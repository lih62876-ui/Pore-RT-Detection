"""One locked background-scale or projection run. Production and preflight are separate processes."""
from pathlib import Path
import argparse, hashlib, os, sys, time, math, statistics, gc, json
from collections import Counter
from importlib.metadata import version
import torch
import numpy as np
from run_records import K,SEEDS,NEW,load,put,sha,require,rows,write
from baseline import load_recipe,build_model,state_sha,ObservedViews,order,sequence_digest,write_csv
import n60_data, pandas as pd, functools

def setup(root,device):
    lock=load(K/'training_lock.json')
    cfg=lock['original']
    if device=='cuda':
        require(torch.cuda.device_count()==1 and 'P40' in torch.cuda.get_device_name(0),'Expected one P40')
        changed={name:[ver,version(name)] for name,ver in cfg['packages'].items() if version(name)!=ver}
        require(not changed and torch.version.cuda==cfg['cuda'],'Server library versions differ from N60-B '+str(changed))
    elif os.name=='nt':
        import types
        sys.modules.setdefault('fcntl',types.ModuleType('fcntl'))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    trainer,data,repo,cls=load_recipe(root,dict(config=cfg))
    co=root/'Pore_RT_DFINE_6_Image_Check/dfine_n_coco.pth'
    require(sha(co)==cfg['coco_sha256']==trainer.COCO_SHA256,'Incorrect COCO prior')
    require((trainer.SIZE,trainer.SCALE,trainer.BATCH,trainer.EPOCHS)==(384,3,8,60),'Changed training engine')
    return lock,trainer,data,repo,cls,co


def recipe(t,cls,repo,arm):
    require(arm in ('N60B','J'),'Only B and P3')
    cfg=cls(str(repo/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
        eval_spatial_size=[384,384],remap_mscoco_category=False,**t.ablation.model_overrides(arm=='J'))
    model=cfg.model
    if arm=='J':
        # Native D-FINE bases width on ordinal level. Prepending a level
        # otherwise doubles the old P4/P5 priors in BOTH modes.
        dec=model.decoder
        dec._generate_anchors=functools.partial(dec._generate_anchors,grid_size=.025)
        dec.anchors,dec.valid_mask=dec._generate_anchors()
    return model,cfg

def initialize(ctx,s,device,folder):
    lock,t,data,repo,cls,co=ctx
    old,_,_,_,loaded=build_model(t,cls,repo,co,s,'cpu')
    expected=lock['initialization_sha256' if device=='cuda' else 'cpu_init_local'][str(s)]
    require(loaded==663 and state_sha(old)==expected,'B initialization changed, check PyTorch and engine')
    # Consume EXACTLY the original RNG sequence in the main stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(s)
        model,cfg=recipe(t,cls,repo,'J')
    src=old.state_dict()
    coco=torch.load(co,map_location='cpu',weights_only=True)['model']
    target=model.state_dict()
    require(torch.equal(target['decoder.anchors'][:,2304:],src['decoder.anchors']) and
        torch.equal(target['decoder.valid_mask'][:,2304:],src['decoder.valid_mask']),'Changed P4,P5 anchors')
    params=dict(model.named_parameters())
    ledger=[]; used=set()
    for key,v in target.items():
        source=key; action='direct'; n=v.numel()
        for prefix in ('encoder.input_proj.','encoder.downsample_convs.','encoder.pan_blocks.'):
            if key.startswith(prefix):
                i,tail=key[len(prefix):].split('.',1)
                source=prefix+str(int(i)-1)+'.'+tail if int(i)>0 else None
                action='shift P4/P5 by one'
        if key.startswith(('encoder.fpn_blocks.1.','encoder.lateral_convs.1.')):
            source=None
        if source is None:
            n=0;action='new P3 projection or fusion; native seed'
        elif key in ('decoder.anchors','decoder.valid_mask') or key.endswith('.num_points_scale'):
            source=None;n=0;action='derived buffers regenerated'
        elif any(x in key for x in ('.cross_attn.sampling_offsets.','.cross_attn.attention_weights.')):
            # [head,physical level,point,xy or scalar,input]; never flat prefix-copy.
            a=src[source]; h=8; f=2 if 'sampling_offsets' in key else 1
            v.reshape(h,3,6,f,*v.shape[1:])[:,1:].copy_(a.reshape(h,2,6,f,*a.shape[1:]))
            n=a.numel();action='copy P4/P5 per head; new P3 slice native'
        else:
            require(src[source].shape==v.shape,'Unexpected shape '+key)
            v.copy_(src[source])
            if 'score_head.' in key or key=='decoder.denoising_class_embed.weight':
                n=0;action='one class, identical seeded B initialization, not COCO'
        if source is not None:used.add(source)
        if n:require(torch.equal(src[source],coco[source]),'Wrong prior '+key)
        ledger.append(dict(key=key,source=source or '',kind='parameter' if key in params else 'buffer',
            shape=str(list(v.shape)),values=v.numel(),coco_values=n,other_values=v.numel()-n,reason=action))
    remaining=set(src)-used
    require(all(k in ('decoder.anchors','decoder.valid_mask') or k.endswith('.num_points_scale') for k in remaining),
        'Unused original keys '+str(remaining))
    model.load_state_dict(target,strict=True)
    nums=[q for q in ledger if q['kind']=='parameter']
    total=sum(q['values'] for q in nums); reused=sum(q['coco_values'] for q in nums)
    fresh=sum(q['other_values'] for q in nums if 'one class' not in q['reason'])
    base=sum(x.numel() for x in old.parameters())
    require(total-base==fresh,'Parameter accounting mismatch')
    report=dict(seed=s,device=device,prior_sha256=sha(co),B_parameter_count=base,
        coco_source_parameters=sum(coco[k].numel() for k,_ in old.named_parameters()),
        B_state_sha256=expected,J_state_sha256=state_sha(model),J_parameter_count=total,
        COCO_loaded_parameters=reused,remapped_included=sum(q['coco_values'] for q in nums if q['reason']!='direct'),
        new_P3_native=fresh,one_class_seeded=total-reused-fresh,coverage=reused/total,
        skipped_COCO={k:list(v.shape) for k,v in coco.items() if 'score_head.' in k or k=='decoder.denoising_class_embed.weight'},
        overrides=t.ablation.model_overrides(True),anchor_wh=[.025,.05,.10],B_source_entries=loaded)
    write(folder/'transfer.csv',ledger);put(folder/'transfer.json',report)
    model.to(device)
    crit=cfg.criterion.to(device)
    opt=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':1e-5},
        {'params':list(model.encoder.parameters())+list(model.decoder.parameters()),'lr':1e-4}],weight_decay=1e-4)
    require({id(q) for g in opt.param_groups for q in g['params']}=={id(q) for q in model.parameters()},'Optimizer coverage')
    return model,cfg,crit,opt,report

def plan(s):
    ref=K/'history'/f'S{s}'
    cfg=load(ref/'frozen_config.json'); lock=load(K/'training_lock.json')
    require(sha(K/'data_registration/summary.json')==cfg['training_data_registration_sha256'] and
        sha(ref/'training_view_manifest.csv')==cfg['manifest_sha256'] and
        cfg['initialization_state_sha256']==lock['initialization_sha256'][str(s)],'Reference drift')
    require(all(cfg['baseline_config'][k]==lock['original'][k] for k in cfg['baseline_config'] if k not in ('arm','seed')),'Config drift')
    slots=rows(ref/'training_view_manifest.csv')
    require(len(set(q['image_id'] for q in slots))==1440 and all(q['augmentation_seed']=='' for q in slots),'Unpaired slots')
    for positive,num in [(True,20),(False,4)]:
        counts=Counter(q['workpiece_id'] for q in slots if (int(q['reference_count'])>0)==positive)
        require(len(counts)==60 and set(counts.values())=={num},'Wrong sampled backgrounds')
    orders=[sequence_digest([r['image_id'] for r in slots],order(s,i)) for i in range(60)]
    require(orders==[r['order_sha256'] for r in rows(ref/'per_epoch.csv')],'Unmatched epoch order')
    return slots,orders

def data_views(ctx,s,folder):
    import tempfile
    slots,orders=plan(s)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        template=pd.read_csv(K/'n15_slots_S42.csv',keep_default_na=False,dtype={'augmentation_seed':str})
        bank,manifest=n60_data.build_views(ctx[1],ctx[2],template,Path(tmp))
    idx={row['image_id']:(bank[i],row) for i,row in enumerate(rows(K/'data_registration/training_view_manifest.csv'))}
    views=[]
    for q in slots:
        v,r=idx[q['image_id']]
        require(all(q[k]==r[k] for k in ('reference_count','variant','workpiece_id')) and
            len(v[1]['boxes'])==int(q['reference_count']) and v[0].shape==(384,384),'Invalid training slot')
        views.append(v)
    import shutil
    shutil.copyfile(K/'history'/f'S{s}'/'training_view_manifest.csv',folder/'training_view_manifest.csv')
    return views,slots,orders
