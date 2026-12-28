"""Production graph, optimizer, gradient and native N15/B geometry checks."""
import argparse
import gc
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from arm_models import focal_loss, heatmap_target, install, make_optimizer
from geometry import to_feature

HERE = Path(__file__).resolve().parent


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def gitless_hash(state, names):
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode())
        h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def environment(root, history, device):
    if os.name == 'nt' and device == 'cpu':
        sys.modules.setdefault('fcntl', types.ModuleType('fcntl'))
    history = Path(history or root/'Pore_RT_N15_E384_MLCE')
    ensure((history/'preflight_e.py').is_file(), f'Missing historical E kit {history}')
    sys.path.append(str(history))
    import preflight_e as prior
    from train_e import paths
    s3, source, weights, engine = paths(root)
    pilot = s3/'03_Current/Pore_RT_S1/work/e2_pilot'
    sys.path[:0] = [str(source/'D-FINE'), str(engine), str(pilot)]
    import benchmark
    import training_engine_e as trainer
    from src.core import YAMLConfig
    trainer.benchmark = benchmark
    ensure(prior.sha(weights) == trainer.COCO_SHA256, 'COCO weights hash mismatch')
    torch.set_num_threads(2 if device == 'cuda' else 4)
    if device == 'cuda':
        ensure(torch.cuda.device_count() == 1 and 'P40' in torch.cuda.get_device_name(), 'Expected one visible P40')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return pilot, source/'D-FINE', weights, trainer, YAMLConfig, prior


def samples(pilot, trainer):
    import benchmark
    base = pilot/'inputs/N15'
    orig, labels = benchmark.load_data(base/'original', base/'strata/instances.csv')
    aug, augmented_labels = benchmark.load_data(base/'augmented')
    # Geometry comes from generator labels. Check the strata copy against the original labels.
    _, native = benchmark.load_data(base/'original')
    rows = list(orig[orig.split.eq('train')].itertuples())
    chosen = []
    for category, suffix in [('blank','blank'), ('one','single_weak_small'), ('wide','single_ellipse'),
                             ('near','pair055'), ('dense','cluster5'), ('medium','single_weak_medium')]:
        row = next(r for r in rows if r.image_id.endswith('_'+suffix))
        df = labels[row.image_id]
        cols = ['instance_id','cx_px','cy_px','radius_px',*benchmark.BOX]
        ensure(df[cols].equals(native[row.image_id][cols]), f'Strata/native geometry differs: {row.image_id}')
        chosen.append((category,row,df))
    for category, count in [('transplant_one',1), ('transplant_pair',2)]:
        row = next(r for r in aug.itertuples() if r.variant == 'paste' and r.split == 'train'
                   and len(augmented_labels[r.image_id]) == count)
        chosen.append((category,row,augmented_labels[row.image_id]))
    return chosen


def geometry_checks(chosen, trainer, dest):
    views, maps, audit = [], [], []
    # Overlay left: actual 384 input, transformed simulator centers and detector boxes.
    # Right: Gaussian heatmap blended onto this same input with the exact same markers.
    for category,row,df in chosen:
        view = trainer.encode(row,df)
        gray, target, (size,pad) = view
        native_xy = df[['cx_px','cy_px']].to_numpy(dtype=float)
        native_r = df.radius_px.to_numpy(dtype=float)
        feature,radii = to_feature(native_xy,native_r,(size,size))
        heat,details = heatmap_target(feature,radii,96,96)
        grid = np.floor(feature+.5).astype(int)
        xy = 4*(feature+.5)-.5
        np.testing.assert_allclose((xy+.5-pad)/3-.5,native_xy,rtol=0,atol=1e-10)
        np.testing.assert_allclose(radii*4/3,native_r,rtol=0,atol=1e-10)
        ensure(int((heat == 1).sum()) == len(set(map(tuple,grid))), 'Unexpected peaks or implicit relocation')
        ensure(torch.isfinite(heat).all() and float(heat.min()) >= 0 and float(heat.max()) <= 1,
               f'Invalid heatmap {row.image_id}')
        if not len(df):
            ensure(torch.count_nonzero(heat) == 0, 'Nonzero blank target')
        box = df[trainer.benchmark.BOX].to_numpy(dtype=float)*3+pad
        encoded = target['boxes'].numpy()*384
        np.testing.assert_allclose(np.concatenate((encoded[:,:2]-encoded[:,2:]/2,
                                                   encoded[:,:2]+encoded[:,2:]/2),axis=1), box,atol=1e-4)
        ensure(((xy+.5>=box[:,:2]) & (xy+.5<box[:,2:])).all(), 'Transformed GT outside transformed box')
        gray8 = Image.fromarray(np.rint(gray.numpy()*255).astype(np.uint8))
        panels = [gray8.convert('RGB'),gray8.convert('RGB')]
        mask = Image.fromarray(np.rint(heat[0].numpy()*190).astype(np.uint8)).resize(
            gray8.size,Image.Resampling.BILINEAR)
        panels[1].paste((255,88,28), (0,0,384,384), mask)
        for idx,im in enumerate(panels):
            draw = ImageDraw.Draw(im)
            for point,b,cell in zip(xy,box,grid,strict=True):
                x,y = point.tolist()
                if idx == 0:
                    draw.rectangle(b.tolist(), outline=(72,180,245))
                    draw.line((x-2,y,x+2,y),fill='yellow')
                    draw.line((x,y-2,x,y+2),fill='yellow')
                else:
                    cx,cy = cell*4+1.5
                    draw.ellipse((cx-2,cy-2,cx+2,cy+2),outline='yellow')
        combo = Image.new('RGB',(768,410),'white')
        for idx,im in enumerate(panels):
            combo.paste(im,(384*idx,0))
        ImageDraw.Draw(combo).text((4,388),f'{row.image_id}   native simulator centers + detector boxes    |    PCAS target + discrete peaks',fill='black')
        combo.save(dest/(category+'.png'))
        audit.append(dict(category=category,image_id=row.image_id,variant=row.variant,split=row.split,
                          truth_source=('augmented' if row.variant=='paste' else 'original')+'/instances.csv',
                          width=size,pad=pad,instance_ids=df.instance_id.tolist(),
                          native_xy=native_xy.tolist(),native_radii=native_r.tolist(),
                          input_xy=xy.tolist(),boxes_384=box.tolist(),grid_points=details))
        views.append(view)
        maps.append(heat)
    return views,torch.stack(maps),audit


def valid_norm(value,label):
    ensure(value is not None and torch.isfinite(value).all(), f'Missing/nonfinite gradient: {label}')
    n = float(value.detach().float().norm())
    ensure(np.isfinite(n) and n > 0, f'Zero/nonfinite gradient: {label}')
    return n


def main(root,out,seed,arm,device,history):
    pilot,source,weights,tr,YAMLConfig,prior = environment(root,history,device)
    dest = out/arm/f'S{seed}'/'preflight'
    dest.mkdir(parents=True,exist_ok=True)
    chosen = samples(pilot,tr)
    views,maps,audit = geometry_checks(chosen,tr,dest)
    if arm=='G':
        import pandas as pd
        from center_dataset import prepare
        manifest=pd.DataFrame([dict(image_id=r.image_id,variant=r.variant) for _,r,_ in chosen])
        maps_production=prepare(views,manifest,
            {r.image_id:d for _,r,d in chosen if r.variant=='original'},
            {r.image_id:d for _,r,d in chosen if r.variant=='paste'},dest)
        ensure(torch.equal(maps,torch.stack(maps_production)),'Production geometry and overlay targets differ')
    images,targets = tr.batch_input(views,device)
    torch.manual_seed(seed)
    cfg = YAMLConfig(str(source/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
        eval_spatial_size=[384,384],remap_mscoco_category=False,**tr.ablation.model_overrides(False))
    model = cfg.model
    nload = tr.load_initial_weights(model,weights)
    names = list(model.state_dict())
    initial = gitless_hash(model.state_dict(),names)
    model.to(device).eval()
    with torch.inference_mode():
        ref = prior.capture_tensors(model(images[:1]))
    orig_params = sum(p.numel() for p in model.parameters())
    # Attach the same CPU-initialized branch at the same point as production.
    model.cpu()
    state = torch.get_rng_state().clone()
    cstate = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
    mod = install(model,arm,seed)
    ensure(torch.equal(torch.get_rng_state(),state) and (cstate is None or torch.equal(torch.cuda.get_rng_state(),cstate)), 'New module perturbed the B RNG')
    ensure(initial == gitless_hash(model.state_dict(),names), 'Shared initialization changed')
    model.to(device).eval()
    opt = make_optimizer(model)
    idx = 0 if arm == 'E1' else 1
    registered = {id(p) for p in opt.param_groups[idx]['params']}
    ensure(all(p.requires_grad and id(p) in registered for p in mod.parameters()), 'New parameter omitted from intended LR group')
    stage = model.backbone.stages[0]
    checks = {}
    count = []
    if arm == 'E1':
        alpha = float(mod.alpha.detach()); ensure(abs(alpha-.1)<1e-6,'Unexpected E1 alpha')
        torch.nn.init.zeros_(mod.alpha)
    else:
        aux_hook = mod.register_forward_hook(lambda *args: count.append(1))
    with torch.inference_mode():
        result = prior.capture_tensors(model(images[:1]))
    ensure(ref.keys()==result.keys() and ref, 'Inference output keys changed')
    for k in ref:
        ensure(torch.equal(ref[k],result[k]),'Disabled branch changed prediction '+k)
    checks['disabled_output_max_abs']={k:0. for k in ref}
    if arm == 'E1':
        torch.nn.init.constant_(mod.alpha,alpha)
    else:
        ensure(not count,'Auxiliary head executed in production eval')
        aux_hook.remove()
    (dest/f'architecture_{arm}.txt').write_text(str(model)+'\n',encoding='utf-8')
    prior.synchronize(device)
    stats = prior.bench(model,images[:1],device)
    total = sum(p.numel() for p in model.parameters())
    stats.update(parameters=total,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 active_inference_parameters=orig_params if arm=='G' else total,
                 added_params=total-orig_params)
    if arm=='E1':
        extra=prior.module_extra_flops([1,64,96,96])
        # The registered FLOP counter includes the branch convolutions already.
        stats['estimated_flops']=stats['torch_registered_flops']-extra['conv']+extra['total']
        stats['additional_inference_flops']=extra['total']
    else:
        stats['estimated_flops']=stats['torch_registered_flops']
        stats['additional_inference_flops']=0
        stats['auxiliary_training_only_forward_conv_flops']=int(2*96*96*(64*64*9+64*32*9+32))
    crit = cfg.criterion.to(device).train()
    model.train()
    stage_values=[]
    handle = stage.register_forward_hook(lambda _m,_i,o: stage_values.append(o))
    branch_grad = {}
    if arm == 'E1':
        components = mod.components
        def inspect(f):
            values = components(f)
            for name, x in zip(('C3','C5','C7','fusion','gate'),(*values[0],values[1],values[2]),strict=True):
                ensure(torch.isfinite(x).all(),'Invalid '+name)
                x.register_hook(lambda g, key=name: branch_grad.update({key:valid_norm(g,key)}))
            return values
        mod.components=inspect
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    preds = model(images,targets=targets)
    handle.remove()
    ensure(len(stage_values)==1 and list(stage_values[0].shape)==[8,64,96,96], 'Expected stride 4 stage[0] on real batch of 8')
    det = sum(crit(preds,targets,epoch=0,step=0,global_step=0,epoch_step=180).values())
    loss = det
    if arm=='G':
        logits = mod(stage_values[0])
        target = maps.to(logits)
        centre = focal_loss(logits,target)
        blank_idx = [i for i,x in enumerate(audit) if x['category']=='blank'][0]
        z = logits[blank_idx:blank_idx+1].detach().requires_grad_()
        b_loss = focal_loss(z,target[blank_idx:blank_idx+1])
        blank_grad = torch.autograd.grad(b_loss,z)[0]
        ensure((blank_grad >= 0).all(), 'Blank loss must suppress high logits')
        shared_name,shared = next((n,p) for n,p in stage.named_parameters() if p.ndim==4 and p.requires_grad)
        def shared_norm(objective):
            return torch.autograd.grad(objective,shared,retain_graph=True)[0].detach()
        g1,g2 = shared_norm(det),shared_norm(.1*centre)
        n1,n2=valid_norm(g1,'shared detection'),valid_norm(g2,'shared PCAS')
        checks.update(shared_parameter='backbone.stages.0.'+shared_name,
                      shared_detection_gradient_l2=n1,shared_weighted_center_gradient_l2=n2,
                      shared_gradient_norm_ratio=n2/n1,
                      shared_gradient_cosine=float(torch.nn.functional.cosine_similarity(g1.flatten(),g2.flatten(),dim=0)),
                      center_loss=float(centre.detach()),weighted_center_loss=float(.1*centre.detach()),
                      completely_blank_center_loss=float(b_loss.detach()),
                      blank_negative_grad_l2=valid_norm(blank_grad,'blank negatives'),
                      blank_center_positives=int(target[blank_idx].eq(1).sum()),lambda_center=.1)
        loss = det+.1*centre
    ensure(torch.isfinite(loss).all(),'Nonfinite combined loss')
    loss.backward()
    checks['gradient_norms']={n:valid_norm(p.grad,n) for n,p in mod.named_parameters()}
    ensure(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()), 'Nonfinite gradient in original network')
    if arm=='E1':
        ensure(len(branch_grad)==5,'Missing scale gradient')
        del mod.components
        checks['branch_gradient_norm']=branch_grad
    checks['gradient_norm_before_clip']=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True))
    opt.step()
    ensure(all(torch.isfinite(p).all() for p in model.parameters()), 'Nonfinite parameters after optimizer update')
    stats['verification_peak_mib']=prior.mib(device)
    stats['detection_loss']=float(det.detach())
    stats['preflight_train_loss']=float(loss.detach())
    # One genuine production-loop update also tests stage hooks, logging, objective assembly
    # and label routing. Release the manual gradient audit before measuring ordinary training.
    del loss,det,preds,images,targets,opt
    stage_values.clear()
    if arm=='G':
        del logits,target,z,b_loss,blank_grad,centre,g1,g2
    gc.collect()
    model.zero_grad(set_to_none=True)
    if device=='cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    from epoch_pair import train_epoch
    opt=make_optimizer(model)
    small_epoch=train_epoch(tr,model,crit,opt,views,seed,0,device,arm,list(maps) if arm=='G' else None)
    ensure(small_epoch['batches']==1 and np.isfinite(small_epoch['mean_loss']), 'Production batch failed')
    stats['peak_train_mib']=prior.mib(device)
    checks['production_one_batch']=small_epoch
    report=dict(status='passed',device=device,arm=arm,seed=seed,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
        torch=str(torch.__version__),dtype='float32',shared_state_sha256=initial,original_COCO_sha256=prior.sha(weights),
        coco_entries=nload,rng_unchanged=True,optimizer_lr=opt.param_groups[idx]['lr'],stride=4,
        insertion='backbone.stages.0 output',input_output_shape=[1,64,96,96],metrics={arm:stats},
        geometry='Exact simulator centers/radii; B views: isotropic 3x bilinear resize, centered pad; no random geometric transforms. Coordinates on pixel centers. Width example is original B single_ellipse; ordinary paste examples checked separately.',
        source_files={f:prior.sha(HERE/f) for f in ('arm_models.py','geometry.py','mlce.py','center_dataset.py','epoch_pair.py','preflight_pair.py')},
        checks=checks,training_input_ids=[x['image_id'] for x in audit],per_view=audit)
    tr.write_json(dest/'summary.json',report)
    print(f'{arm} S{seed} {device} engineering preflight passed: {dest}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=[42,142,242])
    p.add_argument('--arm',required=True,choices=['E1','G'])
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--history-kit',type=Path)
    a=p.parse_args()
    main(a.root.resolve(),a.out.resolve(),a.seed,a.arm,a.device,a.history_kit)
