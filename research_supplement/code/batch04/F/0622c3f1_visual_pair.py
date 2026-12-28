"""Frozen four-way paired feature audit. No model updates or new thresholds."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch

from arm_models import install

KIT=Path(__file__).resolve().parent
VH=KIT/"visual_history"
ARMS=("B","C","E1","F")
EXTRA=("E1","F")
SEEDED=(42,142,242)
STAGES={"input":"gray384 after frozen preprocessing", "shallow":"backbone.stages.0 before enhancement",
        "enhanced":"backbone.mlce output","fusion_input":"encoder.input_proj.0","fusion_output":"encoder.fpn_blocks.0",
        "residual":"enhanced minus shallow","gate":"backbone.mlce spatial sigmoid gate",
        **{f"contrast{k}":f"MLCE {k}x{k} signed contrast" for k in (3,5,7)}}

def ensure(cond,msg):
    if not cond: raise ValueError(msg)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def js(p):return json.loads(p.read_bytes())

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(p,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    ensure(keys,'No rows in '+str(p))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)

def save_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')

def assets(root,out,seed):
    current=out/'F'/f'S{seed}'
    registered=js(out/'inputs.json')['historical'][str(seed)]
    result={}
    for arm in ARMS:
        ev=(current if arm=='F' else KIT/'history'/f'S{seed}'/arm)/'Evaluation'
        reg=js(ev/'calibration.json')['models'][arm]
        weight=current/'F/model.pth' if arm=='F' else Path(registered[arm]['weight'])
        ensure(sha(weight)==reg['model_sha256'],'Model mismatch '+str(weight))
        devs=[weight.parent/'validation_predictions.npz']
        if arm!='F':devs.append(ev/'validation_predictions.npz')
        dev=next((p for p in devs if p.exists() and sha(p)==reg['prediction_sha256']),None)
        ensure(dev is not None,'No matching development predictions for '+arm)
        result[arm]=(reg,weight,dev,ev)
    return result

def environment(root):
    scripts=js(VH/'index.json')['scripts']
    hist=VH/'reference'
    for script,expected in scripts.items():
        ensure(sha(hist/script)==expected,'Historical feature code changed: '+script)
    sys.path.insert(0,str(hist))
    import visual_e
    repo=root/'Pore_RT_DFINE_N15_P40_Check/D-FINE'
    visual_e.history.source_check(repo)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return visual_e,repo

def build(repo,weight,arm,seed,device):
    sys.path.insert(0,str(repo))
    from src.core import YAMLConfig
    cfg=YAMLConfig(str(repo/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
                   remap_mscoco_category=False,eval_spatial_size=[384,384],HGNetv2={"pretrained":False})
    model=cfg.model
    module=install(model,'E1',seed) if arm in EXTRA else None
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
    return model.to(device).eval(),module,cfg.postprocessor.to(device).eval()

def capture(model,module,post,batches,targets,tmp,dev,device,history,arm):
    cache={};replay=[]
    def hook(name):
        def grab(mod,args,value):cache[name]=value
        return grab
    def mlce(mod,args,value):
        raw=args[0]
        branches,_,gate=mod.components(raw)
        cache.update(shallow=raw,enhanced=value,residual=value-raw,gate=gate)
        for k,b in zip((3,5,7),branches):cache[f"contrast{k}"]=b
    handles=[model.get_submodule(STAGES[k]).register_forward_hook(hook(k)) for k in ('fusion_input','fusion_output')]
    handles.append(module.register_forward_hook(mlce) if module is not None else
                   model.backbone.stages[0].register_forward_hook(hook('shallow')))
    try:
        for ids,inputs in batches:
            cache.clear()
            results=post(model(inputs.to(device)),torch.full((len(ids),2),384,device=device))
            for i,iid in enumerate(ids):
                if iid not in targets:continue
                record={k:v[i].float().cpu().numpy() for k,v in cache.items()}
                for k,t in record.items():
                    side=24 if k.startswith('fusion') else 96
                    ensure(t.shape[-2:]==(side,side) and np.isfinite(t).all(),f'Invalid feature {k}/{iid}')
                np.savez(tmp/(iid+'.npz'),**record)
                rep=history.comparison(history.native_boxes(results[i]),(dev[iid+'__boxes'],dev[iid+'__scores']))
                replay.append(dict(arm=arm,image_id=iid,**rep))
    finally:
        for h in handles:h.remove()
    ensure(len(replay)==len(targets),'Incomplete feature replay')
    return replay

def reuse(root,seed,arm,reg,cases,dest):
    """Only consume cryptographically bound exports. C42 stores tensors before normalization."""
    r=js(VH/'index.json')[str(seed)].get(arm)
    if not r or r['model_sha256']!=reg['model_sha256']:return None
    prior=root/r['path']
    if not all((prior/k).is_file() and sha(prior/k)==v for k,v in r['files'].items()):return None
    if arm=='C':return prior/'raw/C'
    rows=[q for q in read(prior/'Visual/layer_responses.csv') if q['arm']==arm and q['stage']!='input']
    extra=read(prior/'Visual/per_pore_mechanism.csv') if arm=='E1' else []
    for case in cases:
        name=f"{arm}_{case['image_id']}.npz"
        p=prior/'Visual/normalized_maps'/name
        with np.load(p,allow_pickle=False) as z:
            np.savez_compressed(dest/'normalized_maps'/name,**{k:z[k] for k in z.files if not k.startswith('input__')})
    return rows,extra
 
def scored(visual,seed,arm,case,name,positive,blank,maps):
    fields,stats=visual.responses(positive,blank,case)
    maps.update({name+'__'+label:value for label,value in fields.items()})
    return dict(seed=seed,arm=arm,image_id=case['image_id'],instance_id=case['instance_id'],
                blank_id=case['blank_id'],background=case['workpiece_id'],stage=name,
                module=STAGES[name],stride=384//positive.shape[-1],**stats)

def norm_from_raw(visual,seed,arm,cases,dest,tmp):
    rows=[];extra=[]
    for case in cases:
        iid,bid=case['image_id'],case['blank_id']
        with np.load(tmp/(iid+'.npz'),allow_pickle=False) as a,np.load(tmp/(bid+'.npz'),allow_pickle=False) as b:
            maps={};stages={}
            for key in sorted(a.files):
                name={'pre':'fusion_input','post':'fusion_output'}.get(key,key)
                stages[name]=scored(visual,seed,arm,case,name,a[key],b[key],maps)
            if arm in EXTRA:
                reference=stages['shallow']['blank_texture_scale']
                extra.append(dict(image_id=iid,background=case['workpiece_id'],
                    residual_relative_rms=float(np.linalg.norm(a['residual'].astype(float))/max(np.linalg.norm(a['shallow'].astype(float)),1e-12)),
                    paired_residual_over_shallow_scale=stages['residual']['change_region_raw']/reference if reference>0 else None,
                    gate_pore=stages['gate']['positive_scalar_at_pore'],gate_background=stages['gate']['positive_scalar_bg_mean']))
        rows+=list(stages.values())
        np.savez_compressed(dest/'normalized_maps'/f'{arm}_{iid}.npz',**maps)
    return rows,extra

def draw(case,dest,visual,boxes,labels,extra=False):
    from visual_plots import tile,finite_limit
    iid=case['image_id']
    native={}
    for mode,path in [('positive','image_path'),('blank','blank_path')]:
        with Image.open(visual.REF/case[path]) as f:native[mode]=np.asarray(f,dtype=float)
    native['change']=np.abs(native['positive']-native['blank'])
    band=tuple(np.quantile([native['positive'],native['blank']],[.01,.99]))
    modes=('positive','blank','change')
    order=EXTRA if extra else ARMS
    stages=(('shallow','contrast3','contrast5','contrast7','gate','residual','enhanced') if extra else
        ('gray','shallow','fusion_input','fusion_output','boxes'))
    titles=(('Before MLCE','Contrast 3','Contrast 5','Contrast 7','Gate','Residual','After MLCE') if extra else
        ('Native image','Backbone /4','Before fusion /16','After fusion /16','Frozen alarms'))
    side=132;left=115;step=144
    heading=102
    height=heading+len(order)*(3*step+8)
    img=Image.new('RGB',(left+len(stages)*step,height),'white')
    canvas=ImageDraw.Draw(img)
    canvas.text((7,4),f"{iid}   |   cyan: one radius   |   amber: frozen detector calls   |   field: 36 x 36 px",fill='#132f46')
    canvas.text((7,20),"Paired blank used for normalization. All models share each column's scale for images and a separate scale for change.",fill='#495767')
    for j,title in enumerate(titles):canvas.text((left+j*step,39),title,fill='#132f46')
    scales=[]
    for i,a in enumerate(order):
        for row,mode in enumerate(modes):
            y=heading+i*(3*step+8)+row*step
            canvas.text((7,y+42),a+'  '+mode,fill='#132f46')
            if mode!='change':
                info=labels[a]
                rank=info[mode+'_rank'];score=info[mode+'_score']
                caption=f'#{rank}   {score:.3f}' if rank is not None else 'No candidate'
                canvas.text((7,y+60),caption,fill='#145b58')
        canvas.line((7,y+side+4,img.width-10,y+side+4),fill='#c9d4dd')
    with ExitStack() as stack:
        maps={a:stack.enter_context(np.load(dest/'normalized_maps'/f'{a}_{iid}.npz',allow_pickle=False)) for a in order}
        for j,stage in enumerate(stages):
            raw=stage in ('gray','boxes')
            for row,mode in enumerate(modes):
                if stage=='boxes' and mode=='change':continue
                mm=('positive','blank') if mode!='change' else ('change',)
                if raw:
                    lim=band if mode!='change' else (0,max(float(native['change'].max()),1))
                else:
                    lim=(0,finite_limit([z[stage+'__'+m] for z in maps.values() for m in mm],q=1.0 if mode=='change' else 0.995))
                if mode!='blank':
                    leftcol=left+j*step
                    if mode=='positive':
                        for i,val in enumerate(np.linspace(0,1,side)):
                            rgb=[val]*3 if raw else [min(1,2*val),np.clip(2*val-.6,0,1),.15+.5*val]
                            canvas.line((leftcol+i,55,leftcol+i,61),fill=tuple(int(255*o) for o in rgb))
                    txt='Img' if mode=='positive' else 'Diff'
                    canvas.text((leftcol,65 if mode=='positive' else 79),f'{txt} {lim[0]:.3g} to {lim[1]:.3g}',fill='#37465a')
                scales.append(dict(image_id=iid,arm_set='+'.join(order),layer=stage,mode=mode,min=float(lim[0]),max=float(lim[1])))
                for i,a in enumerate(order):
                    y=heading+i*(3*step+8)+row*step
                    data=native[mode] if raw else maps[a][stage+'__'+mode]
                    if not np.isfinite(data).any():
                        canvas.text((left+j*step,y+60),'No blank scale',fill='#616777')
                        continue
                    overlay=boxes[a][mode] if stage=='boxes' else None
                    img.paste(tile(data,case,lim,raw,overlay,side),(left+j*step,y))
    img.save(dest/'figures'/(('mlce_' if extra else 'layers_')+iid+'.png'))
    return scales

def illustrations(cases,sv,seed,visual,dest,src):
    calls=[];scales=[];examples=[]
    with ExitStack() as stack:
        predictions={a:stack.enter_context(np.load(src[a][2],allow_pickle=False)) for a in ARMS}
        for case in cases:
            iid=case['image_id'];labels={};boxes={}
            for a in ARMS:
                boxes[a]={}
                rec=dict(image_id=iid,blank_id=case['blank_id'],background=case['workpiece_id'],arm=a,seed=seed)
                for mode,idx in [('positive',iid),('blank',case['blank_id'])]:
                    metrics,boxes[a][mode]=visual.candidate(predictions[a],idx,case,float(src[a][0]['threshold']))
                    rec.update({mode+'_'+key:value for key,value in metrics.items()})
                calls.append(rec);labels[a]=rec
            for detail in (False,True):scales.extend(draw(case,dest,visual,boxes,labels,detail))
            hits={a:labels[a]['positive_localized'] for a in ARMS}
            cls={0:'持平',1:'改善',-1:'退化'}
            examples.append(dict(seed=seed,image_id=iid,background=case['workpiece_id'],
                        **hits,**{f'F_vs_{a}':cls[hits['F']-hits[a]] for a in ARMS[:-1]}))
    for a in ARMS:
        expected={r['image_id']:int(r[a+'_hit']) for r in read(src[a][3]/'weak104.csv') if int(r['isolated'])}
        actual={r['image_id']:r['positive_localized'] for r in calls if r['arm']==a}
        ensure(actual==expected and len(actual)==21,'Frozen isolated calls differ for '+a)
    save(dest/'candidate_calls.csv',calls);save(dest/'figure_scales.csv',scales);save(dest/'cases.csv',examples)
    return examples

def case_report(seed,examples,dest):
    report=[f'# 种子 {seed} 的孤立弱孔和配对空白图','',
        '四组均使用第 60 轮模型，图中的报警框经过各模型冻结阈值筛选。表内 1 表示孔心一个半径内有有效匹配，0 表示没有。改善、退化和持平只按该二元状态分组。','',
        '每个模型依次显示原生灰度图、配对空白图和差异图对应的特征。青圈标记一个等效孔半径，金框标记检测框。左侧标记阈值筛选前孔附近最高分候选的图内名次与分数。各层响应按本模型、本层空白纹理作归一化，模型之间同列共用色标。原图列使用灰度值。含孔、空白图共用一组范围，差异图使用单独范围。','',
        '| 图像 | B | C | E1 | F | F 相对 E1 | 特征与候选 | 细节 |','|---|---:|---:|---:|---:|---|---|---|']
    for row in sorted(examples,key=lambda r:r['image_id']):
        iid=row['image_id']
        report.append(f"| {iid} | {row['B']} | {row['C']} | {row['E1']} | {row['F']} | {row['F_vs_E1']} | [四组对照](figures/layers_{iid}.png) | [增强分支](figures/mlce_{iid}.png) |")
    report.extend(['','[逐层记录](layer_responses.csv) · [配对候选](candidate_calls.csv) · [分支与门控](per_pore_mechanism.csv) · [原始数据配对核查](pair_audit.csv)'])
    (dest/'results_zh.md').write_text('\n'.join(report)+'\n',encoding='utf8')

@torch.inference_mode()
def run(root,out,seed,device):
    visual,repo=environment(root);history=visual.history
    sv=out/'F'/f'S{seed}'
    dest=sv/'Visual'
    for name in ('native_images','figures','normalized_maps'):(dest/name).mkdir(exist_ok=True,parents=True)
    src=assets(root,out,seed)
    cases=read(visual.REF/'cases.csv')
    audit=visual.audit_inputs(cases)
    ensure(len(audit)==21 and all(r['status']=='matched' for r in audit),'Expected 21 registered strict pairs')
    save(dest/'pair_audit.csv',audit)
    targets,batches=history.batches(history.original_data(root),cases)
    layers=[];effects=[];replays=[];reuse_log={}
    for case in cases:
        inputs=[]
        for key in ('image_path','blank_path'):
            p=visual.REF/case[key]
            shutil.copyfile(p,dest/'native_images'/p.name)
            inputs.append(history.encode(p,int(case['polarity'])).numpy()[None])
        for arm in ARMS:
            layers.append(scored(visual,seed,arm,case,'input',*inputs,{}))
    for arm in ARMS:
        reg,weight,devpath,_=src[arm]
        records=reuse(root,seed,arm,reg,cases,dest)
        if records is None:
            model,module,post=build(repo,weight,arm,seed,device)
            with tempfile.TemporaryDirectory(prefix='vis_raw_',dir=dest) as work,np.load(devpath,allow_pickle=False) as dev:
                replays.extend(capture(model,module,post,batches,targets,Path(work),dev,device,history,arm))
                rows,extra=norm_from_raw(visual,seed,arm,cases,dest,Path(work))
            del model,module,post
            reuse_log[arm]='frozen feature forward only'
        elif isinstance(records,Path):
            rows,extra=norm_from_raw(visual,seed,arm,cases,dest,records)
            reuse_log[arm]='reused archived C tensors and re-normalized'
        else:
            rows,extra=records
            reuse_log[arm]='reused archived normalized features'
        for r in rows:
            ensure(r['arm']==arm and int(r['seed'])==seed,'Mixed feature source')
        layers+=rows
        effects.extend(dict(seed=seed,arm=arm,**r) for r in extra)
    ensure(len(effects)==42 and len(layers)==21*(4+4+10+10),'Incorrect feature count')
    save(dest/'layer_responses.csv',layers)
    save(dest/'per_pore_mechanism.csv',effects);save(dest/'candidate_replay.csv',replays)
    examples=illustrations(cases,sv,seed,visual,dest,src)
    case_report(seed,examples,dest)
    save_json(dest/'mechanism.json',dict(status='complete',seed=seed,arm='F',strict_pairs=21,
            model_sha256={a:src[a][0]['model_sha256'] for a in ARMS},
            prediction_sha256={a:src[a][0]['prediction_sha256'] for a in ARMS},
            models={a:dict(isolated_kept=sum(r[a] for r in examples),source=reuse_log[a]) for a in ARMS},
            backgrounds=len({x['workpiece_id'] for x in cases}),
            normalization='per-case, per-model and per-layer blank local RMS texture scale; legacy visual_e.responses',
            feature_replay_total=len(replays),feature_replay_exact=sum(r['array_identical'] for r in replays),
            detection='All alarm and ranking information comes from official development prediction arrays.'))
    print('Completed 21 paired feature comparisons on B, C, E1 and F',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDED,required=True);p.add_argument('--arm',choices=['F'],required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=p.parse_args()
    run(args.root.resolve(),args.out.resolve(),args.seed,args.device)
