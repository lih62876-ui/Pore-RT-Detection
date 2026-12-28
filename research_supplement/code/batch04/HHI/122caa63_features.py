"""Seed-paired post-training inspection. No ROI is ever passed to the detector."""
import argparse, gc, hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from run_records import ARMS,SEEDS,require,sha,cal,load,put,rows,write
from arm_models import install

ENHANCED=('E1','F','H0','H','I')
def build(repo,arm,s,state,device):
    sys.path.insert(0,str(repo))
    from src.core import YAMLConfig
    cfg=YAMLConfig(str(repo/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
        remap_mscoco_category=False,eval_spatial_size=[384,384],HGNetv2={'pretrained':False})
    model=cfg.model
    if arm in ENHANCED:install(model,'E1',s)
    if state:
        model.load_state_dict(torch.load(state,map_location='cpu',weights_only=True),strict=True)
    require(not hasattr(model,'pcas') and not hasattr(model,'ppds'),'unexpected auxiliary inference head')
    total=sum(x.numel() for x in model.parameters())
    require(total==(3735979 if arm in ENHANCED else 3731817),'Unexpected graph '+arm)
    return model.to(device).eval()

def sources(root):
    panel=root/'Pore_RT_NearPair_Spacing_Blur/panel'
    for name in ['Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3','Pore_RT_Checkpoint_S3']:
        dev=root/name/'03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15/original'
        if (dev/'records.csv').is_file():break
    result={}
    for folder,which in ((dev,'val'),(panel,'test')):
        for r in rows(folder/'records.csv'):
            if r['split']==which:result[r['image_id']]=(folder/r['image_path'],int(r['polarity']))
    require(len(result)==2440,'Visual inventory differs')
    return result,{x['pair_id']:x for x in rows(panel/'conditions.csv')}

def image(src,iid):
    path,polarity=src[iid]
    with Image.open(path) as im:arr=np.asarray(im).copy()
    require(arr.shape==(128,128) and arr.dtype==np.uint8,'Unexpected native shape '+iid)
    if polarity==-1:arr=255-arr
    a=np.asarray(Image.fromarray(arr).resize((384,384),Image.Resampling.BILINEAR),dtype=np.float32)/255
    return torch.from_numpy(np.clip(a-np.median(a)+.5,0,1)).unsqueeze(0).repeat(3,1,1)

def sample(out,s):
    """Select deterministically within improvement, regression and ties; do not cherry pick effect size."""
    examples=[]
    for base,treatment,role,metric in [('H0','H','panel','pair_correct'),('E1','I','dev','hit'),('N60B','I','dev','hit')]:
        def tab(a):
            folder=out/a/f'S{s}'/'Evaluation'
            if role=='panel':return {x['pair_id']:x for x in rows(folder/'per_scene.csv')}
            return {x['image_id']+'#'+x['instance_id']:x for x in rows(folder/'pore420.csv') if x['weak']=='1'}
        x,y=tab(base),tab(treatment)
        require(x.keys()==y.keys() and len(x)==(1080 if role=='panel' else 104),'Unpaired examples')
        for i,j,label in [(0,1,'gain'),(1,0,'loss'),(1,1,'both'),(0,0,'neither')]:
            matched=[key for key in x if (int(x[key][base+'_'+metric]),int(y[key][treatment+'_'+metric]))==(i,j)]
            key=min(matched,key=lambda k:hashlib.sha256(k.encode()).digest(),default='')
            examples.append(dict(seed=s,arm=treatment,reference=base,role=role,metric=metric,label=label,n=len(matched),
                denominator=len(x),case=key,reference_hit=i,model_hit=j,figure='',
                source=x[key] if key else None))
    return examples

def geometry(example,conditions):
    r=example['source']
    if example['role']=='panel':
        c=conditions[r['pair_id']]
        cx,cy,radius=map(float,[c['cx'],c['cy'],c['radius']])
        points=[(float(c['x'+i]),float(c['y'+i])) for i in ('1','2')]
        return cx,cy,radius,c['blank_id'],[('Double',c['pair_id'],points),('Wide',c['wide_id'],[(cx,cy)])]
    x,y,radius=map(float,[r['cx_px'],r['cy_px'],r['radius_px']])
    return x,y,radius,r['group_id']+'_blank',[('Weak',r['image_id'],[(x,y)])]

def features(m,pair,device):
    # Capture the feature of each complete image, then apply reference geometry only to the display.
    data={}
    def hook(k):
        def record(module,args,y):data[k]=y.detach().float().cpu().numpy()
        return record
    handles=[m.get_submodule(name).register_forward_hook(hook(k)) for name,k in [
        ('backbone.stages.0','s4'),('encoder.fpn_blocks.0','s16')]]
    try:m(pair.to(device))
    finally:
        for item in handles:item.remove()
    maps={}
    for key,b in data.items():
        require(np.isfinite(b).all(),'Nonfinite features')
        # Normalize the paired difference by the corresponding blank spatial RMS per model/layer.
        scale=np.sqrt((b[1].var(axis=(-2,-1))).mean()+1e-8)
        maps[key]=np.sqrt(((b[0]-b[1])**2).mean(axis=0))/scale
    return maps

def points(rec,iid,role):
    with np.load(rec['panel_predictions' if role=='panel' else 'development_predictions'],allow_pickle=False) as f:
        scores=f[iid+'__scores'].reshape(-1)
        boxes=f[iid+'__boxes'].reshape(-1,4)
        b=boxes[scores>=float(rec['threshold'])]
        return (b[:,:2]+b[:,2:])/2.

def font(n):
    for path in ['DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','arial.ttf']:
        try:return ImageFont.truetype(path,n)
        except OSError:pass
    return ImageFont.load_default()

def view(a,region,cap=None):
    # Image edges are at 0 and 128 in the common native coordinate system.
    crop=tuple(v*a.shape[0]/128 for v in region)
    q=np.asarray(Image.fromarray(a.astype('float32')).transform((220,220),Image.Transform.EXTENT,crop,Image.Resampling.BILINEAR))
    if cap is None:
        lo,hi=np.quantile(q,[.01,.99])
        p=np.clip((q-lo)/max(hi-lo,.02),0,1)
        return Image.fromarray(np.uint8(255*p)).convert('RGB')
    levels=np.clip(q/cap,0,1)
    colors=np.array([[15,24,57],[26,80,135],[30,164,170],[180,225,150],[255,220,74],[255,104,50]])
    z=np.linspace(0,1,len(colors))
    return Image.fromarray(np.uint8(np.stack([np.interp(levels,z,c) for c in colors.T],axis=2)))

def panel_figure(example,images,models,assets,conditions,device,target):
    left,right=example['reference'],example['arm']
    x,y,r,bid,work=geometry(example,conditions)
    half=min(24.,max(12.,4.5*r))
    region=x-half,y-half,x+half,y+half
    box=Image.new('RGB',(1200,90+len(work)*2*268+56),'#f4f7fb')
    draw=ImageDraw.Draw(box)
    title=example['case']+'     '+right+' vs '+left+'    '+example['label']+'  |  S'+str(example['seed'])
    draw.text((22,15),title,fill='#112641',font=font(20))
    for j,t in enumerate(['Input','Stride 4','Stride 16','Predictions']):
        draw.text((130+268*j,58),t,fill='#34577a',font=font(17))
    raw={}
    for i,(kind,iid,marks) in enumerate(work):
        pair=torch.stack([image(images,iid),image(images,bid)])
        feat={a:features(models[a],pair,device) for a in (left,right)}
        gray=view(pair[0,0].numpy(),region)
        caps={k:max(1e-5,max(float(np.quantile(m[k],.9995)) for m in feat.values())) for k in ('s4','s16')}
        for j,a in enumerate((left,right)):
            yy=90+(2*i+j)*268
            draw.text((22,yy+78),kind,fill='#34577a',font=font(17))
            draw.text((22,yy+110),a,fill='#102c4c',font=font(22))
            last=gray.copy();d=ImageDraw.Draw(last)
            pred=points(assets[a],iid,example['role'])
            for xx,yy2 in marks:
                xx=(xx-region[0])*110/half;yy2=(yy2-region[1])*110/half
                d.ellipse((xx-7,yy2-7,xx+7,yy2+7),outline='#80ffef',width=2)
            for xx,yy2 in pred:
                xx=(xx-region[0])*110/half;yy2=(yy2-region[1])*110/half
                d.line((xx-5,yy2,xx+5,yy2),fill='#ff563b',width=3)
                d.line((xx,yy2-5,xx,yy2+5),fill='#ff563b',width=3)
            for col,tile in enumerate([gray,view(feat[a]['s4'],region,caps['s4']),view(feat[a]['s16'],region,caps['s16']),last]):
                box.paste(tile,(130+col*268,yy))
            for k in ('s4','s16'):
                raw[a+'_'+kind+'_'+k]=feat[a][k]
                draw.text((130+(1 if k=='s4' else 2)*268,yy+224),f"0 to {caps[k]:.3g}  |  normalized RMS",fill='#365973',font=font(13))
            raw[a+'_'+kind+'_centres']=pred
            draw.text((934,yy+224),f"threshold {float(assets[a]['threshold']):.4f}",fill='#365973',font=font(14))
    draw.text((25,box.height-46),'Cyan circle = reference centre    Red cross = detection    Maps = image minus same-background blank',fill='#254365',font=font(16))
    box.save(target)
    np.savez_compressed(target.with_suffix('.npz'),**raw)

def benchmark(out,seed,repo,images,assets):
    ids=sorted(assets['B']['fp_by_blank'])
    require(len(ids)==20 and all(sorted(r['fp_by_blank'])==ids for r in assets.values()),'Inconsistent timing inputs')
    imgs=[image(images,i)[None] for i in ids]
    metrics=[];memory={};folder=out/'Visual'/f'S{seed}'
    for a in ARMS:
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        idle=torch.cuda.memory_allocated()
        m=build(repo,a,seed,assets[a]['weights'],'cuda')
        for t in imgs[:3]:m(t.cuda())
        torch.cuda.synchronize()
        memory[a]=[]
        for t in imgs:
            torch.cuda.reset_peak_memory_stats()
            m(t.cuda());torch.cuda.synchronize()
            memory[a].append((torch.cuda.max_memory_allocated()-idle)/2**20)
        metrics.append(dict(seed=seed,arm=a,params=sum(p.numel() for p in m.parameters()),
            gflops=3.345264512 if a in ENHANCED else 3.155151744,inference_mib=max(memory[a]),model_sha256=assets[a]['model_sha256']))
        del m
    gc.collect();torch.cuda.empty_cache()
    models={a:build(repo,a,seed,assets[a]['weights'],'cuda') for a in ARMS}
    inputs=[v.cuda() for v in imgs]
    for j in range(12):
        for m in models.values():m(inputs[j])
    torch.cuda.synchronize()
    times=[]
    for n,(iid,t) in enumerate(zip(ids,inputs,strict=True)):
        samples={a:[] for a in ARMS}
        for j in range(9):
            first=(n+j)%9
            for a in ARMS[first:]+ARMS[:first]:
                t0=torch.cuda.Event(enable_timing=True);t1=torch.cuda.Event(enable_timing=True)
                t0.record();models[a](t);t1.record();t1.synchronize()
                samples[a].append(float(t0.elapsed_time(t1)))
        for a,values in samples.items():
            require(min(values)>0 and np.isfinite(values).all(),'Invalid timing')
            times.append(dict(seed=seed,arm=a,image_id=iid,ms=float(np.median(values)),samples_ms=json.dumps(values)))
    write(folder/'timing.csv',times)
    for m in metrics:m['ms']=float(np.mean([r['ms'] for r in times if r['arm']==m['arm']]))
    write(folder/'efficiency.csv',metrics)
    return models

@torch.inference_mode()
def run(root,out,s):
    folder=out/'Visual'/f'S{s}'
    folder.mkdir(exist_ok=True,parents=True)
    repo=root/'Pore_RT_DFINE_N15_P40_Check/D-FINE'
    require(torch.cuda.device_count()==1 and 'P40' in torch.cuda.get_device_name(0),'Expose a single P40')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    images,conditions=sources(root)
    assets={a:cal(out,a,s) for a in ARMS}
    for reg in assets.values():require(sha(reg['weights'])==reg['model_sha256'],'Model changed')
    models=benchmark(out,s,repo,images,assets)
    examples=sample(out,s)
    for ex in examples:
        if ex['case']:
            file=folder/(ex['arm']+'_vs_'+ex['reference']+'_'+ex['label']+'.png')
            panel_figure(ex,images,models,assets,conditions,'cuda',file)
            ex['figure']=file.relative_to(out).as_posix()
        ex.pop('source')
    write(folder/'representative_cases.csv',examples)
    put(folder/'done.json',dict(status='complete',seed=s,gpu=torch.cuda.get_device_name(0),
        measurements=len(ARMS)*20*9,figures=sum(bool(x['figure']) for x in examples),
        model_sha256={a:r['model_sha256'] for a,r in assets.items()}))
    print('Paired timing and visual examples complete',s,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=SEEDS)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve(),a.seed)
