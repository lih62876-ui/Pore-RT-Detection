"""Paired post-training diagnostics. No changes to scores or training. Image transform and display LUT from JK features.py."""
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from run_records import ARMS,rows,write,put,require
STRIDES={'N60B':(16,32),'J':(8,16,32)}
OUTCOMES=('gain','loss','both','neither')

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

def native(src,iid):
    path,polarity=src[iid]
    with Image.open(path) as im:arr=np.asarray(im).copy()
    require(arr.shape==(128,128) and arr.dtype==np.uint8,'Unexpected native shape '+iid)
    if polarity==-1:arr=255-arr
    return arr

def image(src,iid):
    arr=native(src,iid)
    a=np.asarray(Image.fromarray(arr).resize((384,384),Image.Resampling.BILINEAR),dtype=np.float32)/255
    return torch.from_numpy(np.clip(a-np.median(a)+.5,0,1)).unsqueeze(0).repeat(3,1,1)

@lru_cache(maxsize=12)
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


def outcome(b,j):
    return {(0,1):'gain',(1,0):'loss',(0,0):'neither',(1,1):'both'}[int(b),int(j)]

def paired_data(out,seed,conditions):
    def table(fname,ids):
        pair={}
        for arm in ARMS:
            recs=rows(out/arm/f'S{seed}'/'Evaluation'/(fname+'.csv'))
            x={tuple(r[k] for k in ids.split()):r for r in recs}
            require(len(x)==len(recs),'Repeated key in '+fname)
            if not pair:pair=x
            else:
                require(x.keys()==pair.keys(),'Unpaired '+fname)
                for key,r in x.items():pair[key].update({k:v for k,v in r.items() if k.startswith(arm+'_')})
        return list(pair.values())
    sites=defaultdict(list)
    index={}
    for role,file,idkey in [('dev','dev_films','image_id'),('panel','blank_fp','blank_id')]:
        for rec in table(file,idkey):
            iid=rec[idkey]
            b,j=(int(rec[arm+'_fp']) for arm in ARMS)
            index[iid]=dict(group_id=rec['group_id'],role=role,scene=rec.get('scene','blank'),fp_B=b,fp_J=j)
    changes=[]
    for r in table('pore420','image_id instance_id'):
        iid=r['image_id']
        p={k:r[k] for k in ('group_id','image_id','instance_id','weak','isolated','diameter_px','cnr','cnr_bin','blur_sigma_px','spacing_stratum','signal_cnr','scene','n_gt','cx_px','cy_px','radius_px')}
        p.update(outcome=outcome(r['N60B_hit'],r['J_hit']))
        for arm in ARMS:p.update({arm+'_'+k:r[arm+'_'+k] for k in ('hit','rank','distance_r','score')})
        changes.append(p)
        sites[iid].append((float(r['cx_px']),float(r['cy_px']),float(r['radius_px']),r['instance_id'],p['outcome']))
        index[iid]['isolated']=r['isolated']=='1'
    require(len(changes)==420 and sum(int(p['isolated']) for p in changes)==21,'Unexpected dev support')
    for r in table('per_scene','pair_id'):
        c=conditions[r['pair_id']]
        label=outcome(r['N60B_pair_correct'],r['J_pair_correct'])
        for kind in ('pair','wide'):
            iid=r[kind+'_id']
            index[iid]=dict(group_id=r['group_id'],role='panel',scene=kind,pair_id=r['pair_id'],ratio=c['ratio'],psf=c['psf'],
                pair_outcome=label,same_pixels=r['pair_wide_same_pixels'],clue=r['specific_clue'])
            if kind=='pair':
                sites[iid]=[(float(c['x'+i]),float(c['y'+i]),float(c['radius']),i,label) for i in ('1','2')]
            else:sites[iid]=[(float(c['cx']),float(c['cy']),float(r['wide_equivalent_radius']),'1',label)]
    require(len(index)==2440 and len(sites)==2380,'Wrong scene count')
    return sites,index,changes

def select(index,sites,seed):
    selected=[]
    for category in ('isolated','panel'):
        ids=[iid for iid,r in index.items() if (r.get('isolated') if category=='isolated' else r['scene']=='pair')]
        require(len(ids)==(21 if category=='isolated' else 1080),'case denominator')
        for label in OUTCOMES:
            group=[i for i in ids if sites[i][0][4]==label]
            iid=min(group,key=lambda k:hashlib.sha256(k.encode()).digest(),default='')
            selected.append(dict(seed=seed,category=category,endpoint='hit' if category=='isolated' else 'PairCorrect',
                outcome=label,n=len(group),denominator=len(ids),image_id=iid,figure=category+'_'+label+'.png' if iid else ''))
    return selected

@contextmanager
def traced(m,arm):
    d=m.decoder
    expected=STRIDES[arm]
    require(not m.training and tuple(d.feat_strides)==expected and d.num_queries==300 and d.query_select_method=='default','Unexpected decoder')
    before=d._select_topk
    original=d.__dict__.get('_select_topk')
    maps={}; data={}; handles=[]
    def capture(k):
        def hook(module,args,y):maps[k]=y.detach()
        return hook
    def post(module,args,y):
        require(len(y)==len(expected),'decoder inputs')
        for s,f in zip(expected,y):maps[f'post{s}']=f.detach()
    def traced_select(memory,logits,anchors,k):
        result=before(memory,logits,anchors,k)
        scores,idx=torch.topk(logits.max(-1).values,k,dim=-1)
        target=anchors.gather(1,idx.unsqueeze(-1).expand(-1,-1,4))
        require(torch.equal(target,result[2]),'Selected anchors do not match trace')
        require(memory.shape[1]==sum((384//s)**2 for s in expected),'encoder token count')
        data.update(index=idx,proposal=scores.sigmoid())
        return result
    try:
        for i,s in enumerate((4,8,16,32)):
            handles.append(m.get_submodule(f'backbone.stages.{i}').register_forward_hook(capture(f's{s}')))
        for i,s in enumerate(expected):
            handles.append(m.get_submodule(f'encoder.input_proj.{i}').register_forward_hook(capture(f'pre{s}')))
        handles.append(m.encoder.register_forward_hook(post))
        d._select_topk=traced_select
        yield maps,data
    finally:
        for h in handles:h.remove()
        if original is None:del d._select_topk
        else:d._select_topk=original

def responses(maps,blank):
    out={}
    for k,f in maps.items():
        a=f.float()
        b=blank[k]
        mu=b.mean((-1,-2),keepdim=True)
        scale=(b-mu).square().mean().add(1e-8).sqrt()
        pos=(a-mu).square().mean(1).sqrt()/scale
        neg=(b-mu).square().mean(1).sqrt()/scale
        diff=(a-b).square().mean(1).sqrt()/scale
        out[k]=torch.stack((pos,neg.expand_as(pos),diff),dim=1).cpu().numpy()
        require(np.isfinite(out[k]).all(),'nonfinite '+k)
    return out

@lru_cache(maxsize=8)
def grid(side):
    v=(np.arange(side)+.5)*128/side-.5
    return np.meshgrid(v,v)

def summarize_maps(features,site):
    cx,cy,r=site[:3]
    for k,m in features.items():
        side=m.shape[-1];step=128/side
        x,y=grid(side)
        dist=np.hypot(x-cx,y-cy)
        core=dist<=r
        if not core.any():core=dist==dist.min()
        ring=(dist>=max(2*r,1.5*step))&(dist<max(4*r,3.5*step))
        require(ring.any(),'no local background')
        center=m[:,core].mean(1);ref=m[:,ring].mean(1)
        yield dict(layer=k,stride=384//side,diameter_cells=2*r/step,core_n=int(core.sum()),ring_n=int(ring.sum()),
                   positive=center[0],positive_ring=ref[0],blank=center[1],blank_ring=ref[1],
                   relative_positive=center[0]-ref[0],relative_blank=center[1]-ref[1],
                   change_of_contrast=(center[0]-ref[0])-(center[1]-ref[1]),
                   paired_rms=center[2],paired_ring=ref[2],paired_excess=center[2]-ref[2])


def query_stats(arm,idx,raw,final,boxes):
    starts=np.cumsum([(384//s)**2 for s in STRIDES[arm]])
    levels=np.asarray(STRIDES[arm])[np.searchsorted(starts,idx,side='right')]
    require(len(levels)==300 and np.isfinite(final).all() and np.isfinite(raw).all() and np.isfinite(boxes).all(),'invalid queries')
    stats={f's{s}_query':int(np.count_nonzero(levels==s)) for s in (8,16,32)}
    top=np.argsort(-final,kind='stable')[:10]
    stats.update({f's{s}_final_top10':int(np.count_nonzero(levels[top]==s)) for s in (8,16,32)})
    return stats

def audit_blank(src,iid,bid,sites):
    a=native(src,iid); b=native(src,bid)
    mask=np.ones(a.shape,bool)
    y,x=np.indices(a.shape)
    for cx,cy,r,_,_ in sites:mask&=np.hypot(x-cx,y-cy)>max(12.,4*r)
    return dict(image_id=iid,blank_id=bid,outer_pixels=int(mask.sum()),different_outer=int((a[mask]!=b[mask]).sum()),
                median_shift_dn=float(np.median(a))-float(np.median(b)),different_pixels=int((a!=b).sum()))

def texture(a):
    x=a.astype(float)
    return dict(blank_sd_dn=float(x.std()),texture_rms=float(np.sqrt(.5*(np.mean(np.diff(x,axis=0)**2)+np.mean(np.diff(x,axis=1)**2)))))

def background_stats(images,src):
    table=[]
    for bid,b in sorted(images.items()):
        if b['scene']!='blank':continue
        group=b['group_id']
        recs=[r for r in images.values() if r['group_id']==group and r['role']==b['role'] and 'fp_B' in r]
        x=sum(r['fp_B'] for r in recs);y=sum(r['fp_J'] for r in recs)
        table.append(dict(group_id=group,blank_id=bid,role=b['role'],n_images=len(recs),fp_B=x,fp_J=y,delta_fp=y-x,
                          blank_fp_B=b['fp_B'],blank_fp_J=b['fp_J'],**texture(native(src,bid))))
    require(len(table)==60,'wrong background inventory')
    for role in ('dev','panel'):
        subset=sorted((r for r in table if r['role']==role),key=lambda r:(r['texture_rms'],r['group_id']))
        for i,r in enumerate(subset):r['texture_quartile']=1+4*i//len(subset)
    return table

def summary_rows(records,fields,values):
    groups=defaultdict(list)
    for r in records:groups[tuple(r[z] for z in fields)].append(r)
    for key,g in sorted(groups.items()):
        r=dict(zip(fields,key))
        r['n']=len(g)
        for v in values:r['mean_'+v]=float(np.mean([float(x[v]) for x in g]))
        yield r

def strata(changes):
    result=[]
    for scope in ['all','weak']:
        t=[r for r in changes if scope=='all' or r['weak']=='1']
        for key in ['scene','diameter_px','cnr_bin','blur_sigma_px','spacing_stratum','group_id']:
            for value in sorted({r[key] for r in t}):
                grp=[r for r in t if r[key]==value]
                result.append(dict(scope=scope,field=key,value=value,n=len(grp),n_backgrounds=len(set(x['group_id'] for x in grp)),
                        **{k:sum(r['outcome']==k for r in grp) for k in OUTCOMES}))
    return result

def scan(folder,src,arm,m,groups,sites,index,chosen):
    device=next(m.parameters()).device
    detail=[];queries=[];records=[];maps_saved={};local=[]
    with traced(m,arm) as (maps,data):
        for bid,keys in sorted(groups.items()):
            for i in range(0,len(keys),8):
                ids=keys[i:i+8]
                x=torch.stack([image(src,k) for k in ids]).to(device)
                maps.clear();data.clear()
                result=m(x)
                if i==0:
                    require(ids[0]==bid,'Missing blank')
                    blank={k:v[:1].float().clone() for k,v in maps.items()}
                require(len(maps)==4+2*len(STRIDES[arm]),'missing taps')
                for key,v in maps.items():
                    side=384//int(''.join(c for c in key if c.isdigit()))
                    require(v.shape[-2:]==(side,side),'wrong feature extent')
                response=responses(maps,blank)
                indices=data['index'].cpu().numpy().astype(np.int16)
                proposal=data['proposal'].cpu().numpy()
                final=result['pred_logits'].sigmoid().squeeze(-1).cpu().numpy()
                boxes=result['pred_boxes'].cpu().numpy()
                for j,iid in enumerate(ids):
                    r=index[iid]
                    row=dict(arm=arm,group_id=r['group_id'],role=r['role'],scene=r['scene'],image_id=iid,blank_id=bid)
                    trace=(indices[j],proposal[j],final[j],boxes[j])
                    if iid==bid:blank_trace=trace
                    queries.append(dict(row,**query_stats(arm,*trace)))
                    records.append((iid,*trace))
                    feats={k:v[j] for k,v in response.items()}
                    if iid in chosen:maps_saved[iid]={k:v.copy() for k,v in feats.items()}
                    for site in sites.get(iid,()):
                        rec=dict(row,instance_id=site[3],outcome=site[4],cohort='isolated21' if r.get('isolated') else r['scene'] if r['role']=='panel' else 'other_dev',
                                 ratio=r.get('ratio',''),psf=r.get('psf',''))
                        local.append(dict(rec,**nearby(site,trace,arm),**{'blank_'+k:v for k,v in nearby(site,blank_trace,arm).items()}))
                        for v in summarize_maps(feats,site):detail.append(dict(rec,**v))
            del blank
    require(len(queries)==len(index) and len({r['image_id'] for r in queries})==len(index),'trace coverage')
    def stack(n):return np.stack([r[n] for r in records])
    np.savez_compressed(folder/f'query_trace_{arm}.npz',image_id=np.array([r[0] for r in records]),
        strides=np.array(STRIDES[arm]),token=stack(1),proposal=stack(2),final=stack(3),cxcywh=stack(4))
    write(folder/f'local_queries_{arm}.csv',local)
    return detail,queries,maps_saved

def predictions(asset,iid,role):
    file=asset['panel_predictions' if role=='panel' else 'development_predictions']
    with np.load(file,allow_pickle=False) as f:
        scores=f[iid+'__scores'].reshape(-1);boxes=f[iid+'__boxes'].reshape(-1,4)
    valid=(scores>=float(asset['threshold'])) & np.isfinite(scores) & np.isfinite(boxes).all(1)
    return np.column_stack((boxes[valid],scores[valid]))

def figure(folder,ex,src,index,sites,assets,cache,conditions):
    iid=ex['image_id']
    ids=[iid]
    if ex['category']=='panel':ids.append(conditions[iid]['wide_id'])
    taps=['s4','s8','s16','s32','pre16','post16']
    ux,uy,r=np.mean([v[:3] for v in sites[iid]],axis=0)
    half=max(13.,4.5*r)
    region=ux+.5-half,uy+.5-half,ux+.5+half,uy+.5+half
    canvas=Image.new('RGB',(2110,112+len(ids)*2*254+52),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((18,12),f"S{ex['seed']}    {iid}     J vs N60-B    {ex['endpoint']}    {ex['outcome']}    ({ex['n']}/{ex['denominator']})",font=font(24),fill='#153349')
    for j,label in enumerate(['Input','Stage 0 s4','P3 s8','P4 s16','P5 s32','Pre s16','Post s16','Post s8','Frozen alarms']):
        draw.text((85+j*225,65),label,fill='#064f56',font=font(18))
    payload={}
    scales={k:max([1e-7]+[float(m[k][2].max()) for arm in ARMS for i in ids for m in [cache[arm][i]] if k in m]) for k in taps+['post8']}
    for i,key in enumerate(ids):
        raw=native(src,key);gray=view(raw,region)
        payload[f'{i}_native']=raw
        for j,arm in enumerate(ARMS):
            y=108+254*(i*2+j)
            draw.text((7,y+77),['Weak','Pair','Wide'][0 if len(ids)==1 else i+1],fill='#064f56',font=font(15))
            draw.text((7,y+105),'N60-B' if j==0 else 'J',fill='#153349',font=font(19))
            canvas.paste(gray,(85,y))
            m=cache[arm][key]
            for k,x in enumerate(taps+['post8'],1):
                if x not in m:
                    draw.text((85+k*225+31,y+90),'No P3 output',fill='#3a5266',font=font(18));continue
                canvas.paste(view(m[x][2],region,scales[x]),(85+k*225,y))
                draw.text((85+k*225+6,y+223),f"0 to {scales[x]:.3g}",fill='#3a5266',font=font(14))
            for x,arr in m.items():payload[f'{i}_{arm}_{x}']=arr
            pred=predictions(assets[arm],key,index[key]['role'])
            payload[f'{i}_{arm}_boxes_scores']=pred
            pic=gray.copy(); d=ImageDraw.Draw(pic)
            for xx,yy,*_ in sites[key]:
                xx=(xx+.5-region[0])*110/half; yy=(yy+.5-region[1])*110/half
                d.line((xx-5,yy,xx+5,yy),fill='cyan',width=2);d.line((xx,yy-5,xx,yy+5),fill='cyan',width=2)
            near=[]
            for x1,y1,x2,y2,score in pred:
                if not(region[0]<=.5*(x1+x2)<region[2] and region[1]<=.5*(y1+y2)<region[3]):continue
                rect=tuple((v-region[i%2])*110/half for i,v in enumerate([x1,y1,x2,y2]))
                d.rectangle(rect,outline='#ff6742',width=2);near.append(float(score))
            canvas.paste(pic,(85+8*225,y))
            label=' '.join(f'{v:.3f}' for v in sorted(near,reverse=True)[:4]) if near else 'No local alarms'
            draw.text((85+8*225,y+223),label,font=font(14),fill='#3a5266')
    draw.text((18,canvas.height-45),'Cyan = target. Orange = frozen predictions centred in crop (top four scores below). Maps = RMS change from paired blank / blank scale. Display only, full images scored.',font=font(17),fill='#153349')
    canvas.save(folder/ex['figure'])
    np.savez_compressed((folder/ex['figure']).with_suffix('.npz'),**payload)

@torch.inference_mode()
def run(root,out,seed,models,assets):
    folder=out/'Visual'/f'S{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    src,conditions=sources(root)
    sites,index,changes=paired_data(out,seed,conditions)
    require(set(src)==set(index),'different image set')
    selected=select(index,sites,seed)
    chosen={x['image_id'] for x in selected if x['image_id']}
    chosen.update(conditions[i]['wide_id'] for i in list(chosen) if i in conditions)
    groups={k:[k] for k,r in index.items() if r['scene']=='blank'}
    audit=[]
    for iid in sorted(sites):
        r=index[iid];bid=r['group_id']+'_blank'
        if r['role']=='panel':require(conditions[r['pair_id']]['blank_id']==bid,'wrong panel blank')
        groups[bid].append(iid)
        audit.append(dict(isolated=int(r.get('isolated',False)),**audit_blank(src,iid,bid,sites[iid])))
    require(len(groups)==60,'Unexpected groups')
    textures=background_stats(index,src)
    write(folder/'pairing.csv',audit)
    write(folder/'background_texture.csv',textures)
    write(folder/'pore_changes.csv',changes)
    write(folder/'strata.csv',strata(changes))
    detail=[];queries=[];cache={}
    for arm in ARMS:
        metrics,q,cache[arm]=scan(folder,src,arm,models[arm],groups,sites,index,chosen)
        detail.extend(metrics);queries.extend(q)
        print('Mechanism',seed,arm,len(q),'images and',len(metrics),'site-layer records',flush=True)
    write(folder/'query_distribution.csv',queries)
    qsum=list(summary_rows(queries,['arm','role','scene'],[f's{s}_{v}' for s in (8,16,32) for v in ('query','final_top10')]))
    for r in qsum:
        for s in (8,16,32):
            r[f'fraction_s{s}']=r[f'mean_s{s}_query']/300
            r[f'fraction_final_top10_s{s}']=r[f'mean_s{s}_final_top10']/10
    write(folder/'query_shares.csv',qsum)
    write(folder/'feature_sites.csv',detail)
    means=list(summary_rows(detail,['arm','cohort','outcome','layer'],['diameter_cells','relative_positive','relative_blank','change_of_contrast','paired_rms','paired_excess']))
    write(folder/'feature_summary.csv',means)
    for ex in selected:
        if ex['image_id']:figure(folder,ex,src,index,sites,assets,cache,conditions)
    write(folder/'representative_cases.csv',selected)
    describe(folder,seed,changes,textures,selected,queries,detail,audit)
    put(folder/'done.json',dict(seed=seed,status='complete',images_per_arm=len(queries)//2,site_layers=len(detail),
        figures=sum(bool(e['image_id']) for e in selected),model_sha256={a:assets[a]['model_sha256'] for a in ARMS}))

def describe(folder,seed,changes,textures,selected,queries,detail,audit):
    notes=[f'# S{seed} 的配对特征与查询来源','',
        '所有检出标签复用固定阈值的单图预测。独立机制回放仅提取特征和查询，不反馈到预测。增减按照孔 ID 比较，近邻场景按整对同时正确比较。各层变化为描述性关联，不能据此认定因果。','',
        '## 全开发集查询来源','']
    for arm in ARMS:
        g=[r for r in queries if r['arm']==arm and r['role']=='dev']
        fmt='，'.join(f'步长 {s} 占 '+format(sum(r[f's{s}_query'] for r in g)/(len(g)*300),'.2%') for s in STRIDES[arm])
        notes.append(f'- {arm} 共 {len(g)} 张 × 300 个查询，{fmt}。')
    notes+=['','## 21 个孤立弱孔','']
    for arm in ARMS:
        for tap in ('s4','s8','s16','s32','pre16','post16','post8'):
            g=[r for r in detail if r['cohort']=='isolated21' and r['arm']==arm and r['layer']==tap]
            if not g:continue
            require(len(g)==21,'Incomplete isolated support')
            notes.append(f"- {arm} {tap}，孔区相对环带的配对变化中位数为 {np.median([r['paired_excess'] for r in g]):.4f}。")
    notes+=['','## 检出增减与背景纹理','']
    for event in ('gain','loss'):
        subset=[r for r in changes if r['outcome']==event]
        label='新增' if event=='gain' else '丢失'
        notes.append(f"- J {label} {len(subset)} 孔，涉及 {len(set(r['group_id'] for r in subset))} 个背景。其中弱孔 {sum(r['weak']=='1' for r in subset)} 个，多孔图中的气孔 {sum(int(r['n_gt'])>1 for r in subset)} 个。")
    for role in ('dev','panel'):
        g=[r for r in textures if r['role']==role]
        pos=[r for r in g if r['delta_fp']>0]
        n=sum(r['delta_fp'] for r in pos)
        notes.append(f"- {role} 各背景的净增误报之和为 {sum(r['delta_fp'] for r in g):+d}。其中增加的 {len(pos)} 个背景合计增加 {n} 框，按空白图纹理四分位由低到高分别增加 "+'、'.join(str(sum(r['delta_fp'] for r in pos if r['texture_quartile']==q)) for q in range(1,5))+' 框。开发集包含全部图，面板只统计共享空白。')
    outside=sum(r['different_outer']>0 for r in audit)
    notes+=['','## 读表约定','',
        f'- positive、blank 分别为扣除本模型配对空白各通道空间均值后孔区的通道 RMS，除以本层空白全图标准差（所有通道方差取平均，加 1e−8 后开方）。paired_rms 为含孔与配对空白向量差的通道 RMS，除以同一尺度。paired_excess 再减邻域环带均值。两张图均独立归一化。原图孔外存在差异的图共 {outside}/{len(audit)}，详见 pairing.csv。若孔外不一致或归一化中位数不同，不可将特征变化完全归因于气孔。孔外定义为距每个孔心均超过 max(12, 4r) 原图像素。',
        '- s4、s8、s16、s32 对应 backbone.stages.0 至 .3。pre 为 encoder.input_proj 输出，post 为最终 HybridEncoder 送入解码器的特征。网格中心按 (j+0.5)×128/W−0.5 映回原图。等效半径 r 内没有网格中心时取最近格。环带为 [max(2r,1.5g), max(4r,3.5g))，g 为原图等效格距。近邻孔可能共用网格和背景，不能将两处响应视为独立样本。',
        '- query_trace 中 token 是按特征层顺序展平后的零基索引，proposal 是编码器 score head 选中位置的概率，final 和 cxcywh 是同一查询在诊断前向中的分数及归一化坐标。诊断批次按背景组织，可能有微小数值差异，不用于重新评分。',
        '- local_queries 记录每一孔心 1r 内最终分数最高的诊断候选及同位空白图的对应结果，proposal_rank 指编码器排序，local_best_rank 指最后解码排序，local_source_stride 指被选中查询所在尺度。局部诊断允许不同孔参考同一查询，仅用于观察，正式检出仍按冻结的一对一匹配。含孔与空白对照中出现相同响应并不能自动证明误报来源。',
        '- 纹理以对应空白图水平、垂直相邻像素差的均方根为指标，四分位在开发集与面板分别排序，同值按背景编号排序。只报告关联。弱孔分组分母见 strata.csv。特征均值按孔位汇总，不作独立推断。',
        '- 备选案例按冻结结局分组，各组取图像 ID 的 SHA-256 最小者。空组保留零计数。每对图使用同尺度共同色限。所有框来自正式归档，热力图仅供解释，特征组图 NPZ 对应通道依次为含孔、空白、两者差的归一化响应。']
    loc=rows(folder/'local_queries_J.csv')
    notes+=['','## 孤立弱孔的查询起点','']
    for event in OUTCOMES:
        z=[r for r in loc if r['cohort']=='isolated21' and r['outcome']==event]
        if not z:continue
        w=[x for x in z if x.get('local_source_stride')]
        notes.append(f"- {event} 共 {len(z)} 个，其中 {len(w)} 个附近有候选。附近最高分查询来自 P3 的有 {sum(x['local_source_stride']=='8' for x in w)} 个。特征层间存在融合，仅凭查询起点无法将效果归因于单一尺度。")
    (folder/'mechanism_zh.md').write_text('\n'.join(notes)+'\n',encoding='utf8')

def nearby(site,trace,arm):
    """Diagnostic local query descriptor only. Multiple pores can share this readout. Not a detection count."""
    x,y,r=site[:3]
    tokens,proposal,final,boxes=trace
    xy=boxes[:,:2]*128
    half=boxes[:,2:]*64
    lo=np.maximum(xy-half,0);hi=np.minimum(xy+half,128)
    valid=((xy>=0)&(xy<128)&(hi>lo)).all(axis=1)
    dist=np.linalg.norm((lo+hi-1)/2-[x,y],axis=1)/r
    order=np.argsort(-final,kind='stable')
    order=order[valid[order]]
    ranks=np.nonzero(dist[order]<=1)[0]
    if len(ranks)==0:return dict(local_queries=0)
    q=order[ranks[0]]
    starts=np.cumsum([(384//s)**2 for s in STRIDES[arm]])
    stride=STRIDES[arm][np.searchsorted(starts,tokens[q],side='right')]
    return dict(local_queries=len(ranks),local_best_score=float(final[q]),local_best_rank=int(ranks[0])+1,
                distance_r=float(dist[q]),local_source_stride=stride,proposal_rank=int(q)+1,proposal_score=float(proposal[q]))
