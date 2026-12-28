"""Verify historical D and N60-B against real 384 tensors. No evaluation background enters training."""
import argparse, collections, hashlib, importlib.util, math, os, sys, types
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from PIL import Image
import torch
import d_views
from audit_f import KIT,SEEDS,need,read,put,table,rows,sha,audit
from train_pair import paths

ASSETS=KIT/'train_assets'
N60=ASSETS/'N60'
DESIGN=ASSETS/'D_design'
PILOT='03_Current/Pore_RT_S1/work/e2_pilot'

def manifest_hash(df):
    return hashlib.sha256(df.to_csv(index=False,lineterminator="\n").encode()).hexdigest()

def check_registry(a):
    reg=read(N60/'registration.json')
    src=read(N60/'data_registration/summary.json')
    train=set(reg['train_background_ids'])
    confirmations=read(N60/'confirmation_ids.json')
    need(len(train)==60 and set(a['training_groups'])<=train and
         set(a['validation_groups'])==set(reg['development_background_ids']) and
         set(confirmations)==set(reg['confirmation_background_ids']) and
         not train.intersection(set(a['panel_groups'])|set(a['validation_groups'])|
                                set(a['registered_holdout_groups'])|set(confirmations)),'Background ID overlap')
    bg=rows(N60/'data_registration/backgrounds.csv')
    seeds={int(r['background_seed']) for r in bg}
    forbidden=set(confirmations.values())
    for name in ['common_validation_groups.csv','heldout_backgrounds.csv']:
        forbidden.update(int(r['background_seed']) for r in rows(KIT/'reference'/name))
    need(len(seeds)==len(bg)==len({r['background_pixels_sha256'] for r in bg})==60 and
         not seeds.intersection(forbidden) and {x['group_id'] for x in bg}==train,'Training seed/texture overlap')
    need(sorted(src['donors'])==sorted(reg['donors'])==a['B_only_simulated_donors'],'N60 changed donor set')
    need(sha(N60/'n60_data.py')==reg['old_kit_files']['n60_data.py'] and
         sha(N60/'data_registration/summary.json')==reg['old_kit_files']['data_registration/summary.json'],
         'N60 registry code changed')
    for p,digest in src['inputs'].items():
        need(sha(N60/'data_registration'/p)==digest,'N60 bank differs '+p)
    d_views.verify_files(DESIGN,d_views.REG['design_files'])
    return dict(N15_groups=a['training_groups'],N60_groups=sorted(train),donors=sorted(src['donors']),
                N60_native_hashes=src['inputs'],N60_backgrounds=60,confirmation_ids=sorted(confirmations),
                training_and_evaluation_overlap=[],holdout_images_opened=False)

def encode_bank(tr,data,target):
    """Original S42 builder verifies all 1,440 native pixel hashes before encoding."""
    spec=importlib.util.spec_from_file_location('n60_locked',N60/'n60_data.py')
    bank=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bank)
    t=pd.read_csv(KIT/'reference/S42/B_views.csv',keep_default_na=False,dtype={'augmentation_seed':str})
    with TemporaryDirectory(dir=target) as folder:
        return bank.build_views(tr,data,t,Path(folder))

def ordered_bank(seed,bank):
    views,df=bank
    reg=read(N60/'registration.json')['seeds'][str(seed)]
    target=pd.read_csv(N60/f'slots_S{seed}.csv',keep_default_na=False,dtype={'augmentation_seed':str})
    ref=pd.read_csv(KIT/f'reference/S{seed}/B_views.csv',keep_default_na=False,dtype={'augmentation_seed':str})
    need(manifest_hash(ref)==reg['manifest'] and manifest_hash(target)==reg['n60_manifest'],'N60/N15 manifest mismatch')
    indices={x:i for i,x in enumerate(df.image_id)}
    scene=pd.read_csv(N60/'data_registration/scenes.csv',keep_default_na=False).set_index('image_id',verify_integrity=True).loc[target.image_id]
    need(len(target)==len(indices)==target.image_id.nunique()==1440 and
         set(target.workpiece_id.value_counts())=={24} and set(target[target.reference_count.gt(0)].workpiece_id.value_counts())=={20}
         and scene.workpiece_id.tolist()==target.workpiece_id.tolist() and
         scene.anchor_image_id.tolist()==ref.image_id.tolist() and scene.parent_group_id.tolist()==ref.workpiece_id.tolist() and
         scene.replica.tolist()==ref.groupby('image_id').cumcount().tolist() and
         all(target[k].tolist()==ref[k].tolist() for k in ('stream','slot','variant','augmentation_seed','reference_count')),
         'N60/B anchor, layout or exposure differs')
    result=[views[indices[i]] for i in target.image_id]
    need([len(v[1]['labels']) for v in result]==target.reference_count.tolist(),'N60 labels differ')
    return result,target,[]

def geometry(pair):
    # Same square for both members, including 25% extra context per side.
    d=float(pair['major_px'])*.75
    x,y=(float(pair[k]) for k in ('cx_px','cy_px'))
    roi=np.array([x-d,y-d,x+d,y+d],dtype=np.float64)
    need(roi.min()>=0 and roi.max()<=96,'ROI outside valid native field')
    return roi

def d_data(tr,inputs,seed):
    v,man=tr.training_views(*inputs,'C',seed)
    views,m=d_views.make_d_views(tr,v,man,seed)
    mapping=collections.defaultdict(list)
    for i,k in enumerate(m.image_id):mapping[k].append(i)
    result=[]
    for r in rows(DESIGN/'D_training_twins.csv'):
        pid,wid=r['matched_C_twin'],r['wide_id']
        p,w=mapping[pid],mapping[wid]
        need((len(p),len(w))==(4,2),'Expected four double and two wide appearances')
        # Only two of the four existing positive slots are linked. Keep the other two ordinary.
        for i,j in zip(p[1::2],w,strict=True):
            need(views[i][2]==views[j][2] and views[i][2][0]==96 and len(views[i][1]['labels'])==2
                 and len(views[j][1]['labels'])==1 and m.workpiece_id.iloc[i]==m.workpiece_id.iloc[j]==r['group_id'],
                 'D pair geometry / annotations changed')
            effective=not torch.equal(views[i][0],views[j][0])
            roi=tuple((geometry(r)*tr.SCALE+views[i][2][1]).tolist())
            result.append(dict(double=i,wide=j,double_id=pid,wide_id=wid,valid=effective,roi=roi))
    need(len(result)==66 and len({k for x in result for k in [x['double'],x['wide']]})==132,'Invalid paired slots')
    return views,m,result

def materialize(tr,inputs,seed,arm,data,target):
    if arm=='I':return ordered_bank(seed,encode_bank(tr,data,target))
    need(arm in ('H','H0'),'Invalid arm')
    return d_data(tr,inputs,seed)

def order_hash(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()

def plan(seed,epoch,pairs):
    """Shuffle 66 pairs into distinct 8-view batches. No label-by-position convention."""
    g=torch.Generator().manual_seed(seed+epoch)
    def perm(n):return torch.randperm(n,generator=g).tolist()
    if not pairs:return perm(1440),{}
    order=[None]*1440; members={}
    for step,link in zip(perm(180)[:66],pairs,strict=True):
        d,w=perm(8)[:2]
        order[step*8+d]=link['double']
        order[step*8+w]=link['wide']
        members[step]=dict(link,d=d,w=w)
    taken=set(order)
    free=iter(i for i in perm(len(order)) if i not in taken)
    order=[next(free) if i is None else i for i in order]
    need(len(members)==66 and sorted(order)==list(range(1440)),'Pair sampler violated slot budget')
    return order,members

def orders(seed,manifest,pairs,folder=None):
    hashes=[]; schedule=[]
    ids=manifest.image_id.tolist()
    expected=read(N60/f'order_S{seed}.json')
    for epoch in range(60):
        order,links=plan(seed,epoch,pairs)
        hashes.append(order_hash(order))
        if not pairs:
            need(hashlib.sha256('\n'.join(ids[i] for i in order).encode()).hexdigest()==expected[epoch],'N60 epoch order drift')
        for step,L in sorted(links.items()):
            need(order[8*step+L['d']]==L['double'] and order[8*step+L['w']]==L['wide'],'Pair indexing failed')
            schedule.append(dict(epoch=epoch+1,batch=step+1,**L))
    if folder and schedule:table(folder/'pair_schedule.csv',schedule)
    return hashes

def paired_pixels(tr,inputs,data,views,manifest,pairs):
    def image(path):
        with Image.open(path) as im:return np.array(im,dtype=np.int16)
    aug={r.image_id:r for r in inputs[2].itertuples()}
    org={r.image_id:r for r in inputs[0].itertuples() if r.split=='train'}
    meta=read(ASSETS/'C_training_geometry.json')
    drows={r['image_id']:r for r in rows(DESIGN/'records.csv')}
    twins={r['wide_id']:r for r in rows(DESIGN/'D_training_twins.csv')}
    ann={r['image_id']:r for r in rows(DESIGN/'instances.csv')}
    result=[]
    for L in pairs[::2]:
        pid,wid=L['double_id'],L['wide_id']
        t,wide,scene,a=twins[wid],drows[wid],meta[pid],aug[pid]
        need(a.split==wide['split']==scene['split']=='train' and
             a.workpiece_id==scene['group_id']==wide['workpiece_id']==t['group_id'] and
             a.parent_image_id==wide['parent_image_id'] and a.pair_id==wide['pair_id']==scene['pair_id']
             and int(a.polarity)==int(wide['polarity']),'Pair IDs/geometry differ')
        x,y,w,ht=scene['crop_xywh']
        base=image(data/'original'/org[a.parent_image_id].image_path)[y:y+ht,x:x+w]
        p=image(data/'augmented'/a.image_path)
        u=image(DESIGN/wide['image_path'])
        need(base.shape==p.shape==u.shape==(96,96) and
             int(((p-base)*int(a.polarity)).max())==int(t['pair_peak_dn'])==int(t['wide_peak_dn'])==
             int(((u-base)*int(a.polarity)).max()) and
             int((u!=p).sum())==int(t['pair_wide_changed_pixels']),'Export contrast/geometry mismatch')
        geo=inputs[3][pid][['cx_px','cy_px','radius_px']].to_numpy(dtype=float)
        x0,y0=geo[:,:2].mean(axis=0)
        dx,dy=geo[1,:2]-geo[0,:2]
        r=geo[0,2]
        span=math.hypot(dx,dy)+2*r
        need(np.allclose(geo,[[z['x'],z['y'],z['a']] for z in scene['pores']],atol=1e-7,rtol=0)
             and np.allclose([x0,y0,r,span,2*r,math.degrees(math.atan2(dy,dx)),scene['sigma_px']],
                             [float(ann[wid]['cx_px']),float(ann[wid]['cy_px']),geo[1,2],float(t['major_px']),
                              float(t['minor_px']),float(t['angle_deg']),float(t['equal_psf_px'])],rtol=0,atol=1e-6),
             'Scene/annotation mismatch '+pid)
        # Outside the common envelope plus Gaussian support, the original native background is shared.
        iy,ix=np.indices(base.shape)
        far=np.hypot(ix+.5-x0,iy+.5-y0)>span/2+6*scene['sigma_px']+2
        need(np.array_equal(p[far],base[far]) and np.array_equal(u[far],base[far]),'Different off-pore noise')
        tensor,targets=tr.batch_input([views[L['double']],views[L['wide']]],'cpu')
        need(tensor.shape==(2,3,384,384) and torch.isfinite(tensor).all() and
             torch.equal(tensor[:,0],tensor[:,1]) and torch.equal(tensor[:,1],tensor[:,2]),'Malformed gray pair')
        diff=(tensor[0,0]-tensor[1,0]).abs()
        x1,y1,x2,y2=map(round,L['roi'])
        local=diff[y1:y2,x1:x2]
        result.append(dict(**t,common_roi_384=L['roi'],native_radius_px=r,outside_pixels_checked=int(far.sum()),
                           outside_mismatches=0,changed_input_pixels=int(diff.count_nonzero()),
                           max_abs=float(diff.max()),roi_mean_abs=float(local.mean()),roi_rms=float(local.square().mean().sqrt()),
                           double_input_sha256=hashlib.sha256(tensor[0].numpy().tobytes()).hexdigest(),
                           wide_input_sha256=hashlib.sha256(tensor[1].numpy().tobytes()).hexdigest(),
                           valid_for_ppds=int(L['valid'])))
    return result

def run(root,out):
    import gc
    if os.name=='nt':sys.modules.setdefault('fcntl',types.ModuleType('fcntl'))
    s3,source,coco,engine=paths(root)
    pilot=s3/PILOT
    dest=out/'train_registry';dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    prior=audit(pilot,dest/'N15_source')
    info=check_registry(prior)
    sys.path[:0]=[str(engine),str(pilot)]
    import benchmark, round2_runtime, training_engine as tr
    tr.benchmark=benchmark;tr.runtime=round2_runtime
    data=pilot/'inputs/N15'
    inputs=round2_runtime.prepared_inputs(data)
    benchmark.prepare_references(inputs[2],inputs[3])
    exposure={}
    for seed in SEEDS:
        v,m,L=d_data(tr,inputs,seed)
        if seed==42:
            checks=paired_pixels(tr,inputs,data,v,m,L)
            table(dest/'pair_input_differences.csv',checks)
            info.update(training_pairs=len(checks),valid_unique_pairs=sum(r['valid_for_ppds'] for r in checks),
                        changed_pixels_range=[min(r['changed_input_pixels'] for r in checks),max(r['changed_input_pixels'] for r in checks)],
                        identical_pair_exclusion='Both detection labels retained, PPDS masked on equal tensors.',
                        augmentation='Original D/N60 inputs. No stochastic pixel or geometric augmentation, paired views share the same scaling and padding.')
        need(sum(r['valid'] for r in L)==2*info['valid_unique_pairs']>=3,'Insufficient non-identical pairs')
        exposure[str(seed)]={'paired':dict(manifest_sha256=manifest_hash(m),epoch_order_sha256=orders(seed,m,L),pairs=len(L))}
        del v,m,L
    gc.collect()
    bank=encode_bank(tr,data,dest)
    for seed in SEEDS:
        v,m,L=ordered_bank(seed,bank)
        exposure[str(seed)]['I']=dict(manifest_sha256=manifest_hash(m),epoch_order_sha256=orders(seed,m,L))
    info.update(status='passed',seeds=exposure)
    put(dest/'summary.json',info)
    print('Training data verified. D training pairs',info['valid_unique_pairs'],'/ 33; all 60 N60-B backgrounds and 15 simulated donors verified.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve())
