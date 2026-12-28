"""Run frozen B/C on the registered near-pair panel and score the paired samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from collections import defaultdict

import numpy as np

PANEL = '0bb30cb18da7208cf89acc6e6c02df940f061df20c0b6ff3ca8d8a235aac8542'
REFERENCES = {
    'Pore_RT_N15_BC_NearPair_S42/score_bc.py': 'd8614ab3616a5c4f96db2d1c1bea655c2e1afcaff47e2998b3043142d22b59b6',
    'Pore_RT_N15_BC_NearPair_S42/infer_bc.py': '5f906a8456de28ba48a1dc3fe31d80ff8d682927198107d32de97182ae63c24c',
    'Pore_RT_NearPair_Spacing_Blur/infer_panel.py': 'c6096a1f9d451023592889ca2f18e7f39d6757fce4bf4393d300755a5a172597',
    'Pore_RT_NearPair_Spacing_Blur/register_models.py': '9ba62c98ad00c87dc23e01a5ab322d6dcc145910ec6115e63d1394fbbfddf214',
}
B_PRED = {
    142:'edf127b882ed4df5949bc57c73f5388bb458090e8ee73e69c02627616fbe1043',
    242:'af531ae77abde594f069919be371ff66292ce3bc11ae15bdf475f75fc42eb33f',
}
SUFFIXES = ('__boxes','__scores')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    temp=p.with_suffix('.tmp.json')
    temp.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    os.replace(temp,p)


def sources(root):
    for name, digest in REFERENCES.items():
        require(sha(root/name)==digest, 'Unexpected prior implementation: '+name)
    spacing=root/'Pore_RT_NearPair_Spacing_Blur'
    sys.path[:0]=[str(root/'Pore_RT_N15_BC_NearPair_S42'),str(spacing)]
    import infer_bc as forward
    import score_bc as scoring
    import infer_panel as engine
    return spacing/'panel',engine,forward,scoring


def copy_b(root,folder,seed,expected,threshold):
    """Read original bytes even when only the original return archive survives."""
    folder.mkdir(exist_ok=True,parents=True)
    archive_dir=root/'Pore_RT_NearPair_Spacing_Blur_Results'
    historical=archive_dir/f'N15/S{seed}'
    output=folder/'predictions.npz'
    for candidate in (folder,historical):
        pred=candidate/'predictions.npz'
        side=candidate/'identity.json'
        if side.is_file() and pred.is_file() and sha(pred)==B_PRED[seed]:
            ident=read(side)
            if candidate!=folder:
                shutil.copyfile(pred,folder/'predictions.tmp.npz')
                os.replace(folder/'predictions.tmp.npz',output)
            break
    else:
        name='Pore_RT_NearPair_Spacing_Blur_return.tar.gz'
        packed=next((p for p in [archive_dir/name,root/name] if p.is_file()),None)
        require(packed is not None,'Missing registered B panel output or '+name)
        with tarfile.open(packed,'r:gz') as tar:
            prefix=f'N15/S{seed}/'
            ident=json.load(tar.extractfile(prefix+'identity.json'))
            tmp=folder/'predictions.tmp.npz'
            with tar.extractfile(prefix+'predictions.npz') as s, tmp.open('wb') as d:
                shutil.copyfileobj(s,d)
            require(sha(tmp)==B_PRED[seed],'Invalid B panel archive')
            os.replace(tmp,output)
    require(ident['seed']==seed and ident['arm'] in ('B','N15') and ident['model_sha256']==expected['model_sha256']
            and ident['prediction_sha256']==B_PRED[seed] and ident['panel_sha256']==PANEL
            and ident['status']=='complete' and ident['n_images']==2200, 'B archive does not match the registered seed/weight')
    historical_threshold=ident.get('original_panel_threshold',ident['threshold'])
    ident.update(original_panel_threshold=historical_threshold,threshold=threshold,
                 threshold_recalibrated=historical_threshold!=threshold,arm='B',source_archive='Pore_RT_NearPair_Spacing_Blur_return.tar.gz',inference_this_round=0)
    write(folder/'identity.json',ident)
    return output


def candidate_c(root,folder,seed,weight_sha):
    """Find a registered complete C output with the identical input lock and frozen weight."""
    candidates=[folder]
    for result in sorted(root.glob('Pore_RT*NearPair*Results*')):
        candidates.extend((result/f'S{seed}/panel/C',result/f'C/S{seed}'))
    for path in dict.fromkeys(candidates):
        if (path/'identity.json').is_file():
            side=read(path/'identity.json')
            if all(side.get(k)==v for k,v in dict(seed=seed,arm='C',model_sha256=weight_sha,panel_sha256=PANEL,
                                                    status='complete',n_images=2200).items()):
                require(sha(path/'predictions.npz')==side['prediction_sha256'],'Missing or corrupt C predictions in '+str(path))
                return path,side
    return None,None


def predict_c(root,panel,folder,seed,model,threshold,engine,forward,primary,independent):
    folder.mkdir(exist_ok=True,parents=True)
    ids={iid for group in primary.values() for iid in group}
    checkpoint=root/Path(model['weights'])
    digest=model['model_sha256']
    prior,identity=candidate_c(root,folder,seed,digest)
    if prior is not None and identity.get('independent_wide_forward')==len(independent):
        if prior!=folder:
            shutil.copyfile(prior/'predictions.npz',folder/'predictions.tmp.npz')
            os.replace(folder/'predictions.tmp.npz',folder/'predictions.npz')
            identity.update(reused_panel_source=str(prior))
        identity.update(threshold=threshold)
        write(folder/'identity.json',identity)
        return folder/'predictions.npz'
    require(checkpoint.is_file() and sha(checkpoint)==digest,'Missing or wrong frozen C: '+str(checkpoint))
    fixed=dict(seed=seed,arm='C',model_sha256=digest,weights=str(checkpoint),panel_sha256=PANEL,
               engine_sha256=REFERENCES['Pore_RT_NearPair_Spacing_Blur/infer_panel.py'],frozen=True)
    raw={}
    plans=[]
    if prior is not None:
        raw=engine.load_outputs(prior/'predictions.npz',ids)
    else:
        plans.append(('primary',list(primary)))
    plans.append(('wide_independent',[w for p,w in independent]))
    run=None
    for role, ordered in plans:
        for offset in range(0,len(ordered),512):
            wanted=ordered[offset:offset+512]
            part=folder/'chunks'/f'{role}_{offset}'
            part.mkdir(exist_ok=True,parents=True)
            key=dict(fixed,role=role,index=offset,keys_sha256=hashlib.sha256(('\n'.join(wanted)+'\n').encode()).hexdigest())
            data=forward.verified_part(part,key,wanted,engine)
            if data is None:
                if run is None:
                    run=engine.prepare_gpu(root,panel)
                pred=run(checkpoint,wanted)
                require(set(pred)==set(wanted),'Incomplete C forward batch')
                data={iid+suffix:prediction for iid,values in pred.items() for suffix,prediction in zip(SUFFIXES,values,strict=True)}
                engine.save(part,data,key)
            raw.update(data)
            print('Frozen C',seed,role,min(len(ordered),offset+512),'/',len(ordered),flush=True)
    full={}
    for representative,group in primary.items():
        for iid in group:
            source=iid if iid+'__boxes' in raw else representative
            for s in SUFFIXES:
                full[iid+s]=raw[source+s]
    side=dict(fixed,threshold=threshold,n_images=len(ids),status='complete',independent_wide_forward=len(independent),
              n_unique_inputs=len(primary),primary_forward_inputs=0 if prior else len(primary),reused_panel_source=str(prior) if prior else None)
    engine.save(folder,full,side)
    return folder/'predictions.npz'


def score_one(arm,seed,sc,old,conditions,measured,ids,source,threshold):
    scored={}; blanks={}; raw_subset={}
    with np.load(source,allow_pickle=False) as data:
        require(set(data.files)=={i+s for i in ids for s in SUFFIXES},'Incomplete panel prediction keys')
        xy={i:old.candidates(data,i,threshold) for i in ids}
        for c,im in zip(conditions,measured,strict=True):
            p,w,b=(c[k] for k in ('pair_id','wide_id','blank_id'))
            left,right=old.match(xy[p],c)
            wleft,wright=old.match(xy[w],c)
            local=int(np.count_nonzero(np.linalg.norm(xy[w]-[c['cx'],c['cy']],axis=1)<=3*c['radius']))
            rec=sc.state(sum(i is not None for i in (left,right)),local>=2,sum(i is not None for i in (wleft,wright)))
            rec.update(pair_left_rank=left,pair_right_rank=right,wide_left_rank=wleft,wide_right_rank=wright,wide_near_count=local,
                       pair_thresholded_count=len(xy[p]),wide_thresholded_count=len(xy[w]))
            for name in ('boxes','scores'):
                eq=None; diff=None
                if im['pair_wide_same_pixels']:
                    pv=data[p+'__'+name];wv=data[w+'__'+name]
                    eq=int(pv.dtype==wv.dtype and pv.shape==wv.shape and pv.tobytes()==wv.tobytes())
                    if pv.shape==wv.shape:
                        diff=float(np.max(np.abs(pv.astype(float)-wv.astype(float)),initial=0))
                    if (c['ratio'],c['psf'])==(.55,1.6):
                        raw_subset[f'{arm}__{p}__{name}']=pv
                        raw_subset[f'{arm}__{w}__{name}']=wv
                rec[name+'_equal']=eq;rec[name+'_max_abs_diff']=diff
            rec['pair_raw_count']=len(data[p+'__scores']) if im['pair_wide_same_pixels'] else None
            rec['wide_raw_count']=len(data[w+'__scores']) if im['pair_wide_same_pixels'] else None
            scored[p]=rec;blanks[b]=len(xy[b])
    require(len(blanks)==40 and len(scored)==1080 and len(raw_subset)==116,'Unexpected counts')
    return scored,blanks,raw_subset


def run(root,out,seed,b_only=False):
    directory=out/f'S{seed}'
    models=read(directory/'models.json')
    calibration=read(directory/'calibration.json')['models']
    arms=('B',) if b_only else ('B','C')
    panel,engine,forward,sc=sources(root)
    images,groups=engine.inputs(panel,{'panel_sha256':PANEL})
    ids={r['image_id'] for r in images}
    require(len(ids)==2200 and len(groups)==2155,'Panel changed')
    primary,independent=forward.unique_plan(engine,panel,groups)
    old=sc.locked_scorer(panel)
    cond=old.load_conditions(panel)
    measured=sc.measured_table(panel,cond)
    predictions={'B':copy_b(root,directory/'panel/B',seed,models['B'],calibration['B']['threshold'])}
    if not b_only:
        predictions['C']=predict_c(root,panel,directory/'panel/C',seed,models['C'],calibration['C']['threshold'],
                                    engine,forward,primary,independent)
    per_arm={}; blanks={}; raws={}
    for a in arms:
        if 'model_sha256' in calibration[a]:
            require(calibration[a]['model_sha256']==models[a]['model_sha256'], 'Calibration is for different weights')
        per_arm[a],blanks[a],raw=score_one(a,seed,sc,old,cond,measured,ids,predictions[a],calibration[a]['threshold'])
        raws.update(raw)
    results=[sc.paired_row(im,{a:per_arm[a][im['pair_id']] for a in arms}) for im in measured]
    cells=defaultdict(list)
    for row in results:
        cells[(row['ratio'],row['psf'])].append(row)
    n_bg={r['block_id'] for r in results}
    require(len(cells)==9 and len(n_bg)==120 and all(len(g)==120 and {r['block_id'] for r in g}==n_bg for g in cells.values()),
            'Expected the same 120 anchors per cell')
    comparisons=[dict(ratio=ratio,psf=psf,**sc.paired_counts(g,arms)) for (ratio,psf),g in sorted(cells.items())]
    ridge=[r for r in results if (r['ratio'],r['psf'],r['specific_clue'])==(1.1,.6,1)]
    ident=[r for r in results if (r['ratio'],r['psf'],r['pair_wide_same_pixels'])==(.55,1.6,1)]
    require(len(ridge)==25 and len(ident)==29,'Prefixed subsets changed')
    dest=directory/('B_replay' if b_only else 'Comparison')
    dest.mkdir(exist_ok=True,parents=True)
    counts={a:sum(blanks[a].values()) for a in arms}
    summary=dict(seed=seed,status='B_reference_only' if b_only else f'complete_frozen_S{seed}',panel_sha256=PANEL,
                 thresholds={a:calibration[a]['threshold'] for a in arms},weight_sha256={a:models[a]['model_sha256'] for a in arms},
                 conditions=comparisons,n_backgrounds=40,n_shared_blanks=40,blank_fp=counts,fp_per_blank={a:n/40 for a,n in counts.items()},
                 total_repeated_conditions=sc.paired_counts(results,arms),ridge25=sc.transitions(ridge,arms),identical29=sc.transitions(ident,arms),
                 identical29_exact_arrays={a:sum(int(r[a+'_boxes_equal']) and int(r[a+'_scores_equal']) for r in ident) for a in arms})
    for name,rows in [('conditions',comparisons),('per_scene',results),('ridge25',ridge),('identical29',ident),
                      ('blank_fp',[dict(blank_id=b,**{a+'_fp':blanks[a][b] for a in arms}) for b in sorted(blanks['B'])])]:
        sc.write_csv(dest/(name+'.csv'),rows)
    np.savez_compressed(dest/'identical29_raw.npz',**raws)
    write(dest/'summary.json',summary)
    print('Completed seed',seed,'panel:',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(142,242),required=True)
    p.add_argument('--b-only',action='store_true')
    args=p.parse_args()
    run(args.root.resolve(),args.out.resolve(),args.seed,args.b_only)
