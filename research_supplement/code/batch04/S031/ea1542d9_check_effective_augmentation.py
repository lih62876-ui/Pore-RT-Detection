"""Read-only training/validation diagnostics; no fitting, tuning, or test-set reads."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import os
from pathlib import Path
import subprocess
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import expit
import benchmark as b
import round2_runtime as r

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'development_effective_augmentation_v1'
SPEC=ROOT.parents[1]/'Pore_RT_Improvement_Development_Spec_v1_20261126.md'
TRAIN=ROOT/'round2_training_v1'
CALLS=Counter()
EXTRA=['raw_tp','raw_pairs','raw_both','pairs','both','blank_films','blank_fp',
       'miss_no_candidate','miss_with_candidate','weak_miss_no_candidate','weak_miss_with_candidate',
       'unknown_miss_no_candidate','unknown_miss_with_candidate',
       'positive_candidates','negative_candidates','positive_kept','negative_kept',
       'low_gt','low_tp']
RATIOS={'recall':('tp','gt'),'weak_recall':('weak_tp','weak_gt'),'double_hit_rate':('both','pairs'),
        'raw_recall':('raw_tp','gt'),'raw_double_coverage':('raw_both','raw_pairs'),
        'fp_per_film':('fp','films'),'blank_fp_per_film':('blank_fp','blank_films'),
        'group_count_mae':('count_abs','groups'),'dense_instance_recall':('dense_tp','dense_gt'),
        'positive_keep_rate':('positive_kept','positive_candidates'),
        'negative_pass_rate':('negative_kept','negative_candidates'),'low_recall':('low_tp','low_gt')}


def rate(a,d):return float(a/d) if d else np.nan


def replay_indices(y,seed):
    rng=np.random.default_rng(seed+19)
    chosen=[]
    for label in [0,1]:
        ix=np.flatnonzero(y==label)
        if not len(ix):raise ValueError('Missing original class')
        chosen.append(rng.choice(ix,2500,replace=len(ix)<2500))
    return rng.permutation(np.concatenate(chosen))


def blocked(name):
    def stop(*args,**kwargs):
        CALLS[name]+=1
        raise RuntimeError('Forbidden in read-only development check: '+name)
    return stop


def install_no_fit_guards():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    LogisticRegression.fit=blocked('classifier_fit')
    StandardScaler.fit=blocked('scaler_fit')
    Pipeline.fit=blocked('pipeline_fit')
    r.train_one=blocked('train_one')
    b.train_detectors=blocked('train_detectors')
    b.choose_thresholds=r.choose_thresholds=blocked('threshold_selection')


def permitted_read(path):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT):return p==SPEC.resolve() or not p.is_relative_to(ROOT.parent)
    rel=p.relative_to(ROOT)
    if p.is_relative_to(OUT):return True
    if rel.suffix=='.py' and len(rel.parts)==1:return True
    if rel.parts[0] in ['round2_spec_v1','round2_training_v1','main_simulation_v1_1']:return True
    if rel.parts[0]=='round2_prepared_v1':
        return len(rel.parts)==2 or rel.parts[1] in ['N15','N60']
    return str(rel) in ['development_checks_v1_2/01_complement_per_instance.csv',
                        'development_checks_v1_2/complement_cut_frozen.json']


def audit_access(seen):
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve()
        flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        mode=args[1] if len(args)>1 and isinstance(args[1],str) else ''
        writing=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)) or any(x in mode for x in 'wax+')
        if writing and not p.is_relative_to(OUT):raise PermissionError('Write outside new output: '+str(p))
        if not writing and not permitted_read(p):raise PermissionError('Read outside development scope: '+str(p))
        if not writing and (p.is_relative_to(ROOT) or p==SPEC):seen.add(str(p))
    sys.addaudithook(hook)


def stage_counts(boxes,scores,threshold,refs,low_ids=(),blank=False):
    rawgroup=[];raw=b.count_image(boxes,refs,.15,group_detail=rawgroup)
    chosen=boxes[scores >= (np.inf if threshold is None else threshold)]
    group=[];instances=[]
    counts=b.count_image(chosen,refs,.15,group_detail=group,instance_detail=instances)
    overlap=b.ious(boxes,refs[b.BOX].to_numpy(float))
    any_candidate=(overlap>=.15).any(axis=0)
    y=b.labels_for(boxes,refs,.15)
    kept=scores >= (np.inf if threshold is None else threshold)
    pairs=[x for x in group if x['n_ref']==2]
    counts.update(raw_tp=raw['tp'],raw_pairs=sum(x['n_ref']==2 for x in rawgroup),
        raw_both=sum(x['n_ref']==2 and x['n_matched']==2 for x in rawgroup),pairs=len(pairs),
        both=sum(x['n_matched']==2 for x in pairs),blank_films=int(blank),blank_fp=counts['fp'] if blank else 0,
        positive_candidates=int(np.sum(y==1)),negative_candidates=int(np.sum(y==0)),
        positive_kept=int(np.sum((y==1)&kept)),negative_kept=int(np.sum((y==0)&kept)),
        low_gt=len(low_ids),low_tp=sum(x['hit'] and str(x['instance_id']) in low_ids for x in instances))
    for prefix in ['','weak_','unknown_']:
        counts[prefix+'miss_no_candidate']=counts[prefix+'miss_with_candidate']=0
    details=[]
    for j,item in enumerate(instances):
        item=dict(item,has_candidate=bool(any_candidate[j]))
        details.append(item)
        if item['hit']:continue
        suffix='miss_with_candidate' if any_candidate[j] else 'miss_no_candidate'
        counts[suffix]+=1
        if item['weak'] is True:counts['weak_'+suffix]+=1
        if item['weak'] is None:counts['unknown_'+suffix]+=1
    assert counts['miss_no_candidate']+counts['miss_with_candidate']==counts['gt']-counts['tp']
    assert counts['weak_miss_no_candidate']+counts['weak_miss_with_candidate']==counts['weak_gt']-counts['weak_tp']
    assert counts['tp']<=counts['raw_tp']
    return counts,details


def metadata():
    source={x['image_id']:x for x in map(json.loads,(r.SOURCE/'source_scenes.jsonl').read_text().splitlines())}
    pairs={x['pair_id']:x for x in map(json.loads,(r.SOURCE/'pair_scenes.jsonl').read_text().splitlines())}
    def describe(iid,pair=''):
        if pair:
            x=pairs[pair];pores=x['pores'];kind=x['kind']
            spacing=round(float(np.hypot(pores[0]['x']-pores[1]['x'],pores[0]['y']-pores[1]['y'])/
                (pores[0]['a']+pores[1]['a'])),2) if kind=='pair' else 0.
            return dict(kind=kind,radius=x['reference_chord_px']/2,psf=x['sigma_px'],
                input_ratio=x['input_reference_cnr'],spacing=spacing)
        x=source[iid]['recipe']
        return dict(kind=x['kind'],radius=x['radius_px'],psf=x['sigma_px'],
                    input_ratio=x['input_reference_cnr'],spacing=x['spacing_ratio'])
    return describe


def training_diagnostics(describe):
    cache={};next_id=0;images=[];entries={};inputs={};runtime_cache={}
    # Source image identities are distinct from repeated view slots and numeric features.
    def get(row,truth,stream,n):
        nonlocal next_id
        key=(0 if stream=='base' else n,stream,row.image_id)
        if key not in cache:
            box,x=b.proposal_set(row,truth);y=b.labels_for(box,truth,.15)
            sim=b.ious(box,truth[b.BOX].to_numpy(float))
            ids=np.arange(next_id,next_id+len(box));next_id+=len(box)
            cache[key]=dict(box=box,x=x,y=y,sim=sim,ids=ids,truth=truth,
                meta=describe(row.image_id,row.pair_id if stream=='aug' else ''),
                image_id=row.image_id,stream=stream,group_id=row.workpiece_id)
        q=cache[key]
        runtime_cache[str(row.folder),row.image_id]=(q['x'],q['y'])
        return q
    for n in [15,60]:
        rec,truth,aug,ag=r.prepared_inputs(r.DEFAULT_DATA/f'N{n:02}');inputs[n]=(rec,truth,aug,ag)
        rows=rec[rec.split.eq('train')]
        for stream,frame,refs in [('base',rows,truth),('aug',aug,ag)]:
            for row in frame.itertuples(index=False):
                q=get(row,refs[row.image_id],stream,n)
                entries[n,stream,row.image_id]=q
                group=[];raw=b.count_image(q['box'],q['truth'],.15,group_detail=group)
                images.append(dict(n_backgrounds=n,arm='shared' if stream=='base' else ('B' if row.variant=='paste' else 'C'),
                    stream=stream,image_id=row.image_id,pair_id=row.pair_id,group_id=row.workpiece_id,**q['meta'],
                    gt=len(q['truth']),weak_gt=int(q['truth'].weak.fillna(False).sum()),
                    weak_unknown_gt=int(q['truth'].weak.isna().sum()),candidates=len(q['box']),positive=int(np.sum(q['y']==1)),
                    negative=int(np.sum(q['y']==0)),ignored=int(np.sum(q['y']==-1)),
                    any_covered=int((q['sim']>=.15).any(axis=0).sum()),matched_covered=raw['tp'],
                    pairs=sum(x['n_ref']==2 for x in group),
                    both_covered=sum(x['n_ref']==2 and x['n_matched']==2 for x in group)))
        print(f'Training unique-image candidate extraction N{n} complete',flush=True)
    imageframe=pd.DataFrame(images)
    assert len(imageframe)==2700 and imageframe.stream.eq('aug').sum()==1800
    imageframe.to_csv(OUT/'train_image_coverage.csv',index=False)
    summary=[]
    count=['gt','weak_gt','weak_unknown_gt','candidates','positive','negative','ignored','any_covered','matched_covered','pairs','both_covered']
    for dim in ['all','kind','radius','psf','input_ratio','spacing']:
        frame=imageframe.copy()
        frame['condition']='all' if dim=='all' else frame[dim].astype(str)
        for key,t in frame.groupby(['n_backgrounds','arm','stream','condition'],sort=True):
            counts={c:int(t[c].sum()) for c in count}
            summary.append(dict(n_backgrounds=key[0],arm=key[1],stream=key[2],dimension=dim,condition=key[3],
                images=len(t),background_groups=t.group_id.nunique(),**counts,
                candidate_instance_coverage=rate(counts['matched_covered'],counts['gt']),
                candidate_pair_coverage=rate(counts['both_covered'],counts['pairs'])))
    pd.DataFrame(summary).to_csv(OUT/'train_coverage_by_condition.csv',index=False)
    replay=[];draw_images=[];instance_rows=[]
    for n in [15,60]:
        rec,truth,aug,ag=inputs[n]
        pairmap={(x.pair_id,x.variant):x.image_id for x in aug.itertuples(index=False)}
        for seed in [42,142,242]:
            slots=r.checked_slots(n,seed)
            for arm in ['B','C']:
                ordered=[]
                for s in slots[slots.stream.eq('base_all_arms')].sort_values('slot').itertuples():
                    ordered.append(entries[n,'base',s.source_id])
                for s in slots[slots.stream.eq('extra')].sort_values('slot').itertuples():
                    ordered.append(entries[n,'aug',pairmap[s.source_id,'paste' if arm=='B' else 'physics']])
                assert len(ordered)==1440
                X=np.vstack([q['x'] for q in ordered]);y=np.concatenate([q['y'] for q in ordered])
                ids=np.concatenate([q['ids'] for q in ordered])
                # Cross-check view order against the frozen existing iterator, without fitting.
                existing=list(r.view_arrays(n,seed,arm,r.DEFAULT_DATA,runtime_cache))
                np.testing.assert_array_equal(y,np.concatenate([v[1] for v in existing]))
                np.testing.assert_array_equal(X,np.vstack([v[0] for v in existing]));del existing
                chosen=replay_indices(y,seed);selected=ids[chosen]
                run_id=f'R2_N{n}_{arm}_S{seed}';folder=TRAIN/run_id
                run=json.loads((folder/'run.json').read_text())
                fit=json.loads((folder/'fit_audit.json').read_text())['observations'][0]
                par=json.loads((folder/'model.json').read_text())
                numeric=(X[chosen]-np.array(par['scaler_mean']))/np.array(par['scaler_scale'])
                unique_numeric=len(np.unique(numeric,axis=0));unique_pos=len(np.unique(numeric[y[chosen]==1],axis=0))
                assert unique_numeric==fit['distinct_numeric_fit_vectors'] and unique_pos==fit['distinct_numeric_positive_vectors']
                assert {str(k):int(np.sum(y==k)) for k in [0,1]}==run['fitted_classes']
                assert np.sum(y[chosen]==0)==np.sum(y[chosen]==1)==2500
                hits=np.bincount(selected,minlength=next_id)
                unique_entries={q['image_id']:q for q in ordered}
                streams=Counter();covered_gt=covered_any=0
                positive_ids=set(selected[y[chosen]==1].tolist())
                for q in unique_entries.values():
                    amount=hits[q['ids']];pos=q['y']==1;neg=q['y']==0
                    streams[q['stream']+'_positive']+=int(amount[pos].sum())
                    streams[q['stream']+'_negative']+=int(amount[neg].sum())
                    pick=(amount>0)&pos
                    exists=(q['sim'][pick]>=.15).any(axis=0)
                    counts=b.count_image(q['box'][pick],q['truth'],.15)
                    covered_gt+=len(q['truth']);covered_any+=int(exists.sum())
                    draw_images.append(dict(run_id=run_id,n_backgrounds=n,seed=seed,arm=arm,stream=q['stream'],
                        image_id=q['image_id'],group_id=q['group_id'],**q['meta'],gt=len(q['truth']),
                        sampled_positive_draws=int(amount[pos].sum()),sampled_negative_draws=int(amount[neg].sum()),
                        unique_positive_candidates=int(np.sum(pick)),unique_negative_candidates=int(np.sum((amount>0)&neg)),
                        any_gt_with_sampled_positive=int(exists.sum()),one_to_one_gt_with_sampled_positive=counts['tp']))
                    for j,obj in enumerate(q['truth'].itertuples(index=False)):
                        instance_rows.append(dict(run_id=run_id,stream=q['stream'],image_id=q['image_id'],
                            instance_id=obj.instance_id,**q['meta'],any_positive_sampled=bool(exists[j]),
                            has_positive_candidate=bool((q['sim'][:,j]>=.15).any())))
                replay.append(dict(run_id=run_id,n_backgrounds=n,seed=seed,arm=arm,
                    pooled_positive=int(np.sum(y==1)),pooled_negative=int(np.sum(y==0)),
                    positive_draws=2500,negative_draws=2500,unique_candidates=len(set(selected.tolist())),
                    repeated_identity_draws=5000-len(set(selected.tolist())),unique_positive_candidates=len(positive_ids),
                    distinct_numeric_fit_vectors=unique_numeric,distinct_numeric_positive_vectors=unique_pos,
                    gt_unique_images=covered_gt,gt_with_any_sampled_positive=covered_any,**streams,
                    matches_original_fit_audit=True))
                print('Replayed fixed sampling '+run_id,flush=True)
    pd.DataFrame(replay).to_csv(OUT/'fit_sampling_replay.csv',index=False)
    draws=pd.DataFrame(draw_images);draws.to_csv(OUT/'fit_sampling_by_image.csv',index=False)
    pd.DataFrame(instance_rows).to_csv(OUT/'fit_sampling_instance_existence.csv',index=False)
    conditioned=[]
    for dim in ['all','kind','radius','psf','input_ratio','spacing']:
        frame=draws.copy();frame['condition']='all' if dim=='all' else frame[dim].astype(str)
        for key,t in frame.groupby(['run_id','stream','condition'],sort=True):
            cols=['gt','sampled_positive_draws','sampled_negative_draws','unique_positive_candidates',
                  'any_gt_with_sampled_positive','one_to_one_gt_with_sampled_positive']
            conditioned.append(dict(run_id=key[0],stream=key[1],dimension=dim,condition=key[2],
                images=len(t),background_groups=t.group_id.nunique(),**{c:int(t[c].sum()) for c in cols}))
    pd.DataFrame(conditioned).to_csv(OUT/'fit_sampling_by_condition.csv',index=False)


def validation_diagnostics(describe):
    rec,truth=b.load_data(r.SOURCE/'original',r.SOURCE/'strata/instances.csv')
    rows=list(rec[rec.split.eq('val')].itertuples(index=False));assert len(rows)==240
    complement=pd.read_csv(ROOT/'development_checks_v1_2/01_complement_per_instance.csv',dtype={'instance_id':str})
    # Column names inspected before execution; historical cut never re-estimated.
    values=complement.set_index(['image_id','instance_id'])['expected_component_peak_noise_index'].to_dict()
    cut=.7458507504723151
    features={row.image_id:b.proposal_set(row,truth[row.image_id]) for row in rows}
    models=json.loads((TRAIN/'models_27.json').read_text())
    thresholds=json.loads((TRAIN/'frozen_thresholds_81.json').read_text())
    old=pd.read_csv(TRAIN/'validation_per_image.csv').set_index(['run_id','budget','image_id'])
    per_image=[];totals=[];instances=[];maximum=0.;checked=0;cache_missing=[]
    for run_id,model in models.items():
        cachepath=TRAIN/run_id/'validation_predictions.npz'
        cache=np.load(cachepath) if cachepath.exists() else None
        if cache is None:cache_missing.append(run_id)
        pred={}
        p=model['parameters']
        for row in rows:
            iid=row.image_id;box,x=features[iid]
            score=expit(((x-np.array(p['scaler_mean']))/np.array(p['scaler_scale']))@np.array(p['class1_coef'])+p['class1_intercept'])
            if cache is not None:
                np.testing.assert_array_equal(box,cache[iid+'__boxes'])
                err=float(np.max(abs(score-cache[iid+'__scores']))) if len(score) else 0.
                assert err<=1e-12;maximum=max(maximum,err);checked+=1
                score=cache[iid+'__scores']
            pred[iid]=(box,score)
        if cache is not None:cache.close()
        for th in [x for x in thresholds if x['run_id']==run_id]:
            identity=dict(run_id=run_id,n_backgrounds=model['n_backgrounds'],seed=model['seed'],arm=model['arm'],budget=th['budget'])
            total=dict.fromkeys(b.COUNTS+EXTRA,0)
            for row in rows:
                iid=row.image_id;box,score=pred[iid];refs=truth[iid]
                low={str(x.instance_id) for x in refs.itertuples(index=False) if values[iid,str(x.instance_id)]<=cut}
                counts,details=stage_counts(box,score,th['threshold'],refs,low,iid.endswith('_blank'))
                previous=old.loc[run_id,float(th['budget']),iid]
                assert all(int(previous[c])==counts[c] for c in b.COUNTS)
                per_image.append(dict(**identity,image_id=iid,group_id=row.workpiece_id,**describe(iid),**counts))
                for key,value in counts.items():total[key]+=value
                if th['budget']==1.:
                    instances.extend(dict(**identity,image_id=iid,group_id=row.workpiece_id,**describe(iid),
                        generator_signal_index=values[iid,str(x['instance_id'])],**x) for x in details)
            totals.append(dict(**identity,**total,**{m:rate(total[a],total[d]) for m,(a,d) in RATIOS.items()}))
        print('Reconciled validation '+run_id,flush=True)
    pd.DataFrame(per_image).to_csv(OUT/'validation_per_image.csv',index=False)
    table=pd.DataFrame(totals);table.to_csv(OUT/'validation_stage_metrics.csv',index=False)
    mean=table.groupby(['n_backgrounds','arm','budget'])[list(RATIOS)+
        ['gt','tp','weak_gt','weak_tp','raw_tp','pairs','both','raw_both','miss_no_candidate','miss_with_candidate',
         'weak_miss_no_candidate','weak_miss_with_candidate','low_gt','low_tp']].mean().reset_index()
    mean.to_csv(OUT/'validation_stage_mean.csv',index=False)
    inst=pd.DataFrame(instances);inst.to_csv(OUT/'validation_instance_details.csv',index=False)
    strat=[]
    for dim in ['kind','radius','psf','input_ratio','spacing','weak_state','generator_low']:
        frame=inst.copy()
        frame['weak_state']=frame.weak.map({True:'weak',False:'nonweak'}).fillna('unknown')
        frame['generator_low']=frame.generator_signal_index.le(cut).map({True:'low',False:'not_low'})
        frame['condition']=frame[dim].astype(str)
        for key,t in frame.groupby(['run_id','condition'],sort=True):
            strat.append(dict(run_id=key[0],dimension=dim,condition=key[1],gt=len(t),
                background_groups=t.group_id.nunique(),weak_unknown=int(t.weak.isna().sum()),
                has_any_candidate=int(t.has_candidate.sum()),hit=int(t.hit.sum()),
                misses_without_candidate=int((~t.hit&~t.has_candidate).sum()),
                misses_with_candidate=int((~t.hit&t.has_candidate).sum())))
    pd.DataFrame(strat).to_csv(OUT/'validation_marginal_strata.csv',index=False)
    assert len(totals)==81 and len(per_image)==19440 and len(instances)==27*420
    return dict(validation_score_checks=checked,max_score_error=maximum,missing_caches=cache_missing,
                all_19440_original_validation_image_counts_reconciled=True)


def main():
    if OUT.exists():raise ValueError('Fresh development directory required; never overwrite')
    tests=subprocess.run([sys.executable,'-m','unittest','-v','test_effective_augmentation'],
        cwd=ROOT,capture_output=True,text=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
    OUT.mkdir()
    (OUT/'unit_tests.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    r.json_write(OUT/'execution_entry_freeze.json',dict(spec_sha256=r.sha(SPEC),
        implementation_sha256=r.sha(Path(__file__)),test_code_sha256=r.sha(ROOT/'test_effective_augmentation.py'),
        tests_passed=True,training_authorized=False,scope='registered train and validation only'))
    seen=set();audit_access(seen);install_no_fit_guards()
    r.spec_check()
    frozen=json.loads((TRAIN/'all_models_freeze.json').read_text())
    manifest=json.loads((r.DEFAULT_DATA/'prepared_manifest.json').read_text())
    protected=[ROOT/x for x in json.loads((r.SPEC/'spec.json').read_text())['source_sha256']]
    protected += [r.SPEC/'spec.json',TRAIN/'all_models_freeze.json',TRAIN/'models_27.json',TRAIN/'frozen_thresholds_81.json',
        TRAIN/'validation_per_image.csv',r.DEFAULT_DATA/'prepared_manifest.json',SPEC]
    protected += [r.DEFAULT_DATA/name for name in manifest['data_files_sha256'] if name.startswith(('N15/','N60/'))]
    protected += [TRAIN/name for name in frozen['individual_artifacts_sha256']]
    protected += list(TRAIN.glob('R2_*/validation_predictions.npz'))
    protected=list(dict.fromkeys(protected))
    before={str(p):r.sha(p) for p in protected}
    for name,digest in manifest['data_files_sha256'].items():
        if name.startswith(('N15/','N60/')):assert before[str(r.DEFAULT_DATA/name)]==digest,name
    for name,digest in frozen['individual_artifacts_sha256'].items():assert before[str(TRAIN/name)]==digest,name
    assert r.sha(TRAIN/'models_27.json')==frozen['models_sha256']
    assert r.sha(TRAIN/'frozen_thresholds_81.json')==frozen['thresholds_sha256']
    describe=metadata()
    training_diagnostics(describe)
    checks=validation_diagnostics(describe)
    assert not CALLS
    assert before=={str(p):r.sha(p) for p in protected}
    r.json_write(OUT/'input_audit.json',dict(status='PASSED_READ_ONLY_DEVELOPMENT_DIAGNOSTIC',
        protected_inputs_sha256=before,all_protected_inputs_unchanged=True,
        accessed_project_input_files=sorted(seen),test_set_file_reads=0,
        train_calls=0,threshold_selection_calls=0,new_models=0,new_confirmation_images=0,
        runtime_denies_out_of_scope_reads_and_non_output_writes=True,**checks,
        interpretation='Development observations, not independent efficacy or causal explanation'))
    print('Development checks completed without fit, tuning, or test-set reads.',flush=True)


if __name__=='__main__':main()
