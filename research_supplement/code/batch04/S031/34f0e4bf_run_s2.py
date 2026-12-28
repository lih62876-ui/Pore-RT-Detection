import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,time,warnings
import numpy as np
import pandas as pd
import joblib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'e2_pilot';sys.path.insert(0,str(ROOT))
import benchmark as b
import round2_runtime as r
from e2_pilot import environment,evaluate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
OUT=HERE/'results_v2';SEEDS=[42,142,242]
HGB=dict(loss='log_loss',learning_rate=.1,max_iter=100,max_leaf_nodes=7,max_depth=3,min_samples_leaf=20,l2_regularization=1.,max_bins=255,early_stopping=False,class_weight=None)
MET=['recall','weak_recall','double_hit_rate','fp_per_film','blank_fp_per_film','group_count_mae','group_deficit_per_group','merge_group_rate','dense_instance_recall','precision','f1']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def main():
 start=time.perf_counter();OUT.mkdir(exist_ok=False);data=ROOT/'inputs';source=data/'N15'
 expected=json.loads((source/'e2_input_audit.json').read_text())['expected_sha256']
 for n,h in expected.items():assert sha(source/n)==h,n
 code={str(p):sha(p) for p in [Path(__file__),HERE/'S2_SPEC_ZH.md',ROOT/'benchmark.py',ROOT/'round2_runtime.py',ROOT/'e2_pilot.py']}
 dump(OUT/'freeze_before_fit.json',dict(status='FROZEN',source_sha256=expected,code_sha256=code,environment=environment(),hgb=HGB,seeds=SEEDS,models=18,confirmation=False))
 records,truth,_,_=r.prepared_inputs(source);val=list(records[records.split.eq('val')].itertuples());vcache={};raw=[];rawinst=[]
 for row in val:
  box,x=b.proposal_set(row,truth[row.image_id]);vcache[row.image_id]=(box,x)
  groups=[];inst=[];counts=b.count_image(box,truth[row.image_id],.15,group_detail=groups,instance_detail=inst)
  pairs=[g for g in groups if g['n_ref']==2]
  raw.append(dict(image_id=row.image_id,background=row.workpiece_id,**counts,pairs=len(pairs),both=sum(g['n_matched']==2 for g in pairs)))
  overlaps=b.ious(box,truth[row.image_id][b.BOX].to_numpy(float));anybox=(overlaps>=.15).any(axis=0)
  rawinst.extend(dict(image_id=row.image_id,background=row.workpiece_id,has_any_eligible_candidate=bool(anybox[j]),**v) for j,v in enumerate(inst))
 pd.DataFrame(raw).to_csv(OUT/'raw_candidate_per_image.csv',index=False);pd.DataFrame(rawinst).to_csv(OUT/'raw_candidate_per_instance.csv',index=False)
 totals=pd.DataFrame(raw).select_dtypes('number').sum()
 dump(OUT/'raw_candidate_summary.json',dict(gt=int(totals['gt']),matched=int(totals.tp),weak_gt=int(totals.weak_gt),weak_matched=int(totals.weak_tp),pairs=int(totals.pairs),both=int(totals.both),predicted=int(totals.tp+totals.fp),fp_per_image=float(totals.fp/totals.films),warning='All candidates retained; not achievable low-FP performance'))
 allmetrics=[];fitlog=[];stage=[];cache={};fits=0
 for arm in 'ABC':
  for seed in SEEDS:
   views=list(r.view_arrays(15,seed,arm,data,cache));assert len(views)==1440
   X=np.vstack([v[0] for v in views]);y=np.concatenate([v[1] for v in views])
   rng=np.random.default_rng(seed+19);ix=[]
   for label in [0,1]:
    pool=np.flatnonzero(y==label);assert len(pool)>0
    ix.append(rng.choice(pool,2500,replace=len(pool)<2500))
   selected=rng.permutation(np.concatenate(ix));xt=X[selected];yt=y[selected]
   assert yt.sum()==2500 and len(yt)==5000
   arrayhash=hashlib.sha256(xt.tobytes()+yt.tobytes()).hexdigest()
   for scorer in ['LR','HGB']:
    out=OUT/f'{scorer}_{arm}_S{seed}';out.mkdir()
    model=(make_pipeline(StandardScaler(),LogisticRegression(max_iter=800,solver='lbfgs',random_state=seed)) if scorer=='LR' else HistGradientBoostingClassifier(**HGB,random_state=seed))
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as ws:
     warnings.simplefilter('always');model.fit(xt,yt);fits+=1
    elapsed=time.perf_counter()-t
    if any(issubclass(w.category,ConvergenceWarning) for w in ws):raise RuntimeError('Nonconvergence')
    if scorer=='LR':
     sc,lr=model.steps[0][1],model.steps[1][1]
     pars=dict(scaler_mean=sc.mean_.tolist(),scaler_scale=sc.scale_.tolist(),class1_coef=lr.coef_[0].tolist(),class1_intercept=float(lr.intercept_[0]))
     hist=json.loads((ROOT/f'round2_training_v1/R2_N15_{arm}_S{seed}/model.json').read_text())
     for k in pars:assert np.allclose(pars[k],hist[k],rtol=1e-10,atol=1e-12),(arm,seed,k)
     dump(out/'model_parameters.json',pars)
    else:assert model.n_iter_==100
    joblib.dump(model,out/'model.joblib',compress=3);loaded=joblib.load(out/'model.joblib')
    predictions={};arrays={}
    for iid,(box,x) in vcache.items():
     scores=model.predict_proba(x)[:,1] if len(box) else np.array([])
     if len(box):assert np.allclose(scores,loaded.predict_proba(x)[:,1],rtol=0,atol=1e-14)
     predictions[iid]=(box,scores);arrays[iid+'__boxes']=box;arrays[iid+'__scores']=scores
    np.savez_compressed(out/'validation_predictions.npz',**arrays)
    thresholds=b.choose_thresholds(predictions,val,truth,[1.,.5,.25],.15)
    metrics=evaluate(predictions,val,truth,thresholds,out)
    for m in metrics:
     tp,fp,fn=m['tp'],m['fp'],m['gt']-m['tp']
     m.update(scorer=scorer,arm=arm,seed=seed,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)
     allmetrics.append(m)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    # Candidate identity-aware failure stages at the primary threshold.
    threshold=thresholds[1.][0]
    for row in val:
     box,scores=predictions[row.image_id];inst=[]
     b.count_image(box[scores>=threshold],truth[row.image_id],.15,instance_detail=inst)
     overlaps=b.ious(box,truth[row.image_id][b.BOX].to_numpy(float));anybox=(overlaps>=.15).any(axis=0)
     for j,v in enumerate(inst):
      stage.append(dict(scorer=scorer,arm=arm,seed=seed,image_id=row.image_id,background=row.workpiece_id,has_any_eligible_candidate=bool(anybox[j]),failure_stage='hit' if v['hit'] else ('miss_with_candidate' if anybox[j] else 'miss_without_candidate'),**v))
    log=dict(scorer=scorer,arm=arm,seed=seed,sample_sha256=arrayhash,rows=5000,positive=2500,negative=2500,fit_seconds=elapsed,warnings=[str(w.message) for w in ws],model_sha256=sha(out/'model.joblib'))
    fitlog.append(log);dump(out/'fit_audit.json',log)
    print(scorer,arm,seed,'complete',flush=True)
 frame=pd.DataFrame(allmetrics);frame.to_csv(OUT/'all_metrics_162.csv',index=False)
 primary=frame[frame.budget.eq(1)&frame.iou.eq(.15)];primary.to_csv(OUT/'primary_seed_metrics_18.csv',index=False)
 mean=primary.groupby(['scorer','arm'])[MET].mean();mean.to_csv(OUT/'primary_mean_metrics_6.csv')
 pd.DataFrame(fitlog).to_csv(OUT/'fit_audit_18.csv',index=False)
 stages=pd.DataFrame(stage);stages.to_csv(OUT/'primary_failure_stages.csv',index=False)
 stages.groupby(['scorer','arm','seed','failure_stage'],dropna=False).size().to_csv(OUT/'primary_failure_summary.csv')
 stages[stages.weak.eq(True)].groupby(['scorer','arm','seed','failure_stage'],dropna=False).size().to_csv(OUT/'primary_weak_failure_summary.csv')
 differences=[]
 for seed in SEEDS:
  for arm in 'ABC':
   left=primary[primary.scorer.eq('HGB')&primary.arm.eq(arm)&primary.seed.eq(seed)].iloc[0];right=primary[primary.scorer.eq('LR')&primary.arm.eq(arm)&primary.seed.eq(seed)].iloc[0]
   differences.append(dict(comparison='HGB-LR',arm=arm,seed=seed,**{m:float(left[m]-right[m]) for m in MET}))
  for scorer in ['LR','HGB']:
   for ref in 'AB':
    left=primary[primary.scorer.eq(scorer)&primary.arm.eq('C')&primary.seed.eq(seed)].iloc[0];right=primary[primary.scorer.eq(scorer)&primary.arm.eq(ref)&primary.seed.eq(seed)].iloc[0]
    differences.append(dict(comparison='C-'+ref,scorer=scorer,seed=seed,**{m:float(left[m]-right[m]) for m in MET}))
 pd.DataFrame(differences).to_csv(OUT/'paired_differences.csv',index=False)
 decisions={};eps=1e-12
 for arm in 'ABC':
  d=mean.loc[('HGB',arm)]-mean.loc[('LR',arm)]
  checks=dict(weak_preserved=bool(d.weak_recall>=-eps),double_preserved=bool(d.double_hit_rate>=-eps),recall_tolerated=bool(d.recall>=-.005-eps),fp_not_increased=bool(d.fp_per_film<=eps),mae_not_increased=bool(d.group_count_mae<=eps),target_improved=bool(d.weak_recall>eps or d.double_hit_rate>eps))
  decisions[arm]=dict(checks=checks,passed=all(checks.values()))
 dump(OUT/'retention.json',dict(arms=decisions,BC_both_pass=decisions['B']['passed'] and decisions['C']['passed'],inference='Development-only point estimates'))
 # All exported counts reconciled separately from summaries, all seeds retained.
 for log in fitlog:
  out=OUT/f"{log['scorer']}_{log['arm']}_S{log['seed']}"
  imgs=pd.read_csv(out/'per_image.csv');groups=pd.read_csv(out/'per_group.csv');inst=pd.read_csv(out/'per_instance.csv')
  for m in pd.read_csv(out/'metrics.csv').itertuples():
   f=imgs[imgs.budget.eq(m.budget)&imgs.iou.eq(m.iou)];assert len(f)==240
   for k in b.COUNTS:assert abs(f[k].sum()-getattr(m,k))<1e-8
   g=groups[groups.budget.eq(m.budget)&groups.iou.eq(m.iou)&groups.n_ref.eq(2)]
   assert len(g)==80 and g.n_matched.eq(2).sum()==m.both
   ii=inst[inst.budget.eq(m.budget)&inst.iou.eq(m.iou)];assert len(ii)==420 and ii.hit.sum()==m.tp
 logs=pd.DataFrame(fitlog);assert logs.groupby(['arm','seed']).sample_sha256.nunique().eq(1).all()
 for n,h in expected.items():assert sha(source/n)==h,n
 for n,h in code.items():assert sha(Path(n))==h,n
 assert fits==18 and len(frame)==162
 dump(OUT/'completion.json',dict(status='S2_DEVELOPMENT_COMPLETE',models=18,fits=fits,metric_rows=162,threshold_records=54,input_unchanged=True,matched_sample_check='PASSED',model_reload_check='PASSED',export_reconciliation='PASSED',LR_parameter_reproduction='PASSED',confirmation_evaluated=False,elapsed_seconds=time.perf_counter()-start,environment=environment()))
 print(mean.to_string());print(json.dumps(decisions))
if __name__=='__main__':main()
