import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,shutil,time,warnings
import numpy as np
import pandas as pd
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'e2_pilot';sys.path.insert(0,str(ROOT))
import benchmark as b
import round2_runtime as r
from e2_pilot import evaluate, environment
from dataset import write_image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
OUT=HERE/'strength_pilot_v1'
SEEDS=[42,142,242]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def core_signal(signal,gt,sign):
 yy,xx=np.indices(signal.shape);out=[]
 for q in gt.itertuples():
  ax=(q.x_max-q.x_min)/2;ay=(q.y_max-q.y_min)/2
  cx=(q.x_max+q.x_min)/2;cy=(q.y_max+q.y_min)/2
  mask=np.hypot((xx+.5-cx)/ax,(yy+.5-cy)/ay)<=.8
  if not mask.any():raise ValueError('Empty core')
  out.append(float(np.mean(signal[mask])*sign))
 return float(np.mean(out))
def main():
 start=time.perf_counter();OUT.mkdir(exist_ok=False)
 source=ROOT/'inputs/N15'
 expected=json.loads((source/'e2_input_audit.json').read_text())['expected_sha256']
 for n,h in expected.items():assert sha(source/n)==h,n
 frozen={'spec_sha256':sha(HERE/'STRENGTH_PILOT_SPEC_ZH.md'),'script_sha256':sha(Path(__file__)), 'source_sha256':expected,'environment':environment(),'planned_models':9,'new_confirmation':False}
 dump(OUT/'freeze_before_generation.json',frozen)
 data=OUT/'data';shutil.copytree(source,data/'N15')
 scenes={x['pair_id']:x for x in map(json.loads,(ROOT/'main_simulation_v1_1/pair_scenes.jsonl').read_text().splitlines())}
 rec,gt=b.load_data(data/'N15/augmented');by={x.image_id:x for x in rec.itertuples()}
 qc=[]
 for row in rec[rec.variant.eq('paste')].itertuples():
  s=scenes[row.pair_id];base=np.asarray(Image.open(source/'original/images'/f"{s['group_id']}_blank.png"),float)/255
  x,y,w,h=s['crop_xywh'];bg=base[y:y+h,x:x+w]
  old=np.asarray(Image.open(source/'augmented'/row.image_path),float)/255
  crow=by[row.pair_id+'_physics'];c=np.asarray(Image.open(source/'augmented'/crow.image_path),float)/255
  labels=gt[row.image_id];sign=float(row.polarity)
  if len(labels):
   before=core_signal(old-bg,labels,sign);target=core_signal(c-bg,labels,sign)
   if not np.isfinite([before,target]).all() or min(before,target)<=0:raise ValueError('Nonpositive core strength '+row.image_id)
   gain=target/before;unclipped=bg+gain*(old-bg)
   if unclipped.min()<0 or unclipped.max()>1:raise ValueError('Clipping required '+row.image_id)
   write_image(data/'N15/augmented'/row.image_path,unclipped,255)
   image=np.asarray(Image.open(data/'N15/augmented'/row.image_path),float)/255
   after=core_signal(image-bg,labels,sign)
   error=abs(after-target)
   if error>max(.05*target,.5/255):raise ValueError('Normalization mismatch '+row.image_id)
  else:
   gain=1.;before=target=after=error=0.
   assert np.array_equal(old,bg)
  qc.append(dict(pair_id=row.pair_id,kind=s['kind'],pores=len(labels),gain=gain,before=before,target=target,after=after,error=error))
 pd.DataFrame(qc).to_csv(OUT/'normalization_qc.csv',index=False)
 for n,h in expected.items():
  if n.startswith('augmented/images/') and n.endswith('_paste.png'):continue
  assert sha(data/'N15'/n)==h,n
 # Verify all blank pixels and all original source bytes, including B, remain unchanged.
 for row in rec[rec.variant.eq('paste')].itertuples():
  if gt[row.image_id].empty:assert sha(source/'augmented'/row.image_path)==sha(data/'N15/augmented'/row.image_path)
 for n,h in expected.items():assert sha(source/n)==h,n
 dump(OUT/'preflight.json',dict(status='PASSED',paired_scenes=len(qc),nonblank=sum(q['pores']>0 for q in qc),fit_calls=0,freeze_sha256=sha(OUT/'freeze_before_generation.json'),qc_sha256=sha(OUT/'normalization_qc.csv')))
 print('S1 preflight passed; preparing 9 fixed models',flush=True)
 # Cache feature extraction across seeds; retain original sampling and 1440 slots.
 records,truth,_,_=r.prepared_inputs(source)
 val=list(records[records.split.eq('val')].itertuples());valcache={}
 for row in val:valcache[row.image_id]=b.proposal_set(row,truth[row.image_id])
 allmetrics=[];fits=0
 for name,arm,folder in [('B_original','B',source.parent),('B_normalized','B',data),('C_original','C',source.parent)]:
  cache={}
  for seed in SEEDS:
   folderout=OUT/f'{name}_S{seed}';folderout.mkdir()
   views=list(r.view_arrays(15,seed,arm,folder,cache))
   assert len(views)==1440
   X=np.vstack([v[0] for v in views]);y=np.concatenate([v[1] for v in views])
   rng=np.random.default_rng(seed+19);ix=[]
   for label in [0,1]:
    pool=np.flatnonzero(y==label);assert len(pool)
    ix.append(rng.choice(pool,2500,replace=len(pool)<2500))
   chosen=rng.permutation(np.concatenate(ix));assert np.sum(y[chosen])==2500
   model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=800,solver='lbfgs',random_state=seed))
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always');model.fit(X[chosen],y[chosen]);fits+=1
   if any(issubclass(w.category,ConvergenceWarning) for w in ws):raise RuntimeError('Nonconvergence')
   scaler,lr=model.steps[0][1],model.steps[1][1]
   pars=dict(scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),class1_coef=lr.coef_[0].tolist(),class1_intercept=float(lr.intercept_[0]))
   if name!='B_normalized':
    hist=json.loads((ROOT/f'round2_training_v1/R2_N15_{arm}_S{seed}/model.json').read_text())
    for k in pars:assert np.allclose(pars[k],hist[k],rtol=1e-10,atol=1e-12),(name,seed,k)
   dump(folderout/'model.json',pars)
   pred={};arrays={}
   for iid,(box,features) in valcache.items():
    score=model.predict_proba(features)[:,1] if len(box) else np.array([])
    if len(box):
     from scipy.special import expit
     assert np.allclose(score,expit(((features-scaler.mean_)/scaler.scale_)@lr.coef_[0]+lr.intercept_[0]),atol=1e-14)
    pred[iid]=(box,score);arrays[iid+'__boxes']=box;arrays[iid+'__scores']=score
   np.savez_compressed(folderout/'validation_predictions.npz',**arrays)
   thresholds=b.choose_thresholds(pred,val,truth,[1.,.5,.25],.15)
   metrics=evaluate(pred,val,truth,thresholds,folderout)
   for m in metrics:
    tp,fp,fn=m['tp'],m['fp'],m['gt']-m['tp']
    m.update(condition=name,seed=seed,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)
    allmetrics.append(m)
   pd.DataFrame(metrics).to_csv(folderout/'metrics.csv',index=False)
   dump(folderout/'fit_audit.json',dict(seed=seed,fit_samples=5000,positive=2500,negative=2500,iterations=int(lr.n_iter_[0]),warnings=[str(w.message) for w in ws]))
   print(name,seed,'completed',flush=True)
 frame=pd.DataFrame(allmetrics);frame.to_csv(OUT/'all_metrics_81.csv',index=False)
 primary=frame[frame.budget.eq(1)&frame.iou.eq(.15)]
 primary.to_csv(OUT/'primary_seed_metrics_9.csv',index=False)
 metrics=['recall','weak_recall','double_hit_rate','fp_per_film','group_count_mae','dense_instance_recall','precision','f1','blank_fp_per_film','group_deficit_per_group','merge_group_rate']
 means=primary.groupby('condition')[metrics].mean();means.to_csv(OUT/'primary_mean_metrics_3.csv')
 diffs=[]
 for left,right in [('B_normalized','B_original'),('C_original','B_original'),('C_original','B_normalized')]:
  for seed in SEEDS:
   a=primary[primary.condition.eq(left)&primary.seed.eq(seed)].iloc[0];z=primary[primary.condition.eq(right)&primary.seed.eq(seed)].iloc[0]
   diffs.append(dict(comparison=left+' minus '+right,seed=seed,**{k:float(a[k]-z[k]) for k in metrics}))
 pd.DataFrame(diffs).to_csv(OUT/'paired_differences.csv',index=False)
 d=means.loc['B_normalized']-means.loc['B_original'];eps=1e-12
 checks=dict(weak_preserved=bool(d.weak_recall>=-eps),double_preserved=bool(d.double_hit_rate>=-eps),recall_tolerated=bool(d.recall>=-.005-eps),fp_not_increased=bool(d.fp_per_film<=eps),mae_not_increased=bool(d.group_count_mae<=eps),target_improved=bool(d.weak_recall>eps or d.double_hit_rate>eps))
 dump(OUT/'retention.json',dict(checks=checks,passed=all(checks.values()),interpretation='Development-only engineering screening, not statistical inference'))
 # Independently reconcile image-level exports and primary pair rates.
 for name in primary.condition.unique():
  for seed in SEEDS:
   p=OUT/f'{name}_S{seed}';images=pd.read_csv(p/'per_image.csv');groups=pd.read_csv(p/'per_group.csv');instances=pd.read_csv(p/'per_instance.csv')
   table=pd.read_csv(p/'metrics.csv')
   for m in table.itertuples():
    subset=images[images.budget.eq(m.budget)&images.iou.eq(m.iou)]
    assert len(subset)==240
    for key in b.COUNTS:assert abs(subset[key].sum()-getattr(m,key))<1e-8,key
    g=groups[groups.budget.eq(m.budget)&groups.iou.eq(m.iou)&groups.n_ref.eq(2)]
    assert len(g)==80 and int(g.n_matched.eq(2).sum())==m.both
    ii=instances[instances.budget.eq(m.budget)&instances.iou.eq(m.iou)]
    assert len(ii)==420 and ii.hit.sum()==m.tp
 assert fits==9 and sha(HERE/'STRENGTH_PILOT_SPEC_ZH.md')==frozen['spec_sha256'] and sha(Path(__file__))==frozen['script_sha256']
 for n,h in expected.items():assert sha(source/n)==h,n
 dump(OUT/'completion.json',dict(status='S1_DEVELOPMENT_COMPLETE',models_trained=fits,score_thresholds=27,metric_rows=len(frame),fit_calls=fits,confirmation_evaluated=False,source_unchanged=True,export_reconciliation='PASSED',baseline_parameter_reproduction='PASSED',elapsed_seconds=time.perf_counter()-start,environment=environment()))
 print(means.to_string());print('Retention:',checks,all(checks.values()))
if __name__=='__main__':main()
