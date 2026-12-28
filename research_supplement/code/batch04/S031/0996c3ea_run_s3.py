import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,time
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'e2_pilot';sys.path.insert(0,str(ROOT))
import benchmark as b
import round2_runtime as r
from e2_pilot import evaluate,environment
from prepare_main_simulation import background,gaussian_increment,labels as make_labels
from projection import layout_pores
from pixel_model import PixelNet,RADII,normalize,dense,proposals,train
OUT=HERE/'results_v2';SEEDS=[42,142,242]
MET=['recall','weak_recall','double_hit_rate','fp_per_film','blank_fp_per_film','group_count_mae','group_deficit_per_group','merge_group_rate','dense_instance_recall','precision','f1']
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def radius_class(q):return 1+int(np.argmin(abs(RADII-float(q.radius_px))))
def sample_patches(views,loader,count,seed):
 rng=np.random.default_rng(seed+2026112707)
 positives=[(i,j) for i,v in enumerate(views) for j in range(len(v['gt']))]
 assert positives
 selected=rng.choice(len(positives),count//2,replace=len(positives)<count//2)
 patch=[];target=[];manifest=[];cache={}
 def plane(i):
  v=views[i];key=v['cache_key']
  if key not in cache:cache[key]=loader(v)
  return cache[key]
 def append(i,x,y,c):
  image,roi=plane(i)
  if not(8<=x<image.shape[1]-8 and 8<=y<image.shape[0]-8 and roi[y,x]):raise ValueError('Sample outside valid ROI')
  patch.append(image[y-8:y+9,x-8:x+9]);target.append(c)
  manifest.append(dict(slot=i,image_id=views[i]['image_id'],x=int(x),y=int(y),target=int(c),augmentation_seed=views[i].get('aug_seed')))
 for identity in selected:
  i,j=positives[identity];q=views[i]['gt'].iloc[j];x=int(np.rint(q.cx_px));y=int(np.rint(q.cy_px))
  append(i,x,y,radius_class(q))
 for _ in range(count//2):
  i=int(rng.integers(len(views)));image,roi=plane(i);g=views[i]['gt']
  for attempt in range(10000):
   x=int(rng.integers(8,image.shape[1]-8));y=int(rng.integers(8,image.shape[0]-8))
   if roi[y,x] and (g.empty or np.min(np.hypot(g.cx_px.to_numpy(float)-x,g.cy_px.to_numpy(float)-y))>2.5):break
  else:raise ValueError('Cannot sample valid negative')
  append(i,x,y,0)
 x=np.stack(patch).astype(np.float32);y=np.array(target,dtype=np.int64)
 assert x.shape==(count,17,17) and np.sum(y==0)==count//2 and np.isfinite(x).all()
 return x,y,pd.DataFrame(manifest)
def predict(model,records,truth):
 pred={}
 for row in records:
  image,roi,sign,white=b.pixels(row)
  gt=truth[row.image_id]
  if not gt.empty:
   assert ((gt.cx_px>=8)&(gt.cy_px>=8)&(gt.cx_px<image.shape[1]-8)&(gt.cy_px<image.shape[0]-8)).all()
  p=dense(model,normalize(image,roi,sign,white));pred[row.image_id]=proposals(p,roi)
 return pred
def patch_dense_check(model,plane):
 p=dense(model,plane)
 coords=[(20,20),(35,41),(48,48),(60,56)]
 blocks=np.stack([plane[y-8:y+9,x-8:x+9] for y,x in coords])
 with torch.no_grad():small=torch.softmax(model(torch.from_numpy(blocks[:,None])),1)[:,:,0,0].numpy()
 error=max(float(np.max(abs(small[i]-p[:,y,x]))) for i,(y,x) in enumerate(coords))
 assert error<=1e-5,error
 return error
def smoke():
 out=OUT/'trainability_check';out.mkdir();records=[];truth={};planes={};views=[]
 for i in range(6):
  bg,sigma=background(202611273000+i);bg=bg[:96,:96];sign=1 if i%2==0 else -1
  kind='single' if i<2 else ('pair' if i<4 else 'zero')
  pores=layout_pores(kind,48,48,radius_px=3.,spacing_ratio=1.55,angle_deg=0)
  im=np.rint(np.clip(bg+gaussian_increment(bg.shape,pores,4.8,sigma,.6,sign),0,1)*255).astype(np.uint8)
  iid=f'SMOKE_{i}';Image.fromarray(im).save(out/(iid+'.png'))
  refs=pd.DataFrame(make_labels(iid,pores,(96,96),cnr=4.8))
  if refs.empty:refs=pd.DataFrame(columns=['image_id','instance_id','cx_px','cy_px','radius_px',*b.BOX,'cluster_id','weak'])
  for k in [*b.BOX,'cx_px','cy_px','radius_px']:refs[k]=pd.to_numeric(refs[k])
  refs['weak']=pd.array([False]*len(refs),dtype='boolean');truth[iid]=refs
  for col in ['cluster_id']:refs[col]=refs[col].astype(str)
  row=dict(image_id=iid,workpiece_id=iid,folder=str(out),image_path=iid+'.png',roi_path='',polarity=sign,white_level=255,split='train')
  records.append(row);planes[iid]=(normalize(im.astype(np.float32)/255,np.ones(im.shape,bool),sign),np.ones(im.shape,bool))
  views.append(dict(image_id=iid,gt=refs,cache_key=iid))
 pd.DataFrame(records).to_csv(out/'records.csv',index=False)
 pd.concat(truth.values()).to_csv(out/'instances.csv',index=False)
 x,y,m=sample_patches(views,lambda v:planes[v['image_id']],2000,42);m.to_csv(out/'sample_manifest.csv',index=False)
 model,history=train(x,y,42,64);pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
 torch.save(model.state_dict(),out/'model.pt');reload=PixelNet();reload.load_state_dict(torch.load(out/'model.pt',weights_only=True));reload.eval()
 rows=list(pd.DataFrame(records).itertuples(index=False));pred=predict(model,rows,truth);pred2=predict(reload,rows,truth)
 for iid in pred:
  assert np.array_equal(pred[iid][0],pred2[iid][0]) and np.allclose(pred[iid][1],pred2[iid][1],rtol=0,atol=1e-7)
 thresholds=b.choose_thresholds(pred,rows,truth,[1.],.15)
 metrics=evaluate(pred,rows,truth,thresholds,out);primary=next(z for z in metrics if z['iou']==.15)
 error=patch_dense_check(model,planes['SMOKE_0'][0])
 checks=dict(loss_decreased=history[-1]['loss']<history[0]['loss'],all_six_hit=primary['tp']==6,both_pairs_hit=primary['both']==2,fp_budget=primary['fp_per_film']<=1,patch_dense_consistency=error<=1e-5,model_reload=True)
 passed=all(checks.values());dump(out/'decision.json',dict(passed=passed,checks=checks,primary=primary,patch_dense_error=error,warning='Training-set fit/threshold check only; not generalization or industrial POD'))
 print('TRAINABILITY',passed,checks,'tp',primary['tp'],'both',primary['both'],'FP',primary['fp'],flush=True)
 return passed
def views_for(arm,seed,records,truth,aug,ag):
 original={row.image_id:row for row in records[records.split.eq('train')].itertuples()}
 added={(row.pair_id,row.variant):row for row in aug.itertuples()};slots=r.checked_slots(15,seed);views=[]
 for stream in ['base_all_arms','extra']:
  for slot in slots[slots.stream.eq(stream)].sort_values('slot').itertuples():
   if stream=='base_all_arms':row=original[slot.source_id];refs=truth[row.image_id];aseed=None
   elif arm=='A':row=original[slot.A_source_id];refs=truth[row.image_id];aseed=int(slot.A_augmentation_seed)
   else:row=added[(slot.source_id,'paste' if arm=='B' else 'physics')];refs=ag[row.image_id];aseed=None
   views.append(dict(image_id=row.image_id,row=row,gt=refs,aug_seed=aseed,cache_key=(str(row.folder),row.image_id,aseed)))
 assert len(views)==1440
 return views
def load_view(v):
 image,roi,sign,white=b.pixels(v['row'])
 if v['aug_seed'] is not None:
  rng=np.random.default_rng(v['aug_seed']);image=gaussian_filter(image,rng.uniform(.05,.65));amp=rng.uniform(0,.0035);image=np.clip(image+rng.normal(0,amp,image.shape),0,1)
 return normalize(image,roi,sign,white),roi
def main():
 start=time.perf_counter();OUT.mkdir(exist_ok=False);data=ROOT/'inputs/N15'
 expected=json.loads((data/'e2_input_audit.json').read_text())['expected_sha256']
 for n,h in expected.items():assert sha(data/n)==h,n
 sourcecode=[HERE/'run_s3.py',HERE/'pixel_model.py',HERE/'S3_SPEC_ZH.md',ROOT/'benchmark.py',ROOT/'round2_runtime.py',ROOT/'e2_pilot.py']
 frozen={str(p):sha(p) for p in sourcecode};env=environment();env['torch']=torch.__version__;env['torch_threads']=torch.get_num_threads()
 dump(OUT/'freeze_before_fit.json',dict(code_sha256=frozen,input_sha256=expected,environment=env,smoke_models=1,planned_main_models=9,confirmation=False))
 if not smoke():
  dump(OUT/'completion.json',dict(status='STOPPED_AT_TRAINABILITY_CHECK',smoke_models=1,main_models=0,confirmation=False,elapsed_seconds=time.perf_counter()-start));return
 rec,truth,aug,ag=r.prepared_inputs(data);val=list(rec[rec.split.eq('val')].itertuples());allmetrics=[];fitlog=[]
 for arm in 'ABC':
  for seed in SEEDS:
   out=OUT/f'CNN_{arm}_S{seed}';out.mkdir();views=views_for(arm,seed,rec,truth,aug,ag)
   x,y,manifest=sample_patches(views,load_view,5000,seed);manifest.to_csv(out/'sample_manifest.csv',index=False)
   arrayhash=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
   t=time.perf_counter();model,history=train(x,y,seed,40);fitseconds=time.perf_counter()-t
   pd.DataFrame(history).to_csv(out/'loss.csv',index=False)
   torch.save(model.state_dict(),out/'model.pt')
   reload=PixelNet();reload.load_state_dict(torch.load(out/'model.pt',weights_only=True));reload.eval()
   pred=predict(model,val,truth)
   # Full-map inference equivalence and model reloading on a fixed validation image.
   image,roi,sign,white=b.pixels(val[0]);plane=normalize(image,roi,sign,white)
   error=patch_dense_check(model,plane);assert np.allclose(dense(model,plane),dense(reload,plane),rtol=0,atol=1e-7)
   arrays={}
   for iid,(box,score) in pred.items():arrays[iid+'__boxes']=box;arrays[iid+'__scores']=score
   np.savez_compressed(out/'validation_predictions.npz',**arrays)
   thresholds=b.choose_thresholds(pred,val,truth,[1.,.5,.25],.15);metrics=evaluate(pred,val,truth,thresholds,out)
   for m in metrics:
    tp,fp,fn=m['tp'],m['fp'],m['gt']-m['tp']
    m.update(arm=arm,seed=seed,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)
    allmetrics.append(m)
   pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
   log=dict(arm=arm,seed=seed,rows=5000,positive=2500,negative=2500,epochs=40,fit_seconds=fitseconds,samples_sha256=arrayhash,model_sha256=sha(out/'model.pt'),patch_dense_error=error,initial_loss=history[0]['loss'],final_loss=history[-1]['loss'])
   dump(out/'fit_audit.json',log);fitlog.append(log)
   print('CNN',arm,seed,'complete','fit seconds',round(fitseconds,2),flush=True)
 frame=pd.DataFrame(allmetrics);frame.to_csv(OUT/'all_metrics_81.csv',index=False)
 primary=frame[frame.budget.eq(1)&frame.iou.eq(.15)];primary.to_csv(OUT/'primary_seed_metrics_9.csv',index=False)
 means=primary.groupby('arm')[MET].mean();means.to_csv(OUT/'primary_mean_metrics_3.csv')
 pd.DataFrame(fitlog).to_csv(OUT/'fit_audit_9.csv',index=False)
 ref_path=HERE.parent/'scorer_audit_20261127/results_v2/primary_seed_metrics_18.csv'
 reference=pd.read_csv(ref_path);reference=reference[reference.scorer.eq('LR')]
 diffs=[]
 for seed in SEEDS:
  for arm in 'ABC':
   left=primary[primary.arm.eq(arm)&primary.seed.eq(seed)].iloc[0];right=reference[reference.arm.eq(arm)&reference.seed.eq(seed)].iloc[0]
   diffs.append(dict(comparison='CNN-LR',arm=arm,seed=seed,**{m:float(left[m]-right[m]) for m in MET}))
  for refarm in 'AB':
   left=primary[primary.arm.eq('C')&primary.seed.eq(seed)].iloc[0];right=primary[primary.arm.eq(refarm)&primary.seed.eq(seed)].iloc[0]
   diffs.append(dict(comparison='CNN_C-'+refarm,seed=seed,**{m:float(left[m]-right[m]) for m in MET}))
 pd.DataFrame(diffs).to_csv(OUT/'paired_differences.csv',index=False)
 refmean=reference.groupby('arm')[MET].mean();decisions={};eps=1e-12
 for arm in 'ABC':
  d=means.loc[arm]-refmean.loc[arm];checks=dict(weak_preserved=bool(d.weak_recall>=-eps),double_preserved=bool(d.double_hit_rate>=-eps),recall_tolerated=bool(d.recall>=-.005-eps),fp_not_increased=bool(d.fp_per_film<=eps),mae_not_increased=bool(d.group_count_mae<=eps),target_improved=bool(d.weak_recall>eps or d.double_hit_rate>eps))
  decisions[arm]=dict(checks=checks,passed=all(checks.values()))
 dump(OUT/'retention.json',dict(arms=decisions,BC_both_pass=decisions['B']['passed'] and decisions['C']['passed'],inference='Development engineering criteria only'))
 for log in fitlog:
  out=OUT/f"CNN_{log['arm']}_S{log['seed']}";images=pd.read_csv(out/'per_image.csv');groups=pd.read_csv(out/'per_group.csv');inst=pd.read_csv(out/'per_instance.csv')
  for m in pd.read_csv(out/'metrics.csv').itertuples():
   im=images[images.budget.eq(m.budget)&images.iou.eq(m.iou)];assert len(im)==240
   for k in b.COUNTS:assert abs(im[k].sum()-getattr(m,k))<1e-8
   g=groups[groups.budget.eq(m.budget)&groups.iou.eq(m.iou)&groups.n_ref.eq(2)];assert len(g)==80 and g.n_matched.eq(2).sum()==m.both
   ii=inst[inst.budget.eq(m.budget)&inst.iou.eq(m.iou)];assert len(ii)==420 and ii.hit.sum()==m.tp
 for n,h in expected.items():assert sha(data/n)==h,n
 for n,h in frozen.items():assert sha(Path(n))==h,n
 dump(OUT/'completion.json',dict(status='S3_DEVELOPMENT_COMPLETE',smoke_models=1,main_models=9,total_fits=10,metric_rows=81,threshold_records=27,confirmation=False,input_unchanged=True,export_reconciliation='PASSED',reference_sha256=sha(ref_path),environment=env,elapsed_seconds=time.perf_counter()-start))
 print(means.to_string());print(json.dumps(decisions))
if __name__=='__main__':main()
