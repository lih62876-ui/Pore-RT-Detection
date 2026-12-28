"""Training-only observable-CNR and candidate-coverage audit; no fit or threshold selection."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, hashlib, platform, time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]/'e2_pilot'
sys.path.insert(0,str(ROOT))
import benchmark as b
from measure_annotations import measure_one
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def forbidden(*a,**k): raise RuntimeError('Fitting/threshold selection forbidden in training audit')
LogisticRegression.fit=StandardScaler.fit=Pipeline.fit=forbidden
b.choose_thresholds=b.train_detectors=forbidden
OUT=Path(__file__).resolve().parent/'results_v2'
CUT=.8275460247153593

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run():
 start=time.perf_counter()
 OUT.mkdir(exist_ok=False)
 data=ROOT/'inputs/N15'
 pairs={x['pair_id']:x for x in map(json.loads,(ROOT/'main_simulation_v1_1/pair_scenes.jsonl').read_text().splitlines())}
 scenes={x['image_id']:x for x in map(json.loads,(ROOT/'main_simulation_v1_1/source_scenes.jsonl').read_text().splitlines())}
 # Pin before measurements. The historical recipes contain metadata for all splits;
 # only N15 training identities are selected and no validation/test pixels or results read.
 used={}; rows=[]; images=[]
 for folder,arm in [('original','base'),('augmented','paired')]:
  rec,truth=b.load_data(data/folder)
  rec=rec[rec.split.eq('train')]
  for row in rec.itertuples(index=False):
   if row.split!='train':raise RuntimeError('Non-training row')
   image,roi,sign,white=b.pixels(row)
   for rel in [row.image_path,row.roi_path]:
    if rel:
     p=data/folder/rel;used[str(p.relative_to(ROOT))]=sha(p)
   boxes,_=b.candidates(image,roi,sign,white)
   gt=truth[row.image_id]; objs=list(gt.itertuples(index=False))
   matches=set(b.match_boxes(boxes,gt[b.BOX].to_numpy(float),.15).values())
   a=arm if arm=='base' else ('B' if row.variant=='paste' else 'C')
   s=scenes[row.image_id] if arm=='base' else pairs[row.pair_id]
   p=s['pores']; recipe=s['recipe'] if arm=='base' else s
   kind=recipe['kind'];psf=recipe['sigma_px'];input_cnr=recipe['input_reference_cnr']
   radius=recipe.get('radius_px',s.get('reference_chord_px',0)/2)
   spacing=(round(float(np.hypot(p[0]['x']-p[1]['x'],p[0]['y']-p[1]['y'])/(p[0]['a']+p[1]['a'])),8) if kind=='pair' else np.nan)
   images.append(dict(arm=a,image_id=row.image_id,group=row.workpiece_id,kind=kind,radius=radius,psf=psf,input_cnr=input_cnr,spacing=spacing,pores=len(objs),candidates=len(boxes),covered=len(matches),both=int(len(matches)==2) if kind=='pair' else np.nan))
   for j,obj in enumerate(objs):
    val=measure_one(obj,objs,image,roi,data/folder,'ellipse')
    rows.append(dict(arm=a,image_id=row.image_id,instance_id=obj.instance_id,group=row.workpiece_id,kind=kind,radius=radius,psf=psf,input_cnr=input_cnr,spacing=spacing,covered=int(j in matches),weak=int(val['cnr']<=CUT) if np.isfinite(val['cnr']) else np.nan,**val))
 df=pd.DataFrame(rows);im=pd.DataFrame(images)
 df.to_csv(OUT/'per_instance.csv',index=False);im.to_csv(OUT/'per_image.csv',index=False)
 def summarize(keys):
  out=[]
  for key,g in df.groupby(keys,dropna=False):
   key=key if isinstance(key,tuple) else (key,)
   valid=g.cnr.notna(); weak=g.weak.eq(1)
   out.append(dict(zip(keys,key),pores=len(g),measured=int(valid.sum()),unknown=int((~valid).sum()),weak=int(weak.sum()),weak_among_measurable=float(weak.sum()/valid.sum()) if valid.sum() else np.nan,cnr_q10=g.cnr.quantile(.1),cnr_median=g.cnr.median() if valid.any() else np.nan,cnr_q90=g.cnr.quantile(.9),candidate_covered=int(g.covered.sum()),coverage=g.covered.mean(),weak_covered=int(g.loc[weak,'covered'].sum()),weak_coverage=g.loc[weak,'covered'].mean()))
  return pd.DataFrame(out)
 summary=summarize(['arm']);summary.to_csv(OUT/'summary.csv',index=False)
 summarize(['arm','kind','radius','psf','input_cnr']).to_csv(OUT/'stratified.csv',index=False)
 df.groupby(['arm','quality'],dropna=False).size().to_csv(OUT/'measurement_quality.csv')
 im[im.kind.eq('pair')].groupby(['arm','spacing']).agg(images=('image_id','size'),both=('both','sum')).to_csv(OUT/'pair_spacing.csv')
 # Reconcile identity totals and check every byte actually consumed remained unchanged.
 assert len(im[im.arm.eq('base')])==180
 assert len(im[im.arm.eq('B')])==len(im[im.arm.eq('C')])==180
 assert len(df[df.arm.eq('B')])==len(df[df.arm.eq('C')])==336
 assert im.groupby('arm').pores.sum().to_dict()==df.groupby('arm').size().to_dict()
 for name,digest in used.items():assert sha(ROOT/name)==digest,name
 meta=dict(status='TRAINING_ONLY_AUDIT_COMPLETE',cut=CUT,cut_source='historical training cut, unchanged',fit_calls=0,threshold_selections=0,validation_images_read=0,confirmation_images_read=0,groups=int(im.group.nunique()),inputs_sha256=used,code_sha256={n:sha(ROOT/n) for n in ['benchmark.py','measure_annotations.py']},audit_sha256=sha(Path(__file__)),python=platform.python_version(),elapsed_seconds=time.perf_counter()-start,limitations=['Exploratory training audit, not independent efficacy evidence','Base and augmented image sizes/layout differ; distribution differences are not causal proof','Measured CNR includes background and neighbor influence; unknown is not weak','Coverage is one-to-one IoU>=0.15 with all raw candidates; no low-FP guarantee'])
 (OUT/'completion.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
 print(summary.to_string(index=False));print((OUT/'pair_spacing.csv').read_text())
 print('Complete:',len(im),'images,',len(df),'instances; no fit')
if __name__=='__main__':run()
