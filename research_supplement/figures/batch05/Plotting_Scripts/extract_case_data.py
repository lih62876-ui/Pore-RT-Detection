"""Optional rebuild of the selected case archive from the project's read-only source tree.
Usage: python extract_case_data.py [path/to/实验过程数据]. No model imports or inference.
The resulting compact subset is already bundled so this step is not needed to render."""
from pathlib import Path
import os,sys,json,csv,hashlib,tarfile,zipfile,re,collections,io
root=Path(__file__).resolve().parents[1]
base=Path(sys.argv[1]) if len(sys.argv)>1 else root.parents[1]/'实验过程数据';up=base/'上传服务器数据'
h=base/'H0_H_I384_实验结果复核/原始回传'
sim=base/'MLCE本机预检/local_replay_sources'
s3=sim/'Pore_RT_Checkpoint_S3';pilot=s3/'03_Current/Pore_RT_S1/work/e2_pilot'
dev=pilot/'inputs/N15/original'
panel=up/'Pore_RT_NearPair_Spacing_Blur/panel'
data=root/'Plotting_Scripts/case_data'
data.mkdir(exist_ok=True,parents=True)
def text(p):return p.read_text(encoding='utf-8-sig')
def js(p):return json.loads(text(p))
def rows(p):return list(csv.DictReader(io.StringIO(text(p))))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
aug=pilot/'inputs/N15/augmented'
f=base/'N15_F384_双因素实验/服务器结果'
v=f/'F/S142/Visual'
def ev(a='B',s=42):return h/a/f'S{s}/Evaluation'
def cal(a='B',s=42):return js(ev(a,s)/'calibration.json')['models'][a]
import numpy as np
from PIL import Image
import functools
bg=base/'近邻双孔间距与模糊'
A=['B','C','E1','F','N60B']
P=bg/'N15_BC跨种子复现/服务器完整结果/S142'
D={'B':P/'B/development_predictions.npz','C':P/'C/development_predictions.npz','E1':base/'N15_E1_G双方案实验/服务器结果/E1/S142/E1/validation_predictions.npz','F':f/'F/S142/F/validation_predictions.npz','N60B':up/'N60_B384_three_seeds_return.tar.gz'}
T={'B':P/'B/panel_predictions.npz','C':P/'C/panel_predictions.npz','E1':base/'N15_E1_G双方案实验/服务器结果/E1/S142/panel/E1/predictions.npz','F':f/'F/S142/panel/F/predictions.npz','N60B':bg/'历史预测/N60/S142/predictions.npz'}
@functools.lru_cache(None)
def archive(a,is_panel):
 p=(T if is_panel else D)[a]
 if is_panel or a!='N60B':
  raw=p.read_bytes()
 else:
  with tarfile.open(p) as tar:raw=tar.extractfile('S142/n60/validation_predictions.npz').read()
 v=hashlib.sha256(raw).hexdigest()
 chosen=cal(a,142)['panel_prediction_sha256' if is_panel else 'prediction_sha256']
 assert v==chosen,(a,is_panel,v,chosen)
 return np.load(io.BytesIO(raw),allow_pickle=False)
def pred(a,i):
 p=archive(a,i.startswith('N60CF'))
 s=p[i+'__scores'].ravel();b=p[i+'__boxes'].reshape(-1,4);t=cal(a,142)['threshold']
 return [(int(j+1),s[k],b[k]) for j,k in enumerate(np.argsort(-s,kind='stable')) if s[k]>=t]
allGT=collections.defaultdict(list)
for folder in (dev,panel,aug):
 for r in rows(folder/'instances.csv'):
  allGT[r['image_id']].append(list(map(float,[r['cx_px'],r['cy_px'],r['radius_px']])))
conditions={r['pair_id']:r for r in rows(panel/'conditions.csv')}
manifest={r['image_id']:r['sha256'] for r in rows(panel/'image_manifest.csv')}
s3hash=js(dev.parent/'e2_input_audit.json')['expected_sha256']
meta={x['image_id']:x for d in (dev,aug,panel) for x in rows(d/'records.csv')}

imgs,info={},{}
selected={}
def load_image(folder,i):
 fn=folder/meta[i]['image_path']
 digest=sha(fn)
 assert (manifest[i] if folder==panel else s3hash[fn.relative_to(dev.parent).as_posix()])==digest
 with Image.open(fn) as img:imgs[i]=np.asarray(img).copy()
 assert imgs[i].dtype==np.uint8 and imgs[i].ndim==2
 info[i]=dict(sha256=digest,polarity=int(meta[i]['polarity']),source=fn.relative_to(base).as_posix(),gt=allGT[i])
 return imgs[i]
def save_table(stem,rs):
 with (data/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as o:
  c=csv.DictWriter(o,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
  c.writeheader();c.writerows(rs)

# Same-background B and C signals. The insertions differ only by the registered variant here.
sels=['SIM_G097_A01','SIM_G097_A10','SIM_G055_A07']
for case in sels:
 for m in ['paste','physics']:
  for id_ in [case,case[:8]+'_A00']:load_image(aug,id_+'_'+m)
 assert np.array_equal(imgs[case[:8]+'_A00_paste'],imgs[case[:8]+'_A00_physics'])
 assert info[case+'_paste']['gt']==info[case+'_physics']['gt']
 assert meta[case+'_paste']['pair_id']==meta[case+'_physics']['pair_id']==case
selected['Fig2']=sels
assert sha(dev.parent/'donor_provenance.json')==s3hash['donor_provenance.json']
selected['donors']=[row for row in js(dev.parent/'donor_provenance.json') if row['pair_id'] in sels]
for row in selected['donors']:
 for suffix in ['paste','physics']:
  assert row[suffix+'_sha256']==info[row['pair_id']+'_'+suffix]['sha256']
panel_rows={a:rows(ev(a,142)/'per_scene.csv') for a in A[:-1]}
block=[r for r in panel_rows['B'] if r['block_id']=='N60CF_G023_pair110']
assert len(block)==9
selected['Fig4']=[]
for r in block:
 i,b=r['pair_id'],r['wide_id'];c=conditions[i]
 assert np.isclose(float(c['pre_psf_pair_mass_DN']), float(c['pre_psf_wide_mass_DN']), rtol=0, atol=1e-12)
 x,y=load_image(panel,i),load_image(panel,b)
 assert int(np.array_equal(x,y))==int(r['pair_wide_same_pixels'])
 selected['Fig4'].append({**c,**{z:r[z] for z in ('specific_clue','pair_wide_same_pixels','raw_dip_z')}})
load_image(panel,c['blank_id'])
isol='SIM_G099_single_ellipse';iso_blank='SIM_G099_blank'
load_image(dev,isol);load_image(dev,iso_blank)
audit=next(r for r in rows(v/'pair_audit.csv') if r['image_id']==isol)
assert audit['outside_changed']=='0' and audit['input_outside_changed']=='0'
selected['Fig9']=audit
paired='N60CF_G002_pair055_R110_B06_pair'
layout=[(paired,56,72,21),(paired[:-4]+'wide',56,72,21),('N60CF_G006_pair110_R085_B16_wide',55,58,24),
        ('SIM_G051_pair085',62,63,42),('SIM_G051_blank',62,63,42)]
assert conditions[paired]['wide_id']==layout[1][0]
selected['Fig10']=layout
for i,*_ in layout:load_image(panel if i.startswith('N60CF') else dev,i)
selected['info']=info
vis_sha=js(f/'SHA256.json')
for z in ['candidate_calls.csv','layer_responses.csv','pair_audit.csv']:
 assert sha(v/z)==vis_sha[(v/z).relative_to(f).as_posix()]
maps=[];predictions={};raw_scores=[];scene=[]
calls={r['arm']:r for r in rows(v/'candidate_calls.csv') if r['image_id']==isol}
response=rows(v/'layer_responses.csv')
for a in A[:-1]:
 path=v/'normalized_maps'/f'{a}_{isol}.npz';digest=sha(path)
 assert digest==vis_sha[path.relative_to(f).as_posix()]
 with np.load(path,allow_pickle=False) as mat:
  for stage in ('shallow','fusion_input','fusion_output'):
   row=next(r for r in response if r['image_id']==isol and r['arm']==a and r['stage']==stage)
   layer=mat[stage+'__change']
   key=a+'__'+stage;imgs[key]=layer
   assert np.isfinite(layer).all() and layer.min()>=0
   maps.append(dict(key=key,file=path.relative_to(f).as_posix(),source_sha256=digest,**row))
for ix,(i,cx,cy,n) in enumerate([(isol,65,71,32)]+layout):
 chosen=A[:-1] if ix<=3 else ['B','C','F','N60B']
 predictions[i]={}
 for a in chosen:
  meta_a=cal(a,142)
  t=float(meta_a['threshold']);is_panel=i.startswith('N60CF')
  sourceHash=meta_a['panel_prediction_sha256' if is_panel else 'prediction_sha256']
  coords=[]
  rawList=pred(a,i)
  for rank,score,box in rawList or [(None,None,None)]:
   if rank is not None:
    x0,y0,x1,y1=bb=box.astype(float)-.5
    x,y=(x0+x1)/2,(y0+y1)/2
    lx=cx-n//2-.5;ly=cy-n//2-.5
    shown=lx<=x<lx+n and ly<=y<ly+n
    if shown:
     assert lx<=x0<x1<=lx+n and ly<=y0<y1<=ly+n,(a,i,bb)
     coords.append(dict(score=float(score),bbox_edges=bb.tolist(),rank=rank))
   raw_scores.append(dict(image_id=i,seed=142,model=a,source_npz_sha256=sourceHash,score_threshold=t,
         gt_center_radius=json.dumps(allGT[i]),rank=rank,score=float(score) if rank else '',displayed=shown if rank else False,
         raw_xyxy=json.dumps(box.tolist()) if rank else '',display_xyxy=json.dumps(bb.tolist()) if rank and shown else ''))
  if i==isol:
   assert int(calls[a]['positive_localized'])==len(coords)
   assert int(calls[a]['positive_rank'])==1
   proposals=archive(a,False)
   top_idx=int(np.argmax(proposals[i+'__scores']))
   candidate_box=proposals[i+'__boxes'][top_idx].reshape(4)
   candidate_conf=float(proposals[i+'__scores'].reshape(-1)[top_idx])
   assert np.isclose(candidate_conf,float(calls[a]['positive_score']),atol=1e-6) 
   calls[a]['top1_xyxy']=candidate_box.astype(float).tolist()
   calls[a]['top1_edges']=(candidate_box.astype(float)-.5).tolist()
  if is_panel:
   label='pair_id' if i==paired else 'wide_id'
   r=next(z for z in panel_rows[a] if z[label]==i)
   if i==paired:assert r['specific_clue']=='1' and float(r['psf'])==.6 and float(r['ratio'])==1.10
   assert int(r[a+('_pair_hits' if i==paired else '_wide_near_count')])==len(coords)
   if i==paired:scene.append(dict(arm=a,pair_id=i,wide_id=r['wide_id'],**{k:r[a+'_'+k]for k in ('pair_hits','wide_near_count','wide_correct_single','pair_correct','exact_joint')}))
  predictions[i][a]=dict(display=coords,threshold=t)
selected['predictions']=predictions;selected['calls']=calls
save_table('feature_measurements',maps)
save_table('candidate_scores',raw_scores)
save_table('matched_outcomes',scene)
np.savez_compressed(data/'case_pixels.npz',**imgs)
selected['npz_sha256']=sha(data/'case_pixels.npz')
(data/'cases.json').write_text(json.dumps(selected,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print('Verified',len(imgs),'arrays and',len(raw_scores),'candidate rows incl. missing alarms.')
