import numpy as np
from PIL import Image
ddr=old/'method/train_assets/D_design'
n15dir=pilot/'inputs/N15'
img={};ann=collections.Counter();du=collections.defaultdict(list)
def record(row,path):
 with Image.open(path) as im:
  a=np.asarray(im)
  assert a.dtype==np.uint8
  assert a.shape in ((96,96),(128,128))
 x=a if int(row['polarity'])==1 else 255-a
 gray=np.asarray(Image.fromarray(x).resize((3*a.shape[1],3*a.shape[0]),Image.Resampling.BILINEAR),np.float32)/255
 gray=np.clip(gray-np.median(gray)+0.5,0,1)
 pad=(384-gray.shape[0])//2
 c=np.full((384,384),0.5,np.float32)
 c[pad:pad+gray.shape[0],pad:pad+gray.shape[1]]=gray
 iid=row['image_id']
 img[iid]=(hashlib.sha256(a.tobytes()).hexdigest(),hashlib.sha256(c.tobytes()).hexdigest())
for folder in [n15dir/'original',n15dir/'augmented',ddr]:
 for r in rows(folder/'records.csv'):
  if r['split']!='train':continue
  record(r,folder/r['image_path'])
 ann.update(r['image_id'] for r in rows(folder/'instances.csv'))
with zipfile.ZipFile(n/'data_registration/new_images.zip') as src:
 for r in rows(n/'data_registration/scenes.csv'):
  if r['image_id'] not in img:
   record(r,io.BytesIO(src.read(r['image_id']+'.png')))
   ann[r['image_id']]=int(r['instance_count'])
  assert img[r['image_id']][0]==r['pixel_sha256']
reg=js(old/'train_registry/summary.json')
assert len(reg['donors'])==15 and not reg['training_and_evaluation_overlap']
assert set(reg['N15_groups']) < set(reg['N60_groups'])
assert not set(reg["N60_groups"]) & (set(reg["confirmation_ids"])|set(js(old/'Comparison/analysis.json')['dev_backgrounds']))
counts={}
for a,sf in [('B','E'),('C','F'),('D','H0'),('N60-B','I')]:
 for s in [42,142,242]:
  path=(old/sf/f'S{s}'/sf if sf in ('H0','I') else ee/f'S{s}/E' if sf=='E' else ff/'F'/f'S{s}/F')/'training_view_manifest.csv'
  m=rows(path);ids=[r['image_id'] for r in m]
  groups=collections.Counter(r['workpiece_id'] for r in m)
  out=[len(groups),set(groups.values()).pop(),len(set(ids)),len({img[x][0] for x in ids}),len({img[x][1] for x in ids}),sum(ann[x] for x in set(ids)),sum(ann[x] for x in ids),sum(ann[x]==0 for x in ids),sum(ann[x]==2 for x in ids)]
  assert len(set(groups.values()))==1
  assert not any(r['augmentation_seed'] for r in m)
  assert len(ids)==1440
  if s==42:counts[a]=out
  else:assert counts[a]==out
print(counts)
(W/'unique.json').write_text(json.dumps(counts))