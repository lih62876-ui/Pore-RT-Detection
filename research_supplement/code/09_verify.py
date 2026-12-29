"""Validate batch 09 from research_supplement. Standard library only."""
from pathlib import Path
from collections import Counter, defaultdict
import csv,hashlib,zipfile
if not __debug__:raise RuntimeError("Run without -O")
def sha(data):return hashlib.sha256(data).hexdigest()
def read(p):
 with open(p,encoding="utf-8-sig") as f:yield from csv.DictReader(f)
def table(name):return read('evaluation/09_'+name+'.csv')
for line in Path('SHA256SUMS_09').read_text().splitlines():
 h,p=line.split('  ',1);assert sha(Path(p).read_bytes())==h,p
reg=list(table('manifest44'))
assert len(reg)==44
for r in reg:
 if r['repository_path']:assert sha(Path(r['repository_path']).read_bytes())==r['sha256']
assert sha(''.join(r['sha256']+'  '+r['historical_path']+'\n' for r in sorted(reg,key=lambda x:x['historical_path']) if r['historical_path']!='SHA256.json').encode())=='33beccfe47bb188077e322109ad5bc622cdf09ea357057571037d32eaba8c69e'
with zipfile.ZipFile('data/09_blank_images.zip') as z:
 assert len(z.namelist())==60
 for r in read('data/09_blank_index.csv'):assert sha(z.read(r['image_id']+'.png'))==r['supplied_png_sha256']
def key(r):return r['arm'],r['seed']
runs={key(r):float(r['score_threshold']) for r in table('thresholds')}
assert set(runs)=={(a,s) for a in 'B C D E E1 F G H0 H I N60-B'.split() for s in ('42','142','242')}
scores=defaultdict(list);count=Counter()
for r in table('calibration'):
 k=key(r);v=float(r['score']);scores[k].append(v)
 assert (v>=runs[k])==bool(int(r['retained']))
 count[k,r['blank_id']]+=int(r['retained'])
boxes=Counter();n=0
for k,t in runs.items():
 v=sorted(scores[k],reverse=True);assert v[19]==t>v[20]
 for r in read('predictions/09_boxes_%s_%s.csv'%k):
  assert float(r['score'])>=t
  boxes[k,r['image_id']]+=1;n+=1
  assert boxes[k,r['image_id']]==int(r['rank'])
assert n==123180
blanks=list(table('blanks'));assert len(blanks)==1980
for r in blanks:
 k=key(r),r['image_id'];assert boxes[k]==int(r['fp'])
 if r['cohort']=='dev':assert count[k]==int(r['fp'])
sc={(key(r),r['wide_id']):r for r in read('predictions/batch03/per_scene.csv') if key(r) in runs}
assert len(sc)==35640
for r in table('pairs'):
 old=sc.pop((key(r),r['wide_image']))
 for f in 'pair_two wide_local_split wide_two_sites wide_correct_single joint_success strict_joint pair_correct exact_joint'.split():assert old[f]==r[f]
assert not sc
print('OK | 44 entries | 33 runs | 35640 pairs | 123180 boxes | 1980 blank evaluations')
