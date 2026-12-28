"""Python 3.9+ 使用已归档的论文文件核对表格、导出排版图。"""
from pathlib import Path
import hashlib,csv,io,sys,statistics,shutil
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
T=R/'evaluation/02_master_tables'
def audit():
 a=read(T/'table1_per_seed_counts.csv')
 n=0
 for x in read(T/'table1_all_11_arms_frozen.csv'):
  for k in [i[:-5] for i in x if i.endswith('_mean')]:
   v=[float(y['numerator'])/float(y['denominator']) for y in a if y['arm']==x['arm'] and y['metric']==k]
   if len(v)!=3 or abs(statistics.mean(v)-float(x[k+'_mean']))>1e-8:raise ValueError((x['arm'],k,v))
   n+=1
 print('verified means',n)
if __name__=='__main__':
 k=sys.argv[1]
 if k=='check':
  for line in (R/'SHA256SUMS').read_text().splitlines():
   h,f=line.split('  ',1)
   if sha(R/f)!=h:raise ValueError(f)
  audit()
  print('OK')
 else:
  row=next(t for t in read(R/'figures/index.csv') if t['id']==k)
  p=R/row['asset']
  if sha(p)!=row['sha256']:raise ValueError(k)
  out=Path(sys.argv[2])/row['output']
  out.parent.mkdir(exist_ok=True,parents=True)
  with out.open('xb') as f:f.write(p.read_bytes())
  print(out,sha(out))
