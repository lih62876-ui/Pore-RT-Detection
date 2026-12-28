"""Validate the public source subset. Optional reconstruction into a NEW directory only."""
from pathlib import Path
from hashlib import sha256
import argparse,csv,zipfile,ast,json,sys,platform,importlib.metadata as md
from collections import Counter
B=Path(__file__).resolve().parents[1]
def read(name):
    with (B/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def safe(base,name):
    p=(base/name).resolve()
    if not p.is_relative_to(base.resolve()) or p==base.resolve():raise ValueError(name)
    return p
def check(b,h,p):
    if sha256(b).hexdigest()!=h:raise ValueError(p)
args=argparse.ArgumentParser()
args.add_argument('--assemble',type=Path)
args.add_argument('--environment',action='store_true')
a=args.parse_args()
rows=read('code/08_inventory.csv')
if len(rows)!=775:sys.exit('Incomplete inventory')
data={}
with zipfile.ZipFile(B/'code/08_sources.zip') as z:
    for r in rows:
        p=r['path'];k=r['status']
        if k in ('EXTERNAL','UPSTREAM'):continue
        b=safe(B,r['location']).read_bytes() if k=='REPO' else z.read(r['location'])
        check(b,r['published_sha256'],p)
        if k!='RELATIVE_TEMPLATE':check(b,r['source_sha256'],p)
        if p.endswith('.py'):ast.parse(b,filename=p)
        data[p]=b
for r in read('configs/08_locks.csv'):
    v=json.loads(data[r['path']])
    for key in r['field'].split('.'):v=v[key]
    check(data['Pore_RT_N15_SimBC384_S42/reference/engine/train_ablation.py'],v,r['path'])
print('Published paths:',len(data),'Locks checked: 6',Counter(x['status'] for x in rows))
if a.assemble:
    root=a.assemble.resolve()
    if root.is_relative_to(B):sys.exit('Choose a NEW directory outside research_supplement')
    root.mkdir(exist_ok=False)
    for p,b in data.items():
        target=safe(root,p)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(b)
    print('Partial reconstruction only. External inputs and original templates still required.')
if a.environment:
    gaps=[]
    for line in (B/'environment/08_versions.txt').read_text().splitlines():
        n,v=line.split('==')
        try:actual=md.version(n)
        except md.PackageNotFoundError:actual='not installed'
        if actual!=v:gaps.append((n,v,actual))
    print('Python',platform.python_version(),'expected 3.12.16. Version differences:',gaps)
    if gaps or platform.python_version()!='3.12.16':sys.exit(2)
