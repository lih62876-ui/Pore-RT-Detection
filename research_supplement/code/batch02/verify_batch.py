"""Validate GitHub batch 2 from a raw extraction, without importing training code."""
import csv, hashlib, json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
def verify(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(path)
for line in (root/'SHA256SUMS_02').read_text().splitlines():
    h,n=line.split('  ',1)
    verify(root/n,h)
with (here/'sources.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
for row in rows:
    p=here/row['file']
    verify(p,row['release_sha256'])
    compile(p.read_bytes(),str(p),'exec')
configs=json.loads((root/'configs/batch02/frozen.json').read_text(encoding='utf-8'))
print('OK:',len(rows),'archived scripts,',len(configs),'configuration records')
