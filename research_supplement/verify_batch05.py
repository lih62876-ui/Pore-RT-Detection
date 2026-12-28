"""Offline audit of registered batch05 files only. No training, network, or model loading."""
from pathlib import Path
import csv,hashlib
from collections import Counter
root=Path(__file__).resolve().parent
def check(value,msg):
    if not value: raise ValueError(msg)
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(name):return hashlib.sha256((root/name).read_bytes()).hexdigest()
refs={}
for line in (root/'SHA256SUMS_05').read_text(encoding='utf-8').splitlines():
    sha,name=line.split('  ',1)
    check(name not in refs and root in (root/name).resolve().parents and digest(name)==sha,name)
    refs[name]=sha
check(len(refs)==98,'expected 98 manifest entries')
items=read('figures/batch05/index.csv')
check(len({v['id'] for v in items})==23,'figure/table IDs')
for v in items:
    check(refs[v['output']]==v['sha256'],v['id'])
    for p in [v['script']]+v['data'].split(','):check(p.strip() in refs,p)
for v in read('figures/batch05/archive_hashes.csv'):check(refs['figures/batch05/'+v['path']]==v['sha256'],v['path'])
for v in read('code/batch05/sources.csv'):check(refs[v['file']]==v['sha256'],v['file'])
models=read('checkpoints/batch05/models.csv')
key=lambda r:(r['scope'],r['arm'],r['seed'])
M={key(x):x['sha256'] for x in models}
check(len(M)==len(models)==45,'model IDs')
pred=read('predictions/batch05/index.csv')
check(len(pred)==111,'prediction records')
for x in pred:check(M[key(x)]==x['weights_sha256'],key(x))
counts=Counter((x['run_scope'],x['run_arm'],x['run_seed']) for x in read('logs/batch05/epochs.csv'))
expect={key(x):int(x['epochs']) for x in read('logs/batch05/index.csv') if x['source_log']}
check(counts==expect and len(expect)==53 and sum(counts.values())==3180,'log counts')
print('OK: 98 hashes, 23 assets, 45 model records, 111 prediction records, 53 logs / 3180 rows')
