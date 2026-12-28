"""Cross-check published counts against archived scene decisions. Python 3.8+."""
from pathlib import Path
import csv
from collections import defaultdict
root=Path(__file__).resolve().parents[2]
def rows(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def total(records,key):
    return sum(int(float(x[key])) for x in records)
def require(test,msg):
    if not test: raise ValueError(msg)
runs={x['run']:x for x in rows('configs/batch03/runs.csv')}
require(len(runs)==36,'runs')
by_run=defaultdict(list)
for x in rows('configs/batch03/training_views.csv'): by_run[x['run']].append(x)
require(set(by_run)==set(runs),'training run IDs')
out={}
for n,x in runs.items():
    require(len(by_run[n])==1440 and len({v['workpiece_id'] for v in by_run[n]})==int(x['backgrounds']),n)
    if x['log']: require([int(a['epoch']) for a in rows(x['log'])]==list(range(1,61)),n)
for file,idcol,size in [('dev_films','image_id',240),('weak104','instance_id',104),('blank_fp','blank_id',40),('per_scene','wide_id',1080)]:
    groups=defaultdict(list)
    for x in rows('predictions/batch03/'+file+'.csv'):
        groups[x['arm']+'_S'+x['seed']].append(x)
    require(set(groups)==set(runs),file)
    for n,g in groups.items():
        require(len(g)==len({(v.get('image_id'),v[idcol]) for v in g})==size,(file,n))
        d=out.setdefault(n,{})
        if file=='dev_films':
            tp,fp,fn,ae=[total(g,k) for k in ('tp','fp','fn','abs_error')]
            require(tp+fn==420,n)
            d.update(recall=(tp,420),precision=(tp,tp+fp),f1=(2*tp,tp+fp+420),dev_fp=(fp,240),count_mae=(ae,240))
        elif file=='weak104':
            for k,t in [('weak_recall',g),('isolated_recall',[v for v in g if v['isolated']=='1']),('multi_weak_recall',[v for v in g if v['isolated']=='0'])]:
                d[k]=(total(t,'hit'),len(t))
        elif file=='blank_fp': d['blank_fp']=(total(g,'fp'),40)
        else:
            for k in 'pair_two wide_local_split wide_two_sites wide_correct_single joint_success strict_joint pair_correct exact_joint'.split():
                d[k]=(total(g,k),1080)
seen=set()
for x in rows('evaluation/02_master_tables/table1_per_seed_counts.csv'):
    n=x['arm']+'_S'+x['seed'];k=x['metric']
    expected=(int(x['numerator']),int(x['denominator']))
    require(out[n][k]==expected,(n,k,expected,out[n][k]))
    seen.add((n,k))
require(len(seen)==561,'paper rows')
print('OK: 36 run manifests, 561 paper counts (33 x 17).')
follow=set()
for x in rows('evaluation/batch03/J_per_seed.csv'):
    if x['arm']!='J' or x['scope'] not in ('development','panel_blank','panel'): continue
    n='J_S'+x['seed']; k=x['metric']
    if k not in out[n]:continue
    expected=(int(float(x['numerator'])),int(float(x['denominator'])))
    require(out[n][k]==expected,(n,k,expected,out[n][k]))
    follow.add((n,k))
print('OK: J follow-up counts:',len(follow))
require(len(follow)==51,'J rows')
