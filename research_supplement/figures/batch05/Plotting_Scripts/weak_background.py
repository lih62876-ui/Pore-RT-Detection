"""Reproduce supplementary tables S1 and S3 with no model execution.
Optional argument is the local directory with extracted HHI records."""
import json,sys
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parents[1]
s=p/'Supplementary'
e=p/'Evidence_Index'
f=e/'frozen'
lock=json.loads((f/'analysis_lock.json').read_text(encoding='utf-8-sig'))
ids=lock['development']['backgrounds']
assert len(set(ids))==20
S=[42,142,242]
keys=['group_id','image_id','instance_id','isolated']
if len(sys.argv)>1:
    raw=Path(sys.argv[1])
    df=None
    for seed in S:
        for model in ['B','N60B']:
            row=pd.read_csv(raw/model/f'S{seed}/Evaluation/weak104.csv')
            assert len(row)==104 and not row.duplicated(keys).any()
            r=row[keys+[model+'_hit']].rename(columns={model+'_hit':model+'_'+str(seed)})
            df=r if df is None else df.merge(r,on=keys,validate='one_to_one')
    assert len(df)==104
    df.to_csv(e/'weak_matches.csv',index=False,encoding='utf-8-sig')
else:
    df=pd.read_csv(e/'weak_matches.csv')
assert not df.duplicated(keys).any() and len(df)==104 and df.isolated.sum()==21
assert set(df.group_id).issubset(ids)
def agg(d):
    return d.groupby(df.group_id).sum().reindex(ids,fill_value=0)
table=pd.DataFrame({'weak':df.groupby('group_id').size().reindex(ids,fill_value=0),'isolated':agg(df.isolated)})
delta=pd.DataFrame()
for seed in S:
    b,n=[df[m+'_'+str(seed)] for m in ('B','N60B')]
    assert b.isin([0,1]).all() and n.isin([0,1]).all()
    delta[seed]=n-b
    for key,x in [('B',b),('N60B',n),('new',n>b),('lost',n<b),('net',n-b)]:
        table[key+'_'+str(seed)]=agg(x)
    print(seed,b.sum(),n.sum(),(n>b).sum(),(n<b).sum())
table['net_mean']=agg(delta.mean(axis=1))
table['same_new_all_seeds']=agg((delta==1).all(axis=1))
table['same_loss_all_seeds']=agg((delta==-1).all(axis=1))
table['B_all_seeds']=agg(df[['B_'+str(k) for k in S]].all(axis=1))
table['N60B_all_seeds']=agg(df[['N60B_'+str(k) for k in S]].all(axis=1))
print(table.iloc[:,-5:].to_string())
print(table.iloc[:,-5:].sum())
x=table.net_mean
print('positive/equal/negative',(x>1e-8).sum(),(x.abs()<=1e-8).sum(),(x<-1e-8).sum())
table.to_csv(s/'Table_S3_weak_by_background.csv',encoding='utf-8-sig',float_format='%.8g')
d=pd.read_csv(f/'table2_paired_deltas_and_interactions.csv',dtype=str)
d=d[d.scope.isin(['development','panel','panel_blank'])].copy()
d['ties']=3-d.positive_seeds.astype(int)-d.negative_seeds.astype(int)
for seed in S:
    d['display_delta_s'+str(seed)]=d['delta_s'+str(seed)].astype(float)*d.unit.map(lambda x:100 if x=='fraction' else 1)
assert (d.ties>=0).all()
d.to_csv(s/'Table_S1_directions.csv',encoding='utf-8-sig',index=False)
print(len(d))
