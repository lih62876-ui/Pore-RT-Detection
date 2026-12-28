"""Exploratory contrasts, calculated only on previously saved per-scene outcomes."""
from pathlib import Path
import csv,json
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parents[1]
tab=p/'Evidence_Index'/'paired_conditions.csv'
if not tab.exists():
 hh=p.parents[1]/'实验过程数据'/'H0_H_I384_实验结果复核'/'原始回传'
 src=[]
 for a in ['B','C','N60B','E1','F']:
  for s in [42,142,242]:
   df=pd.read_csv(hh/a/f'S{s}'/'Evaluation'/'per_scene.csv')
   df=df.rename(columns=lambda c:c.removeprefix(a+'_'))
   assert len(df)==1080 and len(df.group_id.unique())==40 and df.pair_id.is_unique
   df['arm']=a.replace('N60B','N60-B');df['seed']=s
   src.append(df[['group_id','block_id','pair_id','ratio','psf','arm','seed','pair_two','wide_local_split','pair_correct','wide_near_count','pair_local_count','specific_clue','pair_wide_same_pixels']])
 pd.concat(src).to_csv(tab,index=False,encoding='utf-8-sig')
df=pd.read_csv(tab)
names=['pair_two','wide_local_split','pair_correct']
groups=json.loads((p/'Evidence_Index/frozen/analysis_lock.json').read_text(encoding='utf8'))['panel']['backgrounds']
weights=np.random.default_rng(20261213).multinomial(40,np.full(40,1/40),size=20000)
out=[]
def estimate(arm,metric,compare,sub):
 arr=sub.groupby(['group_id','seed']).value.mean().unstack().loc[groups].to_numpy()*100
 assert arr.shape==(40,3) and np.isfinite(arr).all()
 seed=arr.mean(0);av=arr.mean(1);lo,hi=np.quantile((weights@av)/40,[.025,.975])
 out.append([arm,metric,compare,*seed,seed.mean(),seed.std(ddof=1),lo,hi,40,120,20000])
for (arm),df0 in df.groupby('arm'):
 for met in names:
  pv=df0.pivot(index=['group_id','block_id','seed'],columns=['ratio','psf'],values=met)
  v={}
  for blur in [.6,1.,1.6]:
   v[blur]=pv[1.1,blur]-pv[.55,blur]
   estimate(arm,met,'1.10D minus 0.55D at sigma '+str(blur),v[blur].rename('value').reset_index())
  estimate(arm,met,'spacing effect at sigma 1.6 minus 0.6',(v[1.6]-v[.6]).rename('value').reset_index())
pd.DataFrame(out,columns=['arm','metric','contrast','pp42','pp142','pp242','mean_pp','sd_pp','lo95','hi95','backgrounds','anchors','draws']).to_csv(p/'Supplementary'/'spacing_sensitivity.csv',index=False,encoding='utf-8-sig')
