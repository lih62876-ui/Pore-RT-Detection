"""Read only the public numerical tables. Write a new, separate review directory."""
import sys,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[2]
t=root/'evaluation/02_master_tables'
fig=root/'figures/04_figures'
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=False)
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name):
    plt.tight_layout()
    plt.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight')
    plt.close()
x=read(fig/'Fig1_profiles.csv')
f,axes=plt.subplots(1,3,figsize=(11,3.5))
for ax,role in zip(axes,['physics','pair','wide']):
    for ident in sorted({v['image_id'] for v in x if v['role']==role}):
        a=[v for v in x if v['image_id']==ident and v['role']==role]
        ax.plot([float(v['offset_px']) for v in a],[float(v['delta_dn'] or v['gray_dn']) for v in a],alpha=.65)
    ax.set(title=role,xlabel='Offset (px)',ylabel='Delta DN' if role=='physics' else 'Gray (DN)')
save('F1_profiles')
x=read(t/'table3_curve_coordinates.csv')
f,axes=plt.subplots(1,2,figsize=(11,4))
for ax,k in zip(axes,['recall','weak_recall']):
    for arm in dict.fromkeys(v['arm'] for v in x):
        a=[v for v in x if v['arm']==arm]
        ax.step([float(v['actual_fp_per_image']) for v in a],[100*float(v[k]) for v in a],where='post',label=arm)
    ax.set(xlabel='False positives / image',ylabel=k.replace('_',' ')+' (%)',xlim=(0,2))
axes[1].legend(bbox_to_anchor=(1,1))
save('F2_FROC')
x=read(t/'table1_all_11_arms_frozen.csv')
plt.figure(figsize=(8,5))
def pct(k):return [100*float(v[k+'_mean']) for v in x]
a,b=pct('wide_local_split'),pct('pair_two')
plt.scatter(a,b,c=pct('pair_correct'),s=75)
plt.colorbar(label='PairCorrect (%)')
for i,v in enumerate(x):plt.annotate(v['arm'],(a[i],b[i]),xytext=(4,4),textcoords='offset points')
plt.xlabel('Wide single split (%)')
plt.ylabel('Double localized (%)')
save('F3_tradeoff')
x=[v for v in read(t/'table2_paired_deltas_and_interactions.csv') if v['kind']=='interaction' and v['scope']=='panel' and v['metric'] in ('pair_two','wide_local_split','pair_correct')]
plt.figure(figsize=(9,4))
for i,v in enumerate(x):
    plt.plot([float(v['display_low']),float(v['display_high'])],[i,i],color='steelblue')
    plt.scatter(float(v['display_delta']),i,color='navy')
plt.yticks(range(len(x)),[v['metric']+'   '+v['contrast'] for v in x])
plt.axvline(0,color='gray',ls='--')
plt.xlabel('Interaction, percentage points (95% CI)')
save('F4_interactions')
x=read(t/'table4_nine_grid_and_subgroups.csv')
f,axes=plt.subplots(3,4,figsize=(12,8))
for i,k in enumerate(['pair_two','wide_local_split','pair_correct']):
    d={(v['arm'],v['subset']):float(v['mean'])*100 for v in x if v['metric']==k}
    for j,arm in enumerate(['B','C','E1','F']):
        ax=axes[i,j]
        m=np.array([[d[arm,a+'x'+b] for b in ['0.6','1.0','1.6']] for a in ['0.55','0.85','1.10']])
        ax.imshow(m,vmin=0,vmax=100,cmap='Blues')
        for (y,z),val in np.ndenumerate(m):ax.text(z,y,f'{val:.1f}',ha='center',va='center',color='white' if val>55 else 'black')
        ax.set_xticks(range(3),['0.6','1.0','1.6'])
        ax.set_yticks(range(3),['0.55','0.85','1.10'])
        ax.set_title(arm+' '+k+' (%)',fontsize=10)
        if not j:ax.set_ylabel('Spacing / D')
        if i==2:ax.set_xlabel('Blur sigma (px)')
save('F5_grid')
x=read(fig/'Fig6_shallow_response.csv')
plt.figure(figsize=(6,4))
plt.bar([v['model'] for v in x],[float(v['registered_change']) for v in x])
plt.ylabel('Registered shallow response')
plt.title(x[0]['image_id']+'  seed '+x[0]['seed'])
save('F6_response')
sys.path.insert(0,str(Path(__file__).parent/'S081/Pore_RT_Main_Simulation'))
from prepare_main_simulation import background
from projection import layout_pores,render
bg,sig=background(12345)
p=layout_pores('pair',64,64,radius_px=4,spacing_ratio=.85)
y=render(bg,p,sigma_px=1.,target_cnr=2.,bg_sigma=sig)
assert np.isfinite(y['image']).all() and y['image'].shape==(128,128)
f,axes=plt.subplots(1,3,figsize=(10,3.5))
for ax,z,k in zip(axes,[bg,y['thickness_px'],y['image']],['Simulated background','Projected thickness','Synthetic pair']):
    ax.imshow(z,cmap='gray',**({} if k=='Projected thickness' else dict(vmin=.38,vmax=.62)))
    ax.set_title(k)
    ax.axis('off')
save('DEMO_only')
print('6 review figures + 1 synthetic demo')
