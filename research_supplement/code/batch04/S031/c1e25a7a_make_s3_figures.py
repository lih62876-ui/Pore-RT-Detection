"""Deterministic validation examples and descriptive operating-point plots."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'e2_pilot';sys.path.insert(0,str(ROOT))
import benchmark as b
import round2_runtime as r
from pixel_model import PixelNet,normalize,dense,proposals
OUT=HERE/'results_v2';torch.set_num_threads(1)
def main():
 assert json.loads((OUT/'completion.json').read_text())['status']=='S3_DEVELOPMENT_COMPLETE'
 rec,truth,_,_=r.prepared_inputs(ROOT/'inputs/N15');val=rec[rec.split.eq('val')].sort_values('image_id')
 weak=[row for row in val.itertuples() if truth[row.image_id].weak.fillna(False).any()]
 pair=[row for row in val.itertuples() if len(truth[row.image_id])==2 and truth[row.image_id].cluster_id.ne('').all()]
 blank=[row for row in val.itertuples() if truth[row.image_id].empty]
 rows=[weak[0],pair[0],blank[0]];models={};thresholds={}
 for arm in 'ABC':
  model=PixelNet();model.load_state_dict(torch.load(OUT/f'CNN_{arm}_S42/model.pt',weights_only=True));model.eval();models[arm]=model
  thresholds[arm]=next(x['threshold'] for x in json.loads((OUT/f'CNN_{arm}_S42/thresholds.json').read_text()) if x['budget']==1)
 fig,axes=plt.subplots(3,4,figsize=(13,9),constrained_layout=True);identities=[]
 for i,row in enumerate(rows):
  image,roi,sign,white=b.pixels(row);gt=truth[row.image_id];plane=normalize(image,roi,sign,white);identities.append(row.image_id)
  for j in range(4):
   ax=axes[i,j];ax.imshow(image,cmap='gray',vmin=float(image.min()),vmax=float(image.max()));ax.set_xticks([]);ax.set_yticks([])
   for q in gt.itertuples():ax.add_patch(Rectangle((q.x_min,q.y_min),q.x_max-q.x_min,q.y_max-q.y_min,edgecolor='red',facecolor='none',lw=1))
   if j==0:ax.set_title(row.image_id+'\nGround truth (red)',fontsize=9)
   else:
    arm='ABC'[j-1];box,score=proposals(dense(models[arm],plane),roi);cut=thresholds[arm]
    box=box[score>=(np.inf if cut is None else cut)];c=b.count_image(box,gt,.15)
    for x0,y0,x1,y1 in box:ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,edgecolor='cyan',facecolor='none',lw=.8))
    ax.set_title(f'CNN {arm}, seed42: TP={c["tp"]}, FP={c["fp"]}',fontsize=9)
 fig.suptitle('Fixed first eligible validation examples; budget=1, IoU>=0.15\nIndependent panel contrast windows; predictions use the unchanged images',fontsize=11)
 fig.savefig(OUT/'fixed_examples_seed42.png',dpi=150);plt.close(fig)
 (OUT/'figure_selection.json').write_text(json.dumps(dict(rule='first image_id with measurable weak; first two-member cluster; first blank, selected before inspecting predictions',image_ids=identities,seed=42,budget=1.,iou=.15),indent=2))
 current=pd.read_csv(OUT/'all_metrics_81.csv');lr=pd.read_csv(HERE.parent/'scorer_audit_20261127/results_v2/all_metrics_162.csv');lr=lr[lr.scorer.eq('LR')]
 fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
 for frame,style,name in [(lr,'--','LR'),(current,'-','CNN')]:
  selected=frame[frame.iou.eq(.15)]
  for arm,color in zip('ABC',['#3759a6','#da7c30','#2b8c65']):
   values=selected[selected.arm.eq(arm)].groupby('budget')[['fp_per_film','weak_recall','double_hit_rate']].mean().sort_values('fp_per_film')
   for ax,key in zip(axes,['weak_recall','double_hit_rate']):ax.plot(values.fp_per_film,values[key]*100,style,marker='o',color=color,label=f'{name}-{arm}')
 for ax,title in zip(axes,['Weak-pore recall (%)','Both-pore detection (%)']):
  ax.set_xlabel('Actual false positives per image');ax.set_ylabel(title);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
 fig.suptitle('Development validation; three prespecified budgets, fixed-seed means\nConnected points are guides, not a fully sampled FROC')
 fig.savefig(OUT/'operating_points.png',dpi=150);plt.close(fig)
 print('Saved fixed examples and operating-point plot')
if __name__=='__main__':main()
