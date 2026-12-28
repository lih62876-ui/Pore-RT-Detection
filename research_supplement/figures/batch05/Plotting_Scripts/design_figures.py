"""Schematics for the frozen N15/N60 experiment. No sampled or invented imagery.
All dimensions and operations correspond to AGGREGATE metadata, the protocol and training code.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import csv,json
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#142B40'})
v=Path(__file__).resolve().parents[1]; g=v/'Figures'
data=v/'Evidence_Index'/'frozen'
lock=json.loads((data/'analysis_lock.json').read_text(encoding='utf-8-sig'))
assert lock['development']['pores']==420 and lock['panel']['pairs_total']==1080
assert len(list(csv.DictReader((data/'table1_operating_points.csv').open(encoding='utf-8-sig'))))==33
ink='#163044'; blue='#3568A8';teal='#007D84';amber='#B45119';purp='#754A83'
def new(y):
 global ax,fig
 fig=plt.figure(figsize=(7.45,y*7.45/180));ax=fig.add_axes([0,0,1,1],xlim=(0,180),ylim=(y,0));ax.axis('off')
def label(x,y,text,sz=8.5,align='left',bold=False,c=ink):
 ax.text(x,y,text,color=c,fontsize=sz,ha=align,va='center',weight='bold' if bold else 'normal',linespacing=1.3)
def box(x,y,w,h,cap,sub,c=teal):
 ax.add_patch(Rectangle((x,y),w,h,ec=c,fc=c+'0B',lw=.7))
 label(x+w/2,y+4,cap,8.7,'center',True,c)
 label(x+w/2,y+(h+6)/2,sub,8.05,'center')
def arr(x,y,X,Y,c=ink,ls='-'):
 ax.add_patch(FancyArrowPatch((x,y),(X,Y),mutation_scale=8,arrowstyle='-|>',lw=.95,color=c,linestyle=ls,shrinkA=.7,shrinkB=.7))
def save(fn):
 for suffix in ['pdf','png','svg']:fig.savefig(g/(fn+'.'+suffix),dpi=360)
 plt.close(fig)
def rule(x,y,X,Y,col=ink):
 ax.plot([x,X],[y,Y],lw=.85,color=col)
new(114)
label(3,5,'a    Matched training budget',10,bold=True)
label(177,5,'Simulated weld radiographs',8.5,'right',c=teal)
box(3,11,52,20,'Training backgrounds','15 or 60 backgrounds\n96 or 24 views per background',blue)
box(64,11,52,20,'Augmentation','Template transfer or projection\nWide-single intervention',blue)
box(125,11,52,20,'Detector','D-FINE-N   ·   384 × 384\n11 arms   ×   3 seeds',blue)
arr(55,21,64,21);arr(116,21,125,21)
label(90,36,'1,200 positive + 240 blank views per epoch     /     60 epochs     /     10,800 updates per model',8.6,'center')
rule(3,41,177,41,'#C4D1D8')
label(3,47,'b    Calibration and evaluation',10,bold=True)
box(3,53,52,21,'Development','20 backgrounds   ·   240 images\n420 pores   ·   104 weak',teal)
box(64,53,52,21,'Threshold per model','20 false alarms across\n20 development blanks',teal)
box(125,53,52,21,'Paired panel','1,080 pairs   ·   40 blanks\nLocalization and false splits',amber)
arr(55,63,64,63);arr(116,63,125,63)
box(3,84,52,20,'Full-image FROC','240 images   ·   0–2 FP/image\nRe-select at each budget',purp)
box(64,84,52,20,'Frozen operating point','Development recall, precision\nand actual false positives',teal)
box(125,84,52,20,'Retrospective check','480 images   ·   840 pores\nSame 40 panel backgrounds',amber)
arr(29,74,29,84,purp);arr(90,74,90,84,teal);rule(116,68,120.5,68);rule(120.5,68,120.5,94);arr(120.5,94,125,94)
label(90,110,'All statistical comparisons preserve pairing by background and random seed.',8.6,'center',c=ink)
save('Fig1')
new(119)
label(3,5,'a    Inference path',10,bold=True)
label(177,5,'One input image per prediction',8.5,'right',c=blue)
box(3,11,32,19,'Gray input','3 × 384 × 384\nReplicated',blue)
box(42,11,39,19,'HGNetv2-B0','Stage 0   ·   stride 4\n64 × 96 × 96',blue)
box(88,11,40,19,'MLCE (optional)','Residual contrast\nSame dimensions',teal)
box(135,11,42,19,'Backbone stages','Stride 16   ·   512 ch\nStride 32   ·   1,024 ch',blue)
for x0 in [35,81,128]:arr(x0,20,x0+7,20)
box(135,39,42,19,'Hybrid encoder','Two output scales\n128 channels each',blue)
box(88,39,40,19,'Query selection','300 candidates\nTwo feature levels',blue)
box(42,39,39,19,'Decoder','3 layers\nBox refinement',blue)
box(3,39,32,19,'Output','Pore scores\nand boxes',blue)
arr(156,30,156,39)
for x0 in [135,88,42]:arr(x0,48,x0-7,48)
label(3,65,'b    Local contrast and supervision branches',10,bold=True)
box(3,71,54,34,'PCAS   ·   G only','Pre-MLCE feature (stride 4)\nGaussian center targets\nFocal loss × 0.1\nTraining only',purp)
box(63,71,54,34,'MLCE   ·   E / E1 / F / H0 / H / I','Local normalization: 3, 5, 7\n1 × 1 fusion: 192 → 16 → 64\nSpatial gate × residual scale\nActive during inference',teal)
box(123,71,54,34,'PPDS   ·   H only','Post-MLCE feature (stride 4)\nPaired 7 × 7 RoI features\nBinary and ranking losses\nTraining only',purp)
label(90,113,'H0 uses the same paired batches as H. The G detector has no MLCE block.',8.7,'center')
save('Fig3')
