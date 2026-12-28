from pathlib import Path
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
root=Path(__file__).resolve().parents[1]
t=dat=root/'Evidence_Index'/'frozen'
g=root/'Figures'
g.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
        'axes.linewidth':.65,'axes.labelsize':8.3,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlepad':8,
        'text.color':'#182A3B','axes.labelcolor':'#182A3B','axes.edgecolor':'#263C4A','xtick.color':'#263C4A','ytick.color':'#263C4A',
        'xtick.direction':'in','ytick.direction':'in','xtick.top':False,'ytick.right':False,
        'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.labelsize':7.3,'ytick.labelsize':7.3,'axes.axisbelow':True,'legend.frameon':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white',
        'lines.solid_capstyle':'round','lines.dash_capstyle':'butt','lines.linewidth':1.1})
arms=['B','C','D','E','E1','F','G','H0','H','N60-B','I']
palette=dict(zip(arms,['#3568A8','#D5752B','#928068','#888888','#198677','#A64467','#8166AB','#A8A44A','#704998','#007D91','#BE4141']))
dark='#19394B';teal='#007D84';amber='#BE5E1C';purple='#734B87';grey='#536575'
master=pd.read_csv(t/'table1_all_11_arms_frozen.csv').set_index('arm')
delta=pd.read_csv(t/'table2_paired_deltas_and_interactions.csv').set_index(['scope','contrast','metric'])
def export(fig,name,exclude=()):
 for fmt in ('pdf','png'):
  fig.savefig(g/(name+'.'+fmt),dpi=360,facecolor='white')
 plt.close(fig)
def heading(ax,letter,title):
 ax.set_title(letter+'   '+title,loc='left',color=dark)
def guide(ax):
 ax.grid(axis='y',color='#DFE6EB',lw=.43)
 ax.tick_params(pad=5.6)
def froc():
 # Do equal false-positive burdens retain the observed recall differences?
 df=pd.read_csv(t/'table3_curve_coordinates.csv')
 fig,axs=plt.subplots(1,2,figsize=(7.45,3.52))
 fig.subplots_adjust(left=.083,right=.974,bottom=.18,top=.78,wspace=.255)
 order=['B','C','E1','F','G','N60-B','H','I']
 dash={'B':'-','C':(0,(4,1.4)),'E1':(0,(1.2,1)),'F':(0,(6,1,1,1)),'G':(0,(2,1.5)),'N60-B':'-','H':(0,(3,1,1,1)),'I':(0,(6,1.5))}
 for i,(ax,col,cap,title) in enumerate(zip(axs,['recall','weak_recall'],[60,40],['All pores (n = 420)','Weak pores (n = 104)'])):
  heading(ax,'ab'[i],title);guide(ax)
  for x in [.5,1.]:ax.axvline(x,color='#9CABB3',lw=.62,ls=(0,(2.5,2.5)),zorder=0)
  for a in order:
   v=df[df.arm==a]
   assert len(v)==481
   strong=a in ('B','N60-B')
   ax.plot(v.actual_fp_per_image,v[col]*100,ls=dash[a],color=palette[a],label=a,lw=1.52 if strong else .97,zorder=4 if strong else 2,drawstyle='steps-post')
  ax.set(ylim=(0,cap),xlim=(0,2),xticks=[0,.5,1,1.5,2],yticks=np.arange(0,cap+1,10),xlabel='False positives per image',ylabel='Recall (%)')
  ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,.989),ncol=8,handlelength=2.45,columnspacing=1.56,handletextpad=.52,fontsize=7.8)
 export(fig,'Fig5')
def trade():
 # Direct pairing reveals whether double hits are specific to actual pairs.
 fig,(ax,bx)=plt.subplots(1,2,figsize=(7.6,4.08))
 fig.subplots_adjust(left=.08,right=.972,bottom=.259,top=.89,wspace=.40)
 heading(ax,'a','Paired scenes (n = 1,080)');heading(bx,'b','Wide single in newly localized pairs')
 ax.tick_params(pad=4);ax.set(xlabel='Wide-single splitting (%)',ylabel='Complete pair localization (%)',xlim=(16.8,31),ylim=(15.05,30.55),xticks=[18,20,22,24,26,28,30],yticks=[16,18,20,22,24,26,28,30])
 cmap=LinearSegmentedColormap.from_list('joint',['#E4CDAF','#66B0B5','#185377','#102B54'])
 norm=Normalize(5.5,9.5)
 off={'B':(-6,-6),'C':(6,6),'D':(7,-2),'E':(-5,6),'E1':(-6,-1),'F':(6,3),'G':(-3,-9),'H0':(5,-7),'H':(6,-4),'N60-B':(-6,4),'I':(7,0)}
 for a,r in master.iterrows():
  x,y,z=[100*r[u+'_mean'] for u in ('wide_local_split','pair_two','pair_correct')]
  ax.scatter(x,y,c=[cmap(norm(z))],s=(14 if a in ['G','H'] else 39),edgecolors='#173D50',linewidths=.55,zorder=5)
  dx,dy=off[a]
  ax.annotate(a,(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',va='center',fontsize=7.4,weight='bold',zorder=6)
 pos=ax.get_position();ca=fig.add_axes([pos.x0+.033,.086,pos.width-.066,.022])
 cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ca,orientation='horizontal',ticks=[5.5,6.5,7.5,8.5,9.5])
 ca.tick_params(length=0,labelsize=7,pad=2);ca.set_title('PairCorrect (%)',size=7.6,fontweight='normal',pad=3)
 comparisons=['C−B','E1−B','F−B','H−H0','N60-B−B','I−E1','I−N60-B']

 y=np.arange(len(comparisons))
 dec=pd.read_csv(dat/'false_splitting_decomposition.csv',dtype={'seed':str})
 dec=dec.loc[dec.seed=='mean'].set_index('contrast').loc[comparisons]
 left=np.zeros(len(y))
 for label,col,color in [('New split','fraction_new_split',amber),('Existing split','old','#E5BA84'),('Correct single','fraction_correct_single',teal),('Other','other','#D8E2EA')]:
  val=dec.fraction_split-dec.fraction_new_split if col=='old' else (1-dec.fraction_split-dec.fraction_correct_single if col=='other' else dec[col])
  bx.barh(y,100*val,height=.61,left=left,color=color,edgecolor='white',lw=.55,label=label)
  left+=100*val.to_numpy()
 bx.set_yticks(y,labels=comparisons)
 bx.set(xlim=(0,100),ylim=(6.6,-.6),xlabel='Share of newly localized pairs (%)')
 bx.tick_params(axis='y',length=0,pad=5)
 bx.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,fontsize=7.2,columnspacing=.8,handlelength=1.2)
 export(fig,'Fig7')
def forest():
 pairs=['C−B','D−C','E−B','E1−B','F−C','G−B','H−H0','N60-B−B','I−N60-B','I−E1']
 fig,axs=plt.subplots(1,5,figsize=(7.65,3.85))
 fig.subplots_adjust(left=.105,right=.98,top=.824,bottom=.19,wspace=.15)
 for i,(a,met,label,unit,col) in enumerate(zip(axs,
 ['recall','weak_recall','pair_two','wide_local_split','pair_correct'],['Recall','Weak recall','Both located','Wide split','PairCorrect'],['development']*2+['panel']*3,[dark,'#3568A8',teal,amber,purple])):
  a.set_title(label,fontsize=8.4)
  a.axvline(0,lw=.75,color='#54667A',ls='--')
  for j,pair in enumerate(pairs):
   r=delta.loc[unit,pair,met]
   if j%2==0:a.axhspan(j-.5,j+.5,color='#EFF4F6',zorder=-2,lw=0)
   a.errorbar(r.display_delta,j,xerr=[[r.display_delta-r.display_low],[r.display_high-r.display_delta]],fmt='o',ms=3.1,color=col,capsize=1.8,lw=1,markeredgewidth=.6)
  lim=[15,21,16,16,6][i];xx=[10,15,10,10,4][i]
  a.set(ylim=(len(pairs)-.5,-.5),xlim=(-lim,lim),xticks=[-xx,0,xx],yticks=range(len(pairs)),yticklabels=pairs if i==0 else [])
  assert max(abs(delta.loc[unit,p,met]['display_'+s])for p in pairs for s in ('low','high'))<lim
  a.tick_params(axis='y',length=0,pad=5)
 fig.text(.545,.043,'Paired difference (percentage points) with 95% background-bootstrap intervals',ha='center',fontsize=8.4)
 export(fig,'Fig6')
def interaction():
 # Four inferential endpoints, two exploratory factorial contrasts. Equal axes within each row.
 fig,axes=plt.subplots(4,2,figsize=(7.35,7.35))
 fig.subplots_adjust(left=.124,right=.96,bottom=.079,top=.865,hspace=.405,wspace=.24)
 for i,(m,label,ylim,ticks) in enumerate([('weak_recall','Weak recall (%)',(15,34),[16,20,24,28,32]),('pair_two','Pair localized (%)',(15,35),[16,20,24,28,32]),('wide_local_split','Wide split (%)',(15,35),[16,20,24,28,32]),('pair_correct','PairCorrect (%)',(4.8,11.6),[5,7,9,11])]):
  for j,(main,enh,contrast) in enumerate([(('B','C'),('E1','F'),'(F−E1)−(C−B)'),(('B','N60-B'),('E1','I'),'(I−N60-B)−(E1−B)')]):
   ax=axes[i,j];ax.tick_params(pad=4)
   if i==0:heading(ax,'ab'[j],['Augmentation × MLCE','Background count × MLCE'][j])
   ax.set(ylim=ylim,yticks=ticks,xlim=(-.27,1.27),xticks=[0,1],xticklabels=[['Transfer','Projection'],['15 backgrounds','60 backgrounds']][j])
   ax.tick_params(axis='x',length=0)
   if j==0:ax.set_ylabel(label)
   for lab,group,clr,mk,sty in [('Original detector',main,'#3568A8','o','-'),('MLCE (E1)',enh,'#B94F38','s','--')]:
    y=[100*master.loc[a,m+'_mean'] for a in group]
    ax.plot([0,1],y,marker=mk,ms=4.2,label=lab,color=clr,ls=sty,lw=1.35)
    for x,a in enumerate(group):
     ax.annotate(a,(x,y[x]),xytext=(-6 if x==0 else 6,(3.7 if a in ['F','N60-B'] else -3.7) if (i==1 and x==1) else ((1.8 if a=='I' else -1.8) if i==2 and j==1 and x==1 else 0)),textcoords='offset points',ha='right' if x==0 else 'left',va='center',fontsize=7.45,color=clr,weight='bold')
   r=delta.loc[('development' if i==0 else 'panel',contrast,m)]
   ax.text(.5,.922,f"ΔΔ  {r.display_delta:+.2f}  [{r.display_low:+.2f}, {r.display_high:+.2f}]",transform=ax.transAxes,ha='center',va='top',fontsize=7.6)
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.532,.989),ncol=2,columnspacing=3)
 fig.text(.53,.925,'Interaction in percentage points  ·  Mean [95% paired CI]',ha='center',fontsize=8,color=grey)
 export(fig,'Fig11')
def heat():
 # Cell-level denominators fixed at 120 across all metrics and arms.
 tb=pd.read_csv(t/'table4_nine_grid_and_subgroups.csv').set_index(['arm','metric','subset'])
 fig,axs=plt.subplots(3,4,figsize=(7.65,6.15))
 fig.subplots_adjust(left=.146,right=.977,bottom=.131,top=.922,wspace=.24,hspace=.25)
 cmap=LinearSegmentedColormap.from_list('seq',['#F5F9F9','#C6E4E1','#72BDB9','#26828C','#16546F','#142C50'])
 for i,(m,lab) in enumerate(zip(['pair_two','wide_local_split','pair_correct'],['Pair localized','Wide split','PairCorrect'])):
  for j,a in enumerate(['B','C','F','N60-B']):
   ax=axs[i,j]
   mat=np.array([[tb.loc[(a,m,f'{x:.2f}x{y:.1f}'),'mean']*100 for x in [.55,.85,1.10]] for y in [.6,1,1.6]])
   assert np.max(mat)<=40.0001
   ax.pcolormesh(np.arange(4),np.arange(4),mat,cmap=cmap,vmin=0,vmax=40,edgecolors='white',linewidth=.85,shading='flat')
   ax.set(xlim=(0,3),ylim=(3,0),xticks=[.5,1.5,2.5],yticks=[.5,1.5,2.5])
   ax.tick_params(length=0,pad=3)
   ax.set_xticklabels(['0.55','0.85','1.10'] if i==2 else [])
   ax.set_yticklabels(['0.6','1.0','1.6'] if j==0 else [])
   for sp in ax.spines.values():sp.set_linewidth(.48);sp.set_color('#8497A2')
   for (r,c),val in np.ndenumerate(mat):
    ax.text(c+.5,r+.5,f'{val:.1f}',color='white' if val>22.5 else '#0B2234',ha='center',va='center',fontsize=8.2)
   if i==0:ax.set_title(a,fontsize=10)
   if j==0:ax.set_ylabel('abc'[i]+'   '+lab,weight='bold',fontsize=8.5,labelpad=7)
 fig.text(.027,.53,'Blur σ (native pixels)',rotation=90,rotation_mode='anchor',ha='center',va='center',fontsize=8,color=grey)
 fig.text(.325,.048,'Spacing / diameter',ha='center',fontsize=8.4)
 ca=fig.add_axes([.56,.052,.36,.018])
 cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,40),cmap=cmap),cax=ca,orientation='horizontal',ticks=[0,10,20,30,40])
 ca.tick_params(length=0,pad=2,labelsize=7);ca.set_title('Rate (%)',fontsize=7.6,pad=3,weight='normal')
 export(fig,'Fig8',[ca])
for fun in (froc,trade,forest,interaction,heat):
 print(fun.__name__,flush=True)
 fun()
