"""Draw Figs 2, 4, 9, 10 from project images, calibrated boxes and frozen feature maps.

Run: python plot_cases.py. Requires Python 3.10+, numpy, scipy, matplotlib.
No model execution. The archive and compact records in case_data are read-only.
To audit with nature-figure, add its scripts directory to PYTHONPATH.
"""
import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches,patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
try:
 from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
 require_matplotlib_panel_alignment=None

src=Path(__file__).resolve().parent
data=src/'case_data'; output=src.parent/'Figures'
qa=src.parent/'Evidence_Index'/'case_geometry'
for directory in [output,qa]:directory.mkdir(exist_ok=True,parents=True)
r=json.loads((data/'cases.json').read_text(encoding='utf8'))
assert hashlib.sha256((data/'case_pixels.npz').read_bytes()).hexdigest()==r['npz_sha256']
images=np.load(data/'case_pixels.npz',allow_pickle=False)
with (data/'feature_measurements.csv').open(encoding='utf-8-sig')as f:
 feat={z['key']:float(z['change_region_excess_norm']) for z in csv.DictReader(f)}
info=r['info'];models=['B','C','E1','F']
ink='#182A3B';blue='#3568A8';orange='#C16720';teal='#007D91';dim='#465E72'
boxcolors=['#FFD344','#38EDFA','#FA9BE6'];scorecolors=['#91520B','#006581','#962775']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.linewidth':.65,'axes.labelsize':8.1,'axes.titlesize':8.5,'axes.titleweight':'bold','axes.titlepad':4,
 'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#263C4A','xtick.color':'#263C4A','ytick.color':'#263C4A',
 'xtick.direction':'in','ytick.direction':'in','xtick.top':False,'ytick.right':False,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.labelsize':7.2,'ytick.labelsize':7.2,'axes.axisbelow':True,'legend.frameon':False,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white',
 'lines.solid_capstyle':'round','lines.dash_capstyle':'butt','lines.linewidth':1.1})
def save(fig,key):
 fig.canvas.draw()
 if require_matplotlib_panel_alignment:
  require_matplotlib_panel_alignment(fig,json_out=qa/(key+'.alignment.json'),strict=True)
 else:
  # Portable minimum check for grids when the separate layout-audit package is absent.
  groups={}
  for ax in fig.axes:
   spec=ax.get_subplotspec()
   if spec is None:continue
   groups.setdefault((spec.get_gridspec(),spec.rowspan.start),[]).append(ax.get_position())
  for boxes in groups.values():
   assert np.ptp([b.width for b in boxes])*fig.get_figwidth()*72<1.5
   assert np.ptp([b.height for b in boxes])*fig.get_figheight()*72<1.5
 fig.savefig(output/(key+'.png'),dpi=400,facecolor='white')
 fig.savefig(output/(key+'.pdf'),dpi=400,facecolor='white')
 fig.savefig(qa/(key+'.svg'),dpi=400,facecolor='white')
 plt.close(fig)
def plain(ax):
 ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set_linewidth(.45)
def title(fig,x,y,letter,s,detail=''):
 fig.text(x,y,letter,fontsize=10.4,weight='bold',va='baseline')
 fig.text(x+.03,y,s,fontsize=8.65,weight='bold',va='baseline')
 if detail:fig.text(.974,y,detail,fontsize=7.35,ha='right',color=dim,va='baseline')
def label(ax,s,col=ink,yy=-.138,sz=7.4):
 ax.text(.5,yy,s,transform=ax.transAxes,ha='center',fontsize=sz,color=col)
def gray(i):
 a=images[i].astype(float)
 return 255-a if info[i]['polarity']==-1 else a
def center(i):
 return np.rint(np.mean(np.array(info[i]['gt'])[:,:2],axis=0)).astype(int)
def crop(ax,cx,cy,n):
 x,y=cx-n//2-.5,cy-n//2-.5
 ax.set_xlim(x,x+n);ax.set_ylim(y+n,y)
stroke=[pe.Stroke(linewidth=2.1,foreground='#15283B'),pe.Normal()]
def crosses(ax,i):
 for x,y,_ in info[i]['gt']:
  ax.plot(x,y,'+',markersize=5,markeredgewidth=1,color='white',path_effects=stroke,zorder=7)
def scale_bar(ax,n):
 ax.plot([.065,.065+5/n],[.087,.087],transform=ax.transAxes,lw=1.35,color='white',solid_capstyle='butt',path_effects=stroke)
def rectangle(ax,bb,k=0,dashed=False):
 x,y,x2,y2=bb
 ax.add_patch(patches.Rectangle((x,y),x2-x,y2-y,lw=1,ls=(0,(2,2)) if dashed else '-',fill=False,
  edgecolor=boxcolors[k],path_effects=[pe.Stroke(linewidth=1.95,foreground='#0D1D2C'),pe.Normal()]))
def profile_table(name,items):
 with (data/name).open('w',encoding='utf-8-sig',newline='') as o:
  w=csv.DictWriter(o,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def fig2():
 # Question: how do the two simulated insertions differ if source layout and peak are matched?
 # Background-containing image and actual integer difference are paired at every site.
 W,H=6.5,4.90
 fig=plt.figure(figsize=(W,H))
 L,R,ws=.093,.975,.135
 image_w=(R-L)/(3+2*ws)
 image_h=image_w*W/H/2
 profiles=[];imdata={}
 for row,(arm,var,method,col,steps) in enumerate([
  ('B','paste','Ordinary transfer',blue,'Simulated donor  →  warp to target ellipse  →  match peak'),
  ('C','physics','Physical projection',orange,'Ellipsoid chord  →  subpixel integration  →  Gaussian blur')]):
  top=.895-row*.290
  title(fig,.025,top+(.070 if row==0 else .035),'ab'[row],arm+'   /   '+method,steps)
  grid=fig.add_gridspec(1,3,left=L,right=R,top=top,bottom=top-image_h,wspace=ws)
  for j,key in enumerate(r['Fig2']):
   i=key+'_'+var;b=key[:8]+'_A00_'+var
   a=fig.add_subplot(grid[0,j]);plain(a)
   if row==0:a.set_title(['Single pore','Two pores','Five-pore cluster'][j])
   cx,cy=center(i)
   n=39;area=np.s_[cy-19:cy+20,cx-19:cx+20]
   blank=gray(b);raw=gray(i);sig=raw-blank
   assert sig.min()>=-1 and raw[area].shape==(n,n)
   imdata[arm,j]=(sig,cx,cy,i,b)
   window=np.clip((raw[area]-np.median(blank)+23)/46,0,1)
   plate=np.hstack((window,(sig[area]+1)/16))
   a.imshow(plate,cmap='gray',interpolation='nearest',aspect='auto',vmin=0,vmax=1)
   a.axvline(38.5,color='white',lw=1.0)
   if j==1:a.axvline(58,color='#FFD779',ls=(0,(2,1.8)),lw=.85)
   else:a.plot([38.5,77.5],[19,19],color='#FFD779',ls=(0,(2,1.8)),lw=.85)
   scale_bar(a,78)
   if row==0:label(a,key,yy=-.175,sz=7.25)
 fig.text(.531,.380,'Left: augmented crop      |      Right: change from blank (−1 to 15 DN)',ha='center',fontsize=7.5,color=dim)
 title(fig,.025,.327,'c','Profiles along the dashed lines')
 grid=fig.add_gridspec(1,3,left=L,right=R,top=.285,bottom=.093,wspace=ws)
 for j in range(3):
  a=fig.add_subplot(grid[0,j])
  for k,arm in enumerate(['B','C']):
   sig,cx,cy,i,b=imdata[arm,j]
   x=np.arange(-19,20);xs=cx+(0 if j==1 else 1)*x;ys=cy+(1 if j==1 else 0)*x
   vals=sig[ys,xs]
   a.plot(x,vals,lw=1.25,color=[blue,orange][k],ls=['-',(0,(3,1.5))][k],label=arm)
   for v,xx,yy,o in zip(vals,xs,ys,x):
    profiles.append(dict(arm=arm,image_id=i,blank_id=b,offset_px=o,x=xx,y=yy,signal_dn=v,
                         peak_dn=sig.max(),full_image_signal_sum=sig.sum(),full_image_l1_dn=np.abs(sig).sum()))
  a.set(xlim=(-19.5,19.5),ylim=(-1.5,15.7),yticks=[0,5,10,15],xticks=[-16,-8,0,8,16])
  if j==0:a.set_ylabel('Signal (DN)')
 fig.legend(*a.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.985,.335),ncol=2,fontsize=8,
            handlelength=2.1,handletextpad=.5,columnspacing=1.3)
 fig.text(.535,.016,'Offset (pixels)',ha='center')
 profile_table('Fig2_profiles.csv',profiles)
 save(fig,'Fig2')

def fig4():
 # Fixed acquisition with a discriminable dip and a pair of indistinguishable images.
 W,H=6.55,5.3
 fig=plt.figure(figsize=(W,H));L,R=.113,.974;ws=.135
 title(fig,.022,.962,'a','True pair (left) and wide single (right)','N60CF_G023_pair110   /   D = 3 px')
 top=.891;ph=(R-L)*W/(3+2*ws)/2/H
 stack=fig.add_gridspec(3,3,left=L,right=R,top=top,bottom=top-ph*3.24,hspace=.12,wspace=ws)
 ends=[];profiles=[]
 for row in r['Fig4']:
  ix=[.55,.85,1.1].index(float(row['ratio']));iy=[.6,1.,1.6].index(float(row['psf']))
  pair=images[row['pair_id']].astype(float);wide=images[row['wide_id']].astype(float)
  assert np.array_equal(pair,wide)==bool(int(row['pair_wide_same_pixels']))
  x,y=[round(float(row[k])) for k in ('cx','cy')]
  area=np.s_[y-6:y+7,x-6:x+7]
  ax=fig.add_subplot(stack[iy,ix]);plain(ax)
  ax.imshow(np.hstack([pair[area],wide[area]]),interpolation='nearest',aspect='auto',cmap='gray',vmin=101,vmax=121)
  ax.axvline(12.5,color='white',lw=1.1)
  if iy==0:ax.set_title('Spacing '+['0.55D','0.85D','1.10D'][ix])
  if ix==0:ax.set_ylabel('σ = '+['0.6','1.0','1.6'][iy],rotation=0,rotation_mode='anchor',labelpad=5,ha='right',va='center',fontsize=7.8)
  if (iy,ix) in [(0,2),(2,0)]:
   cue=(iy,ix)==(0,2)
   col=teal if cue else orange
   assert int(row['specific_clue' if cue else 'pair_wide_same_pixels'])==1
   for b in ax.spines.values():b.set_color(col);b.set_linewidth(1.55)
   ends.append((cue,row,pair,wide))
 title(fig,.022,.321,'b','Gray profiles along the two pore centers')
 axis=fig.add_gridspec(1,2,left=L,right=R,top=.247,bottom=.097,wspace=.245)
 for ind,(cue,c,pair,wide) in enumerate(sorted(ends,key=lambda k:-int(k[0]))):
  a=fig.add_subplot(axis[0,ind]);col=teal if cue else orange
  a.set_title('Valley cue   /   1.10D, σ = 0.6' if cue else 'Identical pixels   /   0.55D, σ = 1.6',color=col,fontsize=8.2)
  mid=np.array([float(c[k])for k in ('cx','cy')]);u=np.array([float(c[k])for k in ('x2','y2')])-mid
  rad=np.linalg.norm(u);u/=rad
  distance=np.unique(np.r_[np.arange(-4.,4.01,.0625),-rad,rad])
  xy=mid[:,None]+u[:,None]*distance[None,:]
  a.axvspan(-rad,rad,color=col,alpha=.085,linewidth=0,zorder=0)
  for part,z,iid,color,ls in [('pair',pair,c['pair_id'],blue,'-'),('wide',wide,c['wide_id'],orange,(0,(3,2)))]:
   raw=map_coordinates(z,xy[::-1],order=1,prefilter=False,mode='nearest')
   a.plot(distance,raw,color=color,ls=ls,lw=1.4 if part=='pair' else 1.05,zorder=2,label='Two pores' if part=='pair' else 'Wide single')
   if part=='pair':
    select=np.isin(distance,[-rad,0,rad])
    a.scatter(distance[select],raw[select],s=12,c=blue,edgecolors='white',linewidths=.5,zorder=4)
   for di,x,y,dn in zip(distance,xy[0],xy[1],raw):profiles.append(dict(image_id=iid,x=x,y=y,offset_px=di,gray_dn=dn))
  a.set(xlim=(-4,4),xticks=[-4,-2,0,2,4],ylim=(105,121),yticks=[105,110,115,120])
  if ind==0:a.set_ylabel('Gray level (DN)')
 fig.text(.54,.026,'Distance from midpoint (pixels)',ha='center')
 fig.legend(*a.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.986,.331),ncol=2,fontsize=7.4,
            handlelength=1.85,handletextpad=.45,columnspacing=1.1)
 profile_table('Fig4_profiles.csv',profiles)
 save(fig,'Fig4')

def fig9():
 # Same pore and background, before and after feature fusion, then thresholded candidates.
 W,H=6.5,6.3
 fig=plt.figure(figsize=(W,H))
 i=r['Fig9']['image_id'];blank=r['Fig9']['blank_id']
 raw=gray(i);back=gray(blank);med=np.median(raw)
 n,cx,cy=40,65,71
 top=.903
 # An equal-sided grid with the additional left margin used for row labels.
 height=.129
 width=height*H/W
 left=.18;right=.96
 ws=((right-left)/width-4)/3
 top=.914;gap=.173
 grid=fig.add_gridspec(5,4,left=left,right=right,top=top,bottom=top-4*gap-height,wspace=ws,hspace=(gap-height)/height)
 title(fig,.021,.966,'','Isolated weak pore and matched blank',i+'   /   Seed 142')
 for ix in range(5):
  for j,a in enumerate(models):
   ax=fig.add_subplot(grid[ix,j]);plain(ax)
   if not ix:
    mat=[raw,raw,back,abs(raw-back)][j]
    lim=(med-23,med+23) if j<3 else (0,6)
    ax.imshow(mat,cmap='gray',interpolation='nearest',vmin=lim[0],vmax=lim[1])
    if j==0:
     ax.add_patch(patches.Rectangle((cx-n//2-.5,cy-n//2-.5),n,n,fill=False,edgecolor='#FFD344',lw=1))
    else:
     crop(ax,cx,cy,n);scale_bar(ax,n)
    ax.set_title(['Full image','Pore crop','Blank crop','|Difference|'][j],fontsize=7.7)
   elif ix<4:
    if ix==1:ax.set_title(a,fontsize=8.5)
    key=a+'__'+['','shallow','fusion_input','fusion_output'][ix]
    arr=images[key]
    assert arr.max()<=1.9
    ax.imshow(arr,interpolation='nearest',extent=(-.5,127.5,127.5,-.5),cmap='magma',vmin=0,vmax=1.90)
    crop(ax,cx,cy,n);label(ax,f'{feat[key]:.3f}',yy=-.164)
   else:
    ax.imshow(raw,cmap='gray',interpolation='nearest',vmin=med-23,vmax=med+23)
    crop(ax,cx,cy,n)
    call=r['calls'][a];passed=int(call['positive_localized'])
    rect=call['top1_edges']
    rectangle(ax,rect,dashed=not passed)
    crosses(ax,i)
    score=float(call['positive_score']);thr=r['predictions'][i][a]['threshold']
    label(ax,f'{score:.3f} / {thr:.3f}',yy=-.172,sz=7.15)
   if j==0:
    text=['Input\n40 px crop','Shallow\nStride 4','Pre-fusion\nStride 16','Post-fusion\nStride 16','Rank 1\nScore / threshold'][ix]
    fig.text(.018,top-gap*ix-height/2,text,ha='left',va='center',fontsize=8,color=ink,linespacing=1.35,weight='bold')
 cb=fig.add_axes([.207,.017,.217,.017],label='<colorbar>')
 cb.imshow(np.linspace(0,1.9,200)[None,:],aspect='auto',cmap='magma',extent=(0,1.9,0,1))
 plain(cb)
 fig.text(.018,.017,'Response change',fontsize=7.5)
 fig.text(.195,.017,'0',ha='right',fontsize=7.4)
 fig.text(.437,.017,'1.9',fontsize=7.4)
 fig.text(.971,.017,'Solid = retained      Dashed = below threshold',ha='right',fontsize=7.4)
 save(fig,'Fig9')

def fig10():
 W,H=6.55,6.52
 fig=plt.figure(figsize=(W,H))
 left=.027;right=.973;ws=.10
 width=(right-left)/(5+4*ws);height=width*W/H
 # Rows use square pixels and tight spans.
 height=.13; width=height*H/W
 left=.023;right=.977
 # Slightly wider montage, with label and score below every image.
 height=.130
 width=height*H/W
 gap=.189;top=.955
 left=.06;right=.94
 ws=((right-left)/width-5)/4
 grid=fig.add_gridspec(5,5,left=left,right=right,top=top,bottom=top-gap*4-height,wspace=ws,hspace=(gap-height)/height)
 for ix,(i,cx,cy,n) in enumerate(r['Fig10']):
  yt=top-ix*gap
  title(fig,.022,yt+.010,'abcde'[ix],['Pair with a valley cue','Matched wide single','Wide single at high blur','Two weak pores','Matched blank'][ix],i)
  raw=gray(i)
  if ix in (0,2,3):med=float(np.median(raw))
  arms=models if ix<3 else ['B','C','F','N60B']
  for j,a in enumerate([None]+arms):
   ax=fig.add_subplot(grid[ix,j]);plain(ax)
   ax.imshow(raw,cmap='gray',interpolation='nearest',vmin=med-23,vmax=med+23)
   crop(ax,cx,cy,n)
   if j==0:
    scale_bar(ax,n)
    label(ax,('Blank'if ix==4 else 'Image')+f'   /   {n} px',yy=-.154,sz=7.3)
   else:
    values=r['predictions'][i][a]['display']
    for k,obj in enumerate(values):rectangle(ax,obj['bbox_edges'],k)
    ax.text(-.045,.50,('N60-B' if a=='N60B' else a),ha='center',va='bottom',rotation=90,rotation_mode='anchor',weight='bold',transform=ax.transAxes,fontsize=7.5)
    if values:
     for k,v in enumerate(values):ax.text(.50+(k-(len(values)-1)/2)*.343,-.151,f"{v['score']:.2f}",fontsize=7.25,ha='center',weight='bold',color=scorecolors[k],transform=ax.transAxes)
    else:label(ax,'No box',dim,yy=-.151,sz=7.2)
   crosses(ax,i)
 fig.text(.019,.009,'Seed 142    |    +  Pore center    |    Bars = 5 px    |    Boxes and scores by local rank',fontsize=7.3)
 for k,col in enumerate(boxcolors):
  fig.add_artist(patches.Rectangle((.832+.044*k,.008),.024,.011,transform=fig.transFigure,lw=.45,edgecolor=ink,facecolor=col))
 save(fig,'Fig10')

if __name__=='__main__':
 fig2()
 fig4()
 fig9()
 fig10()
