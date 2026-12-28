"""Small, non-pretrained fully convolutional center/scale baseline."""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import gaussian_filter,maximum_filter,label,find_objects
RADII=np.array([1.5,3.,5.])
class PixelNet(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Conv2d(1,8,3),nn.ReLU(),nn.Conv2d(8,8,3,dilation=2),nn.ReLU(),nn.Conv2d(8,8,3,dilation=3),nn.ReLU(),nn.Conv2d(8,4,5))
 def forward(self,x):return self.net(x)
def normalize(image,roi,sign,white=255):
 image=np.asarray(image,dtype=np.float32)*sign
 fine=image-gaussian_filter(image,1.)
 center=fine[roi]-np.median(fine[roi]);noise=max(1.4826*float(np.median(np.abs(center))),.5/white)
 plane=np.clip((image-gaussian_filter(image,4.))/noise,-8,8)/4
 if not np.isfinite(plane).all():raise ValueError('Nonfinite normalized image')
 return plane.astype(np.float32)
def dense(model,plane):
 padded=np.pad(plane,8,mode='reflect')
 with torch.no_grad():p=torch.softmax(model(torch.from_numpy(padded[None,None])),dim=1)[0].numpy()
 assert p.shape==(4,*plane.shape) and np.isfinite(p).all()
 return p
def proposals(prob,roi):
 score=1-prob[0];mask=roi.copy();mask[:8]=False;mask[-8:]=False;mask[:,:8]=False;mask[:,-8:]=False
 maxima=mask&(score==maximum_filter(score,size=3,mode='nearest'))
 regions,_=label(maxima,structure=np.ones((3,3),int));ys=[];xs=[]
 for index,section in enumerate(find_objects(regions),1):
  y,x=np.argwhere(regions[section]==index)[0];ys.append(section[0].start+y);xs.append(section[1].start+x)
 yy=np.array(ys,dtype=int);xx=np.array(xs,dtype=int)
 if not len(xx):return np.empty((0,4)),np.empty(0)
 r=RADII[np.argmax(prob[1:,yy,xx],axis=0)]
 h,w=roi.shape
 boxes=np.column_stack([np.maximum(0,xx-r),np.maximum(0,yy-r),np.minimum(w,xx+r+1),np.minimum(h,yy+r+1)])
 return boxes,score[yy,xx].astype(float)
def train(patches,labels,seed,epochs):
 torch.manual_seed(seed);model=PixelNet();optim=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
 x=torch.from_numpy(patches[:,None]);y=torch.from_numpy(labels.astype(np.int64));gen=torch.Generator().manual_seed(seed)
 history=[]
 for epoch in range(epochs):
  order=torch.randperm(len(x),generator=gen);total=0
  model.train()
  for start in range(0,len(x),128):
   ix=order[start:start+128];optim.zero_grad();logits=model(x[ix])[:,:,0,0]
   loss=nn.functional.cross_entropy(logits,y[ix]);loss.backward();optim.step();total+=float(loss.detach())*len(ix)
  history.append(dict(epoch=epoch+1,loss=total/len(x)))
 model.eval()
 if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite weights')
 return model,history
