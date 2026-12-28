"""Paired maps share a colour scale within each column and response type."""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def tile(array,case,limit,gray=False,boxes=None,side=140):
    cx,cy=map(float,(case["cx_px"],case["cy_px"]))
    # Display identical 36 x 36 native pixels centered on the GT in every panel.
    size=36.;xx=(np.arange(side)+.5)*size/side +cx-size/2
    yy=(np.arange(side)+.5)*size/side +cy-size/2
    h,w=array.shape
    ix=np.clip(np.rint((xx+.5)*w/128-.5).astype(int),0,w-1)
    iy=np.clip(np.rint((yy+.5)*h/128-.5).astype(int),0,h-1)
    val=np.nan_to_num(array[iy[:,None],ix[None,:]],nan=0.)
    v=np.clip((val-limit[0])/max(limit[1]-limit[0],1e-10),0,1)
    rgb=np.stack([v,v,v],axis=2) if gray else np.stack([np.minimum(1,2*v),np.clip(2*v-.6,0,1),.15+.5*v],axis=2)
    im=Image.fromarray(np.uint8(rgb*255));draw=ImageDraw.Draw(im)
    if boxes is not None:
        for b in boxes:
            l,t,r,bot=(b- [cx-size/2+.5,cy-size/2+.5,cx-size/2+.5,cy-size/2+.5])*side/size
            if r>=0 and l<side and bot>=0 and t<side:draw.rectangle((l,t,r,bot),outline="#ffbf47")
    rr=float(case["radius_px"])*side/size
    draw.ellipse((side/2-rr,side/2-rr,side/2+rr,side/2+rr),outline="#40e2ec",width=1)
    return im


def finite_limit(arrays,q=.99):
    valid=[v[np.isfinite(v)] for v in arrays]
    valid=[v for v in valid if v.size]
    return max(float(np.quantile(np.concatenate(valid),q)),1e-7) if valid else 1.


def render(dest,case,arms,plots,source,dog_branch=False):
    iid=case["image_id"]; side=140; left=130; step=147
    cols=["shallow","contrast3","contrast5","contrast7","fused","gate","residual"] if dog_branch else [
        "gray","shallow","mlce_in","enhanced","fusion_input","fusion_output","boxes"]
    titles=["Input to MLCE","k=3","k=5","k=7","Fusion","Gate","Output - input"] if dog_branch else [
        "Native grayscale","Stage 4","MLCE input","MLCE output","Before fusion /16","After fusion /16","Final boxes"]
    rowlist=[(a,m) for a in arms for m in ("positive","blank","change")]
    sheet=Image.new("RGB",(left+step*len(cols),66+len(rowlist)*(side+5)+55),"white")
    d=ImageDraw.Draw(sheet);d.text((7,5),iid+" | cyan: one equivalent radius; amber: alarms at frozen threshold",fill="black")
    for j,title in enumerate(titles):d.text((left+j*step,44),title,fill="black")
    delta=abs(source["positive"]-source["blank"])
    allraw=np.concatenate([source["positive"].ravel(),source["blank"].ravel()])
    limits={};meta=[];weights={a:np.load(dest/"normalized_maps"/f"{a}_{iid}.npz") for a in arms}
    try:
        for col in cols:
            if col in ("gray","boxes"):continue
            key="shallow" if col=="mlce_in" else col
            for mode in ("pair","change"):
                keys=[key+"__"+s for s in (("positive","blank") if mode=="pair" else ("change",))]
                items=[obj[q] for a,obj in weights.items() if not(col=="mlce_in" and a=="B") for q in keys if q in obj]
                limits[col,mode]=finite_limit(items)
                meta.append(dict(image_id=iid,column=col,mode=mode,norm_max=limits[col,mode]))
        for i,(arm,m) in enumerate(rowlist):
            y=66+i*(side+5);d.text((7,y+side//2),arm+" "+m,fill="black")
            for j,col in enumerate(cols):
                x=left+j*step; boxes=None
                if col in ("gray","boxes"):
                    if col=="boxes" and m=="change":continue
                    a=delta if m=="change" else source[m]
                    lim=(0,max(float(delta.max()),1)) if m=="change" else tuple(np.quantile(allraw,[.01,.99]))
                    if col=="boxes":boxes=plots[arm][iid,m]
                else:
                    key=("shallow" if col=="mlce_in" else col)+"__"+m
                    if key not in weights[arm] or (col=="mlce_in" and arm=="B"):
                        d.text((x+3,y+60),"not in this model",fill="#555555");continue
                    a=weights[arm][key]
                    if not np.isfinite(a).any():
                        d.text((x+3,y+60),"zero blank scale",fill="#555555");continue
                    lim=(0,limits[col,"change" if m=="change" else "pair"])
                sheet.paste(tile(a,case,lim,col in ("gray","boxes"),boxes,side),(x,y))
    finally:
        for obj in weights.values():obj.close()
    d.text((7,sheet.height-42),"36 x 36 native pixels. Features: channel RMS relative to blank. Change: RMS of positive - blank tensor. No interpolation of grid colours.",fill="black")
    d.text((7,sheet.height-25),"Colours use a common B/E range per feature column; positive and blank share the same scale. Limits saved in figure_scales.csv.",fill="black")
    name=(("branches_" if dog_branch else "layers_")+iid+".png")
    sheet.save(dest/"figures"/name)
    return name,meta
