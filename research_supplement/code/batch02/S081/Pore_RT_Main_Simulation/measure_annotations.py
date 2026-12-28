"""Estimate an observable local pore CNR from original images and freeze a train-only cut."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def read_plane(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 2:
        raise ValueError(f"Expected single-channel image or mask: {path}")
    return a


def bounds(obj):
    return (float(obj.x_min), float(obj.y_min), float(obj.x_max), float(obj.y_max))


def measure_one(obj, others, image, roi, base, footprint):
    x0, y0, x1, y1 = bounds(obj)
    h, w = image.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Invalid half-open bounding box: {obj.image_id}/{obj.instance_id}")
    ax, ay = (x1-x0)/2, (y1-y0)/2
    cx, cy = (x0+x1)/2, (y0+y1)/2
    border = int(np.ceil(2*max(ax, ay)))+4
    top, bottom = max(0,int(np.floor(y0))-border), min(h,int(np.ceil(y1))+border)
    left, right = max(0,int(np.floor(x0))-border), min(w,int(np.ceil(x1))+border)
    yy, xx = np.mgrid[top:bottom, left:right]
    # Pixel cell boundaries use [min,max); pixel indices i have cell centre i+.5.
    dx, dy = xx+.5-cx, yy+.5-cy
    rho = np.hypot(dx/ax, dy/ay)
    if footprint=="mask":
        mask = read_plane(base/str(obj.instance_mask_path))
        if mask.shape != image.shape:
            raise ValueError("Instance mask must be in source-image coordinates")
        inside = mask[top:bottom,left:right] > 0
    else:
        inside = rho <= .8
    good = roi[top:bottom,left:right]
    ref = good & (rho >= 1.45) & (rho <= 2.65)
    for other in others:
        ox0, oy0, ox1, oy1 = bounds(other)
        ref &= ~((xx+.5>=ox0-1)&(xx+.5<ox1+1)&(yy+.5>=oy0-1)&(yy+.5<oy1+1))
    inside &= good
    base_result = {"core_pixels":int(inside.sum()),"background_pixels":int(ref.sum())}
    if inside.sum()<3 or ref.sum()<24:
        return dict(**base_result,cnr=np.nan,signed_difference=np.nan,noise_sigma=np.nan,quality="too_few_pixels")
    block=image[top:bottom,left:right]
    X = np.column_stack([np.ones(ref.sum()),dx[ref],dy[ref]])
    y = block[ref]
    keep = np.ones(len(y),dtype=bool)
    for _ in range(3):
        if keep.sum()<12 or np.linalg.matrix_rank(X[keep])<3:
            return dict(**base_result,cnr=np.nan,signed_difference=np.nan,noise_sigma=np.nan,quality="bad_background_fit")
        beta = np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
        d = y-X@beta
        center = np.median(d)
        sigma = 1.4826*np.median(np.abs(d-center))
        if sigma<=1e-10:
            return dict(**base_result,cnr=np.nan,signed_difference=np.nan,noise_sigma=sigma,quality="unresolved_noise")
        keep = np.abs(d-center)<=3.5*sigma
    difference=float(np.median(block[inside]-(beta[0]+beta[1]*dx[inside]+beta[2]*dy[inside]))-center)
    return dict(**base_result,cnr=abs(difference)/sigma,signed_difference=difference,noise_sigma=sigma,quality="ok")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Directory with original records.csv and instances.csv")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--footprint",choices=["ellipse","mask"],default="ellipse",
                        help="Fixed central ellipse from a box, or full-size binary instance_mask_path")
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--quantile",type=float,default=None,help="Training-only cut, default 1/3")
    choice.add_argument("--cut",type=float,help="Fixed absolute CNR cut for sensitivity studies")
    args=parser.parse_args()
    base=args.data
    rec=pd.read_csv(base/"records.csv",dtype=str,keep_default_na=False)
    objects=pd.read_csv(base/"instances.csv",dtype=str,keep_default_na=False)
    if rec.image_id.duplicated().any() or objects.duplicated(["image_id","instance_id"]).any():
        raise ValueError("IDs must be unique")
    if set(objects.image_id)-set(rec.image_id):
        raise ValueError("Unknown image_id in instances")
    if "variant" in rec and not rec.variant.isin(["original",""]).all():
        raise ValueError("Measure original images only")
    domains=set(rec.domain) if "domain" in rec else set()
    if len(domains)!=1:
        raise ValueError("Use one declared data domain per analysis")
    if args.footprint=="mask" and ("instance_mask_path" not in objects or (objects.instance_mask_path=="").any()):
        raise ValueError("Mask mode requires one coregistered binary mask path per instance")
    source=rec.set_index("image_id")
    if rec.groupby("workpiece_id").split.nunique().gt(1).any() or rec.groupby("film_id").split.nunique().gt(1).any():
        raise ValueError("Training strata cannot share a film/workpiece across splits")
    measures=[]
    for iid,group in objects.groupby("image_id",sort=False):
        row=source.loc[iid]
        image=read_plane(base/row.image_path).astype(float)
        if not np.isfinite(image).all():
            raise ValueError("Nonfinite image values")
        roi=read_plane(base/row.roi_path)>0 if row.get("roi_path","") else np.ones(image.shape,bool)
        if roi.shape!=image.shape:
            raise ValueError("Invalid ROI shape")
        items=list(group.itertuples(index=False))
        for obj in items:
            val=measure_one(obj,items,image,roi,base,args.footprint)
            measures.append(dict(image_id=iid,instance_id=obj.instance_id,split=row.split,**val))
    audit=pd.DataFrame(measures)
    if audit.empty:
        raise ValueError("Need original labeled indications")
    if args.cut is not None:
        if not np.isfinite(args.cut) or args.cut<0:raise ValueError("cut must be finite and nonnegative")
        cut=float(args.cut)
    else:
        q=1/3 if args.quantile is None else args.quantile
        train=audit.loc[audit.split.eq("train"),"cnr"].dropna()
        if not (0<q<1) or train.empty:raise ValueError("Need measurable training cases and 0<quantile<1")
        cut=float(train.quantile(q))
    audit["weak"]=pd.array(np.where(audit.cnr.isna(),np.nan,(audit.cnr<=cut).astype(float)),dtype="Int64")
    merge_keys=["image_id","instance_id"]
    replaced=objects.drop(columns=["cnr","weak"],errors="ignore").merge(audit[merge_keys+["cnr","weak"]],on=merge_keys,validate="one_to_one",sort=False)
    replaced["cnr_basis"] = "observed_local_median_"+args.footprint+"_ring_MAD"
    args.out.mkdir(parents=True,exist_ok=False)
    replaced.to_csv(args.out/"instances.csv",index=False)
    audit.to_csv(args.out/"cnr_audit.csv",index=False)
    (args.out/"stratum.json").write_text(json.dumps(dict(domain=next(iter(domains)),cut=cut,
        cut_source="prespecified" if args.cut is not None else "training_quantile",quantile=None if args.cut is not None else q,
        footprint=args.footprint,measured=int(audit.cnr.notna().sum()),total=len(audit)),indent=2),encoding="utf-8")
    print(f"Weak cut {cut:.4g}; measured {audit.cnr.notna().sum()}/{len(audit)} indications")


if __name__=="__main__":
    main()
