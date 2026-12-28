"""Frozen, descriptive PCAS peak diagnostics. Main detection scoring never reads this output."""
import csv
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from geometry import to_feature

PEAK_CUTOFF = 0.5


def local_peaks(heat, cutoff=PEAK_CUTOFF):
    """3x3 maxima, 8-connected plateaus counted once. Closest to centroid, then row/col."""
    if heat.ndim != 2 or not np.isfinite(heat).all():
        raise ValueError("Nonfinite or nonplanar PCAS heatmap")
    mask = (heat >= cutoff) & (heat == ndimage.maximum_filter(heat, size=3, mode="nearest"))
    labels, count = ndimage.label(mask, np.ones((3,3), dtype=int))
    points = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        y,x = np.where(labels[sl] == idx)
        best = np.argmin((y-y.mean())**2 + (x-x.mean())**2)
        points.append((x[best] + sl[1].start, y[best] + sl[0].start))
    return np.asarray(points,dtype=float).reshape(count,2)


def to_native(peaks):
    # The frozen 128-square development/panel images have no padding after the 3x resize.
    return (peaks+.5)*(4./3.)-.5


def reference_heat(points,radii):
    from arm_models import heatmap_target
    xy,r = to_feature(points,radii,128)
    output,_ = heatmap_target(xy,r,96,96)
    return output[0].numpy()


def roi_metrics(heat,cx,cy,r,inner):
    xy,rf = to_feature([(cx,cy)],[r],128)
    yy,xx = np.indices(heat.shape)
    dist = np.hypot(xx-xy[0,0], yy-xy[0,1])
    local,ring = dist <= rf[0], (dist >= inner*.75) & (dist <= 32*.75)
    if not local.any() or not ring.any():
        raise ValueError("Insufficient measured PCAS sites for a registered development pore")
    peaks = to_native(local_peaks(heat))
    distances = np.linalg.norm(peaks-[cx,cy],axis=1)
    return dict(region_mean=float(heat[local].mean()),region_max=float(heat[local].max()),
                annulus_mean=float(heat[ring].mean()),annulus_p95=float(np.quantile(heat[ring],.95)),
                nearest_peak_px=float(distances.min()) if len(peaks) else None,
                matched=int(np.any(distances<=r)),total_peaks=len(peaks))


def save_map(archive,key,array):
    with archive.open(key+".npy","w") as member:
        np.lib.format.write_array(member,np.asarray(array,dtype=np.float16),allow_pickle=False)


def thumbnails(raw,pred,gt,points):
    raw=np.asarray(raw,dtype=float)
    d_min,d_max=np.quantile(raw,[.01,.99])
    gray=np.uint8(255*np.clip((raw-d_min)/max(d_max-d_min,1),0,1))
    def to_img(prob):
        a=np.uint8(255*np.clip(prob,0,1))
        return Image.fromarray(a).resize((192,192),Image.Resampling.BILINEAR)
    g=Image.fromarray(gray).resize((192,192),Image.Resampling.BILINEAR).convert("RGB")
    hm=to_img(pred)
    heat=np.asarray(hm)/255
    layer=np.asarray(g,dtype=float)/255
    color=np.array([1.,.18,.04])
    overlay=Image.fromarray(np.uint8(255*np.clip(layer*(1-heat[:,:,None]*.85)+color*heat[:,:,None]*.85,0,1)))
    board=Image.new("RGB",(192*4,216),"white")
    draw=ImageDraw.Draw(board)
    for n,(name,pic) in enumerate(zip(("Original","GT center target","Predicted (0 to 1)","Overlay"),(g,to_img(gt),hm,overlay))):
        board.paste(pic,(192*n,24));draw.text((192*n+4,5),name,fill="black")
    for x,y in points:
        px,py=(x+.5)*1.5-.5,(y+.5)*1.5-.5+24
        draw.ellipse((px-4,py-4,px+4,py+4),outline="#41ddff")
    return board


def panel(root,model,head,device,dest,history):
    import torch
    from evaluate_e import sources, rows, write_rows
    src=sources(root)
    p=src["panel"]
    records=rows(p/"records.csv")
    geometry={}
    for c in src["conditions"]:
        r=c["radius"]
        geometry[c["pair_id"]]=([(c["x1"],c["y1"]),(c["x2"],c["y2"])],[r,r])
        geometry[c["wide_id"]]=([(c["cx"],c["cy"])],[np.sqrt(c["wide_a"]*c["wide_b"])])
        geometry[c["blank_id"]]=([],[])
    if len(geometry)!=2200 or set(geometry)!={r["image_id"] for r in records}:
        raise ValueError("PCAS panel cohort differs from frozen detector panel")
    first_by_cell={}
    for c in src["conditions"]:
        first_by_cell.setdefault((c["ratio"],c["psf"]),c)
    examples={c[k] for c in first_by_cell.values() for k in ("pair_id","wide_id","blank_id")}
    previews={}; peaks={}; peak_values={}
    archive=dest/"panel_center_heatmaps.npz"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for start in range(0,len(records),8):
            batch=records[start:start+8]
            x=torch.stack([history.encode(p/r["image_path"],int(r["polarity"])) for r in batch]).unsqueeze(1).repeat(1,3,1,1).to(device)
            # Same read-only prefix confirmed against the full detector pass on the development batch.
            shallow=model.backbone.stages[0](model.backbone.stem(x))
            hm=head(shallow).float().sigmoid()[:,0].cpu().numpy()
            for row,h in zip(batch,hm,strict=True):
                iid=row["image_id"]
                peaks[iid]=to_native(local_peaks(h))
                peak_values[iid]=float(h.max())
                centers,radii=geometry[iid]
                gt=reference_heat(centers,radii)
                save_map(z,iid+"__prob",h)
                save_map(z,iid+"__target",gt)
                if iid in examples:
                    with Image.open(p/row["image_path"]) as original:
                        previews[iid]=thumbnails(original,h,gt,centers)
    scenes=[];blanks={}
    for c,measured in zip(src["conditions"],src["measured"],strict=True):
        pair,wide,blank=[c[k] for k in ("pair_id","wide_id","blank_id")]
        pair_hits=sum(i is not None for i in src["old"].match(peaks[pair],c))
        wide_hits=sum(i is not None for i in src["old"].match(peaks[wide],c))
        count=int(np.sum(np.linalg.norm(peaks[wide]-[c["cx"],c["cy"]],axis=1)<=3*c["radius"]))
        scenes.append(dict(pair_id=pair,wide_id=wide,blank_id=blank,background=c["group_id"],ratio=c["ratio"],psf=c["psf"],
                           specific_clue=int(measured["specific_clue"]),same_pixels=int(measured["pair_wide_same_pixels"]),
                           pair_matched=pair_hits,wide_virtual_matched=wide_hits,wide_3r_peaks=count,
                           pair_peak_max=peak_values[pair],wide_peak_max=peak_values[wide]))
        blanks[blank]=dict(blank_id=blank,background=c["group_id"],false_peaks=len(peaks[blank]),peak_max=peak_values[blank])
    write_rows(dest/"panel_peak_scenes.csv",scenes)
    write_rows(dest/"panel_blank_peaks.csv",list(blanks.values()))
    bins=defaultdict(list)
    for row in scenes:
        bins[(row["ratio"],row["psf"])].append(row)
    write_rows(dest/"panel_peak_cells.csv",[
        dict(ratio=r,psf=s,n=len(v),pair_two=sum(a["pair_matched"]==2 for a in v),
             wide_virtual_two=sum(a["wide_virtual_matched"]==2 for a in v),
             wide_3r_multiple=sum(a["wide_3r_peaks"]>=2 for a in v))
        for (r,s),v in sorted(bins.items())])
    for (ratio,psf),c in first_by_cell.items():
        sheet=Image.new("RGB",(828,216*3+22),"white")
        draw=ImageDraw.Draw(sheet);draw.text((4,4),f"PCAS, spacing {ratio}D, blur {psf}; fixed first anchor in cell",fill="black")
        for j,(key,tag) in enumerate((("pair_id","Pair"),("wide_id","Wide"),("blank_id","Blank"))):
            sheet.paste(previews[c[key]],(60,22+216*j))
            draw.text((4,110+216*j),tag,fill="black")
        sheet.save(dest/"figures"/f"panel_G_{ratio}_{psf}.png")
    return dict(pairs_with_two_peaks=sum(r["pair_matched"]==2 for r in scenes),
                wide_with_two_virtual_peaks=sum(r["wide_virtual_matched"]==2 for r in scenes),
                wide_with_two_neighborhood_peaks=sum(r["wide_3r_peaks"]>=2 for r in scenes),n_scenes=len(scenes),
                blank_peaks=sum(r["false_peaks"] for r in blanks.values()),n_blank=len(blanks),peak_cutoff=PEAK_CUTOFF,
                peak_method="sigmoid >= 0.5, fixed 3x3 maximum, one per 8-connected plateau. Distinct peaks matched at 1 native equivalent radius, wide neighborhood 3r. The model detection scores and calibration remain separate.",
                maps="panel_center_heatmaps.npz stores FP16 snapshots; statistics use unrounded FP32 probabilities.")

