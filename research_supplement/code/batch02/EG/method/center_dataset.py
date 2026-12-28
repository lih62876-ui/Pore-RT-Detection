"""Generate training heatmaps from native pore annotations after frozen B preprocessing."""
from collections import Counter

import numpy as np
import pandas as pd

from arm_models import heatmap_target
from geometry import to_feature


def spacing_bin(distance):
    if distance is None:
        return "no_neighbor"
    if distance < .7:
        return "<0.70"
    if distance < .975:
        return "0.70_to_<0.975"
    if distance < 1.325:
        return "0.975_to_<1.325"
    return ">=1.325"


def prepare(views, manifest, truth, augmented_truth, output):
    maps = {}
    rows, scenes = [], []
    counts = Counter(manifest.image_id)
    for v, rec in zip(views, manifest.itertuples(), strict=True):
        image_id = rec.image_id
        if image_id in maps:
            continue
        refs = (truth if rec.variant == "original" else augmented_truth)[image_id]
        extent, pad = v[2]
        xy = refs[["cx_px","cy_px"]].to_numpy(float)
        radii = refs.radius_px.to_numpy(float)
        if len(refs) != len(v[1]["boxes"]) or (384-extent*3)//2 != pad:
            raise ValueError(f"Geometry or reference count changed for {image_id}")
        boxes = refs[["x_min","y_min","x_max","y_max"]].to_numpy(float)
        if ((xy < boxes[:,:2]) | (xy > boxes[:,2:])).any():
            raise ValueError(f"True pore center lies outside historical detection box: {image_id}")
        fxy, fr = to_feature(xy,radii,extent)
        heat, entries = heatmap_target(fxy, fr, 96, 96)
        maps[image_id] = heat
        n = len(entries)
        effective = int(heat.eq(1).sum())
        ratio = None
        if n == 2:
            ratio = float(np.linalg.norm(xy[0]-xy[1])/(radii[0]+radii[1]))
        tag = image_id.rsplit("_",1)[-1]
        spacing = tag if tag in {"pair055","pair085","pair110","pair155"} else spacing_bin(ratio) if n==2 else ("cluster" if n>2 else "no_pair")
        scenes.append(dict(image_id=image_id, variant=rec.variant, spacing=spacing,
            pair_spacing_over_mean_diameter=ratio, pores=n, effective_peaks=effective,
            unrepresentable_extra_centers=n-effective, colliding_pores=sum(d["pores_in_cell"]>1 for d in entries),
            collision_image=int(n>effective), slots_per_epoch=counts[image_id]))
        for ref, detail in zip(refs.itertuples(), entries, strict=True):
            rows.append(dict(image_id=image_id, id=ref.instance_id, native_x=ref.cx_px,
                             native_y=ref.cy_px,native_radius=ref.radius_px,spacing=spacing,**detail))
    table = pd.DataFrame(scenes)
    table.to_csv(output/"training_center_scenes.csv", index=False)
    pd.DataFrame(rows).to_csv(output/"training_center_instances.csv", index=False)
    bu = []
    for spacing, group in table.groupby("spacing"):
        for basis in ("unique_images","views_per_epoch"):
            mult = group.slots_per_epoch if basis=="views_per_epoch" else np.ones(len(group),int)
            ng = int(mult.sum())
            n = int((group.pores*mult).sum())
            dropped = int((group.unrepresentable_extra_centers*mult).sum())
            affected = int((group.colliding_pores*mult).sum())
            bad = int((group.collision_image*mult).sum())
            bu.append(dict(spacing=spacing,basis=basis,images=ng,pores=n,colliding_images=bad,
                           colliding_pores=affected,unrepresentable_extra_centers=dropped,
                           affected_pore_fraction=affected/n if n else None,
                           lost_center_fraction=dropped/n if n else None, affected_image_fraction=bad/ng))
    pd.DataFrame(bu).to_csv(output/"training_center_collisions.csv",index=False)
    return [maps[k] for k in manifest.image_id]
