"""Build a reproducible pore-insertion dataset from reviewed training radiographs."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from projection import Pore, layout_pores, render


RECORD = ("image_id", "workpiece_id", "film_id", "split", "domain", "variant", "image_path",
          "roi_path", "normal_reviewed", "region", "polarity", "white_level", "parent_image_id",
          "pair_id", "calibration_ref", "pixel_pitch_mm", "delta_mu_per_mm")
INSTANCE = ("image_id", "instance_id", "cx_px", "cy_px", "radius_px", "x_min", "y_min",
            "x_max", "y_max", "cluster_id", "cnr", "weak", "cnr_basis")
DEFAULT_RECIPES = [
    {"kind":"single","radius_px":{"min":1.8,"max":3.5},"aspect_z":0.8,"target_cnr":2.0,"sigma_px":1.1},
    {"kind":"pair","radius_px":3.0,"spacing_ratio":{"min":0.62,"max":1.30},"angle_deg":{"min":0,"max":160},"target_cnr":3.0,"sigma_px":1.2},
    {"kind":"cluster","radius_px":2.5,"n_cluster":4,"spacing_ratio":1.05,"target_cnr":3.1,"sigma_px":1.1},
    {"kind":"sham","target_cnr":0.,"sigma_px":1.0},
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"empty or duplicate header: {path}")
        return list(reader)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_image(path, image, white):
    if not 1 <= white <= 65535:
        raise ValueError("white_level must be an integer in [1,65535]")
    dtype = np.uint8 if white <= 255 else np.uint16
    Image.fromarray(np.rint(np.clip(image, 0, 1)*white).astype(dtype)).save(path)


def pixels(base, rec):
    with Image.open(base / rec["image_path"]) as source:
        raw = np.asarray(source)
    if raw.ndim != 2 or raw.dtype.kind not in "ui":
        raise ValueError(f"{rec['image_id']}: expected 2D integer PNG/TIFF")
    white = int(rec["white_level"])
    if not 1 <= white <= 65535 or raw.min() < 0 or raw.max() > white:
        raise ValueError(f"{rec['image_id']}: invalid white level/image range")
    with Image.open(base / rec["roi_path"]) as source:
        mask = np.asarray(source)
    if mask.shape != raw.shape or not np.isin(mask, [0,1,255,65535]).all() or not mask.any():
        raise ValueError(f"{rec['image_id']}: expected nonempty aligned binary ROI")
    return raw.astype(np.float64)/white, mask>0


def validate_register(records, domain, base):
    if not records or not {"train", "val", "test"} == {r["split"] for r in records}:
        raise ValueError("supply the frozen train/val/test source register")
    group_sets, film_sets, content_sets, image_ids = {}, {}, {}, set()
    for r in records:
        if (r["domain"] != domain or r["variant"] != "original"
                or r["normal_reviewed"] not in {"0","1"} or r["polarity"] not in {"1","-1"}
                or not all(r.get(k,"").strip() for k in
                           ("image_id","workpiece_id","film_id","image_path","roi_path","region"))):
            raise ValueError("register contains unknown domain, source, polarity, review flag or IDs")
        if r["image_id"] in image_ids:
            raise ValueError("image_id is not unique")
        image_ids.add(r["image_id"])
        if r["split"] != group_sets.setdefault(r["workpiece_id"],r["split"]):
            raise ValueError("workpiece split leak")
        if (r["split"],r["workpiece_id"]) != film_sets.setdefault(r["film_id"],(r["split"],r["workpiece_id"])):
            raise ValueError("film changes workpiece/split")
        key = digest_file(base/r["image_path"])
        if r["split"] != content_sets.setdefault(key,r["split"]):
            raise ValueError("identical source image bytes in different splits")
        if not (base/r["roi_path"]).is_file():
            raise ValueError("missing ROI file")


def demo(out, seed):
    image_dir, mask_dir = out/"images", out/"roi"
    image_dir.mkdir(); mask_dir.mkdir()
    rng = np.random.default_rng(seed)
    yy,xx = np.mgrid[:128,:128]
    records, objects = [], []
    for w in range(16):
        split = "train" if w<8 else ("val" if w<12 else "test")
        for j in range(4):
            image_id = f"D{w:02d}_{j}"
            sign = 1 if w%2==0 else -1
            sigma = rng.uniform(.015,.028)
            background = (.44 + .07*np.exp(-((yy-60-rng.uniform(-3,3))/30)**2)
                          + .018*np.sin(xx/22+yy/42+w) + .024*gaussian_filter(rng.normal(size=xx.shape),2)
                          + rng.normal(0,sigma,xx.shape))
            roi = ((xx>=4)&(xx<=123)&(yy>=12)&(yy<=115))
            # Gaussian-shaped toy indications are intentionally independent of the ray/PSF insertion routine.
            setups = {
              0: [],
              1: [(42,47,3.3,4.5,""),(84,79,2.4,1.8,"")],
              2: [(52,64,3.0,3.5,"a"),(58,64,2.9,3.0,"a"),(87,85,3,2.1,"")],
              3: [(55,68,2.8,2.1,"a"),(60,67,2.6,2.0,"a"),(58,73,2.4,2.8,"a"),(77,45,3.4,4.7,"")]}
            dx,dy = rng.uniform(-6,6,2)
            for idx,(x,y,r,cnr,g) in enumerate(setups[j]):
                x,y = x+dx+rng.uniform(-.25,.25),y+dy+rng.uniform(-.25,.25)
                gx,gy = r*rng.uniform(.52,.70),r*rng.uniform(.55,.72)
                background += sign*sigma*cnr*np.exp(-.5*(((xx-x)/gx)**2+((yy-y)/gy)**2))
                objects.append(dict(image_id=image_id,instance_id=str(idx+1),cx_px=x,cy_px=y,radius_px=r,
                  x_min=int(np.floor(x-r)),y_min=int(np.floor(y-r)),x_max=int(np.ceil(x+r))+1,
                  y_max=int(np.ceil(y+r))+1,cluster_id=g,cnr=cnr,weak=int(cnr<=2.5),
                  cnr_basis="demo_known_peak_per_component"))
            write_image(image_dir/(image_id+".png"),background,255)
            Image.fromarray(roi.astype(np.uint8)*255).save(mask_dir/(image_id+".png"))
            records.append(dict(image_id=image_id,workpiece_id=f"DEMO_W{w:02d}",film_id=image_id,split=split,
              domain="demo",variant="original",image_path=f"images/{image_id}.png",roi_path=f"roi/{image_id}.png",
              normal_reviewed=int(j==0),region="bead" if w%3!=0 else "flank",polarity=sign,white_level=255))
    write_csv(out/"records.csv",RECORD,records); write_csv(out/"instances.csv",INSTANCE,objects)
    (out/"SYNTHETIC_DEMO.txt").write_text("Artificial equipment, phantoms, scores and annotations. No team/archive images.\n",encoding="utf-8")


def random_patch(mask,size,rng):
    """Uniform choice among all square patches entirely within the approved ROI."""
    if size>min(mask.shape):
        raise ValueError("patch larger than source image")
    table=np.pad(mask.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    sums=table[size:,size:]-table[:-size,size:]-table[size:,:-size]+table[:-size,:-size]
    hits=np.flatnonzero(sums.ravel()==size*size)
    if not len(hits):
        raise ValueError("no full square fits the reviewed ROI; use a smaller patch or review another ROI")
    y,x=np.unravel_index(rng.choice(hits),sums.shape)
    return int(x),int(y)


def collect_donors(base, records, annotations):
    """Extract isolated positive templates only from the frozen training partition."""
    donors=[]
    for rec in records:
        if rec["split"]!="train" or not annotations.get(rec["image_id"]):
            continue
        img,roi=pixels(base,rec)
        objects=annotations[rec["image_id"]]
        if rec["normal_reviewed"]=="1":
            continue  # annotated areas outside the approved normal ROI cannot be template donors here
        for obj in objects:
            if obj.get("cluster_id","").strip() or obj.get("weak","")=="1":
                continue
            x,y=float(obj["cx_px"]),float(obj["cy_px"])
            rx=(float(obj["x_max"])-float(obj["x_min"]))/2
            ry=(float(obj["y_max"])-float(obj["y_min"]))/2
            if not np.isfinite([x,y,rx,ry]).all() or min(rx,ry)<=0:
                raise ValueError("invalid donor bounds")
            others=[a for a in objects if a is not obj]
            if any(abs(float(a["cx_px"])-x) <= 2*rx+float(a["radius_px"])
                   and abs(float(a["cy_px"])-y) <= 2*ry+float(a["radius_px"]) for a in others):
                continue
            ix,iy=int(np.floor(x-2*rx)),int(np.floor(y-2*ry))
            ax,ay=int(np.ceil(x+2*rx))+1,int(np.ceil(y+2*ry))+1
            if ix<0 or iy<0 or ax>img.shape[1] or ay>img.shape[0] or not roi[iy:ay,ix:ax].all():
                continue
            yy,xx=np.mgrid[iy:ay,ix:ax]
            rho=np.hypot((xx-x)/rx,(yy-y)/ry)
            template=(img[iy:ay,ix:ax]-np.median(img[iy:ay,ix:ax][(rho>=1.3)&(rho<=1.9)]))*int(rec["polarity"])
            taper=np.clip((1-rho)/.18,0,1)
            template=template*taper
            if np.quantile(template[rho<=.7],.9)<=0:
                continue
            donors.append((rec["image_id"],obj["instance_id"],template,x-ix,y-iy,rx,ry))
    return donors


def ordinary_paste(background, pores, donors, rng, signal_peak, sign):
    result=np.zeros_like(background)
    yy,xx=np.indices(background.shape)
    ids=[]
    for pore in pores:
        donor=donors[int(rng.integers(len(donors)))]
        image_id,inst,template,x,y,rx,ry=donor
        angle=np.deg2rad(pore.angle_deg)
        dx,dy=xx-pore.x,yy-pore.y
        u=(np.cos(angle)*dx+np.sin(angle)*dy)/pore.a
        v=(-np.sin(angle)*dx+np.cos(angle)*dy)/pore.b
        result+=map_coordinates(template,[y+v*ry,x+u*rx],order=1,mode="constant",cval=0.,prefilter=False)
        ids.append({"image_id":image_id,"instance_id":inst})
    if pores:
        maximum=np.max(result)
        if maximum<=0:
            raise ValueError("donor transfer produced no positive signal at this sampling")
        result*=signal_peak/maximum
    return np.clip(background+sign*result,0,1),ids


def materialize_recipe(config, size, rng):
    numeric_fields = {"radius_px","aspect_xy","aspect_z","spacing_ratio","angle_deg","depth_gap_px",
                      "target_cnr","sigma_px","reference_chord_px","relative_gain_per_px","noise_scale"}
    resolved = dict(config)
    for key in sorted(numeric_fields):
        value = resolved.get(key)
        if isinstance(value,dict):
            if set(value)!={"min","max"} or not np.isfinite([value["min"],value["max"]]).all() or value["min"]>value["max"]:
                raise ValueError(f"{key}: use scalar or a finite, ordered min/max")
            resolved[key]=float(rng.uniform(value["min"],value["max"]))
    if "center_xy" not in resolved:
        # Sample the position within the interior. Validation below also checks the actual PSF halo.
        resolved["center_xy"]=((size-1)*rng.uniform(.26,.74,size=2)).tolist()
    return resolved


def make_pores(recipe,size,seed):
    layout_keys=("radius_px","aspect_xy","aspect_z","spacing_ratio","angle_deg","depth_gap_px","n_cluster")
    center=np.asarray(recipe.get("center_xy",[(size-1)/2,(size-1)/2]),dtype=float)
    if center.shape!=(2,) or not np.isfinite(center).all():
        raise ValueError("center_xy contains the absolute patch pixel centre")
    if recipe["kind"]=="custom":
        if not recipe.get("pores"):
            raise ValueError("custom geometry requires pores")
        return [Pore(float(center[0]+q["x"]),float(center[1]+q["y"]),float(q["z"]),
                     float(q["a"]),float(q["b"]),float(q["c"]),float(q.get("angle_deg",0.))) for q in recipe["pores"]]
    if recipe["kind"] in ("sham","zero"):
        return []
    return layout_pores(recipe["kind"],*center,seed=seed,
                        **{k:recipe[k] for k in layout_keys if k in recipe})


def make_dataset(args,out):
    base=args.manifest.parent
    records=read_csv(args.manifest)
    if args.domain=="archive" and (base/"SYNTHETIC_DEMO.txt").exists():
        raise ValueError("demo marker found in archive input")
    validate_register(records,args.domain,base)
    ann_path=args.instances or base/"instances.csv"
    known={r["image_id"] for r in records}
    annotations={}
    seen_instances=set()
    if ann_path.exists():
        for obj in read_csv(ann_path):
            if obj["image_id"] not in known:
                raise ValueError("annotation references unknown image")
            key=(obj["image_id"],obj["instance_id"].strip())
            if not key[1] or key in seen_instances:
                raise ValueError("duplicate or empty instance identifier within image")
            seen_instances.add(key)
            cx,cy,radius=(float(obj[q]) for q in ("cx_px","cy_px","radius_px"))
            x0,y0,x1,y1=(int(obj[q]) for q in ("x_min","y_min","x_max","y_max"))
            if (not np.isfinite([cx,cy,radius]).all() or radius<=0 or min(x0,y0)<0
                    or not x0<=cx<x1 or not y0<=cy<y1):
                raise ValueError("invalid instance centre, radius or bounds")
            annotations.setdefault(obj["image_id"],[]).append(obj)
    elif args.instances is not None or "paste" in args.variants:
        raise ValueError("instances.csv needed for explicit input / donor templates")
    region_set=set(args.regions or [])
    backgrounds=[r for r in records if r["split"]=="train" and r["normal_reviewed"]=="1"
                 and (not region_set or r["region"] in region_set)]
    if not backgrounds:
        raise ValueError("no train source with approved normal region")
    donors=collect_donors(base,records,annotations) if "paste" in args.variants else []
    if "paste" in args.variants and not donors:
        raise ValueError("no eligible isolated positive train donor; supply a reviewable donor or use --variants physics")
    recipes=json.loads(args.recipes.read_text(encoding="utf-8")) if args.recipes else DEFAULT_RECIPES
    if not isinstance(recipes,list) or not recipes:
        raise ValueError("recipes must be a nonempty JSON array")
    allowed={"kind","name","region","center_xy","pores","radius_px","aspect_xy","aspect_z","spacing_ratio",
             "angle_deg","depth_gap_px","n_cluster","wall_bounds_px","series_id","target_cnr","sigma_px","bg_sigma","noise_scale","reference_chord_px","relative_gain_per_px"}
    for recipe in recipes:
        if not isinstance(recipe,dict) or "kind" not in recipe or set(recipe)-allowed:
            raise ValueError(f"unknown or missing recipe fields: {recipe}")
    for d in ["images","roi","layers"]:
        (out/d).mkdir()
    result=[]; gt=[]; logs=[]
    region_names={r["region"] for r in backgrounds}
    if any(s.get("region") and s["region"] not in region_names for s in recipes):
        raise ValueError("a recipe requests a region with no eligible train background")
    for bi,rec in enumerate(backgrounds):
        img,roi=pixels(base,rec)
        for obj in annotations.get(rec["image_id"],[]):
            xmin,ymin,xmax,ymax=(int(obj[q]) for q in ("x_min","y_min","x_max","y_max"))
            if xmax>img.shape[1] or ymax>img.shape[0]:
                raise ValueError("annotated box exceeds image bounds")
            if roi[ymin:ymax,xmin:xmax].any():
                raise ValueError("reference pore box intersects a reviewed-normal ROI")
        usable=[s for s in recipes if s.get("region",rec["region"])==rec["region"]]
        if not usable:
            continue
        for rep in range(args.per_background or len(usable)):
            config=usable[rep%len(usable)]
            seed=int(np.random.SeedSequence([args.seed,bi,rep]).generate_state(1)[0])
            rng=np.random.default_rng(seed)
            geom_seed=seed
            if "series_id" in config:
                code=int.from_bytes(hashlib.sha256(str(config["series_id"]).encode()).digest()[:4],"little")
                geom_seed=int(np.random.SeedSequence([args.seed,bi,code,rep//len(usable)]).generate_state(1)[0])
            geom_rng=np.random.default_rng(geom_seed)
            x0,y0=random_patch(roi,args.patch_size,geom_rng)
            size=args.patch_size
            recipe=materialize_recipe(config,size,geom_rng)
            bg=img[y0:y0+size,x0:x0+size]
            pores=make_pores(recipe,size,geom_seed)
            if args.mode=="calibrated":
                if rec["polarity"]!="1" or not rec.get("calibration_ref","").strip():
                    raise ValueError("calibrated mode needs positive linear primary intensity and calibration_ref")
                if "wall_bounds_px" not in recipe:
                    raise ValueError("calibrated insertion needs slab depth bounds in square object-plane pixel units")
                calibration={"pixel_pitch_mm":float(rec["pixel_pitch_mm"]),"delta_mu_per_mm":float(rec["delta_mu_per_mm"])}
            else:
                calibration={}
            sign=int(rec["polarity"])
            more={k:recipe[k] for k in ("bg_sigma","reference_chord_px","relative_gain_per_px") if k in recipe}
            rendered=render(bg,pores,mode=args.mode,target_cnr=float(recipe.get("target_cnr",2.0)),
                sigma_px=float(recipe.get("sigma_px",1.0)),polarity=sign,supersample=args.supersample,
                valid_mask=np.ones_like(bg,dtype=bool),placement_mask=np.ones_like(bg,dtype=bool),
                noise_scale=float(recipe.get("noise_scale",0.0)),seed=seed,wall_bounds_px=recipe.get("wall_bounds_px"),
                **calibration,**more)
            if rendered["meta"]["volume_overlap_detected"]:
                raise ValueError("distinct pore targets intersect in 3D; increase their depth separation")

            # Ensure at least four PSF standard deviations of margin around all object support.
            halo=int(np.ceil(4*float(recipe.get("sigma_px",1.0))))+1
            if any(min(p.x,p.y,size-1-p.x,size-1-p.y)<max(p.a,p.b)+halo for p in pores):
                raise ValueError("geometry or blur support exceeds reviewed crop; enlarge patch or adjust recipe")
            pair=f"A{bi:04d}_{rep:03d}"
            np.savez_compressed(out/"layers"/(pair+".npz"),background=bg.astype("f4"),
                thickness_px=rendered["thickness_px"].astype("f4"),expected_delta=rendered["expected_delta"].astype("f4"),
                occupancy=rendered["occupancy"].astype("f4"),instance_masks=rendered["instance_masks"])
            mask_path="roi/"+pair+".png"
            Image.fromarray(np.full(bg.shape,255,np.uint8)).save(out/mask_path)
            meta=rendered["meta"]
            peak=float(np.max(np.abs(rendered["expected_delta"])))
            for variant in args.variants:
                image_id=pair+"_"+variant
                if variant=="physics":
                    output,used=rendered["image"],[]
                else:
                    output,used=ordinary_paste(bg,pores,donors,rng,peak,sign)
                outpath="images/"+image_id+".png"
                write_image(out/outpath,output,int(rec["white_level"]))
                row={**rec,"variant":variant,"image_id":image_id,"image_path":outpath,"roi_path":mask_path,
                     "normal_reviewed":"0","parent_image_id":rec["image_id"],"pair_id":pair}
                result.append({k:row.get(k,"") for k in RECORD})
                changed_px=int(np.count_nonzero(np.rint(output*int(rec["white_level"]))!=np.rint(bg*int(rec["white_level"]))))
                if changed_px and pores and meta["realized_peak_cnr"] is None:
                    raise ValueError("indeterminate CNR: supply an independently estimated bg_sigma")
                for ki,(member,p) in enumerate(zip(rendered["instance_masks"],pores) if changed_px else []):
                    ys,xs=np.where(member)
                    if not len(xs):
                        raise ValueError("pore has no sampled support")
                    # A generated scene's CNR includes projected overlaps. It is not an independently measured individual CNR.
                    est=float(meta["realized_peak_cnr"])
                    gt.append(dict(image_id=image_id,instance_id=str(ki+1),cx_px=p.x,cy_px=p.y,radius_px=np.sqrt(p.a*p.b),
                                x_min=xs.min(),x_max=xs.max()+1,y_min=ys.min(),y_max=ys.max()+1,
                                cluster_id=pair if len(pores)>1 else "",cnr=est,weak=int(est<=2.5),
                                cnr_basis="physics_scene_peak_proxy"))
                logs.append(dict(image_id=image_id,parent_image_id=rec["image_id"],workpiece_id=rec["workpiece_id"],
                      film_id=rec["film_id"],region=rec["region"],split="train",domain=args.domain,variant=variant,
                      recipe=recipe,pair_id=pair,seed=seed,geometry_seed=geom_seed,crop_xywh=[x0,y0,size,size],pores=[asdict(p) for p in pores],
                      changed_pixels_after_quantization=changed_px,baseline_donors=used,physics_meta=meta,layer_path="layers/"+pair+".npz",
                      paired_layers="physics model: geometric templates are approximate labels for warped paste"))
    if not result:
        raise ValueError("no generated records")
    write_csv(out/"records.csv",RECORD,result); write_csv(out/"instances.csv",INSTANCE,gt)
    def encode(v):
        if isinstance(v,np.ndarray):
            return v.tolist()
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    with (out/"scenes.jsonl").open("w",encoding="utf-8") as f:
        for item in logs:
            f.write(json.dumps(item,ensure_ascii=False,default=encode,allow_nan=False)+"\n")
    protocol=dict(domain=args.domain,source_register_sha256=digest_file(args.manifest),seed=args.seed,
       input_annotations_sha256=digest_file(ann_path) if ann_path.is_file() else None,
       recipes=recipes,supersample=args.supersample,mode=args.mode,patch_size=args.patch_size,
       variants=args.variants,eligible_training_backgrounds=len(backgrounds),eligible_training_donors=len(donors),
       output_records=len(result),paired_scenes=len({r["pair_id"] for r in result}))
    (out/"generation.json").write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="cmd",required=True)
    d=subs.add_parser("demo");d.add_argument("--seed",type=int,default=41)
    g=subs.add_parser("generate");g.add_argument("--seed",type=int,default=42)
    for sub in (d,g):
        sub.add_argument("--out",type=Path,required=True)
    g.add_argument("--manifest",type=Path,required=True)
    g.add_argument("--instances",type=Path)
    g.add_argument("--domain",choices=["demo","archive"],required=True)
    g.add_argument("--recipes",type=Path)
    g.add_argument("--per-background",type=int,help="cycle eligible recipes N times per background (default once each)")
    g.add_argument("--patch-size",type=int,default=96)
    g.add_argument("--supersample",type=int,default=3)
    g.add_argument("--regions",nargs="+",help="approved named ROI regions to select")
    g.add_argument("--variants",nargs="+",choices=["physics","paste"],default=["physics","paste"])
    g.add_argument("--mode",choices=["relative","calibrated"],default="relative")
    args=parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    if args.seed<0:
        parser.error("seed must be nonnegative")
    if args.cmd=="generate" and (args.patch_size<8 or (args.per_background is not None and args.per_background<1)
            or len(set(args.variants))!=len(args.variants)):
        parser.error("invalid patch, replicate count or duplicate variant")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as dest:
        fresh=Path(dest)/"result";fresh.mkdir()
        if args.cmd=="demo":
            demo(fresh,args.seed)
        else:
            make_dataset(args,fresh)
        fresh.rename(args.out)
    print("Wrote",args.out)

if __name__=="__main__":
    main()
