"""Frozen near-pair evaluation on matched native images. All distances are native pixels."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment

KIT = Path(__file__).resolve().parent
SEEDS = (42, 142, 242)
ARMS = ("N15", "N60")
CLUE_Z = 1.0

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    require(len(rows)>0, f"No rows: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def save_json(path, d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")

def quantile(values, q=0.5):
    return float(np.quantile(values,q))

def load_conditions(panel):
    cond=read_csv(panel/"conditions.csv")
    for c in cond:
        for k in ("ratio","psf","x1","y1","x2","y2","cx","cy","radius","wide_a","wide_b","angle_deg"):
            c[k]=float(c[k])
        c["polarity"]=int(c["polarity"])
        c["reused_pair"]=int(c["reused_pair"])
        require(c["radius"]>0 and c["polarity"] in (-1,1),"Invalid geometry or polarity")
        dist=np.hypot(c["x2"]-c["x1"],c["y2"]-c["y1"])
        require(np.isclose(dist,2*c["radius"]*c["ratio"]),"Spacing/diameter mismatch")
        require(np.allclose([(c["x1"]+c["x2"])/2,(c["y1"]+c["y2"])/2],[c["cx"],c["cy"]]),"Midpoint mismatch")
    grids={(c["ratio"],c["psf"]) for c in cond}
    blocks={c["block_id"] for c in cond}
    require(len(cond)==len(grids)*len(blocks) and len({(c["block_id"],c["ratio"],c["psf"]) for c in cond})==len(cond),"Incomplete paired grid")
    require(len({c["pair_id"] for c in cond})==len(cond),"Duplicate pair image")
    return cond

def sample(image, xs, ys):
    require(min(xs)>=0 and max(xs)<=image.shape[1]-1 and min(ys)>=0 and max(ys)<=image.shape[0]-1,"Point outside image")
    return map_coordinates(image, np.array([ys,xs]),order=1,prefilter=False,mode="nearest")

def noise_scale(blank,c):
    # Same region for every condition of a block. Remove slow weld background slope.
    rad=c["radius"]; inner=max(8.,4*rad); outer=inner+max(5.,2*rad)
    yy,xx=np.indices(blank.shape); xx=xx-c["cx"]; yy=yy-c["cy"]
    distance=xx*xx+yy*yy
    mask=(distance>=inner*inner)&(distance<=outer*outer)
    require(mask.sum()>=60,"Too few annulus pixels")
    design=np.column_stack([np.ones(mask.sum()),xx[mask],yy[mask]])
    beta=np.linalg.lstsq(design,blank[mask],rcond=None)[0]
    residual=blank[mask]-design@beta
    sigma=1.4826*np.median(np.abs(residual-np.median(residual)))
    require(np.isfinite(sigma) and sigma>0,"Noise scale unmeasurable")
    return float(sigma),int(mask.sum())

def measure(panel,cond):
    paths={r["image_id"]:r["image_path"] for r in read_csv(panel/"records.csv")}
    image_hash={r["image_id"]:r["sha256"] for r in read_csv(panel/"image_manifest.csv")}
    require(set(paths)==set(image_hash),"Unregistered image source")
    checked=set()
    @lru_cache(maxsize=48)
    def image(i):
        if i not in checked:
            require(sha(panel/paths[i])==image_hash[i],"Changed source image: "+i)
            checked.add(i)
        with Image.open(panel/paths[i]) as source:
            a=np.asarray(source,dtype=float)
        require(a.ndim==2 and np.isfinite(a).all(),"Invalid grayscale image")
        return a
    noise={}
    result=[]
    for c in cond:
        key=(c["blank_id"],c["cx"],c["cy"],c["radius"])
        blank=image(c["blank_id"])
        if key not in noise:
            noise[key]=noise_scale(blank,c)
        sigma,ring_pixels=noise[key]
        xs=[c["x1"],c["cx"],c["x2"]];ys=[c["y1"],c["cy"],c["y2"]]
        direction=c["polarity"]
        ab=sample(blank,xs,ys)*direction
        pair_img=image(c["pair_id"]);wide_img=image(c["wide_id"])
        ap=sample(pair_img,xs,ys)*direction
        aw=sample(wide_img,xs,ys)*direction
        def dip(v):
            return float(min(v[0],v[2])-v[1])
        # At both true centers, compare the rendered image to its identical-background blank.
        change=ap-ab
        contrast=float(min(change[0],change[2]))
        raw=dip(ap)
        row={k:c[k] for k in ("group_id","block_id","pair_id","blank_id","wide_id","ratio","psf","polarity","radius","reused_pair")}
        row.update(bg_sigma_dn=sigma,noise_ring_pixels=ring_pixels,left_dn=float(ap[0]*direction),
                   midpoint_dn=float(ap[1]*direction),right_dn=float(ap[2]*direction),
                   raw_dip_dn=raw,raw_dip_z=raw/sigma,blank_dip_z=dip(ab)/sigma,
                   wide_dip_z=dip(aw)/sigma,paired_dip_z=dip(change)/sigma,
                   left_contrast_dn=float(change[0]),right_contrast_dn=float(change[2]),
                   paired_contrast_dn=contrast,paired_contrast_z=contrast/sigma,
                   wide_mid_contrast_dn=float(aw[1]-ab[1]),clue=int(raw/sigma>=CLUE_Z),
                   pair_wide_same_pixels=int(np.array_equal(pair_img,wide_img)),
                   specific_clue=int(raw/sigma>=CLUE_Z and dip(aw)/sigma<CLUE_Z and dip(ab)/sigma<CLUE_Z))
        result.append(row)
    return result

def cells(rows):
    out=defaultdict(list)
    for r in rows:
        out[r["ratio"],r["psf"]].append(r)
    return sorted(out.items())

def image_summary(measured):
    results=[]
    for (ratio,psf),g in cells(measured):
        row=dict(ratio=ratio,psf=psf,n=len(g),backgrounds=len({r["group_id"] for r in g}),
                 specific_clue_n=sum(r["specific_clue"] for r in g),same_pixels_n=sum(r["pair_wide_same_pixels"] for r in g),
                 clue_n=sum(r["clue"] for r in g),blank_clue_n=sum(r["blank_dip_z"]>=CLUE_Z for r in g),
                 wide_clue_n=sum(r["wide_dip_z"]>=CLUE_Z for r in g))
        for k in ("raw_dip_z","raw_dip_dn","paired_dip_z","blank_dip_z","wide_dip_z","paired_contrast_dn","paired_contrast_z","bg_sigma_dn"):
            row[k+"_median"]=quantile([r[k] for r in g])
        row["raw_dip_z_q25"],row["raw_dip_z_q75"]=[quantile([r["raw_dip_z"] for r in g],q) for q in (.25,.75)]
        results.append(row)
    return results

def candidates(data,i,threshold):
    b=np.asarray(data[i+"__boxes"],dtype=np.float64)
    s=np.asarray(data[i+"__scores"],dtype=np.float64)
    require(s.ndim==1 and b.shape==(len(s),4) and np.isfinite(s).all() and np.isfinite(b).all(),"Invalid predictions: "+i)
    indices=np.flatnonzero((b[:,2]>b[:,0]) & (b[:,3]>b[:,1]))
    indices=indices[np.argsort(-s[indices],kind="stable")]
    chosen=indices[s[indices]>=threshold]
    return (b[chosen,:2]+b[chosen,2:]-1)/2

def match(xy,c):
    # Identical cardinality/distance cost and half-open box center to N60 S42 evaluate_n60.match.
    sites=np.array([[c["x1"],c["y1"]],[c["x2"],c["y2"]]])
    d=np.linalg.norm(sites[:,None,:]-xy[None,:,:],axis=2)/c["radius"]
    cost=np.full((2,len(xy)+2),3.0)
    cost[:,:len(xy)]=np.where(d<=1.,d,6.)
    rows,cols=linear_sum_assignment(cost)
    answer=[None,None]
    for i,j in zip(rows,cols):
        if j<len(xy):
            require(d[i,j]<=1.,"Forbidden match")
            answer[i]=int(j)+1
    return answer

def score_model(folder,cond,measured,arm,seed,reg,partial):
    identity=json.loads((folder/"identity.json").read_bytes())
    th=float(reg["threshold"])
    require(identity["threshold"]==th and identity["model_sha256"]==reg["model_sha256"],f"{arm}/{seed}: locked score/checkpoint mismatch")
    require(identity["status"] in (("partial","complete") if partial else ("complete",)),"Predictions incomplete")
    path=folder/"predictions.npz"
    require(sha(path)==identity["prediction_sha256"],f"{arm}/{seed}: prediction hash mismatch")
    with np.load(path,allow_pickle=False) as data:
        keys={k[:-7] for k in data.files if k.endswith("__boxes")}
        require(set(data.files)=={i+t for i in keys for t in ("__boxes","__scores")},"NPZ keys")
        expected={c[k] for c in cond for k in ("pair_id","wide_id","blank_id")}
        require(keys.issubset(expected) and len(keys)==identity["n_images"],"Prediction identity mismatch")
        if not partial or identity["status"]=="complete":
            require(keys==expected,"Unscored conditions")
        xy={i:candidates(data,i,th) for i in keys}
    rows=[]
    for c,im in zip(cond,measured):
        r={k:im[k] for k in ("group_id","block_id","pair_id","wide_id","blank_id","ratio","psf","reused_pair","clue","specific_clue","pair_wide_same_pixels","raw_dip_z")}
        r.update(arm=arm,seed=seed,threshold=th,hit_count=None,left_rank=None,right_rank=None,wide_near_count=None,
                 wide_split=None,wide_two_sites=None,blank_fp=None)
        if c["pair_id"] in xy:
            matches=match(xy[c["pair_id"]],c)
            r.update(left_rank=matches[0],right_rank=matches[1],hit_count=sum(j is not None for j in matches))
        if c["wide_id"] in xy:
            wxy=xy[c["wide_id"]]
            num=int(np.sum(np.linalg.norm(wxy-np.array([c["cx"],c["cy"]]),axis=1)<=3*c["radius"]))
            r.update(wide_near_count=num,wide_split=int(num>=2),
                     wide_two_sites=int(all(j is not None for j in match(wxy,c))))
        if c["blank_id"] in xy:
            r["blank_fp"]=len(xy[c["blank_id"]])
        rows.append(r)
    counts=[]
    for (ratio,psf),g in cells(rows):
        detected=[r for r in g if r["hit_count"] is not None]
        with_clue=[r for r in detected if r["clue"]]
        wide=[r for r in g if r["wide_split"] is not None]
        blanks={r["blank_id"]:r["blank_fp"] for r in g if r["blank_fp"] is not None}
        n=len(blanks);false=sum(blanks.values())
        count=dict(ratio=ratio,psf=psf,arm=arm,seed=seed,threshold=th,pair_n=len(detected),
                   pair_two=sum(r["hit_count"]==2 for r in detected),pair_one=sum(r["hit_count"]==1 for r in detected),
                   pair_none=sum(r["hit_count"]==0 for r in detected),clue_n=len(with_clue),
                   clue_two=sum(r["hit_count"]==2 for r in with_clue),clue_one=sum(r["hit_count"]==1 for r in with_clue),
                   clue_none=sum(r["hit_count"]==0 for r in with_clue),wide_n=len(wide),
                   wide_split=sum(r["wide_split"] for r in wide),wide_two_sites=sum(r["wide_two_sites"] for r in wide),
                   blank_n=n,blank_fp=false,fp_per_blank=false/n if n else None)
        clean=[r for r in detected if r["specific_clue"]]
        count.update(specific_clue_n=len(clean),specific_clue_two=sum(r["hit_count"]==2 for r in clean),
                     specific_clue_one=sum(r["hit_count"]==1 for r in clean),specific_clue_none=sum(r["hit_count"]==0 for r in clean))
        counts.append(count)
    return counts,rows

def display(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"

def mean_rows(metrics):
    means=[]
    for (ratio,psf),cell in cells(metrics):
        for arm in ARMS:
            group=[r for r in cell if r["arm"]==arm]
            require({r["seed"] for r in group}==set(SEEDS) and len(group)==3,"Incomplete seed comparison")
            m=dict(ratio=ratio,psf=psf,arm=arm)
            for k in ("pair_n","clue_n","specific_clue_n","wide_n","blank_n"):
                require(len({r[k] for r in group})==1,"Seed-specific sample denominators")
                m[k]=group[0][k]
            for k in ("pair_two","pair_one","pair_none","clue_two","clue_one","clue_none","specific_clue_two","specific_clue_one","specific_clue_none","wide_split","wide_two_sites","blank_fp","fp_per_blank"):
                m[k]=None if group[0][k] is None else float(np.mean([r[k] for r in group]))
            means.append(m)
    return means

def format_count(r, num, den):
    if not r[den]:
        return "—（0例）"
    v=r[num]
    s=f"{v:.2f}" if isinstance(v,float) else str(v)
    return s+"/"+str(r[den])

def report(images,metrics,means,partial):
    title="# 孔间距与成像模糊对近邻双孔定位的影响"
    summary=["同一模拟背景、噪声和锚点上的配对实验。N15 为主基线，N60 为背景多样性对照；种子 42、142、242 各沿用其锁定的开发阈值。"]
    if not metrics:
        summary.append("当前仅含图像测量，冻结模型前向结果待补。")
    elif partial:
        summary.append("模型结果来自已归档输入完全相同的子集。不同格的可复用双孔来自不同锚点。宽单孔的可复用预测来自与历史双孔像素一致的少量图，不能代表全部宽单孔。完整受控比较以全体配对结果为准。")
    out=[title,"",*summary,"","## 原始灰度图的双孔线索","",
         "双孔位置由真值给出，在两个孔心及其连线中点双线性取样，按插入信号的明暗极性统一方向。较弱孔心与中点之差记为凹谷深度，正数表示中点低于两个孔心。噪声尺度取同背景空白图的局部环带，拟合平面后使用 1.4826 × 残差中位绝对偏差。环带内径为 max(8 px, 4r)，宽度为 max(5 px, 2r)，r 为原孔半径。按每例自身噪声归一化后再跨例汇总。","",
         "原图凹谷深度达到一个局部噪声尺度记为有线索。该判据描述已知位置的局部灰度，背景噪声也可能产生同形起伏。对照通过指双孔原片有线索，而同位空白和宽单孔均低于此界值。每个孔心的实测对比度取渲染图与其配对空白图同坐标的极性校正灰度差，表中汇总两个孔心中的较小值。所有灰度均在输入放大前的 8 位原图上测量。","",
         "| 间距/孔径 | 模糊 σ（px） | 凹谷/噪声中位数 [Q1, Q3] | 较弱孔心对比度中位数（灰度级；噪声倍数） | 双孔有线索 | 同位空白有线索 | 同位宽单孔有线索 | 对照通过 | 双孔与宽单孔像素完全相同 |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in images:
        values=[m["ratio"],m["psf"],f"{m['raw_dip_z_median']:.2f} [{m['raw_dip_z_q25']:.2f}, {m['raw_dip_z_q75']:.2f}]",
                f"{m['paired_contrast_dn_median']:.2f}；{m['paired_contrast_z_median']:.2f}"]
        values+= [format_count(m,k,"n") for k in ("clue_n","blank_clue_n","wide_clue_n","specific_clue_n","same_pixels_n")]
        out.append("| "+" | ".join(map(str,values))+" |")
    if not metrics:
        return "\n".join(out)+"\n"
    out+=["","## 模型定位、误拆及实际空白误报","",
          "双孔按阈值后的候选中心做同图一对一匹配，在各自一个等效半径内首先最大化匹配数，再最小化标准化距离。宽单孔误拆沿用项目的局部重复报警口径，单孔中点半径 1.5 倍原孔径内有至少两个不同过阈值框即计一组，可能包含邻近背景误报。逐条件表另记两个虚拟孔位都获独立匹配的宽单孔组数。空白只按不同图像 ID 计数，九格复用同一组空白，不能跨格累加。","",
          "三个种子评估相同的锚点。下表的模型列报告三个种子计数的均值，分母为该格实际可评的独立图像或配对区组数。原片的线索指标使用全部区组，涉及框的指标使用有对应冻结预测的区组。每种子阈值、原始分子分母和额外宽单孔指标保存在 metrics.csv。","",
          "| 间距/孔径 | 模糊 σ | 训练背景 | 原片凹谷/噪声中位数 | 完整双孔 | 宽单孔误拆 | 空白误报框/空白图数 | 误报/空白图 | 有线索且恰定位1孔 | 有线索但0孔 | 对照通过且恰定位1孔 |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    img={(r["ratio"],r["psf"]):r for r in images}
    for m in means:
        values=[m["ratio"],m["psf"],m["arm"],display(img[m["ratio"],m["psf"]]["raw_dip_z_median"]),
                format_count(m,"pair_two","pair_n"),format_count(m,"wide_split","wide_n"),
                format_count(m,"blank_fp","blank_n"),display(m["fp_per_blank"],3),
                format_count(m,"clue_one","clue_n"),format_count(m,"clue_none","clue_n"),
                format_count(m,"specific_clue_one","specific_clue_n")]
        out.append("| "+" | ".join(map(str,values))+" |")
    out+=["","## 图像有线索但仅定位一孔的条件","",
          "以下按恰好定位一个孔的实际例数排序。括号中的分母仅计该格模型评估过、且原片满足预设凹谷条件的区组。0 孔及 2 孔在 metrics.csv 单列。"]
    for arm in ARMS:
        subset=[r for r in means if r["arm"]==arm and r["clue_n"]]
        subset.sort(key=lambda r:(-r["clue_one"],-r["clue_one"]/r["clue_n"],r["ratio"],r["psf"]))
        positive=[r for r in subset if r["clue_one"]>0]
        if positive:
            best=[r for r in positive if np.isclose(r["clue_one"],positive[0]["clue_one"])]
            desc="、".join(f"间距 {r['ratio']:.2f}、σ={r['psf']:.1f}（平均 {r['clue_one']:.2f}/{r['clue_n']}）" for r in best)
            out+=["",f"{arm} 仅定位一孔的例数最多见于{desc}。"]
        else:
            out+=["",f"{arm} 在已评估的有线索区组中无恰好定位一孔的观察，具体分母见表。"]
        clean=[r for r in means if r["arm"]==arm and r["specific_clue_n"] and r["specific_clue_one"]>0]
        if clean:
            desc="、".join(f"{r['ratio']:.2f} × {r['psf']:.1f}（{r['specific_clue_one']:.2f}/{r['specific_clue_n']}）" for r in clean)
            out.append("同位宽单孔及空白对照均通过时，仍出现恰定位一孔的条件为 "+desc+"。")
    if not partial:
        out+=["","## 间距与模糊的联合变化","",
              "采用完整配对区组，比较间距从最小档增至最大档时，清晰端与模糊端各多完整定位多少组。同一批背景的多个锚点相关，三个种子的差值按原分母描述。"]
        rs=sorted({m["ratio"] for m in means}); ps=sorted({m["psf"] for m in means})
        for arm in ARMS:
            for seed in (*SEEDS,"均值"):
                subset=[m for m in (means if seed=="均值" else metrics) if m["arm"]==arm and (seed=="均值" or m["seed"]==seed)]
                lookup={(m["ratio"],m["psf"]):m for m in subset}
                ds=[lookup[(rs[-1],p)]["pair_two"]-lookup[(rs[0],p)]["pair_two"] for p in [ps[0],ps[-1]]]
                out+=["",f"{arm} 种子{seed}，间距由 {rs[0]} 增至 {rs[-1]}，完整定位数在 σ={ps[0]} 时变化 {ds[0]:+.2f} 组，在 σ={ps[-1]} 时变化 {ds[1]:+.2f} 组；模糊端减清晰端的两项变化之差为 {ds[1]-ds[0]:+.2f} 组。"]
    else:
        out+=["","部分格的归档锚点很少，各格组成不相同。完整的同区组间距 × 模糊交互需等待缺失原片完成冻结前向。"]
    return "\n".join(out)+"\n"

def run(panel,out,predictions=None,partial=False):
    require(panel.is_dir(),"Missing panel")
    lock_hash=sha(panel/"lock.json")
    lock=json.loads((panel/"lock.json").read_bytes())
    for rel,h in lock["files"].items():
        require(sha(panel/rel)==h,"Unexpected panel file: "+rel)
    cond=load_conditions(panel)
    measured=measure(panel,cond)
    im=image_summary(measured)
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"image_cases.csv",measured)
    write_csv(out/"image_metrics.csv",im)
    metrics=[]; means=[];all_rows=[]
    if predictions is not None:
        reg=json.loads((KIT/"model_registry.json").read_bytes())
        require(reg["panel_sha256"]==lock_hash,"Wrong registered panel")
        for arm in ARMS:
            for seed in SEEDS:
                folder=predictions/arm/f"S{seed}"
                model=reg["models"][arm][str(seed)]
                identity=json.loads((folder/"identity.json").read_bytes())
                require(identity["panel_sha256"]==lock_hash,"Predictions refer to different panel")
                m,r=score_model(folder,cond,measured,arm,seed,model,partial)
                metrics.extend(m);all_rows.extend(r)
        means=mean_rows(metrics)
        write_csv(out/"metrics.csv",metrics)
        write_csv(out/"model_means.csv",means)
        write_csv(out/"case_scores.csv",all_rows)
    status="image_only" if predictions is None else ("archive_subset" if partial else "frozen_panel_complete")
    (out/"results_zh.md").write_text(report(im,metrics,means,partial),encoding="utf8")
    save_json(out/"summary.json",dict(status=status,panel_sha256=lock_hash,conditions=len(im),
              blocks_per_cell=im[0]["n"],backgrounds=im[0]["backgrounds"],arms=ARMS if predictions else [],
              seeds=SEEDS if predictions else [],models=len(metrics)//len(im),clue_z=CLUE_Z,measurements=im,
              means=means,per_model=metrics))
    print(status, out/"results_zh.md",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,default=KIT/"panel")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--partial",action="store_true",help="Report only previously archived predictions; keep unavailable denominators explicit")
    args=p.parse_args()
    run(args.panel.resolve(),args.out.resolve(),args.predictions,args.partial)
