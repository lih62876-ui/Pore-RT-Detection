"""Four-arm per-pore attribution at the frozen thresholds. No tuning on strata."""
from pathlib import Path
import argparse
import sys
import numpy as np

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT / "frozen"))
from evaluate_e import read, rows, write_rows, sha, need
from aggregate_e import SEEDS, BOOT_SEED, BOOT

ARMS = ("B", "C", "E1", "F")
CONTRASTS = {"C-B": (-1, 1, 0, 0), "E1-B": (-1, 0, 1, 0), "F-C": (0, -1, 0, 1),
             "F-E1": (0, 0, -1, 1), "F-B": (-1, 0, 0, 1), "Interaction": (1, -1, -1, 1)}
AXES = {"diameter_group": "等效孔径", "cnr_bin": "实测局部 CNR",
        "spacing_stratum": "几何布局", "blur_sigma_px": "模糊 σ"}
LABEL = {"D<=4": "≤4 px", "4<D<=8": "4–8 px（不含 4）", "D>8": ">8 px",
         "weak <0.5": "弱孔且 CNR < 0.5", "weak >=0.5": "弱孔且 CNR ≥ 0.5",
         "nonweak <1.5": "非弱孔且 CNR < 1.5", "nonweak >=1.5": "非弱孔且 CNR ≥ 1.5",
         "unknown": "未测得", "cluster3": "三孔组", "cluster5": "五孔组", "single": "单孔",
         **{f"pair_{d:.2f}D": f"双孔 {d:.2f}D" for d in (0.55,0.85,1.1,1.55)}}


def merge(out):
    paired = []
    frozen_ids = None
    for seed in SEEDS:
        table = {}
        for a in ARMS:
            dest = ((out / a / f"S{seed}") if a == "F" else (KIT / "history" / f"S{seed}" / a)) / "Evaluation"
            reg = read(dest / "calibration.json")
            need(reg["csv_hashes"]["pore420.csv"] == sha(dest / "pore420.csv"), "Changed per-pore input")
            need(int(reg["seed"]) == seed and a in reg["models"], "Source identity mismatch")
            data = rows(dest / "pore420.csv")
            ids = {(r["image_id"], r["instance_id"]) for r in data}
            if frozen_ids is None:
                frozen_ids = ids
            need(len(data) == len(ids) == 420 and ids == frozen_ids, "Unpaired development pore IDs")
            need(sum(int(r[a+"_hit"]) for r in data) == sum(int(r[a+"_tp"]) for r in rows(dest/"dev_films.csv")),
                 "Incorrect per-pore total")
            for r in data:
                key = (r["image_id"], r["instance_id"])
                meta = {k: v for k, v in r.items() if not k.startswith(a+"_")}
                g = table.setdefault(key, {"seed": seed, **meta})
                need(all(g[k] == v for k,v in meta.items()), "Conflicting pore metadata at " + str(key))
                g.update({k: v for k, v in r.items() if k.startswith(a+"_")})
        for key in sorted(table):
            r = table[key]
            d = float(r["diameter_px"])
            r["diameter_group"] = "D<=4" if d <= 4 else "4<D<=8" if d <= 8 else "D>8"
            for a in ("B", "C", "E1"):
                delta = int(r["F_hit"]) - int(r[a+"_hit"])
                r["F_vs_"+a] = "新增" if delta > 0 else "丢失" if delta < 0 else ("双方命中" if int(r["F_hit"]) else "双方未命中")
            paired.append(r)
    return paired


def stats(paired, dest):
    n = 420
    ref = paired[:n]
    for j in range(1,len(SEEDS)):
        for r1,r2 in zip(ref,paired[n*j:n*(j+1)],strict=True):
            need(all(r1[k] == r2[k] for k in ["image_id","instance_id","group_id","weak","cnr",*AXES]),
                 "Pore ID or stratum changed across seeds")
    backgrounds = sorted({r["group_id"] for r in ref})
    need(len(backgrounds) == 20, "Development backgrounds changed")
    # Same multinomial draws as aggregate_e and analyse.py, with a common draw across all axes.
    rng = np.random.default_rng(BOOT_SEED)
    rng.multinomial(40, np.full(40,1/40), size=BOOT)
    draws = rng.multinomial(20, np.full(20,1/20), size=BOOT).astype(float)
    bg_index = np.array([backgrounds.index(r["group_id"]) for r in ref])
    hits = np.array([[int(r[a+"_hit"]) for a in ARMS] for r in paired],dtype=int).reshape(3,n,4)
    groups, by_seed, intervals = [], [], []
    for axis in AXES:
        for name in sorted({r[axis] for r in ref}):
            for target in ("all", "weak"):
                mask = np.array([r[axis]==name and (target=="all" or r["weak"]=="1") for r in ref])
                idx = np.flatnonzero(mask)
                count = len(idx)
                if count == 0:
                    continue
                sparse = np.eye(20)[bg_index[idx]]
                ns = sparse.sum(0)
                totals = hits[:,idx,:].sum(1)
                meta = dict(axis=axis,stratum=name,cohort=target,pores=count,backgrounds=int(np.sum(ns>0)),
                            weak=sum(ref[i]["weak"]=="1" for i in idx),
                            unknown=sum(ref[i]["weak"]=="" for i in idx))
                raw = {}
                for i,a in enumerate(ARMS):
                    raw[a+"_mean_hits"] = float(totals[:,i].mean())
                    raw[a+"_recall"] = float(totals[:,i].mean()/count)
                    raw[a+"_recall_sd"] = float(totals[:,i].std(ddof=1)/count)
                raw["F_minus_B_mean_hits"] = float((totals[:,3]-totals[:,0]).mean())
                groups.append(dict(meta, **raw))
                for j,s in enumerate(SEEDS):
                    record = dict(meta, seed=s)
                    for i,a in enumerate(ARMS):
                        record[a+"_hits"] = int(totals[j,i])
                        record[a+"_recall"] = float(totals[j,i]/count)
                        if a!="F":
                            change = hits[j,idx,3]-hits[j,idx,i]
                            record["F_vs_"+a+"_gained"] = int((change>0).sum())
                            record["F_vs_"+a+"_lost"] = int((change<0).sum())
                    for label,coeff in CONTRASTS.items():
                        record[label] = float(totals[j] @ coeff/count)
                    by_seed.append(record)
                # Denominators are common to all arms and seeds. Average the three numerators
                # per background, then divide by the full reweighted pore count in each draw.
                h = sparse.T @ hits[:,idx,:].mean(0)
                den = draws @ ns
                valid = den>0
                boot = (draws @ h)[valid,:]/den[valid,None]
                for label,coeff in {**dict(zip(ARMS,np.eye(4))), **CONTRASTS}.items():
                    d = totals @ coeff/count
                    sample = boot @ coeff
                    lo,hi = np.quantile(sample,[.025,.975])
                    intervals.append(dict(meta,contrast=label,mean=float(d.mean()),sd=float(d.std(ddof=1)),
                                          low=float(lo),high=float(hi),valid_draws=int(valid.sum())))
    for axis in AXES:
        for target,total in (("all",420),("weak",104)):
            need(sum(r["pores"] for r in groups if r["axis"]==axis and r["cohort"]==target)==total, "Stratum drift")
    write_rows(dest/"pore_strata.csv", groups)
    write_rows(dest/"pore_strata_by_seed.csv", by_seed)
    write_rows(dest/"pore_strata_ci.csv", intervals)
    return groups,intervals


def describe(groups,intervals,dest):
    index = {(r["axis"],r["stratum"],r["cohort"],r["contrast"]):r for r in intervals}
    def label(r):
        return LABEL.get(r["stratum"],r["stratum"])
    def interval(r):
        x = index[r["axis"],r["stratum"],r["cohort"],"F-B"]
        return f'{100*x["mean"]:+.2f} [{100*x["low"]:+.2f}, {100*x["high"]:+.2f}]'
    def focus(cohort):
        found = []
        for axis,title in AXES.items():
            pool = [r for r in groups if r["axis"]==axis and r["cohort"]==cohort and r["stratum"]!="unknown"]
            best = max(r["F_minus_B_mean_hits"] for r in pool)
            names = [label(r)+"，n="+str(r["pores"]) for r in pool if abs(r["F_minus_B_mean_hits"]-best)<1e-9]
            text = title+" "+"/".join(names)+f"，平均净增 {best:.2f} 个" if best>0 else title+"各档均无净增"
            found.append(text)
        return "。".join(found)+"。"
    lines = ["# 开发集逐孔配对与分层结果", "",
             "**冻结阈值下的分层差异。** 按 F 相比 B 的平均净增命中孔数，逐项列出该轴增量最大的已测分层。"
             "在 104 个弱孔中，"+focus("weak")+"各轴有重叠，分层净增不代表总体净增，也不能说明单一因素的因果作用。","",
             "在全部 420 个孔中，"+focus("all"),"",
             "## 统计口径","",
             "先对同图所有真值执行完整的一对一中心匹配，再按真值分组。每一行以相同的孔为分母，命中数是种子 42、142、242 的平均数。"
             "区间以百分点计，按 20 个背景整体配对抽样 20,000 次。某档在抽样中没有真孔时跳过该次，有效次数见明细。"
             "结果用于探索，未对多重分层作校正。","",
             "等效孔径取原图半径的两倍。按原始弱孔标记划分 104 个弱孔、191 个非弱孔和 125 个未知孔。历史训练集局部 CNR 分界为 0.827546。"
             "为展示强度梯度，预先将有记录的弱孔在 0.5 处分组，非弱孔在 1.5 处分组，不重算标记。CNR 指实测局部值，未以名义信号强度替代。"
             "间距以双孔标称直径 D 为单位，三孔、五孔分别列为布局类别。模糊以原图像素计。",""]
    for scope,head in (("weak","已标记弱孔"),("all","全部气孔")):
        lines.extend(["## "+head,"","| 分层 | 档位 | 背景数 | 孔数 | B | C | E1 | F | F−B 召回差及 95% 区间 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for r in groups:
            if r["cohort"]==scope:
                values=[AXES[r["axis"]],label(r),str(r["backgrounds"]),str(r["pores"]),
                        *[f'{r[a+"_mean_hits"]:.2f}' for a in ARMS],interval(r)]
                lines.append("| "+" | ".join(values)+" |")
        lines.append("")
    lines.extend(["[逐孔匹配和 FROC 各档明细](pore420_four_arms.csv) · [分层均值](pore_strata.csv) · "
                  "[逐种子分子与分母](pore_strata_by_seed.csv) · [分层配对差和交互作用区间](pore_strata_ci.csv)",""])
    (dest/"pore_strata_zh.md").write_text("\n".join(lines),encoding="utf-8")


def main(out):
    dest=out/"Comparison"
    dest.mkdir(parents=True,exist_ok=True)
    paired=merge(out)
    write_rows(dest/"pore420_four_arms.csv", paired)
    describe(*stats(paired,dest),dest)
    print("Paired per-pore replay complete",dest/"pore_strata_zh.md",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out.resolve())
