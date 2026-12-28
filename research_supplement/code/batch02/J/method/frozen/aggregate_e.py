"""Paired comparison of fixed operating points. All ratios are micro-averaged within seed."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from froc_e import BUDGETS, resample
from froc_report import add_froc, plot_froc

SEEDS = (42, 142, 242)
ARMS = ("B", "E")
BOOT = 20000
BOOT_SEED = 20261213
RATIOS = (0.55, 0.85, 1.10)
PSFS = (0.6, 1.0, 1.6)
PANEL_MEASURES = ("pair_two", "wide_local_split", "wide_two_sites", "joint_success",
                  "strict_joint", "wide_correct_single", "wide_correct_single_film",
                  "pair_alarm_count", "wide_alarm_count", "zero_hit", "one_hit")
DEV_MEASURES = ("recall", "precision", "f1", "count_mae", "dev_alarm_count", "dev_fp")


def csv_read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump_csv(p, rows):
    if not rows:
        raise ValueError(f"Empty report table {p}")
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def index_rows(rows, fields, expected):
    data = {tuple(row[x] for x in fields): row for row in rows}
    if len(data) != expected or len(rows) != expected:
        raise ValueError(f"{fields}: expected {expected} distinct rows, got {len(data)}/{len(rows)}")
    return data


def read_triplet(out, name, fields, expected, metadata):
    datasets = [index_rows(csv_read(out / f"S{s}/Evaluation/{name}.csv"), fields, expected) for s in SEEDS]
    keys = sorted(datasets[0])
    for data in datasets[1:]:
        if data.keys() != datasets[0].keys():
            raise ValueError(f"Unpaired scene keys in {name}")
        for key in keys:
            if any(data[key][f] != datasets[0][key][f] for f in metadata):
                raise ValueError(f"Inconsistent design at {name} {key}")
    return [[data[key] for key in keys] for data in datasets]


def obs(row, arm, metric):
    def value(column):
        return int(row[arm + "_" + column])
    if metric in ("zero_hit", "one_hit"):
        return int(value("pair_hits") == int(metric == "one_hit")), 1
    if metric == "blank_fp":
        return value("fp"), 1
    if metric in ("weak_recall","isolated_recall"):
        return value("hit"), 1
    if metric in DEV_MEASURES:
        truth, tp, pred = int(row["n_gt"]), value("tp"), value("count")
        if tp + value("fn") != truth or tp + value("fp") != pred or value("abs_error") != abs(pred - truth):
            raise ValueError(f"Development totals inconsistent: {row['image_id']} {arm}")
        return {"recall": (tp, truth), "precision": (tp, pred), "f1": (2*tp, pred+truth),
                "count_mae": (value("abs_error"), 1), "dev_alarm_count": (pred, 1), "dev_fp": (value("fp"),1)}[metric]
    return value(metric), 1


def panel_films(scenes, blanks):
    """Count all 2,200 panel images once. Assign surplus alarms to FP even on matched images."""
    films = []
    for seed_scenes, seed_blanks in zip(scenes, blanks):
        subset = []
        def add(background, iid, truth, detections):
            record = dict(group_id=background, image_id=iid, n_gt=truth)
            for arm,(matches,alarms) in zip(ARMS,detections):
                if not 0 <= matches <= min(truth, alarms):
                    raise ValueError(f"Invalid panel matches at {iid}")
                for key,v in dict(tp=matches, fp=alarms-matches, fn=truth-matches,
                                  count=alarms, abs_error=abs(alarms-truth)).items():
                    record[arm+"_"+key] = v
            subset.append(record)
        for r in seed_scenes:
            for iid,truth,hits,calls in [("pair_id",2,"pair_hits","pair_alarm_count"),
                                         ("wide_id",1,"wide_center_hit","wide_alarm_count")]:
                add(r["group_id"],r[iid],truth,[(int(r[a+"_"+hits]),int(r[a+"_"+calls])) for a in ARMS])
        for r in seed_blanks:
            add(r["group_id"],r["blank_id"],0,[(0,int(r[a+"_fp"])) for a in ARMS])
        if len({r["image_id"] for r in subset})!=2200 or sum(r["n_gt"] for r in subset)!=3240:
            raise ValueError("Panel film denominator changed")
        films.append(subset)
    return films


def dimension(bg, source, expected):
    b = sorted({row["group_id"] for row in source[0]})
    if b != bg or len(b) != expected:
        raise ValueError(f"Unexpected background frame: {len(b)} instead of {expected}")


def main(out):
    comp = out / "Comparison"
    comp.mkdir(parents=True, exist_ok=True)
    panel = read_triplet(out, "per_scene", ("pair_id",), 1080,
        ("group_id", "block_id", "wide_id", "blank_id", "ratio", "psf", "specific_clue", "pair_wide_same_pixels"))
    blanks = read_triplet(out, "blank_fp", ("blank_id",), 40, ("group_id",))
    films = read_triplet(out, "dev_films", ("image_id",), 240, ("group_id", "n_gt"))
    weak = read_triplet(out, "weak104", ("image_id", "instance_id"), 104, ("group_id", "isolated"))
    pbg, dbg = (sorted({r["group_id"] for r in x[0]}) for x in (blanks, films))
    dimension(pbg, panel, 40)
    dimension(dbg, films, 20)
    if sum(int(r["n_gt"]) for r in films[0]) != 420 or not set(r["group_id"] for r in weak[0]) <= set(dbg):
        raise ValueError("Development truth/backgrounds differ from the locked data")
    specs = [("panel", panel, pbg, list(range(1080)), PANEL_MEASURES)]
    def get_cell(row):
        return float(row["ratio"]), float(row["psf"])
    for ratio in RATIOS:
        for psf in PSFS:
            ii = [i for i,r in enumerate(panel[0]) if get_cell(r) == (ratio,psf)]
            if len(ii) != 120 or len({panel[0][i]["block_id"] for i in ii}) != 120:
                raise ValueError(f"Unbalanced panel cell {ratio}/{psf}")
            specs.append((f"{ratio:.2f}x{psf:.1f}", panel, pbg, ii, PANEL_MEASURES))
    for name, cell, flag, n in [("clue25", (1.1,0.6), "specific_clue", 25),
                               ("identical29", (0.55,1.6), "pair_wide_same_pixels", 29)]:
        ii = [i for i,r in enumerate(panel[0]) if get_cell(r) == cell and int(r[flag]) == 1]
        if len(ii) != n:
            raise ValueError(f"Expected {n} {name} scenes; got {len(ii)}")
        focus = [dict(seed=s, **panel[si][i]) for si,s in enumerate(SEEDS) for i in ii]
        dump_csv(comp/f"{name}_detail.csv",focus)
        specs.append((name,panel,pbg,ii,PANEL_MEASURES))
    specs.extend([("panel_films", panel_films(panel,blanks), pbg, list(range(2200)), DEV_MEASURES),
                  ("panel_blank", blanks, pbg, list(range(40)), ("blank_fp",)),
                  ("development", weak, dbg, list(range(104)), ("weak_recall",)),
                  ("development", weak, dbg, [i for i,r in enumerate(weak[0]) if int(r["isolated"])], ("isolated_recall",)),
                  ("development", films, dbg, list(range(240)), DEV_MEASURES)])
    if sum(int(r["isolated"]) for r in weak[0]) != 21:
        raise ValueError("Isolated cohort size")
    rng = np.random.default_rng(BOOT_SEED)
    draws = {n:rng.multinomial(n,np.full(n,1/n),size=BOOT).astype(np.float64) for n in (40,20)}
    per_seed, summary, transitions = [], [], []
    for scope,source,bg,selected,metrics in specs:
        # Sufficient statistics are per background. Missing backgrounds in a subset contribute zero.
        by_bg = {key:i for i,key in enumerate(bg)}
        for metric in metrics:
            pool = np.zeros((len(bg),3,2,2), dtype=np.float64)
            for si, seed_rows in enumerate(source):
                for i in selected:
                    r = seed_rows[i]
                    bi = by_bg[r["group_id"]]
                    for a,arm in enumerate(ARMS):
                        pool[bi,si,a] += obs(r,arm,metric)
            total = pool.sum(axis=0)
            if not np.all(total[:,:,1] > 0):
                raise ValueError(f"Empty whole-sample denominator {scope} {metric}")
            rate = total[:,:,0]/total[:,:,1]
            replicate = (draws[len(bg)] @ pool.reshape(len(bg),-1)).reshape(BOOT,3,2,2)
            ratios = np.divide(replicate[:,:,:,0],replicate[:,:,:,1],
                out=np.full((BOOT,3,2),np.nan),where=replicate[:,:,:,1]>0)
            agg = dict(scope=scope, metric=metric, units="fraction" if metric not in
                       ("blank_fp","count_mae","dev_fp","dev_alarm_count","pair_alarm_count","wide_alarm_count") else "count_per_image",
                       n_units=len(selected), n_backgrounds=len({source[0][i]["group_id"] for i in selected}))
            for si,seed in enumerate(SEEDS):
                row = dict(scope=scope,metric=metric,seed=seed)
                for a,arm in enumerate(ARMS):
                    row[f"{arm}_numerator"],row[f"{arm}_denominator"] = map(int,total[si,a])
                    row[arm] = rate[si,a]
                for a,arm in enumerate(ARMS[:1]):
                    row[f"E_minus_{arm}"] = rate[si,1]-rate[si,a]
                per_seed.append(row)
            for a,arm in enumerate(ARMS):
                agg[arm+"_mean"] = rate[:,a].mean()
                agg[arm+"_sd"] = rate[:,a].std(ddof=1)
            for a,arm in enumerate(ARMS[:1]):
                key = "E_minus_"+arm
                diff = rate[:,1]-rate[:,a]
                paired = (ratios[:,:,1]-ratios[:,:,a]).mean(axis=1)
                valid = paired[np.isfinite(paired)]
                if not len(valid):
                    raise ValueError(f"Missing bootstrap denominator {scope} {metric}")
                agg.update({key+"_mean":diff.mean(),key+"_sd":diff.std(ddof=1),
                            key+"_up":int((diff>0).sum()),key+"_down":int((diff<0).sum()),
                            key+"_valid_draws":len(valid)})
                agg[key+"_low"],agg[key+"_high"] = np.quantile(valid,[0.025,0.975])
            summary.append(agg)
        measures = (("pair_two","wide_local_split","wide_two_sites","joint_success","strict_joint","wide_correct_single")
                    if source is panel else (metrics if source is weak else ()))
        for metric in measures:
            for si,s in enumerate(SEEDS):
                for arm in ("B",):
                    counts = defaultdict(int)
                    for i in selected:
                        a = obs(source[si][i],arm,metric)[0]
                        d = obs(source[si][i],"E",metric)[0]
                        counts[a,d] += 1
                    transitions.append(dict(scope=scope,metric=metric,seed=s,reference=arm,n=len(selected),
                        gained=counts[0,1],lost=counts[1,0],both=counts[1,1],neither=counts[0,0]))
    thresholds=[]
    for seed in SEEDS:
        js = json.loads((out/f"S{seed}/Evaluation/calibration.json").read_text(encoding="utf-8-sig"))
        for arm in ARMS:
            item = js["models"][arm]
            if int(item["n_blanks"]) != 20:
                raise ValueError("Calibration blank population mismatch")
            thresholds.append(dict(seed=seed,model=arm,threshold=item["threshold"],
                actual_blank_fp=item["blank_fp"],n_blank=item["n_blanks"],model_sha256=item["model_sha256"],
                development_prediction_sha256=item["prediction_sha256"]))
    curves=add_froc(out,dbg,draws[20],per_seed,summary,SEEDS,ARMS)
    plot_froc(comp,curves,SEEDS,ARMS)
    dump_csv(comp/"per_seed.csv",per_seed)
    dump_csv(comp/"mean_sd_cluster_ci.csv",summary)
    dump_csv(comp/"paired_transitions.csv",transitions)
    dump_csv(comp/"operating_points.csv",thresholds)
    (comp/"analysis.json").write_text(json.dumps(dict(status="three_seeds_scored",seeds=SEEDS,
       draws=BOOT,bootstrap_seed=BOOT_SEED,panel_backgrounds=pbg,dev_backgrounds=dbg,
       bootstrap="paired cluster percentile, thresholds fixed, mean of three paired seed differences",
       source_files=["per_scene.csv","blank_fp.csv","dev_films.csv","weak104.csv","calibration.json"]),
       ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Three-seed paired comparison complete:",comp/"mean_sd_cluster_ci.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
