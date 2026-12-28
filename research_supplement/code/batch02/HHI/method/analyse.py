"""Paired PPDS and N60 x MLCE comparisons at frozen thresholds and prespecified FROC budgets."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
from pathlib import Path
from collections import Counter

import numpy as np

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT / "frozen"))
from evaluate_e import KEYS, read, rows, write_rows, sha, need, put
from aggregate_e import (BOOT, BOOT_SEED, SEEDS, PANEL_MEASURES, DEV_MEASURES, PSFS, RATIOS,
                         obs, index_rows)
from froc_e import BUDGETS, resample, EVENTS, DEN
from plot_hhi import plot_froc

ARMS = ("B","C","D","E1","F","N60B","H0","H","I")
CONFIRM = ("B","E1","N60B","I")
COMPARISONS = (("H","H0"),("H","E1"),("H","B"),("H0","E1"),("H0","D"),("I","E1"),
               ("I","N60B"),("I","B"),("N60B","B"),("E1","B"))
PANEL_MEASURES = (*PANEL_MEASURES,"pair_correct","exact_joint","pair_local_count","wide_near_count")
OLD_PAIRCORRECT = {"B":(74,72,86), "C":(77,75,68), "E1":(75,65,65), "F":(60,60,64)}
COUNTS = {"blank_fp", "dev_fp", "count_mae", "dev_alarm_count", "pair_alarm_count", "wide_alarm_count", "pair_local_count", "wide_near_count"}
LOWER = {"wide_local_split", "wide_two_sites", "blank_fp", "dev_fp", "count_mae", "zero_hit"}
NEUTRAL = {"one_hit", "dev_alarm_count", "pair_alarm_count", "wide_alarm_count", "pair_local_count", "wide_near_count"}
NROWS = dict(per_scene=1080, blank_fp=40, weak104=104, dev_films=240)
CHECK = dict(per_scene=("group_id", "block_id", "wide_id", "blank_id", "ratio", "psf",
                       "specific_clue", "pair_wide_same_pixels", "radius", "wide_equivalent_radius"),
             blank_fp=("group_id",), weak104=("group_id", "isolated"),
             dev_films=("group_id", "n_gt", "scene"))


def folder(out, arm, seed):
    return out / arm / f"S{seed}" / "Evaluation"


def same(a, b):
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (ValueError, TypeError):
        return False


def project(tab, arm):
    return [{k: v for k, v in row.items() if k.partition("_")[0] not in (*ARMS, "D", "E", "G")
             or k.startswith(arm + "_")} for row in tab]


def merge(out, comp):
    data = {name: [] for name in KEYS}
    threshold_table = []
    for seed in SEEDS:
        joined = {}
        for arm in ARMS:
            directory = folder(out, arm, seed)
            cal = read(directory / "calibration.json")
            item = cal["models"][arm]
            need(int(cal.get("seed", seed)) == seed, "Seed mismatch")
            for name, digest in {**cal["csv_hashes"], **cal["froc_curve_hashes"]}.items():
                need(sha(directory / name) == digest, f"Changed score file {directory / name}")
            need(int(item["n_blanks"]) == len(item["fp_by_blank"]) == 20 and
                 sum(map(int, item["fp_by_blank"].values())) == int(item["blank_fp"]) <= 20,
                 "Invalid blank calibration")
            threshold_table.append(dict(seed=seed, model=arm, threshold=item["threshold"],
                actual_blank_fp=item["blank_fp"], n_blank=item["n_blanks"],
                model_sha256=item["model_sha256"], development_prediction_sha256=item["prediction_sha256"]))
            for name, keys in KEYS.items():
                tab = project(rows(directory / (name + ".csv")), arm)
                indexed = index_rows(tab, keys, NROWS[name])
                if name == "dev_films":
                    observed = {r["image_id"]: int(r[arm+"_fp"]) for r in tab if r["scene"] == "blank"}
                    need(observed == {k: int(v) for k, v in item["fp_by_blank"].items()}, "Unmatched calibration data")
                if name not in joined:
                    joined[name] = indexed
                else:
                    need(joined[name].keys() == indexed.keys(), f"Unpaired {name} {seed} {arm}")
                    for key, current in joined[name].items():
                        extra = indexed[key]
                        for k in current.keys() & extra.keys():
                            need(same(current[k], extra[k]), f"Conflict in {name} {k} {key}")
                        current.update(extra)
        for name, idx in joined.items():
            ordered = [idx[k] for k in sorted(idx)]
            if data[name]:
                first = data[name][0]
                for ref, cur in zip(first, ordered, strict=True):
                    for k in (*KEYS[name], *CHECK[name]):
                        need(same(ref[k], cur[k]), f"Scene or label changed in {name} {k}")
            data[name].append(ordered)
    for name, matrices in data.items():
        write_rows(comp / (name+"_all_arms.csv"),
                   [dict(seed=s, **r) for s, tab in zip(SEEDS, matrices) for r in tab])
    write_rows(comp / "operating_points.csv", threshold_table)
    return data


def summarize(values):
    ok = values[np.isfinite(values)]
    need(len(ok), "No valid bootstrap denominator")
    lo, hi = np.quantile(ok, [.025, .975])
    return dict(low=float(lo), high=float(hi), valid_draws=len(ok))


def ratios(x):
    return np.divide(x[..., 0], x[..., 1], out=np.full(x.shape[:-1], np.nan), where=x[..., 1] > 0)


def diffs(x, arms):
    """Subtract joint draws, then average over seeds. N60B denotes one model."""
    for hi, lo in COMPARISONS:
        if hi in arms and lo in arms:
            yield hi+"-"+lo, x[...,arms.index(hi)]-x[...,arms.index(lo)]
    b,e,n,i=(x[...,arms.index(a)] for a in CONFIRM)
    yield "Interaction", (i-n)-(e-b)


class Result:
    def __init__(self):
        self.arms = ARMS
        self.individual, self.means, self.deltas, self.intervals, self.transitions = [], [], [], [], []

    def record(self, scope, metric, n, nbg, counts, rep):
        # counts [seed,arm,(numerator,denominator)]; rep [joint draw,seed,arm].
        need(counts.shape == (3, len(self.arms), 2) and rep.shape == (BOOT, 3, len(self.arms)), "Rate matrix shape")
        value = ratios(counts)
        need(np.isfinite(value).all(), f"Unidentified point estimate {scope} {metric}")
        direction = "lower" if metric in LOWER else ("descriptive" if metric in NEUTRAL else "higher")
        head = dict(scope=scope, metric=metric, units="count_per_image" if metric in COUNTS else "fraction",
                    direction=direction, n_units=n, n_backgrounds=nbg)
        for i, arm in enumerate(self.arms):
            vals = value[:, i]
            for j, seed in enumerate(SEEDS):
                self.individual.append(dict(**head, seed=seed, arm=arm, numerator=int(counts[j,i,0]),
                    denominator=int(counts[j,i,1]), value=vals[j], **summarize(rep[:, j, i])))
            self.means.append(dict(**head, arm=arm, mean=vals.mean(), sd=vals.std(ddof=1),
                                   **summarize(rep[:, :, i].mean(1))))
        for (ct, point), (_, dist) in zip(diffs(value,self.arms), diffs(rep,self.arms), strict=True):
            # Differences are computed before averaging seeds. No interval endpoint arithmetic.
            for j, seed in enumerate(SEEDS):
                self.deltas.append(dict(**head, seed=seed, contrast=ct, delta=point[j], **summarize(dist[:,j])))
            self.intervals.append(dict(**head, contrast=ct, mean=point.mean(), sd=point.std(ddof=1),
                up=int((point > 1e-14).sum()), down=int((point < -1e-14).sum()),
                **summarize(dist.mean(1))))

    def compute(self, scope, source, background, selected, metrics, draws, transitions=()):
        ids = {key: i for i,key in enumerate(background)}
        nbg = len({source[0][j]["group_id"] for j in selected})
        for metric in metrics:
            need(nbg>0, "No data for scope "+scope)
            contribution = np.zeros((len(ids), 3, len(self.arms), 2), dtype=float)
            scorer = "weak_recall" if metric in ("multi_weak_recall","pore_recall") else metric
            for si, tab in enumerate(source):
                for j in selected:
                    r = tab[j]
                    bi = ids[r["group_id"]]
                    for ai, arm in enumerate(self.arms):
                        contribution[bi, si, ai] += obs(r, arm, scorer)
            replicate = (draws @ contribution.reshape(len(ids), -1)).reshape(BOOT, 3, len(self.arms), 2)
            self.record(scope, metric, len(selected), nbg, contribution.sum(0), ratios(replicate))
            if metric in transitions:
                for seed, tab in zip(SEEDS, source):
                    for hi, lo in COMPARISONS:
                        if hi not in self.arms or lo not in self.arms:
                            continue
                        change = Counter((obs(tab[j], lo, scorer)[0], obs(tab[j], hi, scorer)[0])
                                         for j in selected)
                        self.transitions.append(dict(scope=scope, metric=metric, seed=seed, reference=lo, model=hi,
                            split_corrected=change[1,0] if metric=="wide_local_split" else "",
                            split_new=change[0,1] if metric=="wide_local_split" else "",
                            n=len(selected), gained=change[0,1], lost=change[1,0], both=change[1,1], neither=change[0,0]))

    def save(self, comp):
        for name, tab in (("per_seed", self.individual), ("mean_sd", self.means),
                          ("paired_delta_by_seed", self.deltas), ("paired_cluster_ci", self.intervals),
                          ("interaction_ci", [r for r in self.intervals if r["contrast"]=="Interaction"]),
                          ("paired_transitions", self.transitions)):
            write_rows(comp/(name+".csv"), tab)


def froc(out, comp, bg, draws, results):
    curves, points = {}, []
    metrics = ("recall", "dev_fp", "weak_recall", "isolated_recall", "multi_weak_recall")
    expected_den = [420, 240, 104, 21, 83]
    observed = np.zeros((len(BUDGETS), len(metrics), 3, len(ARMS), 2), dtype=np.int64)
    all_draws = np.empty((len(BUDGETS), len(metrics), BOOT, 3, len(ARMS)))
    ref_den = None
    for si, seed in enumerate(SEEDS):
        for ai, arm in enumerate(ARMS):
            src = folder(out, arm, seed)
            path = src / f"froc_state_{arm}.npz"
            with np.load(path, allow_pickle=False) as z:
                need(list(z["event_fields"]) == list(EVENTS) and list(z["den_fields"]) == list(DEN)
                     and list(z["group_ids"]) == bg, "FROC event order changed")
                den = z["den"]
                need(list(den.sum(0)) == [240,420,104,21] and
                     (ref_den is None or np.array_equal(ref_den,den)), "FROC population changed")
                ref_den = den
                states = z["values"].sum(axis=1)
                thresholds = z["thresholds"]
            curves[seed,arm] = states
            calibrated = {float(r["budget"]): r for r in rows(src / "froc_points.csv") if r["model"] == arm}
            need(set(calibrated) == set(BUDGETS), "Missing FROC point")
            # Exactly the historical threshold re-selection in every joint bootstrap sample.
            boot = resample(path, bg, draws)
            denom = draws @ den
            for ib, budget in enumerate(BUDGETS):
                point = calibrated[budget]
                idx = np.flatnonzero(states[:,1] <= budget*240)[-1]
                tp, fp, weak, iso = map(int, states[idx])
                need([tp,fp,weak,iso] == [int(point[k]) for k in ("tp","fp","weak_tp","isolated_tp")]
                     and float(point["threshold"]) == float(thresholds[idx]), "FROC cutoff drift")
                points.append(dict(seed=seed, **point, multi_weak_tp=weak-iso, n_multi_weak=83))
                observed[ib,:,si,ai,0] = [tp,fp,weak,iso,weak-iso]
                observed[ib,:,si,ai,1] = expected_den
                reps = boot[budget]
                all_draws[ib,:4,:,si,ai] = reps.T
                # The isolated subset is contained in weak. Subtract *counts* after re-selection.
                nw, ni = denom[:,2], denom[:,3]
                nm = nw-ni
                hits = np.rint(np.where(nw>0, reps[:,2]*nw, 0)) - np.rint(np.where(ni>0, reps[:,3]*ni, 0))
                all_draws[ib,4,:,si,ai] = np.divide(hits,nm,out=np.full(len(draws), np.nan),where=nm>0)
    for ib, budget in enumerate(BUDGETS):
        for j, metric in enumerate(metrics):
            populations = [ref_den[:,1], ref_den[:,0], ref_den[:,2], ref_den[:,3], ref_den[:,2]-ref_den[:,3]]
            results.record(f"froc_{budget:g}", metric, expected_den[j], int(np.count_nonzero(populations[j])),
                           observed[ib,j], all_draws[ib,j])
    write_rows(comp / "froc_operating_points.csv", points)
    plot_froc(comp, curves, SEEDS, ARMS)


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


from study_cohorts import cohorts


def main(out):
    comp = out / "Comparison"
    comp.mkdir(parents=True, exist_ok=True)
    data = merge(out, comp)
    films, weak, panel, blanks = (data[key] for key in ("dev_films","weak104","per_scene","blank_fp"))
    dbg, pbg = [sorted({r["group_id"] for r in v[0]}) for v in (films, blanks)]
    need(len(dbg) == 20 and len(pbg) == 40 and len(set(dbg) & set(pbg)) == 0, "Background partition changed")
    need(sum(int(r["n_gt"]) for r in films[0]) == 420 and
         sum(int(r["isolated"]) for r in weak[0]) == 21, "Development denominators changed")
    need(set(pbg) == {r["group_id"] for r in panel[0]} and {r["group_id"] for r in weak[0]} <= set(dbg),
         "Inconsistent background frame")
    for tab in panel:
        for r in tab:
            for a in ARMS:
                pair = int(r[a+"_pair_hits"]) == 2
                split = int(r[a+"_wide_near_count"]) >= 2
                double = int(r[a+"_wide_virtual_hits"]) == 2
                single = int(r[a+"_wide_near_count"])==1 and int(r[a+"_wide_center_hit"])==1
                local = int(r[a+"_pair_local_count"])
                need(0 <= local <= int(r[a+"_pair_alarm_count"]), "Bad pair-local alarm count")
                for key, expected in (("wide_correct_single",single), ("pair_correct",pair and single),
                                      ("exact_joint",pair and single and local==2), ("pair_two",pair), ("wide_local_split",split), ("wide_two_sites",double),
                                      ("joint_success",pair and not double), ("strict_joint",pair and not split)):
                    need(int(r[a+"_"+key]) == expected, f"Bad paired flag {key} on {r['pair_id']}")
    rng = np.random.default_rng(BOOT_SEED)
    draws = {n:rng.multinomial(n, np.full(n, 1/n), size=BOOT).astype(np.float64) for n in (40,20)}
    res = Result()
    for a, expected in OLD_PAIRCORRECT.items():
        found=tuple(sum(int(r[a+"_pair_correct"]) for r in tab) for tab in panel)
        need(found==expected,f"PairCorrect history drift {a}: {found} vs {expected}")
    res.compute("development", films, dbg, range(240), DEV_MEASURES, draws[20])
    for label, flag in (("weak_recall",None), ("isolated_recall",1), ("multi_weak_recall",0)):
        idx = [i for i,r in enumerate(weak[0]) if flag is None or int(r["isolated"]) == flag]
        res.compute("development", weak, dbg, idx, [label], draws[20], [label])
    all_films=panel_films(panel,blanks)
    res.compute("panel_films",all_films,pbg,range(2200),DEV_MEASURES,draws[40])
    write_rows(comp/"panel_films_all_arms.csv",[dict(seed=seed,**r) for seed,tab in zip(SEEDS,all_films) for r in tab])
    res.compute("panel_blank", blanks, pbg, range(40), ["blank_fp"], draws[40])
    panel_transitions = ("pair_two","wide_local_split","wide_two_sites","joint_success","strict_joint","wide_correct_single","pair_correct","exact_joint")
    res.compute("panel", panel, pbg, range(1080), PANEL_MEASURES, draws[40], panel_transitions)
    def cell(r):
        return float(r["ratio"]), float(r["psf"])
    for ratio in RATIOS:
        for psf in PSFS:
            idx = [i for i,r in enumerate(panel[0]) if cell(r) == (ratio,psf)]
            need(len(idx)==120 and len({panel[0][i]["block_id"] for i in idx})==120, "Broken panel grid")
            res.compute(f"{ratio:.2f}x{psf:.1f}", panel, pbg, idx, PANEL_MEASURES, draws[40], panel_transitions)
    for name, which, flag, n in (("clue25",(1.1,.6),"specific_clue",25),
                                 ("identical29",(.55,1.6),"pair_wide_same_pixels",29)):
        idx = [i for i,r in enumerate(panel[0]) if cell(r) == which and int(r[flag])]
        need(len(idx)==n, f"Unexpected subset size {name}")
        res.compute(name, panel, pbg, idx, PANEL_MEASURES, draws[40], panel_transitions)
        write_rows(comp/(name+"_detail.csv"), [dict(seed=s, **tab[i])
                   for s,tab in zip(SEEDS,panel) for i in idx])
    print("Frozen thresholds complete. Resampling FROC within paired backgrounds.", flush=True)
    froc(out, comp, dbg, draws[20], res)
    cohorts(out,comp,data,res,dbg,draws,COMPARISONS,CONFIRM)
    res.save(comp)
    put(comp/"analysis.json", dict(status="nine_arm_paired_complete", seeds=SEEDS, arms=ARMS,
        draws=BOOT, bootstrap_seed=BOOT_SEED, dev_backgrounds=dbg, panel_backgrounds=pbg,
        intervals="Paired 95% percentile CI. Draw whole backgrounds; carry all conditions, models, seeds together. "
                  "Average three seed-specific micro rates in each draw. Ignore undefined subset rates only.",
        frozen="Calibration on 20 development blanks. Thresholds not reselected on the panel or during bootstrap.",
        froc="Reselect maximal feasible threshold index at each FP budget inside each 240-film resample.",
        interaction="(I-N60B)-(E1-B), evaluated directly within each joint draw; signs are raw effects.",
        units="fractions for probabilities, counts per image otherwise", sample_sd_ddof=1))
    from report import render
    render(out,comp,res)
    print("Nine-arm statistics complete", comp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out.resolve())
