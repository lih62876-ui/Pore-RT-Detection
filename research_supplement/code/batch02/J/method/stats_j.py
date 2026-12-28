"""J vs N60B, paired centre-based analysis adapted from J1/J2/K."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import sys
from pathlib import Path
from collections import Counter
import numpy as np

KIT=Path(__file__).resolve().parent
sys.path.insert(0,str(KIT/"frozen"))
from evaluate_e import KEYS as ORIGINAL_KEYS, read, rows, write_rows, sha, need, put
KEYS=dict(ORIGINAL_KEYS, pore420=("image_id","instance_id"))
from aggregate_e import (BOOT, BOOT_SEED, SEEDS, PANEL_MEASURES, DEV_MEASURES, PSFS, RATIOS,
                         obs as frozen_obs, index_rows)
from froc_e import BUDGETS, resample
from eval_plot import plot_froc
ARMS=("N60B","J")
COMPARISONS=(("J","N60B"),)
PANEL_MAE=("pair_count_mae","wide_count_mae","pair_local_mae","wide_local_mae")
PANEL_MEASURES=(*PANEL_MEASURES,"pair_correct","exact_joint","pair_local_count","wide_near_count",*PANEL_MAE)
OLD_PAIRCORRECT={"N60B":(101,93,106)}
COUNTS={"blank_fp","dev_fp","count_mae","dev_alarm_count","pair_alarm_count","wide_alarm_count","pair_local_count","wide_near_count",*PANEL_MAE}
LOWER={"wide_local_split","wide_two_sites","blank_fp","dev_fp","count_mae","zero_hit",*PANEL_MAE}
NEUTRAL={"one_hit","dev_alarm_count","pair_alarm_count","wide_alarm_count","pair_local_count","wide_near_count"}

EXTRA=("pair_merge","pair_incomplete","pair_missed_pores","pair_incomplete_no_merge","pair_unmatched_cover","wide_missed")
PANEL_MEASURES=(*PANEL_MEASURES,*EXTRA)
LOWER.update(EXTRA+("dev_blank_fp","mean_undercount","mean_fn"))
COUNTS.update(("pair_missed_pores","dev_blank_fp","mean_undercount","mean_fn"))
def obs(row,arm,metric):
    if metric=="mean_undercount":
        return max(int(row["n_gt"])-int(row[arm+"_count"]),0),1
    if metric in ("mean_fn","dev_blank_fp"):
        return int(row[arm+("_fn" if metric=="mean_fn" else "_fp")]),1
    if metric in PANEL_MAE:
        key={"pair_count_mae":"pair_alarm_count","wide_count_mae":"wide_alarm_count",
             "pair_local_mae":"pair_local_count","wide_local_mae":"wide_near_count"}[metric]
        return abs(int(row[arm+"_"+key])-(2 if metric.startswith("pair_") else 1)),1
    return frozen_obs(row,arm,metric)

NROWS = dict(pore420=420,per_scene=1080, blank_fp=40, weak104=104, dev_films=240)
CHECK = dict(pore420=("group_id","scene","n_gt","isolated","weak","cluster_id","cx_px","cy_px","radius_px","cnr"),per_scene=("group_id", "block_id", "wide_id", "blank_id", "ratio", "psf",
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
    return [{k: v for k, v in row.items() if k.partition("_")[0] not in (*ARMS,"D","E","E1","F","G","H0","H","I")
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
    if not len(ok):return dict(low="",high="",valid_draws=0)
    lo, hi = np.quantile(ok, [.025, .975])
    return dict(low=0.0 if abs(lo)<1e-13 else float(lo), high=0.0 if abs(hi)<1e-13 else float(hi), valid_draws=len(ok))


def ratios(x):
    return np.divide(x[..., 0], x[..., 1], out=np.full(x.shape[:-1], np.nan), where=x[..., 1] > 0)


def diffs(x, arms):
    """Subtract joint draws, then average over seeds. N60B denotes one model."""
    for hi, lo in COMPARISONS:
        if hi in arms and lo in arms:
            yield hi+"-"+lo, x[...,arms.index(hi)]-x[...,arms.index(lo)]

def relative(ct, delta, baseline, rep, reference_rep):
    """Delta / reference. Interactions have no single reference; zero references are undefined."""
    if ct=="Interaction" or baseline<=0:
        return dict(relative_pct="",relative_low_pct="",relative_high_pct="",relative_valid=0)
    valid=(reference_rep>0)&np.isfinite(rep)&np.isfinite(reference_rep)
    lo,hi=np.quantile(rep[valid]/reference_rep[valid]*100,[.025,.975]) if valid.any() else ("","")
    return dict(relative_pct=100*delta/baseline,relative_low_pct=lo,relative_high_pct=hi,relative_valid=int(valid.sum()))

def judge(value,direction):
    if abs(value)<1e-13:return "tie"
    if direction=="descriptive":return "increase" if value>0 else "decrease"
    return "improved" if (value>0)==(direction=="higher") else "worse"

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
            ref=0 if ct=="Interaction" else self.arms.index(ct.split("-")[1])
            for j,seed in enumerate(SEEDS):
                self.deltas.append(dict(**head,seed=seed,contrast=ct,delta=point[j],**summarize(dist[:,j]),
                    classification=judge(point[j],direction),**relative(ct,point[j],value[j,ref],dist[:,j],rep[:,j,ref])))
            up=int((point>1e-13).sum());down=int((point< -1e-13).sum())
            directions=[judge(p,direction) for p in point]
            self.intervals.append(dict(**head,contrast=ct,mean=point.mean(),sd=point.std(ddof=1),
                up=up,down=down,tie=3-up-down,improved=directions.count("improved") if direction!="descriptive" else "",
                worse=directions.count("worse") if direction!="descriptive" else "",**summarize(dist.mean(1)),
                **relative(ct,point.mean(),value[:,ref].mean(),dist.mean(1),rep[:,:,ref].mean(1))))
    def compute(self, scope, source, background, selected, metrics, draws, transitions=()):
        ids = {key: i for i,key in enumerate(background)}
        nbg = len({source[0][j]["group_id"] for j in selected})
        for metric in metrics:
            need(nbg>0, "No data for scope "+scope)
            contribution = np.zeros((len(ids), 3, len(self.arms), 2), dtype=float)
            scorer = "weak_recall" if metric in ("multi_weak_recall","pore_recall","dense_recall") else metric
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
                          ("paired_transitions", self.transitions)):
            write_rows(comp/(name+".csv"), tab)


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





def main(out):
    comp = out / "Comparison"
    comp.mkdir(parents=True, exist_ok=True)
    data = merge(out, comp)
    pore=data["pore420"]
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
    res.compute("development", films, dbg, range(240), (*DEV_MEASURES,"mean_undercount","mean_fn"), draws[20])
    idx=[i for i,r in enumerate(films[0]) if r["scene"]=="blank"]
    need(len(idx)==20,"Wrong negative set")
    res.compute("development",films,dbg,idx,["dev_blank_fp"],draws[20])
    dense=[i for i,r in enumerate(pore[0]) if r["weak"]=="1" and r["cluster_id"] and int(r["n_gt"])>1]
    need(len(dense)==83 and all(int(pore[0][i]["isolated"])==0 for i in dense), "Dense population changed")
    res.compute("development",pore,dbg,dense,["dense_recall"],draws[20],["dense_recall"])
    for label,condition,count in (("near_weak",lambda r:r["scene"] in ("pair055","pair085"),13),
        ("cluster_weak",lambda r:r["scene"] in ("cluster3","cluster5"),46),
        ("cluster5_weak",lambda r:r["scene"]=="cluster5",39)):
        subset=[i for i in dense if condition(pore[0][i])]
        need(len(subset)==count,"Unexpected dense population "+label)
        res.compute(label,pore,dbg,subset,["weak_recall"],draws[20],["weak_recall"])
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
    for label,col,n in (('identical44','pair_wide_same_pixels',44),('specific52','specific_clue',52)):
        idx=[i for i,r in enumerate(panel[0]) if int(r[col])]
        need(len(idx)==n,'Unanticipated pixel or clue cohort')
        res.compute(label,panel,pbg,idx,PANEL_MEASURES,draws[40],panel_transitions)
        write_rows(comp/(label+"_detail.csv"),[dict(seed=s,**tab[i]) for s,tab in zip(SEEDS,panel) for i in idx])
    idx=[i for i,r in enumerate(panel[0]) if not int(r["pair_wide_same_pixels"])]
    need(len(idx)==1036,"Pixel-difference cohort changed")
    res.compute("nonidentical1036",panel,pbg,idx,PANEL_MEASURES,draws[40],panel_transitions)
    write_rows(comp/"nonidentical1036_detail.csv",[dict(seed=s, **tab[i]) for s,tab in zip(SEEDS,panel) for i in idx])
    print("Frozen thresholds complete. Resampling FROC within paired backgrounds.", flush=True)
    froc(out,comp,dbg,pbg,draws,res,ARMS,SEEDS)
    res.save(comp)
    gain_table=changes(panel,pbg,draws[40],comp)
    from report_j import render
    render(comp,res,gain_table)
    put(comp/"evaluation.json",dict(status="complete",seeds=SEEDS,arms=ARMS,bootstrap_replicates=BOOT,
        bootstrap_seed=BOOT_SEED,development_backgrounds=dbg,panel_backgrounds=pbg,
        denominator="same simulated cases paired across seeds; rates and paired deltas averaged per seed",
        intervals="percentile 0.025, 0.975, resampling backgrounds, conditional on fitted weights",
        calibration="frozen per seed on 20 reviewed negatives; FROC operating points reselected within every draw"))
    print('N60-B vs J scores, bootstrap and Chinese report complete',comp,flush=True)


def froc(out,comp,dbg,pbg,draws,res,arms,seeds):
    detailed=[];curves={}
    num=np.zeros((4,5,3,2,2),int)
    sim=np.empty((4,5,BOOT,3,2))
    ref=None
    for si,seed in enumerate(seeds):
        for ai,arm in enumerate(arms):
            dest=folder(out,arm,seed)
            path=dest/f'froc_state_{arm}.npz'
            with np.load(path,allow_pickle=False) as z:
                den=z['den']
                need(np.array_equal(den.sum(0),[240,420,104,21]) and (den[:,0]==12).all()
                    and (ref is None or np.array_equal(ref,den)),'FROC label mismatch')
                ref=den
                steps=z['thresholds'];events=z['values']
            dist=resample(path,dbg,draws[20])
            subden=draws[20]@den
            states=events.sum(1)
            curves[seed,arm]=states
            points=rows(dest/'froc_points.csv')
            for i,(p,b) in enumerate(zip(points,BUDGETS,strict=True)):
                idx=np.searchsorted(states[:,1],b*240,side='right')-1
                counts=states[idx]
                need(float(p['budget'])==b and float(p['threshold'])==steps[idx]
                     and list(counts)==[int(p[k]) for k in ('tp','fp','weak_tp','isolated_tp')],'FROC point disagreement')
                num[i,:,si,ai,:]=np.stack((np.r_[counts,counts[2]-counts[3]],[420,240,104,21,83]),axis=1)
                sim[i,:4,:,si,ai]=dist[b].T
                d=subden[:,2]-subden[:,3]
                multi=dist[b][:,2]*subden[:,2]-np.where(subden[:,3]>0,dist[b][:,3]*subden[:,3],0)
                sim[i,4,:,si,ai]=np.divide(multi,d,out=np.full(BOOT,np.nan),where=d>0)
                detailed.append(dict(seed=seed,**p,multi_weak_tp=counts[2]-counts[3],n_multi_weak=83,
                    recall=counts[0]/420,weak_recall=counts[2]/104,isolated_recall=counts[3]/21,multi_weak_recall=(counts[2]-counts[3])/83))
    for i,b in enumerate(BUDGETS):
        for j,(metric,mask) in enumerate(zip(('recall','dev_fp','weak_recall','isolated_recall','multi_weak_recall'),
              (ref[:,1],ref[:,0],ref[:,2],ref[:,3],ref[:,2]-ref[:,3]))):
            res.record(f'froc_{b:g}',metric,int(mask.sum()),int(np.count_nonzero(mask)),num[i,j],sim[i,j])
    write_rows(comp/'froc_operating_points.csv',detailed)
    plot_froc(comp,curves,seeds,arms,'development',[240,420,104,21])


def changes(panel,pbg,draws,comp):
    """Track conditional fractions separately. No gains means an undefined conditional rate."""
    table=[];detail=[]
    selected={'panel':list(range(1080))}
    for d in RATIOS:
        for b in PSFS:
            selected[f"{d:.2f}x{b:.1f}"]=[i for i,r in enumerate(panel[0]) if (float(r['ratio']),float(r['psf']))==(d,b)]
    for name,fn in [('clue25',lambda r:int(r['specific_clue']) and float(r['ratio'])==1.1 and float(r['psf'])==.6),
                    ('identical29',lambda r:int(r['pair_wide_same_pixels']) and float(r['ratio'])==0.55 and float(r['psf'])==1.6),
                    ('identical44',lambda r:int(r['pair_wide_same_pixels'])),('specific52',lambda r:int(r['specific_clue'])),('nonidentical1036',lambda r:not int(r['pair_wide_same_pixels']))]:
        selected[name]=[i for i,r in enumerate(panel[0]) if fn(r)]
    metrics=['pair_gain','pair_loss','gain_with_split','gain_with_new_split','gain_split_cleared',
             'gain_with_correct_single','split_added','split_cleared','correct_added','correct_lost']
    for scope,indices in selected.items():
        x=np.zeros((40,3,len(metrics)),float)
        for si,t in enumerate(panel):
            for i in indices:
                r=t[i]
                b,j,s,tj,c,cj=[int(r[arm+'_'+k]) for k in ('pair_two','wide_local_split','pair_correct') for arm in ARMS]
                gain=j*(1-b)
                vals=[gain,b*(1-j),gain*tj,gain*tj*(1-s),gain*s*(1-tj),gain*cj,tj*(1-s),s*(1-tj),cj*(1-c),c*(1-cj)]
                x[pbg.index(r['group_id']),si]+=vals
                if scope=='panel':
                    detail.append(dict(seed=SEEDS[si],group_id=r['group_id'],pair_id=r['pair_id'],wide_id=r['wide_id'],
                        ratio=r['ratio'],psf=r['psf'],**dict(zip(metrics,vals))))
        totals=x.sum(0)
        rep=(draws@x.reshape(40,-1)).reshape(BOOT,3,len(metrics))
        counts=np.bincount([pbg.index(panel[0][i]['group_id']) for i in indices],minlength=40)
        sampled=draws@counts
        for k,key in enumerate(metrics):
            conditional=key.startswith('gain_')
            base=totals[:,0] if conditional else np.full(3,len(indices))
            d=rep[:,:,0] if conditional else np.broadcast_to(sampled[:,None],(BOOT,3))
            point=np.divide(totals[:,k],base,out=np.full(3,np.nan),where=base>0)
            draws_k=np.divide(rep[:,:,k],d,out=np.full((BOOT,3),np.nan),where=d>0)
            for si,seed in enumerate(SEEDS):
                table.append(dict(scope=scope,metric=key,seed=seed,numerator=int(totals[si,k]),denominator=int(base[si]),
                    fraction=float(point[si]) if base[si] else '',sd='',**(summarize(draws_k[:,si]) if base[si] else dict(low='',high='',valid_draws=0))))
            ok=bool((base>0).all())
            table.append(dict(scope=scope,metric=key,seed='mean',numerator=float(totals[:,k].mean()),denominator=float(base.mean()),
                fraction=float(point.mean()) if ok else '',sd=float(point.std(ddof=1)) if ok else '',
                **(summarize(draws_k.mean(1)) if ok else dict(low='',high='',valid_draws=0))))
    write_rows(comp/'paired_decomposition.csv',table)
    write_rows(comp/'paired_change_list.csv',detail)
    return table

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
