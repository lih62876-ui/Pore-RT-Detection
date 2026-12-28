"""Paired development FROC reporting at common false-positive budgets."""
import csv
import numpy as np
from froc_e import BUDGETS,resample


def add_froc(out,bg,draws,per_seed,summary,seeds,arms):
    states={}
    reps={}
    observations={}
    for seed in seeds:
        dest=out/f"S{seed}/Evaluation"
        with (dest/"froc_points.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                observations[seed,row["model"],float(row["budget"])]=row
        for arm in arms:
            p=dest/f"froc_state_{arm}.npz"
            reps[seed,arm]=resample(p,bg,draws)
            with np.load(p,allow_pickle=False) as z:
                states[seed,arm]=z["values"].sum(axis=1)
    metrics=[("recall","tp","n_gt"),("dev_fp","fp","n_films"),
             ("weak_recall","weak_tp","n_weak"),("isolated_recall","isolated_tp","n_isolated")]
    for b in BUDGETS:
        scope=f"froc_{b:g}"
        for j,(measure,hit,n) in enumerate(metrics):
            v={}
            t={}
            for arm in arms:
                rr=[observations[s,arm,b] for s in seeds]
                v[arm]=np.array([int(r[hit])/int(r[n]) for r in rr])
                t[arm]=np.stack([reps[s,arm][b][:,j] for s in seeds],axis=1)
            for si,s in enumerate(seeds):
                row=dict(scope=scope,metric=measure,seed=s)
                for arm in arms:
                    point=observations[s,arm,b]
                    row.update({arm+"_numerator":int(point[hit]),arm+"_denominator":int(point[n]),arm:v[arm][si]})
                row["E_minus_B"]=v["E"][si]-v["B"][si]
                per_seed.append(row)
            population=240 if measure=="dev_fp" else int(rr[0][n])
            agg=dict(scope=scope,metric=measure,
                units="count_per_image" if measure=="dev_fp" else "fraction",n_units=population,n_backgrounds=len(bg))
            for arm in arms:
                agg[arm+"_mean"],agg[arm+"_sd"]=v[arm].mean(),v[arm].std(ddof=1)
            sample=(t["E"]-t["B"]).mean(axis=1)
            sample=sample[np.isfinite(sample)]
            diff=v["E"]-v["B"]
            agg.update(E_minus_B_mean=diff.mean(),E_minus_B_sd=diff.std(ddof=1),E_minus_B_up=int((diff>0).sum()),
                       E_minus_B_down=int((diff<0).sum()),E_minus_B_valid_draws=len(sample))
            agg["E_minus_B_low"],agg["E_minus_B_high"]=np.quantile(sample,[.025,.975])
            summary.append(agg)
    return states


def plot_froc(out,curves,seeds,arms):
    # Exact per-seed step curves, displayed through two false positives per complete film.
    # SVG is deliberately self-contained on the P40 image (no matplotlib runtime needed).
    colors={"B":"#4c6779","E":"#b44c38"}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="425" viewBox="0 0 1100 425">',
         '<rect width="1100" height="425" fill="white"/>','<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172c39">']
    xgrid=np.unique(np.concatenate([c[:,1]/240 for c in curves.values()]+[np.array([0,.25,.5,1,2])]))
    xgrid=xgrid[xgrid<=2]
    series=[]
    for panel,(target,idx,n) in enumerate([("All pores",0,420),("Weak pores",2,104),("Isolated weak pores",3,21)]):
        left=54+panel*363; top=50; w=305; h=285
        svg.append(f'<text x="{left+w/2}" y="28" text-anchor="middle" font-size="17">{target} (n={n})</text>')
        svg.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="none" stroke="#222"/>')
        for xt in [0,.25,.5,1,1.5,2]:
            x=left+xt*w/2
            svg.extend([f'<line x1="{x}" x2="{x}" y1="{top+h}" y2="{top+h-5}" stroke="#222"/>',
                        f'<text x="{x}" y="{top+h+18}" text-anchor="middle" font-size="12">{xt:g}</text>'])
        for yt in [0,25,50,75,100]:
            y=top+h-(yt/100)*h
            svg.extend([f'<line x1="{left}" x2="{left+5}" y1="{y}" y2="{y}" stroke="#222"/>',
                        f'<text x="{left-7}" y="{y+4}" text-anchor="end" font-size="12">{yt}</text>'])
        for arm in arms:
            vals=[]
            for seed in seeds:
                full=curves[seed,arm]
                at=np.searchsorted(full[:,1],xgrid*240+1e-8,side="right")-1
                vals.append(full[at,idx]/n)
            mean=np.mean(vals,axis=0)
            for ii,x in enumerate(xgrid):
                series.append([target,arm,x,*[v[ii] for v in vals],mean[ii]])
            points=[f"M {left:.3f} {top+h*(1-mean[0]):.3f}"]
            for x,y in zip(xgrid[1:],mean[1:]):
                points.append(f"H{left+x*w/2:.3f} V{top+h*(1-y):.3f}")
            svg.append(f'<path d="{" ".join(points)}" fill="none" stroke="{colors[arm]}" stroke-width="2"/>')
    svg.extend(['<text x="545" y="381" text-anchor="middle" font-size="16">False positives per complete development image</text>',
        '<text transform="translate(15,192) rotate(-90)" text-anchor="middle" font-size="14">Recall (%)</text>',
        '<text x="400" y="412" font-size="14" fill="#4c6779">B  Original</text>',
        '<text x="575" y="412" font-size="14" fill="#b44c38">E  MLCE</text>','</g></svg>'])
    (out/"development_froc.svg").write_text("\n".join(svg),encoding="utf8")
    with (out/"development_froc_curve.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["population","model","budget_fp_per_film","S42","S142","S242","mean_recall"])
        writer.writerows(series)
