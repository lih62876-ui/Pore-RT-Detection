"""Post-match subgroup counts, paired transitions and frozen confirmation on 40 reused backgrounds."""
from collections import Counter
from aggregate_e import SEEDS, DEV_MEASURES
from evaluate_e import need, read, rows, write_rows
from froc_e import BUDGETS


def details(out, comp, tag, n, arms, targets):
    tables=[]
    ref=None
    for seed in SEEDS:
        indexed={}
        for arm in arms:
            src=out/arm/f"S{seed}"/"Evaluation"
            tab=rows(src/(tag+".csv"))
            need(len(tab)==n, "Unexpected "+tag+" length")
            unique=set()
            for row in tab:
                key=(row["image_id"],row.get("instance_id",""))
                unique.add(key)
                meta={k:v for k,v in row.items() if not k.startswith(arm+"_")}
                r=indexed.setdefault(key,dict(meta))
                need(all(r[k]==v for k,v in meta.items()), "Unpaired metadata "+str(key))
                r.update({k:v for k,v in row.items() if k.startswith(arm+"_")})
            need(len(unique)==n and set(indexed)==unique,"Unpaired target IDs in "+tag)
        table=[indexed[k] for k in sorted(indexed)]
        if tag=="pore420":
            for r in table:
                d=float(r["diameter_px"])
                r["diameter_group"]="D<=4" if d<=4 else "4<D<=8" if d<=8 else "D>8"
        if ref is not None:
            for a,b in zip(ref,table,strict=True):
                need(all(a[k]==b[k] for k in a if k.partition("_")[0] not in arms),
                     "Metadata changed across seeds "+tag)
        ref=table
        if "hit" in targets:
            for r in table:
                need(r["weak"] in ("1","0","") and r["isolated"] in ("0","1"),"Changed weak flags")
                need(r["isolated"]=="0" or r["weak"]=="1", "Isolated subset should contain only weak pores")
        tables.append(table)
    write_rows(comp/(tag+"_all_arms.csv"),[dict(seed=s,**r) for s,t in zip(SEEDS,tables) for r in t])
    return tables


def transitions(comp,tag,source,keys,fields,comparisons,arms):
    """Write one row per changed endpoint and target. Zero rows still get a header."""
    import csv
    path=comp/(tag+"_changes.csv")
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["seed","model","reference",*keys,"endpoint","ref_value","new_value","state"])
        for s,t in zip(SEEDS,source):
            for hi,lo in comparisons:
                if hi not in arms or lo not in arms:
                    continue
                for r in t:
                    for fld in fields:
                        b=int(r[lo+"_"+fld])
                        y=int(r[hi+"_"+fld])
                        if b==y:
                            continue
                        state=("新增误拆" if y else "纠正误拆") if fld=="wide_local_split" else ("新增" if y else "丢失")
                        w.writerow([s,hi,lo,*(r[k] for k in keys),fld,b,y,state])


def check_films(films,pores,arms):
    for film,pore in zip(films,pores,strict=True):
        gt=Counter(r['image_id'] for r in pore)
        need(set(gt)<={r["image_id"] for r in film},"Pore outside films")
        for arm in arms:
            found=Counter(r['image_id'] for r in pore if int(r[arm+'_hit']))
            for r in film:
                iid=r['image_id']
                need(gt[iid]==int(r['n_gt']) and found[iid]==int(r[arm+'_tp']),"Per-pore totals disagree: "+iid)


def by_background(comp,tag,pores,films,arms):
    records=[]
    for seed,tab,ftab in zip(SEEDS,pores,films):
        for bg in sorted({r["group_id"] for r in ftab}):
            sel=[r for r in tab if r["group_id"]==bg]
            wk=[r for r in sel if r["weak"]=="1"]
            iso=[r for r in wk if r["isolated"]=="1"]
            images=[r for r in ftab if r["group_id"]==bg]
            blanks=[r for r in images if r["scene"]=="blank"]
            need(len(blanks)==1,"Expected one blank per background")
            for a in arms:
                count=lambda entries:sum(int(r[a+'_hit']) for r in entries)
                records.append(dict(seed=seed,group_id=bg,model=a,n_films=len(images),n_gt=len(sel),tp=count(sel),
                    n_weak=len(wk),weak_tp=count(wk),n_isolated=len(iso),isolated_tp=count(iso),
                    fp=sum(int(r[a+"_fp"]) for r in images),blank_fp=int(blanks[0][a+"_fp"])))
    write_rows(comp/(tag+"_by_background.csv"),records)


def cohorts(out,comp,data,res,dbg,draws,comparisons,confirm_arms):
    allarms=res.arms
    films=data['dev_films']
    panel=data['per_scene']
    pore=details(out,comp,"pore420",420,allarms,("hit",))
    check_films(films,pore,allarms)
    by_background(comp,"development",pore,films,allarms)
    keys=("group_id","image_id","instance_id","scene","weak","isolated")
    transitions(comp,"pore420",pore,keys,("hit",*[f"froc{x:g}_hit" for x in BUDGETS]),comparisons,allarms)
    transitions(comp,"panel",panel,("group_id","block_id","pair_id","wide_id","ratio","psf"),
                ("pair_two","wide_local_split","wide_correct_single","joint_success","strict_joint","pair_correct","exact_joint"),
                comparisons,allarms)
    for s,t,wt in zip(SEEDS,pore,data["weak104"]):
        for a in allarms:
            ids=lambda tab:{(r["image_id"],r["instance_id"],r["isolated"],r[a+"_hit"]) for r in tab}
            need(ids(wt)==ids([r for r in t if r["weak"]=="1"]),"Weak IDs or assignments changed")
            for budget in BUDGETS:
                k=a+f"_froc{budget:g}_hit"
                for m,flt in [("recall",lambda r: True),("weak_recall",lambda r:r["weak"]=="1"),
                              ("isolated_recall",lambda r:r["isolated"]=="1")]:
                    count=sum(int(r[k]) for r in t if flt(r))
                    r=next(r for r in res.individual if r["seed"]==s and r["scope"]==f"froc_{budget:g}"
                           and r["arm"]==a and r["metric"]==m)
                    need(count==r["numerator"],"FROC replay count mismatch")
    res.compute("development",pore,dbg,range(420),["pore_recall"],draws[20],["pore_recall"])
    # Fixed-budget transitions count destinations at each arm's own development FROC threshold.
    for u in BUDGETS:
        for metric in ("recall","weak_recall","isolated_recall","multi_weak_recall"):
            def select(r):
                if metric=="recall":
                    return True
                if metric=="weak_recall":
                    return r["weak"]=="1"
                return r["weak"]=="1" and int(r["isolated"])==int(metric=="isolated_recall")
            field=f"_froc{u:g}_hit"
            for seed,tab in zip(SEEDS,pore):
                for a,b in comparisons:
                    pair=Counter((int(r[b+field]),int(r[a+field])) for r in tab if select(r))
                    res.transitions.append(dict(scope=f"froc_{u:g}",metric=metric,seed=seed,reference=b,model=a,
                        split_corrected="",split_new="",n=sum(pair.values()),gained=pair[0,1],lost=pair[1,0],
                        both=pair[1,1],neither=pair[0,0]))
    # Fixed, pre-existing bins. Each pore matched among all ground truths first.
    strata=[]
    for axis in ("diameter_group","cnr_bin","spacing_stratum","blur_sigma_px"):
        for pop, expected in (("all",420),("weak",104)):
            total=0
            for val in sorted({x[axis] for x in pore[0]}):
                idx=[i for i,r in enumerate(pore[0]) if r[axis]==val and (pop=="all" or r["weak"]=="1")]
                if not idx:
                    continue
                scope=f"{pop}/{axis}/{val}"
                strata.append(dict(scope=scope,cohort=pop,axis=axis,stratum=val,n_pores=len(idx),
                           n_backgrounds=len({pore[0][j]['group_id'] for j in idx})))
                res.compute(scope,pore,dbg,idx,["pore_recall"],draws[20],["pore_recall"])
                total+=len(idx)
            need(total==expected,"Wrong stratification denominator")
    write_rows(comp/"strata_index.csv",strata)
    write_rows(comp/"pore_strata_by_seed.csv",[r for r in res.individual if "/" in r["scope"]])
    write_rows(comp/"pore_strata_ci.csv",[r for r in res.intervals if "/" in r["scope"]])

    # Draw the same 40 backgrounds in the same order as the panel, never pool the repeated images.
    res.arms=confirm_arms
    cf=details(out,comp,"confirmation_films",480,confirm_arms,("tp",))
    cp=details(out,comp,"confirmation_pores",840,confirm_arms,("hit",))
    pairs=details(out,comp,"confirmation_pairs",80,confirm_arms,("pair_two",))
    check_films(cf,cp,confirm_arms)
    by_background(comp,"confirmation",cp,cf,confirm_arms)
    transitions(comp,"confirmation_pores",cp,keys,("hit",),comparisons,confirm_arms)
    transitions(comp,"confirmation_pairs",pairs,("group_id","image_id","scene"),("pair_two",),comparisons,confirm_arms)
    bg=sorted({r["group_id"] for r in cf[0]})
    need(len(bg)==40 and bg==sorted({r["group_id"] for r in data["blank_fp"][0]}),"Confirmation/panel background drift")
    cutoffs=[]
    for s,t,pair_table,shared in zip(SEEDS,cf,pairs,data['blank_fp']):
        index={r["image_id"]:r for r in t}
        shared_fp={r["group_id"]:r for r in shared}
        blank=[r for r in t if r["scene"]=="blank"]
        need(len(blank)==40, "Confirmation blank denominator")
        for a in confirm_arms:
            item=read(out/a/f"S{s}"/"Evaluation"/"calibration.json")["models"][a]
            need(float(item["confirmation_threshold"])==float(item["threshold"]),"Threshold changed on confirmation set")
            for r in pair_table:
                need(int(r[a+"_pair_two"])==int(int(index[r["image_id"]][a+"_tp"])==2),"Confirmation pair mismatch")
            cutoffs.append(dict(seed=s,model=a,threshold=item["threshold"],confirmation_threshold=item["confirmation_threshold"],
                         development_blank_fp=item["blank_fp"],development_n_blank=item["n_blanks"],
                         confirmation_blank_fp=sum(int(r[a+"_fp"]) for r in blank),confirmation_n_blank=len(blank),
                         n_blank_counts_different_from_panel=sum(int(r[a+"_fp"])!=int(shared_fp[r["group_id"]][a+"_fp"]) for r in blank)))
    write_rows(comp/"confirmation_thresholds.csv",cutoffs)
    res.compute("confirmation",cf,bg,range(480),DEV_MEASURES,draws[40])
    res.compute("confirmation",cp,bg,range(840),["pore_recall"],draws[40],["pore_recall"])
    res.compute("confirmation",[ [r for r in t if r["scene"]=="blank"] for t in cf],bg,range(40),["blank_fp"],draws[40])
    for name,flag,n in (("weak_recall",None,181),("isolated_recall",1,34),("multi_weak_recall",0,147)):
        sel=[i for i,r in enumerate(cp[0]) if r["weak"]=="1" and (flag is None or int(r["isolated"])==flag)]
        need(len(sel)==n,"Confirmation weak denominator changed")
        res.compute("confirmation",cp,bg,sel,[name],draws[40],[name])
    for sub in ("","pair055","pair085"):
        sel=[i for i,r in enumerate(pairs[0]) if not sub or r["scene"]==sub]
        need(len(sel)==(40 if sub else 80),"Confirmation pair denominator changed")
        res.compute("confirmation"+("_"+sub if sub else ""),pairs,bg,sel,["pair_two"],draws[40],["pair_two"])
    res.arms=allarms
