"""Collect four real arms; keep the original paired cluster resampling implementation."""
import argparse,csv,hashlib,json,os,shutil,sys,tempfile
from pathlib import Path
import numpy as np
KIT=Path(__file__).resolve().parent
sys.path.insert(0,str(KIT/"frozen"))
import aggregate_e as locked
from evaluate_e import KEYS,read,rows,write_rows,sha,need
from plot_four import plot_froc

SEEDS=locked.SEEDS
ARMS=("B","E","E1","G")
CONTRASTS=(("E1","B"),("E1","E"),("G","B"))

def folder(out,arm,seed):
    parent=KIT/"history" if arm in ("B","E") else out/arm
    return parent/f"S{seed}"/"Evaluation"

def project(row,src,dst):
    data={}
    for key,val in row.items():
        prefix,_,suffix=key.partition("_")
        if prefix in ARMS:
            if prefix==src:
                data[dst+"_"+suffix]=val
        else:
            data[key]=val
    return data

def equal(a,b):
    if a==b:return True
    try:return float(a)==float(b)
    except (TypeError,ValueError):return False

def aligned(l,r,keys):
    def key(row):return tuple(row[n] for n in keys)
    idx={key(row):row for row in r}
    need(len(idx)==len(r)==len(l)==len({key(row) for row in l}) and set(idx)=={key(row) for row in l},"Unpaired "+str(keys))
    result=[]
    for row in l:
        other=idx[key(row)]
        for col in row.keys() & other.keys():
            need(equal(row[col],other[col]),f"Conflicting {col} at {key(row)}: {row[col]} vs {other[col]}")
        result.append({**row,**other})
    return result

def projections(out,tmp,new,ref):
    for seed in SEEDS:
        dest=tmp/f"S{seed}"/"Evaluation"
        dest.mkdir(parents=True)
        models={};points=[];tables={}
        for src,dst in ((ref,"B"),(new,"E")):
            directory=folder(out,src,seed)
            registry=read(directory/"calibration.json")
            models[dst]=registry["models"][src]
            need(set(models[dst]["fp_by_blank"])==set(read(folder(out,"B",seed)/"calibration.json")["models"]["B"]["fp_by_blank"]),"Calibration blank IDs changed")
            for nm,expected in {**registry["csv_hashes"],**registry["froc_curve_hashes"]}.items():
                need(sha(directory/nm)==expected,"Frozen score product changed "+str(directory/nm))
            for name,keys in KEYS.items():
                this=[project(row,src,dst) for row in rows(directory/(name+".csv"))]
                tables[name]=aligned(tables[name],this,keys) if name in tables else this
            points += [dict(row,model=dst) for row in rows(directory/"froc_points.csv") if row["model"]==src]
            shutil.copyfile(directory/f"froc_state_{src}.npz",dest/f"froc_state_{dst}.npz")
        for name,table in tables.items():write_rows(dest/(name+".csv"),table)
        write_rows(dest/"froc_points.csv",points)
        (dest/"calibration.json").write_text(json.dumps(dict(models=models)),encoding="utf8")

def main(out):
    comp=out/"Comparison";comp.mkdir(exist_ok=True,parents=True)
    per={};means={};diff=[];ds=[];op={};changes=[];curves={}
    for new,ref in CONTRASTS:
        with tempfile.TemporaryDirectory(dir=out,prefix=".stats_") as temp:
            t=Path(temp);projections(out,t,new,ref);locked.main(t)
            reader=lambda name:rows(t/"Comparison"/name)
            for row in reader("per_seed.csv"):
                base={q:row[q] for q in ("scope","metric","seed")}
                for label,arm in (("B",ref),("E",new)):
                    key=(*base.values(),arm)
                    record=dict(base,arm=arm,numerator=row[label+"_numerator"],denominator=row[label+"_denominator"],value=row[label])
                    need(key not in per or per[key]==record,"Repeated arm mismatch")
                    per[key]=record
                ds.append(dict(base,contrast=new+"-"+ref,delta=row["E_minus_B"]))
            for row in reader("mean_sd_cluster_ci.csv"):
                base={q:row[q] for q in ("scope","metric","units","n_units","n_backgrounds")}
                for label,arm in (("B",ref),("E",new)):
                    means[row["scope"],row["metric"],arm]=dict(base,arm=arm,mean=row[label+"_mean"],sd=row[label+"_sd"])
                diff.append(dict(base,contrast=new+"-"+ref,**{q.removeprefix("E_minus_B_"):v for q,v in row.items() if q.startswith("E_minus_B_")}))
            for row in reader("paired_transitions.csv"):
                changes.append(dict(row,reference=ref,model=new))
            for row in reader("operating_points.csv"):
                arm={"B":ref,"E":new}[row["model"]];op[arm,row["seed"]]=dict(row,model=arm)
    for name,data in (("per_seed.csv",list(per.values())),("mean_sd.csv",list(means.values())),("paired_delta_by_seed.csv",ds),
                      ("paired_cluster_ci.csv",diff),("operating_points.csv",list(op.values())),("paired_transitions.csv",changes)):
        write_rows(comp/name,data)
    for seed in SEEDS:
        for arm in ARMS:
            with np.load(folder(out,arm,seed)/f"froc_state_{arm}.npz",allow_pickle=False) as z:
                curves[seed,arm]=z["values"].sum(axis=1)
    plot_froc(comp,curves,SEEDS,ARMS)
    for name in KEYS:
        product=[]
        for seed in SEEDS:
            merged=None
            for arm in ARMS:
                records=[project(r,arm,arm) for r in rows(folder(out,arm,seed)/(name+".csv"))]
                merged=records if merged is None else aligned(merged,records,KEYS[name])
            product.extend(dict(seed=seed,**r) for r in merged)
        write_rows(comp/(name+"_four_arms.csv"),product)
        if name=="per_scene":
            for label,ratio,psf,flag,n in (("clue25",1.10,.6,"specific_clue",25),("identical29",.55,1.6,"pair_wide_same_pixels",29)):
                focus=[r for r in product if float(r["ratio"])==ratio and float(r["psf"])==psf and int(r[flag])]
                need(len(focus)==3*n,label+" changed");write_rows(comp/(label+"_detail.csv"),focus)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out.resolve())
