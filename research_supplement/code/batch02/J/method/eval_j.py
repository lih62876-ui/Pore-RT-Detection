"""P3 comparison. Only registered development and paired-panel scores."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(var,"1")
import argparse
import sys
from pathlib import Path
import numpy as np

KIT=Path(__file__).resolve().parent
sys.path.insert(0,str(KIT/'frozen'))
from evaluate_e import read,put,sha,need,rows,write_rows,SUFFIX,dev_tables,sources
from eval_rows import panel_tables
from froc_e import build_froc
from score_detail import matched_pores

def panel_error_fields(src,scenes,pred,arm,threshold):
    for c,r in zip(src['conditions'],scenes,strict=True):
        iid=c['pair_id']
        need(iid==r['pair_id'],'Unpaired scene')
        b,s=src['ev'].sorted_valid(pred,iid)
        b=b[s>=threshold]
        need(len(b)==int(r[arm+'_pair_alarm_count']),'Detection count mismatch')
        # Preserve score_panel.match ranks, half-open pixel boxes, and the historical
        # benchmark merge proxy: the assigned box covers a missed second centre.
        xy=(b[:,:2]+b[:,2:]-1)/2
        need(np.array_equal(xy,src['old'].candidates(pred,iid,threshold)),'Sort or box coordinate drift')
        sites=np.array([[c['x1'],c['y1']],[c['x2'],c['y2']]])
        both=np.all((sites>=b[:,None,:2])&(sites<b[:,None,2:]),axis=(1,2))
        ranks=[k for k in [r[arm+'_pair_left_rank'],r[arm+'_pair_right_rank']] if k is not None]
        n=int(r[arm+'_pair_hits'])
        need(len(set(ranks))==n,'Nonunique matches')
        merged=bool(n==1 and both[ranks[0]-1])
        r.update({arm+'_'+k:x for k,x in dict(
            pair_merge=int(merged),pair_incomplete=int(n<2),pair_missed_pores=2-n,
            pair_incomplete_no_merge=int(n<2 and not merged),pair_unmatched_cover=int(n<2 and both.any()),
            wide_missed=1-int(r[arm+'_wide_center_hit'])).items()})

def verify_reference(seed,reg,films,weak,scenes,blanks,points):
    ref=read(KIT/'eval_B_reference.json')[str(seed)]
    for k in ('threshold','fp_by_blank','model_sha256','prediction_sha256','panel_prediction_sha256'):
        need(reg[k]==ref[k],'N60-B archived identity changed: '+k)
    counts={key:sum(r['N60B_'+key] for r in films) for key in ('tp','fp','abs_error')}
    counts['weak']=sum(r['N60B_hit'] for r in weak)
    need(counts==ref['dev_counts'] and sum(r['N60B_hit'] for r in weak if r['isolated'])==ref['isolated_hits'],
         'N60-B development event drift')
    need(all(sum(r['N60B_'+k] for r in scenes)==v for k,v in ref['panel_counts'].items())
         and sum(r['N60B_fp'] for r in blanks)==ref['panel_fp'],'N60-B panel event drift')
    for current,expected in zip(points,ref['froc'],strict=True):
        need(all(float(current[k])==v for k,v in expected.items()),'N60-B FROC drift')

def calculate(src,out,seed,arm,dev,panel,info):
    dest=out/arm/f'S{seed}'/'Evaluation'
    dest.mkdir(parents=True,exist_ok=True)
    reg,films,weak=dev_tables(src,arm,dev,info)
    reg.update(panel_prediction_sha256=sha(panel),panel_predictions=str(panel),development_predictions=str(dev),
               panel_sha256=src['panel_digest'],development_lock_sha256=src['dev'].DLOCK)
    need(len(weak)==104 and sum(t['isolated'] for t in weak)==21,'Weak population changed')
    with np.load(panel,allow_pickle=False) as z:pred=dict(z)
    scenes,blanks=panel_tables(src,arm,panel,reg['threshold'],pred)
    panel_error_fields(src,scenes,pred,arm,reg['threshold'])
    points,events=build_froc(src,dev,dest,arm)
    matched_pores(src,arm,dev,dest,reg,films,weak,points,events)
    if arm=='N60B':
        verify_reference(seed,reg,films,weak,scenes,blanks,points)
    for name,tab in dict(dev_films=films,weak104=weak,per_scene=scenes,blank_fp=blanks,
                         froc_points=points,froc_films=events).items():
        write_rows(dest/(name+'.csv'),tab)
    put(dest/'calibration.json',dict(status='complete',seed=seed,models={arm:reg},
        csv_hashes={p.name:sha(p) for p in dest.glob("*.csv")},
        froc_curve_hashes={p.name:sha(p) for p in dest.glob("*.npz")}))
    print('Frozen scores complete',arm,seed,reg['threshold'],reg['blank_fp'],flush=True)
    return reg

def score(root,out,seed,arm,weight,dev,panel):
    need(arm in ('N60B','J') and seed in (42,142,242),'Wrong arm or seed')
    info=dict(weights=str(weight),model_sha256=sha(weight),prediction_sha256=sha(dev),
              source='archived' if arm=='N60B' else 'trained')
    return calculate(sources(root),out,seed,arm,dev,panel,info)

def analyse(out):
    from stats_j import main
    main(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('root','out','weight','dev','panel'):
        ap.add_argument('--'+arg,type=Path,required=arg=='out')
    ap.add_argument('--seed',type=int,choices=[42,142,242])
    ap.add_argument('--arm',choices=['N60B','J'])
    a=ap.parse_args()
    if a.arm is None and a.seed is None:
        analyse(a.out)
    else:
        score(a.root,a.out,a.seed,a.arm,a.weight,a.dev,a.panel)
