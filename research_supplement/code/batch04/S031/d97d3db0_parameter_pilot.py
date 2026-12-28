"""Predeclared development grid; no detector changes, training, or test access."""
import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
from projection import Pore, project_pores, render, layout_pores
from benchmark import candidates, match_boxes
from audit_generation_candidates import center_matches, write_csv


RADII=[1.5,3.,5.]
PSFS=[.6,1.,1.6]
STRENGTHS=[.8,1.7,3.2]
RATIOS=[.55,.85,1.10,1.55]


def convergence():
    rows=[]
    for radius,(dx,dy) in itertools.product(RADII,[(0.,0.),(.23,.41),(.49,.49)]):
        p=Pore(32+dx,32+dy,0,radius,radius,radius)
        reference=project_pores((65,65),[p],31)['thickness_px']
        volume=4*np.pi*radius**3/3
        for ss in [3,5,9,15,21,31]:
            a=project_pores((65,65),[p],ss)['thickness_px']
            ve=float(abs(a.sum()-volume)/volume)
            pe=float(np.max(abs(a-reference))/(2*radius))
            rows.append(dict(radius=radius,offset_x=dx,offset_y=dy,supersample=ss,
                volume_relative_error=ve,max_pixel_error_over_diameter=pe,
                meets_declared_tolerance=int(ve<=.005 and pe<=.01)))
    eligible=[ss for ss in [3,5,9,15,21]
              if all(r['meets_declared_tolerance'] for r in rows if r['supersample']==ss)]
    if not eligible:
        raise RuntimeError('No affordable sampling passed declared tolerance; stop before grid.')
    return rows,min(eligible)


def full_condition_rows(rows):
    summary=[]
    keys=['kind','radius','psf','input_reference_cnr','spacing_ratio']
    groups={tuple(r[k] for k in keys) for r in rows}
    for key in sorted(groups,key=str):
        a=[r for r in rows if tuple(r[k] for k in keys)==key]
        n=a[0]['pores']
        summary.append(dict(zip(keys,key),images=len(a),gt=sum(r['pores'] for r in a),
            covered_iou015=sum(r['matched_iou015'] for r in a),
            covered_center15=sum(r['matched_center15'] for r in a),
            full_iou015=sum(r['matched_iou015']==n for r in a) if n else None,
            full_center15=sum(r['matched_center15']==n for r in a) if n else None,
            clean_full_center15=sum(r['clean_matched_center15']==n for r in a) if n else None,
            mean_expected_peak_over_sigma=float(np.mean([r['expected_peak_over_sigma'] for r in a])),
            mean_candidates=float(np.mean([r['candidate_count'] for r in a]))))
    return summary


def run(out):
    start=time.perf_counter()
    if out.exists(): raise ValueError('Use a new directory; no overwrite.')
    out.mkdir(parents=True)
    design=dict(stage='DEVELOPMENT_ONLY',background_groups=10,seeds=list(range(2026112510,2026112520)),
        radii_px=RADII,psf_sigma_px=PSFS,input_reference_cnr=STRENGTHS,spacing_over_diameter=RATIOS,
        single_conditions=27,pair_conditions=108,images_including_blank=1360,
        noise_sigma=.014,shape=[96,96],white_level=255,
        reference_chord='2*radius: holds nominal per-pore input CNR constant, not physical gain',
        tolerances=dict(volume_relative_error=.005,max_pixel_error_over_diameter=.01),
        sampling_reference=31,center_tolerance_px=1.5,iou_thresholds=[.15,.3,.5],
        truth_use='One-to-one coverage diagnosis only. No truth supplied to candidate generation.',
        no_training=True,no_score_threshold=True,no_test_set=True,
        warning='Correlated variants share background; only 10 independent background groups. No real imaging claims.')
    (out/'design.json').write_text(json.dumps(design,indent=2),encoding='utf-8')
    conv,ss=convergence()
    write_csv(out/'sampling_convergence.csv',conv)
    print(f'Selected sampling: {ss} subrays per axis',flush=True)
    rows=[];examples=[]
    yy,xx=np.mgrid[:96,:96]
    conditions=[('single',r,s,c,0.) for r,s,c in itertools.product(RADII,PSFS,STRENGTHS)]
    conditions += [('pair',r,s,c,d) for r,s,c,d in itertools.product(RADII,PSFS,STRENGTHS,RATIOS)]
    for group,seed in enumerate(design['seeds']):
        rng=np.random.default_rng(seed)
        background=np.clip(.46+.035*np.exp(-((yy-48)/22)**2)+.008*np.sin(xx/12)
            +.018*gaussian_filter(rng.normal(size=xx.shape),2)+rng.normal(0,.014,xx.shape),0,1)
        cx,cy=48+rng.uniform(-4,4),48+rng.uniform(-4,4)
        angle=float(rng.uniform(0,180));sign=1 if group%2==0 else -1
        for kind,r,s,c,d in [('blank',0.,0.,0.,0.)]+conditions:
            pores=layout_pores(kind,cx,cy,radius_px=r,spacing_ratio=d,angle_deg=angle) if kind!='blank' else []
            if kind=='blank':
                image=background; masks=[];delta=np.zeros_like(background);peak=0.;clipped=0.
            else:
                result=render(background,pores,bg_sigma=.014,target_cnr=c,
                    reference_chord_px=2*r,sigma_px=s,polarity=sign,supersample=ss)
                image=result['image'];masks=result['instance_masks'];delta=result['expected_delta']
                peak=result['meta']['expected_peak_cnr'];clipped=result['meta']['clipped_influence_fraction']
            quant=np.rint(image*255).astype(np.uint8)
            boxes,_=candidates(quant/255,np.ones(xx.shape,bool),sign,255)
            refs=[]
            for m in masks:
                y,x=np.where(m);refs.append([x.min(),y.min(),x.max()+1,y.max()+1])
            clean=np.rint((.46+delta)*255)/255
            clean_boxes,_=candidates(clean,np.ones(xx.shape,bool),sign,255)
            rows.append(dict(group_id=f'GRID_DEV_{group:02}',seed=seed,polarity=sign,
                kind=kind,radius=r,psf=s,input_reference_cnr=c,spacing_ratio=d,pores=len(pores),
                candidate_count=len(boxes),matched_iou015=len(match_boxes(boxes,refs,.15)),
                matched_iou030=len(match_boxes(boxes,refs,.30)),matched_iou050=len(match_boxes(boxes,refs,.50)),
                matched_center15=center_matches(boxes,pores),clean_matched_center15=center_matches(clean_boxes,pores),
                expected_peak_over_sigma=peak,clipped_fraction=clipped))
            if group==0 and kind=='pair' and r==3 and s==1 and c==3.2:
                examples.append((d,quant,boxes,np.asarray([[p.x,p.y] for p in pores])))
        print(f'Finished {group+1}/10 groups, {len(rows)} images, elapsed {time.perf_counter()-start:.1f}s',flush=True)
    summary=full_condition_rows(rows)
    write_csv(out/'per_image.csv',rows);write_csv(out/'per_condition.csv',summary)
    # Aggregate only for compact description; full factorial table remains authoritative.
    slices=[]
    for axis,values in [('spacing_ratio',RATIOS),('radius',RADII),('psf',PSFS),('input_reference_cnr',STRENGTHS)]:
        for value in values:
            a=[r for r in rows if r['kind']=='pair' and r[axis]==value]
            slices.append(dict(axis=axis,value=value,images=len(a),
                fully_covered_iou015=sum(r['matched_iou015']==2 for r in a),
                fully_covered_center15=sum(r['matched_center15']==2 for r in a),
                clean_fully_covered_center15=sum(r['clean_matched_center15']==2 for r in a)))
    write_csv(out/'pair_marginal_summary.csv',slices)
    hashes={n:hashlib.sha256(Path(n).read_bytes()).hexdigest()
            for n in ['parameter_pilot.py','projection.py','benchmark.py','audit_generation_candidates.py']}
    meta=dict(stage='DEVELOPMENT_ONLY',design=design,selected_subrays_per_axis=ss,
        sampling_worst_errors={str(v):dict(volume=max(r['volume_relative_error'] for r in conv if r['supersample']==v),
            pixel_over_diameter=max(r['max_pixel_error_over_diameter'] for r in conv if r['supersample']==v)) for v in [3,5,9,15,21,31]},
        images=len(rows),independent_backgrounds=10,source_sha256=hashes,
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        elapsed_seconds=time.perf_counter()-start,pair_marginals=slices,
        saturated_images=sum(r['clipped_fraction']>0 for r in rows))
    (out/'results.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(11,9),layout='constrained')
    for i,r in enumerate(RADII):
        for j,s in enumerate(PSFS):
            matrix=np.array([[next(a['full_center15']/a['images'] for a in summary
                if a['kind']=='pair' and a['radius']==r and a['psf']==s
                and a['input_reference_cnr']==c and a['spacing_ratio']==d)
                for d in RATIOS] for c in STRENGTHS])
            ax=axes[i,j];im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
            ax.set_xticks(range(4),[str(d) for d in RATIOS]);ax.set_yticks(range(3),[str(c) for c in STRENGTHS])
            ax.set(title=f'r={r:g} px; PSF={s:g} px',xlabel='Spacing / diameter',ylabel='Input reference CNR')
            for a in range(3):
                for b in range(4): ax.text(b,a,f'{matrix[a,b]:.0%}',ha='center',va='center',color='white' if matrix[a,b]<.6 else 'black')
    fig.colorbar(im,ax=axes,label='Both centers covered (<=1.5 px), before score filtering',shrink=.65)
    fig.suptitle('Development grid: 10 background groups per cell; not final detection rates')
    fig.savefig(out/'pair_coverage_grid.png',dpi=150);plt.close(fig)
    np.savez_compressed(out/'example_pairs.npz',**{f'd{d}_{name}':val for d,img,box,truth in examples
        for name,val in [('image',img),('boxes',box),('true_centers',truth)]})
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
