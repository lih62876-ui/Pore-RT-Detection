"""Development-only forward-model and unfiltered candidate audit. No training."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from projection import Pore, project_pores, render, layout_pores
from benchmark import candidates, match_boxes


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def center_matches(boxes, pores):
    if not len(boxes) or not pores:
        return 0
    # Detector boxes are symmetric around integer peak coordinates with +1 upper edge.
    centers = (boxes[:, :2] + boxes[:, 2:] - 1) / 2
    truth = np.array([[p.x, p.y] for p in pores])
    d = np.linalg.norm(centers[:, None] - truth[None], axis=2)
    weights = np.where(d <= 1.5, min(d.shape)+1+(1.5-d)/1.5, 0)
    a, b = linear_sum_assignment(-weights)
    return int(np.count_nonzero(weights[a, b]))


def run(out):
    if out.exists():
        raise ValueError('Use a fresh output directory; existing results are never overwritten.')
    out.mkdir(parents=True)
    (out/'cases').mkdir()
    checks = []
    for radius in [1.5, 3., 5.]:
        p = Pore(32, 32, 0, radius, radius, radius)
        volume = 4*np.pi*radius**3/3
        for ss in [1, 3, 5, 9]:
            a = project_pores((65, 65), [p], supersample=ss)
            checks.append(dict(test='sphere_volume', radius=radius, supersample=ss,
                               expected=volume, observed=float(a['thickness_px'].sum()),
                               abs_relative_error=float(abs(a['thickness_px'].sum()-volume)/volume)))
    bg = np.full((65, 65), .45)
    p = Pore(32, 32, 0, 3, 3, 3)
    one = project_pores(bg.shape, [p], 5)['thickness_px']
    far = project_pores(bg.shape, [p, Pore(32,32,9,3,3,3)], 5)['thickness_px']
    farther = project_pores(bg.shape, [p, Pore(32,32,15,3,3,3)], 5)['thickness_px']
    coincident = project_pores(bg.shape, [p,p], 5)['thickness_px']
    opts = dict(bg_sigma=.014, target_cnr=2.8, reference_chord_px=6, supersample=5)
    sharp = render(bg, [p], sigma_px=0, **opts)
    blur = render(bg, [p], sigma_px=1.3, **opts)
    zero = render(bg, [p], sigma_px=1.3, bg_sigma=.014, target_cnr=0)
    numerical = dict(
        separated_additivity_max_error=float(np.max(abs(far-2*one))),
        separated_depth_shift_max_error=float(np.max(abs(far-farther))),
        coincident_union_max_error=float(np.max(abs(coincident-one))),
        zero_quantized_changed_pixels=int(np.count_nonzero(np.rint(zero['image']*255)!=np.rint(bg*255))),
        psf_relative_integral_error=float(abs(blur['expected_delta'].sum()/sharp['expected_delta'].sum()-1)),
        sharp_peak_over_sigma=sharp['meta']['expected_peak_cnr'],
        blurred_peak_over_sigma=blur['meta']['expected_peak_cnr'])
    conditions = [('blank',0,0), ('single_0.8',.8,0), ('single_1.7',1.7,0),
                  ('single_3.2',3.2,0), ('pair_0.55',2.8,.55), ('pair_0.85',2.8,.85),
                  ('pair_1.10',2.8,1.10), ('pair_1.55',2.8,1.55),
                  ('cluster4',2.8,1.1), ('ellipse_single',2.8,0)]
    rows=[]; examples=[]
    yy,xx=np.mgrid[:96,:96]
    for group in range(10):
        seed=2026112500+group
        rng=np.random.default_rng(seed)
        background=np.clip(.46+.035*np.exp(-((yy-48)/22)**2)+.008*np.sin(xx/12)
                           +.018*gaussian_filter(rng.normal(size=xx.shape),2)
                           +rng.normal(0,.014,xx.shape),0,1)
        cx,cy=48+rng.uniform(-4,4),48+rng.uniform(-4,4)
        angle=float(rng.uniform(0,180)); sign=1 if group%2==0 else -1
        for name,cnr,ratio in conditions:
            if name=='blank': pores=[]
            elif name.startswith('pair'):
                pores=layout_pores('pair',cx,cy,radius_px=3,spacing_ratio=ratio,angle_deg=angle)
            elif name=='cluster4':
                pores=layout_pores('cluster',cx,cy,radius_px=3,spacing_ratio=ratio,n_cluster=4,seed=seed)
            elif name=='ellipse_single':
                pores=[Pore(cx,cy,0,5,2.4,3,angle)]
            else: pores=[Pore(cx,cy,0,3,3,3)]
            rendered=render(background,pores,bg_sigma=.014,target_cnr=cnr,
                            reference_chord_px=6,sigma_px=1.3,polarity=sign,supersample=5)
            quantized=np.rint(rendered['image']*255).astype(np.uint8)
            boxes,_=candidates(quantized/255,np.ones(xx.shape,bool),sign,255)
            refs=[]
            for m in rendered['instance_masks']:
                y,x=np.where(m); refs.append([x.min(),y.min(),x.max()+1,y.max()+1])
            matches={str(t):len(match_boxes(boxes,refs,t)) for t in [.15,.30,.50]}
            np.savez_compressed(out/'cases'/f'bg{group:02}_{name}.npz',
                image=quantized,candidate_boxes=boxes,reference_boxes=np.asarray(refs).reshape(-1,4),
                true_centers=np.asarray([[p.x,p.y] for p in pores]).reshape(-1,2),
                polarity=sign)
            clean=np.rint((.46+rendered['expected_delta'])*255)/255
            clean_boxes,_=candidates(clean,np.ones(xx.shape,bool),sign,255)
            rows.append(dict(group_id=f'DEV_BG_{group:02}',seed=seed,condition=name,
                polarity=sign,pores=len(pores),input_reference_cnr=cnr,spacing_ratio=ratio,
                candidates=len(boxes),matched_iou015=matches['0.15'],matched_iou030=matches['0.3'],
                matched_iou050=matches['0.5'],matched_center15=center_matches(boxes,pores),
                clean_matched_center15=center_matches(clean_boxes,pores),
                expected_scene_peak_over_sigma=rendered['meta']['expected_peak_cnr'],
                clipped_fraction=rendered['meta']['clipped_influence_fraction']))
            if group==0: examples.append((name,quantized,boxes,pores,rendered['expected_delta']))
        print(f'Audited background {group+1}/10',flush=True)
    summary=[]
    for name,_,_ in conditions:
        sub=[r for r in rows if r['condition']==name]; n=sub[0]['pores']
        summary.append(dict(condition=name,images=len(sub),gt=sum(r['pores'] for r in sub),
            covered_iou015=sum(r['matched_iou015'] for r in sub),
            covered_center15=sum(r['matched_center15'] for r in sub),
            fully_covered_iou015=sum(r['matched_iou015']==n for r in sub) if n else None,
            fully_covered_center15=sum(r['matched_center15']==n for r in sub) if n else None,
            clean_fully_covered_center15=sum(r['clean_matched_center15']==n for r in sub) if n else None,
            mean_unfiltered_candidates=float(np.mean([r['candidates'] for r in sub]))))
    write_csv(out/'numerical_checks.csv',checks); write_csv(out/'per_image.csv',rows)
    write_csv(out/'candidate_summary.csv',summary)
    metadata=dict(stage='DEVELOPMENT_ONLY',background_groups=10,images=len(rows),
        no_training=True,no_threshold_selection=True,test_set_used=False,
        coordinate_note='candidate peak=(xmin+xmax-1)/2; IoU refs are geometric sampled supports',
        interpretation='All candidate boxes before learned score filtering; not final detection or FP results. Clean case removes background texture/noise.',
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['projection.py','benchmark.py']},
        numerical=numerical,summary=summary)
    (out/'results.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(2,5,figsize=(15,6),layout='constrained')
    for ax,(name,img,boxes,pores,_) in zip(axes.flat,examples):
        ax.imshow(img,cmap='gray',vmin=95,vmax=155)
        for b in boxes:
            if min(b[0],b[1])>=25 and max(b[2],b[3])<=72:
                ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,color='cyan',lw=.6))
        for p in pores: ax.plot(p.x,p.y,'r+',ms=7)
        ax.set(xlim=(25,72),ylim=(72,25),title=name); ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Development pilot: red=true centers; cyan=unfiltered candidate boxes (central crop)')
    fig.savefig(out/'candidate_examples.png',dpi=150);plt.close(fig)
    print(json.dumps(numerical,indent=2)); print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
