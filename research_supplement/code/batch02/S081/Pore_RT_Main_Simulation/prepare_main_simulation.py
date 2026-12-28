"""Prepare grouped synthetic train/validation originals and paired augmentation.

No test image is rendered. Background groups are not real workpieces.
Primary appearance is an independent 2D Gaussian toy model, not ray projection.
"""
import argparse
import csv
import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from projection import Pore, layout_pores, render
from dataset import RECORD, INSTANCE, write_csv, write_image, collect_donors, ordinary_paste

KINDS=['blank','single_weak_small','single_weak_medium','single_donor',
       'single_large','single_ellipse','pair055','pair085','pair110','pair155','cluster3','cluster5']


def main_design():
    order=np.random.default_rng(2026112599).permutation(100).tolist()
    split={g:('train' if i<60 else 'val' if i<80 else 'test') for i,g in enumerate(order)}
    return dict(version='SIMULATION_DATA_DESIGN_V1',stage='PRETRAINING_DATA_QC',
        split_seed=2026112599,groups=[dict(group_id=f'SIM_G{g:03}',index=g,split=split[g],
            background_seed=2026112700+g) for g in range(100)],
        source_appearance='analytic_2D_gaussian_increment_then_PSF_not_ellipsoid_projection',
        image_shape=[128,128],white_level=255,source_scenes=KINDS,
        planned_originals=dict(train=720,val=240,test_per_family=240),
        test_families=['gaussian_primary','ellipsoid_same_forward_model_secondary',
                       'generalized_gaussian_external_toy_secondary'],
        test_status='REGISTERED_NOT_RENDERED',test_independent_background_groups=20,
        test_family_note='The three test families share the same 20 test background groups; not 60 independent groups. No realism claim.',
        pair_geometry='paired identical positions, spherical dimensions, layouts, crops and background',
        pair_strength='match global expected post-PSF scene peak, not per-pore CNR or integrated signal',
        radii=[1.5,3.,5.],psf_sigma=[.6,1.,1.6],input_reference_cnr=[.8,1.7,3.2],
        ratios=[.55,.85,1.1,1.55],subrays_per_axis=9,
        parameter_allocation='deterministic cyclic sampling of factorial combinations; not a full factorial per background',
        augmentation_scenes_per_background=12,zero_augmentation_scenes_per_background=3,
        planned_augmented_images=dict(paste=720,physics=720),
        equal_training_budget=dict(original_views_per_arm=720,extra_views_per_arm=720,
            candidates_per_class=2500,training_seeds=[42,142,242]),
        evaluation_plan=dict(primary_comparison='physics-minus-paste',primary_iou=.15,
            iou_sensitivity=[.30,.50],primary_fp_budget_per_simulated_image=1.,
            secondary_budgets=[.25,.5],weak_definition='training-only measured CNR lower third; unknowns separate',
            center_error_px=1.5,center_error_role='secondary diagnostic only',
            bootstrap_unit='background_group',bootstrap_replicates=2000),
        detector='original fixed candidates and 7-feature logistic regression; no pair splitting',
        no_real_data=True,no_training_in_this_step=True,
        limits=['Synthetic donor paste is not real defect transplant.',
                'Input CNR controls normalized size conditions, not constant attenuation/exposure.',
                'Main training labels are geometric supports; paste labels are approximate warped-template labels.',
                'Candidate coverage can cap detectability; hardest cases remain reported.'])


def background(seed):
    rng=np.random.default_rng(seed);yy,xx=np.mgrid[:128,:128]
    # Vary amplitude, band position and correlation, without calling these calibrated RT textures.
    sigma=float(rng.uniform(.012,.020))
    bg=(rng.uniform(.40,.51)+rng.uniform(.025,.060)*np.exp(-((yy-rng.uniform(48,80))/rng.uniform(20,35))**2)
        +rng.uniform(.004,.012)*np.sin(xx/rng.uniform(10,24)+rng.uniform(0,6))
        +.020*gaussian_filter(rng.normal(size=xx.shape),rng.uniform(1.3,2.8))
        +rng.normal(0,sigma,xx.shape))
    return np.clip(bg,0,1),sigma


def scene(index,j,shape):
    rng=np.random.default_rng(np.random.SeedSequence([2026112800,index,j]))
    name=KINDS[j];r=[1.5,3.,5.][(index+j)%3]
    psf=[.6,1.,1.6][(index//3+j)%3];cnr=[.8,1.7,3.2][(index//9+j)%3]
    center=shape/2+rng.uniform(-12,12,2);angle=float(rng.uniform(0,180))
    kind='single';ratio=0.
    if name=='blank':kind='zero';cnr=0.
    elif name=='single_weak_small':r=1.5;cnr=.8
    elif name=='single_weak_medium':r=3.;cnr=1.7
    elif name=='single_donor':r=3.;cnr=4.8
    elif name=='single_large':r=5.;cnr=3.2
    elif name.startswith('pair'):
        kind='pair';ratio={'pair055':.55,'pair085':.85,'pair110':1.1,'pair155':1.55}[name]
    elif name.startswith('cluster'):kind='cluster';ratio=1.05
    pores=layout_pores(kind,*center,radius_px=r,aspect_xy=1.6 if name=='single_ellipse' else 1.,
        spacing_ratio=ratio,angle_deg=angle,n_cluster=3 if name=='cluster3' else 5,seed=index*100+j)
    return pores,dict(name=name,kind=kind,radius_px=r,sigma_px=psf,input_reference_cnr=cnr,
        spacing_ratio=ratio,angle_deg=angle,center_xy=center.tolist())


def gaussian_increment(shape,pores,cnr,sigma,psf,sign):
    yy,xx=np.indices(shape);delta=np.zeros(shape)
    for p in pores:
        angle=np.deg2rad(p.angle_deg);x,y=xx-p.x,yy-p.y
        u=np.cos(angle)*x+np.sin(angle)*y;v=-np.sin(angle)*x+np.cos(angle)*y
        delta+=sigma*cnr*np.exp(-.5*((u/(.60*p.a))**2+(v/(.60*p.b))**2))
    return sign*gaussian_filter(delta,psf,mode='constant',cval=0,truncate=4)


def labels(iid,pores,shape,masks=None,cnr=0,basis='nominal_source_input_only'):
    yy,xx=np.indices(shape);objects=[]
    for k,p in enumerate(pores):
        if masks is None:
            a=np.deg2rad(p.angle_deg);x,y=xx-p.x,yy-p.y
            q=((np.cos(a)*x+np.sin(a)*y)/p.a)**2+((-np.sin(a)*x+np.cos(a)*y)/p.b)**2
            m=q<=1
        else:m=masks[k]
        y,x=np.where(m)
        if not len(x):raise ValueError('Empty support')
        objects.append(dict(image_id=iid,instance_id=str(k+1),cx_px=p.x,cy_px=p.y,
            radius_px=np.sqrt(p.a*p.b),x_min=int(x.min()),y_min=int(y.min()),
            x_max=int(x.max()+1),y_max=int(y.max()+1),cluster_id=iid if len(pores)>1 else '',
            cnr=cnr,weak=int(cnr<=1.7),cnr_basis=basis))
    return objects


def record(iid,g,variant,normal,parent='',pair=''):
    return dict(image_id=iid,workpiece_id=g['group_id'],film_id=parent or iid,split=g['split'],domain='demo',
        variant=variant,image_path=f'images/{iid}.png',roi_path='roi/full.png',normal_reviewed=str(int(normal)),
        region='simulated_band',polarity=str(1 if g['index']%2==0 else -1),white_level='255',
        parent_image_id=parent,pair_id=pair,calibration_ref='',pixel_pitch_mm='',delta_mu_per_mm='')


def prepare(out):
    if out.exists():raise ValueError('Fresh directory required; no overwrite.')
    out.mkdir(parents=True)
    design=main_design()
    design['source_hashes']={n:hashlib.sha256(Path(n).read_bytes()).hexdigest()
        for n in ['prepare_main_simulation.py','projection.py','dataset.py','benchmark.py']}
    (out/'design.json').write_text(json.dumps(design,indent=2),encoding='utf-8')
    write_csv(out/'background_register.csv',['group_id','index','split','background_seed'],design['groups'])
    for folder,size in [('original',128),('augmented',96)]:
        base=out/folder
        for d in ['images','roi']: (base/d).mkdir(parents=True)
        Image.fromarray(np.full((size,size),255,np.uint8)).save(base/'roi/full.png')
        (base/'SYNTHETIC_DEMO.txt').write_text('Program-generated development/main simulation. No real RT images.\n')
    source_records=[];source_objects=[];source_scenes=[];train_backgrounds={}
    for g in design['groups']:
        if g['split']=='test':continue
        bg,sigma=background(g['background_seed']);sign=1 if g['index']%2==0 else -1
        if g['split']=='train':train_backgrounds[g['index']]=(bg,sigma)
        for j,name in enumerate(KINDS):
            pores,recipe=scene(g['index'],j,128)
            iid=f"{g['group_id']}_{name}"
            delta=gaussian_increment(bg.shape,pores,recipe['input_reference_cnr'],sigma,recipe['sigma_px'],sign)
            write_image(out/'original/images'/f'{iid}.png',bg+delta,255)
            source_records.append(record(iid,g,'original',name=='blank'))
            source_objects+=labels(iid,pores,bg.shape,cnr=recipe['input_reference_cnr'])
            source_scenes.append(dict(image_id=iid,group_id=g['group_id'],split=g['split'],recipe=recipe,
                pores=[asdict(p) for p in pores],background_seed=g['background_seed'],sigma=sigma,
                clipped_fraction=float(np.mean((bg+delta<0)|(bg+delta>1))),source_family='gaussian'))
    write_csv(out/'original/records.csv',RECORD,source_records)
    write_csv(out/'original/instances.csv',INSTANCE,source_objects)
    with (out/'source_scenes.jsonl').open('w') as f:
        for row in source_scenes:f.write(json.dumps(row)+'\n')
    # Dedicated strong isolated TRAIN donors; no validation source participates.
    donor_recs=[r for r in source_records if r['split']=='train' and r['image_id'].endswith('_single_donor')]
    annotations={r['image_id']:[o for o in source_objects if o['image_id']==r['image_id']] for r in donor_recs}
    donors=collect_donors(out/'original',donor_recs,annotations)
    if not donors:raise ValueError('No eligible train donors')
    aug_records=[];aug_objects=[];pair_logs=[];qc=[]
    for g in design['groups']:
        if g['split']!='train':continue
        # Quantized source background crop: zero signal follows identical read/export path.
        blank=np.asarray(Image.open(out/'original/images'/f"{g['group_id']}_blank.png"))/255
        bg=blank[16:112,16:112];sigma=train_backgrounds[g['index']][1]
        sign=1 if g['index']%2==0 else -1
        for rep in range(12):
            pair=f"{g['group_id']}_A{rep:02}";typ=['zero','single','pair','cluster'][rep%4]
            rng=np.random.default_rng(np.random.SeedSequence([2026112900,g['index'],rep]))
            r=[1.5,3.,5.][(g['index']+rep)%3];psf=[.6,1.,1.6][(g['index']//3+rep)%3]
            cnr=[.8,1.7,3.2][(g['index']//9+rep)%3]
            ratio=[.55,.85,1.1,1.55][(g['index']+rep//4)%4]
            cx,cy=48+rng.uniform(-6,6,2)
            pores=layout_pores(typ,cx,cy,radius_px=r,spacing_ratio=ratio,
                angle_deg=float(rng.uniform(0,180)),n_cluster=3+(g['index']+rep)%4,seed=g['index']*100+rep)
            rendered=render(bg,pores,bg_sigma=sigma,target_cnr=0 if typ=='zero' else cnr,
                reference_chord_px=2*r,sigma_px=psf,polarity=sign,supersample=9)
            if rendered['meta']['volume_overlap_detected']:raise ValueError('Distinct targets intersect')
            peak=float(np.max(abs(rendered['expected_delta'])))
            paste,used=ordinary_paste(bg,pores,donors,rng,peak,sign)
            arrays={}
            for variant,image in [('paste',paste),('physics',rendered['image'])]:
                iid=f'{pair}_{variant}';write_image(out/'augmented/images'/f'{iid}.png',image,255)
                arrays[variant]=np.asarray(Image.open(out/'augmented/images'/f'{iid}.png'))
                aug_records.append(record(iid,g,variant,False,f"{g['group_id']}_blank",pair))
                objects=labels(iid,pores,bg.shape,rendered['instance_masks'],cnr,
                    'nominal_augmentation_input_not_measured_CNR')
                for obj in objects:
                    obj['weak']='';obj['cnr']=''
                    obj['cluster_id']=pair if len(pores)>1 else ''
                aug_objects+=objects
            rawbg=np.rint(bg*255).astype(np.uint8)
            qc.append(dict(pair_id=pair,group_id=g['group_id'],kind=typ,radius=r,psf=psf,
                input_reference_cnr=0 if typ=='zero' else cnr,ratio=ratio,pores=len(pores),
                background_sha256=hashlib.sha256(rawbg.tobytes()).hexdigest(),
                changed_paste=int(np.count_nonzero(arrays['paste']!=rawbg)),
                changed_physics=int(np.count_nonzero(arrays['physics']!=rawbg)),
                paired_pixel_identical=int(np.array_equal(arrays['paste'],arrays['physics'])),
                peak_delta_paste=float(np.max(abs(paste-bg))),peak_delta_physics=peak,
                mean_abs_delta_paste=float(np.mean(abs(paste-bg))),
                mean_abs_delta_physics=float(np.mean(abs(rendered['expected_delta'])))))
            pair_logs.append(dict(pair_id=pair,split='train',group_id=g['group_id'],crop_xywh=[16,16,96,96],
                kind=typ,pores=[asdict(p) for p in pores],sigma=sigma,sigma_px=psf,
                input_reference_cnr=0 if typ=='zero' else cnr,reference_chord_px=2*r,
                donors=used,matching='global expected scene peak only; signal integrals intentionally audited'))
        print(f"Paired {g['group_id']}; total pairs {len(qc)}",flush=True)
    write_csv(out/'augmented/records.csv',RECORD,aug_records)
    write_csv(out/'augmented/instances.csv',INSTANCE,aug_objects)
    write_csv(out/'pair_qc.csv',list(qc[0]),qc)
    with (out/'pair_scenes.jsonl').open('w') as f:
        for row in pair_logs:f.write(json.dumps(row)+'\n')
    assert len(source_records)==960 and len(aug_records)==1440 and len(qc)==720
    assert not any(r['split']=='test' for r in source_records+aug_records)
    assert all(q['changed_paste']==q['changed_physics']==0 for q in qc if q['kind']=='zero')
    assert all(u['image_id'].endswith('_single_donor') for p in pair_logs for u in p['donors'])
    summary=dict(stage='DATA_PREPARATION_NO_TRAINING',originals_train=720,originals_val=240,
        augmented_per_arm=720,paired_scenes=720,train_donors=len(donors),
        zero_signal_pairs=sum(q['kind']=='zero' for q in qc),zero_signal_changes=0,
        test_groups_registered=20,test_images_created=0,
        source_clipped_images=sum(s['clipped_fraction']>0 for s in source_scenes),
        max_pair_peak_difference=max(abs(q['peak_delta_paste']-q['peak_delta_physics']) for q in qc),
        identical_positive_pairs=sum(q['paired_pixel_identical'] for q in qc if q['kind']!='zero'),
        note='QC does not assert matching signal integrals, per-pore CNR, or realism. Source weak labels must be replaced by training-only measured strata before scoring.')
    (out/'qc_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
