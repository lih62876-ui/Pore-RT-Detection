"""Build a paired simulation panel from the archived N60 confirmation backgrounds and S3 source."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

KIT = Path(__file__).resolve().parent
SEPARATIONS = (0.55, 0.85, 1.10)
BLURS = (0.6, 1.0, 1.6)
ANCHORS = ('pair055', 'pair085', 'pair110')
PREFIX = 'Pore_RT_Checkpoint_S3/03_Current/Pore_RT_S1/work/e2_pilot/'
COHORT_LOCK = 'd08c72510185b681a9aebec5f88d0bfafe3a564dbe7f8e63221fd69d5067ad98'

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def jsonout(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode('utf-8'))

def csvout(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def raw_pixels(path):
    with Image.open(path) as im:
        return np.asarray(im).copy()

def quant(image):
    need(np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1, "Image clipped")
    return np.rint(255*image).astype('uint8')

def spectral_audit(upload):
    base = upload.parent/'频谱与双孔分辨实验_20261210'
    design = upload.parent/'频谱与双孔分辨实验设计_20261209/N15_paired_spectral_design.json'
    if not design.exists():
        return {'location':str(design.name), 'available_here':False}
    plan = json.loads(design.read_bytes())
    full = base/'full'
    qa = json.loads((full/'qa.json').read_bytes())
    need(qa['design_sha'] == sha(design.read_bytes()), 'Different prior spectral design')
    expect = set()
    for g in plan['groups']:
        fp=full/(g['group']+'_images.npz')
        with np.load(fp, allow_pickle=False) as bank:
            ids=bank['ids'].tolist()
            need(len(ids)==919 and len(set(ids))==919 and g['blank_id'] in ids, 'Training bank inventory')
            expect.update(ids)
    need(len(expect)==plan['counts']['total'], 'Incomplete training spectral bank')
    return {'location':'频谱与双孔分辨实验_20261210/full', 'design_sha256':qa['design_sha'],
            'scope':plan['scope'],'training_backgrounds':[g['group'] for g in plan['groups']],
            'counts':plan['counts'],'saved_ids_checked':len(expect),
            'wide_rule':'Same integrated pre-PSF signal and continuous axial second moment as pair; single Gaussian.',
            'use':'Reuse wide-control recipe; these 15 train-side backgrounds do not enter the 40-background detector endpoint.'}

def build(upload, dest, audit_path):
    old = upload/'Pore_RT_N60_B384_S42/confirmation_cohort'
    lockfile = old/'lock.json'
    need(sha(lockfile.read_bytes())==COHORT_LOCK, 'Different registered confirmation images')
    lock=json.loads(lockfile.read_bytes())
    expected_files=lock['files']
    for p,digest in expected_files.items():
        need(sha((old/p).read_bytes())==digest, 'Altered confirmed image or annotation '+p)
    training_registration=upload/'Pore_RT_N60_B384_Replication/data_registration/registration.json'
    registered=json.loads(training_registration.read_bytes())
    group_ids={g['group_id'] for g in lock['groups']}
    need(group_ids==set(registered['confirmation_background_ids']) and len(group_ids)==40 and
         group_ids.isdisjoint(registered['train_background_ids']) and group_ids.isdisjoint(registered['development_background_ids']),
         'Background assignment differs')
    prior=spectral_audit(upload)
    need(group_ids.isdisjoint(prior.get('training_backgrounds',[])), 'Prior training bank overlap')
    if prior.get('training_backgrounds'):
        need(set(prior['training_backgrounds']).issubset(registered['train_background_ids']), 'Spectral scope changed')
    need(not dest.exists(), 'Output exists; choose a fresh directory.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    old_ann={}
    for a in csv.DictReader((old/'instances.csv').open(encoding='utf8')):
        old_ann.setdefault(a['image_id'],[]).append(a)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.prepare_panel_') as tmp:
        tmp=Path(tmp)
        with zipfile.ZipFile(upload/'Pore_RT_Checkpoint_20261127_S3.zip') as z:
            for name, expected in lock['generator_sha256'].items():
                data=z.read(PREFIX+name)
                need(sha(data)==expected, 'Different source '+name)
                (tmp/name).write_bytes(data)
        sys.path.insert(0,str(tmp))
        from prepare_main_simulation import KINDS, scene, background, labels, gaussian_increment,record
        from projection import layout_pores
        from dataset import write_csv, RECORD, INSTANCE
        from measure_annotations import measure_one
        folder=tmp/'panel'
        images=folder/'images'
        images.mkdir(parents=True)
        (folder/'roi').mkdir()
        shutil.copyfile(old/'roi/full.png',folder/'roi/full.png')
        (folder/'SYNTHETIC_DEMO.txt').write_bytes(b'Gaussian synthetic paired spacing and blur panel.')
        records=[]; instances=[]; conditions=[]; manifest=[]; quality=Counter()
        max_mass=0.; max_moment_error=0.; identical_pairs=0; identical_cells=Counter()
        observed_different=Counter()
        yy,xx=np.indices((128,128))
        roi=np.ones((128,128),dtype=bool)
        def put(iid,g,img,pores,parent=None):
            px=quant(img)
            path=images/(iid+'.png')
            if parent:
                p=old/'images'/(parent+'.png')
                need(parent==iid and np.array_equal(px,raw_pixels(p)), 'Anchor image does not replay '+iid)
                shutil.copyfile(p,path)
                source='original_confirmation_png'
            else:
                Image.fromarray(px).save(path)
                source='factorial_completion'
            rec=record(iid,g,'original',not pores)
            records.append(rec)
            an=labels(iid,pores,img.shape)
            objs=[SimpleNamespace(**a) for a in an]
            for a,obj in zip(an,objs):
                val=measure_one(obj,objs,px.astype(float),roi,folder,'ellipse')
                quality[val['quality']]+=1
                cnr=val['cnr']; good=np.isfinite(cnr)
                a.update(cnr=float(cnr) if good else '', weak=int(cnr<=lock['cut']) if good else '',
                         cnr_basis='observed_local_median_ellipse_ring_MAD')
                instances.append(a)
            if parent:
                hist=old_ann.get(iid,[])
                need(len(hist)==len(an) and all(all(str(pore[f])==label[f] for f in
                       ('instance_id','x_min','x_max','y_min','y_max','weak')) and all(abs(float(pore[f])-float(label[f]))<1e-10 for f in
                       ('cx_px','cy_px','radius_px')) for pore,label in zip(an,hist)), 'Anchor annotations differ: '+iid)
            manifest.append({'image_id':iid, 'group_id':g['group_id'],'source':source,'old_image_id':parent or '',
                             'sha256':sha(path.read_bytes()),'pixel_sha256':sha(px.tobytes())})
        for g in lock['groups']:
            gid,idx,seed=g['group_id'],g['index'],g['background_seed']
            bg,noise=background(seed)
            sign=1 if idx%2==0 else -1
            blank=gid+'_blank'; put(blank,g,bg,[],blank)
            for kind in ANCHORS:
                oldid=gid+'_'+kind; j=KINDS.index(kind)
                oldpores,cfg=scene(idx,j,128)
                r=cfg['radius_px']; angle=cfg['angle_deg'];cx,cy=cfg['center_xy']
                cnr=cfg['input_reference_cnr']; amp=noise*cnr; std=.6*r
                rad=np.deg2rad(angle)
                along=np.cos(rad)*(xx-cx)+np.sin(rad)*(yy-cy)
                across=-np.sin(rad)*(xx-cx)+np.cos(rad)*(yy-cy)
                block=gid+'_'+kind
                for ratio in SEPARATIONS:
                    pores=layout_pores('pair',cx,cy,radius_px=r,spacing_ratio=ratio,angle_deg=angle,seed=idx*100+j)
                    d=2*r*ratio
                    need(np.isclose(np.hypot(pores[0].x-pores[1].x,pores[0].y-pores[1].y),d), 'Pair geometry')
                    # Preserve the pre-PSF amplitude of EACH pore, including at overlapping spacings.
                    pair0=gaussian_increment(bg.shape,pores,cnr,noise,0.,1)
                    wide_std=np.hypot(std,d/2)
                    wide0=np.exp(-.5*((along/wide_std)**2+(across/std)**2))
                    wide0*=pair0.sum()/wide0.sum()
                    max_mass=max(max_mass,abs(pair0.sum()-wide0.sum()))
                    max_moment_error=max(max_moment_error,abs(((pair0-wide0)*along**2).sum()/pair0.sum()))
                    # Historical labels use a Gaussian standard deviation of 0.60 times each geometrical semiaxis.
                    wide_obj=replace(oldpores[0],x=cx,y=cy,a=wide_std/.6,b=r)
                    for psf in BLURS:
                        tag=f'{block}_R{round(100*ratio):03d}_B{round(10*psf):02d}'
                        reused=ratio==cfg['spacing_ratio'] and psf==cfg['sigma_px']
                        iid=oldid if reused else tag+'_pair'
                        wid=tag+'_wide'
                        pair_delta=gaussian_filter(pair0,psf,mode='constant',cval=0,truncate=4)
                        wide_delta=gaussian_filter(wide0,psf,mode='constant',cval=0,truncate=4)
                        pair=bg+sign*pair_delta;wide=bg+sign*wide_delta
                        put(iid,g,pair,pores,oldid if reused else None)
                        put(wid,g,wide,[wide_obj])
                        # A direct outside-signal pixel test catches independently redrawn additive background noise.
                        # Gaussian signals have long numerical tails: use far field for this additional 8-bit QA.
                        far=np.hypot(xx-cx,yy-cy)>45
                        need(np.array_equal(quant(pair)[far],quant(bg)[far]) and
                             np.array_equal(quant(wide)[far],quant(bg)[far]), 'Far-field mismatch')
                        if np.array_equal(quant(pair),quant(wide)):
                            identical_pairs+=1
                            identical_cells[f"{ratio:.2f}|{psf:.1f}"]+=1
                        conditions.append(dict(group_id=gid,block_id=block,ratio=ratio,psf=psf,
                            pair_id=iid,wide_id=wid,blank_id=blank,polarity=sign,cx=cx,cy=cy,radius=r,
                            angle_deg=angle,x1=pores[0].x,y1=pores[0].y,x2=pores[1].x,y2=pores[1].y,
                            wide_a=wide_obj.a,wide_b=wide_obj.b,background_seed=seed,
                            input_reference_cnr=cnr,gen_noise_sigma=noise,pre_psf_pore_amplitude_DN=255*amp,
                            pre_psf_wide_mass_DN=float(wide0.sum()*255),pre_psf_pair_mass_DN=float(pair0.sum()*255),
                            pair_expected_peak_DN=float(pair_delta.max()*255),wide_expected_peak_DN=float(wide_delta.max()*255),
                            reused_pair=int(reused)))
                for alt in ANCHORS:
                    if alt>kind:
                        _,other=scene(idx,KINDS.index(alt),128)
                        for key in ('radius_px','center_xy','angle_deg','sigma_px','input_reference_cnr'):
                            observed_different[key]+=int(cfg[key]!=other[key])
        counts=Counter(m['source'] for m in manifest)
        need(counts=={'original_confirmation_png':160,'factorial_completion':2040},str(counts))
        need(len({r['image_id'] for r in records})==len(records)==2200 and len(conditions)==1080, 'Bad panel size')
        need(all(n==120 for n in Counter((p['ratio'],p['psf']) for p in conditions).values()), 'Unbalanced panel')
        need(max_mass<1e-11 and max_moment_error<1e-3, 'Wide control moments differ')
        write_csv(folder/'records.csv',RECORD,records); write_csv(folder/'instances.csv',INSTANCE,instances)
        csvout(folder/'conditions.csv',conditions); csvout(folder/'image_manifest.csv',manifest)
        meta={'scope':'Previously examined 40 independent synthetic confirmation backgrounds; 3 matched scene blocks within each. Forward evaluation with locked thresholds.',
              'source_cohort_sha256':COHORT_LOCK,'data_partition_sha256':sha(training_registration.read_bytes()),
              'source_generator_sha256':lock['generator_sha256'],'historical_strict_training_side_panel':prior,
              'additional_archived_blur_probe':'微小气孔信号模糊噪声实验_20261210/study.py uses the same 15 training backgrounds with multiple noise levels. Its peak counts are historical signal probes.',
              'older_expanded_development_fixture':'expanded_pair_development.py: 24 other backgrounds with different noise recipe and pixel spacings 3, 4, 6; distinct design and no PSF factorial.',
              'anchors':list(ANCHORS),'separations_diameter':SEPARATIONS,'psf_sigma_native_px':BLURS,
              'original_pairs_differ_field_counts_among_120_within_background_comparisons':observed_different,
              'original_single_controls':'single_large and single_ellipse archived at their own centers, orientation and signal. These are not the required centered mass/width matched one-peak controls.',
              'image_counts':dict(counts),'backgrounds':len(group_ids),'scene_blocks':120,'cells':9,
              'per_cell':{'pairs':120,'wide':120,'distinct_blanks_shared_across_cells':40},
              'blank_source':'Exact archived blank copied once per background; all images share the frozen continuous noisy background. PSF is applied to object signal only as in S3; same additive noise draw.',
              'source_pre_psf':'Gaussian analytic 2D signal, each pore peak amplitude = source input_reference_cnr * same background noise scale, no post-PSF renormalization. E=0.60*r. The pair can have a higher aggregate peak at smaller spacing.',
              'wide_source':'Single centered elliptical Gaussian following the historical wide control. Sigma_parallel=sqrt((.60*r)^2+(d/2)^2), sigma_perp=.60*r; scale to discrete pre-PSF integral of pair. Sigma PSF and polarity identical; controls match integrated signal, not peak height.',
              'quantization':'Original 128 by 128, nearest-integer 8-bit. 160 old files copied after pixel-exact and GT checks. Farther than 45 native pixels from midpoint, every constructed pair/wide is pixel-identical to its archived blank.',
              'max_wide_discrete_mass_error':float(max_mass),'max_wide_axial_second_moment_error_px2':float(max_moment_error),
              'pair_wide_identical_quantized_images':identical_pairs,'identical_per_cell':dict(identical_cells),'instance_observed_CNR_quality':quality,
              'observed_contrast':'instances.csv uses original post-export, measured local ellipse interior vs robust local detrended surrounding background CNR; unknown if insufficient pixels (never imputed). The image cue analysis also supplies center contrast and valley-to-noise per paired condition.'}
        folder.rename(dest)
        jsonout(audit_path,meta)
        print('Prepared',len(conditions),'conditions;',len(records),'images;',counts,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upload',type=Path,default=KIT.parent)
    parser.add_argument('--out',type=Path,default=KIT/'panel')
    parser.add_argument('--audit',type=Path,default=KIT/'data_audit.json')
    options=parser.parse_args()
    build(options.upload,options.out,options.audit)
