"""Round-2 fixed-budget preparation and preflight. Training requires a separate explicit command."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

from dataset import read_csv, write_csv, write_image, collect_donors, ordinary_paste, RECORD, INSTANCE
from projection import Pore
from benchmark import (load_data, prepare_references, check_pairs, proposal_set, labels_for,
                       MODEL_ARMS, choose_thresholds, count_image, rates, COUNTS)

ROOT=Path(__file__).resolve().parent
SPEC=ROOT/'round2_spec_v1'
SOURCE=ROOT/'main_simulation_v1_1'
DEFAULT_DATA=ROOT/'round2_prepared_v1'
IMPLEMENTATION_FILES=['round2_runtime.py','test_round2_runtime.py','round2_spec_v1/audit_spec.py']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def json_write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def spec_check():
    spec=json.loads((SPEC/'spec.json').read_text())
    if spec['version']!='ROUND2_DATA_AMOUNT_AUGMENTATION_V1':raise ValueError('Unsupported specification')
    for name,h in spec['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Source changed: '+name)
    # Check every previously registered design file, not merely spec.json.
    for line in (SPEC/'SPEC_SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ',1)
        if sha(SPEC/name)!=h:raise ValueError('Registered design changed: '+name)
    return spec

def selected_groups(n):
    s=pd.read_csv(SPEC/'training_subsets.csv')
    part=s[s.n_backgrounds.eq(n)]
    if n not in [15,30,60] or part.group_id.nunique()!=n:raise ValueError('Invalid training subset')
    return set(part.group_id)

def checked_slots(n,seed):
    slots=pd.read_csv(SPEC/'view_slots.csv')
    slots=slots[slots.n_backgrounds.eq(n)&slots.training_seed.eq(seed)]
    if seed not in [42,142,242]:raise ValueError('Undeclared seed')
    for stream in ['base_all_arms','extra']:
        p=slots[slots.stream.eq(stream)]
        if len(p)!=720 or p.slot.nunique()!=720 or p.source_id.nunique()!=12*n:
            raise ValueError('View slot budget changed')
        if not p.source_id.value_counts().eq(60//n).all():raise ValueError('Unbalanced source repetitions')
    if slots.empty:raise ValueError('Missing view slots')
    return slots

def paired_rng(group_index,rep):
    return np.random.default_rng(np.random.SeedSequence([202611250500,int(group_index),int(rep)]))

def ensure_permissions(used,allowed):
    if any(u['image_id'] not in allowed for u in used):raise ValueError('Donor from outside allowed subset')

def prepared_inputs(folder):
    originals,gt=load_data(folder/'original',folder/'strata/instances.csv')
    aug,ag=load_data(folder/'augmented')
    if set(originals.split)!={'train','val'} or set(aug.split)!={'train'}:
        raise ValueError('Train/val-only entry; test or placeholder records forbidden')
    if originals.groupby('workpiece_id').split.nunique().gt(1).any():raise ValueError('Split leakage')
    prepare_references(originals,gt);check_pairs(originals,aug,ag)
    return originals,gt,aug,ag

def prepare(out):
    spec_check()
    if out.exists():raise ValueError('Fresh data output required')
    out.mkdir()
    old_records=read_csv(SOURCE/'original/records.csv')
    nominal=read_csv(SOURCE/'original/instances.csv')
    measured=read_csv(SOURCE/'strata/instances.csv')
    old_aug=read_csv(SOURCE/'augmented/records.csv')
    aug_labels=read_csv(SOURCE/'augmented/instances.csv')
    pair_scenes={r['pair_id']:r for r in map(json.loads,(SOURCE/'pair_scenes.jsonl').read_text().splitlines())}
    qc=pd.read_csv(SOURCE/'pair_qc.csv').set_index('pair_id')
    group_info={r['group_id']:r for r in json.loads((SOURCE/'design.json').read_text())['groups']}
    # Main data must remain unchanged; new images never overwrite first-round pixels.
    protected={str(p.relative_to(ROOT)):sha(p) for p in SOURCE.rglob('*') if p.is_file()}
    design_files={p.name:sha(p) for p in SPEC.iterdir() if p.is_file() and p.suffix!='.pyc'}
    progress=[];donor_log=[];data_hashes={};all_c={}
    for n in [15,30,60]:
        groups=selected_groups(n);folder=out/f'N{n:02}'
        for sub in ['original/images','original/roi','augmented/images','augmented/roi','strata']:
            (folder/sub).mkdir(parents=True)
        orig=[r for r in old_records if r['split']=='val' or r['workpiece_id'] in groups]
        ids={r['image_id'] for r in orig};trainids={r['image_id'] for r in orig if r['split']=='train'}
        assert len(trainids)==12*n and sum(r['split']=='val' for r in orig)==240
        for r in orig:shutil.copy2(SOURCE/'original'/r['image_path'],folder/'original'/r['image_path'])
        shutil.copy2(SOURCE/'original/roi/full.png',folder/'original/roi/full.png')
        shutil.copy2(SOURCE/'augmented/roi/full.png',folder/'augmented/roi/full.png')
        for where in ['original','augmented']:
            (folder/where/'SYNTHETIC_DEMO.txt').write_text('Round2 grouped synthetic train/val preparation. No test images.\n')
        write_csv(folder/'original/records.csv',RECORD,orig)
        write_csv(folder/'original/instances.csv',INSTANCE,[r for r in nominal if r['image_id'] in ids])
        cols=list(measured[0]);write_csv(folder/'strata/instances.csv',cols,[r for r in measured if r['image_id'] in ids])
        shutil.copy2(SOURCE/'strata/stratum.json',folder/'strata/historical_cut_reference.json')
        allowed={g+'_single_donor' for g in groups}
        donor_rec=sorted([r for r in orig if r['image_id'] in allowed],key=lambda r:r['workpiece_id'])
        annotations={r['image_id']:[o for o in nominal if o['image_id']==r['image_id']] for r in donor_rec}
        donors=collect_donors(SOURCE/'original',donor_rec,annotations)
        if {r[0] for r in donors}!=allowed:raise ValueError('Expected donor unavailable; do not silently relax donor rules')
        donor_log.extend(dict(n_backgrounds=n,donor_image_id=d[0],instance_id=d[1]) for d in donors)
        ar=[r for r in old_aug if r['workpiece_id'] in groups]
        aids={r['image_id'] for r in ar};al=[r for r in aug_labels if r['image_id'] in aids]
        assert len(ar)==24*n
        bypair=defaultdict(list)
        for r in ar:bypair[r['pair_id']].append(r)
        provenance=[];zero=0;c_identical=0
        for pair in sorted(bypair):
            s=pair_scenes[pair];index=group_info[s['group_id']]['index'];rep=int(pair.rsplit('A',1)[1])
            rows={r['variant']:r for r in bypair[pair]}
            bgid=s['group_id']+'_blank';parent=next(r for r in orig if r['image_id']==bgid)
            raw=np.array(Image.open(SOURCE/'original'/parent['image_path']))
            x,y,w,h=s['crop_xywh'];bg=raw[y:y+h,x:x+w].astype(float)/255
            pores=[Pore(**p) for p in s['pores']]
            paste,used=ordinary_paste(bg,pores,donors,paired_rng(index,rep),float(qc.loc[pair,'peak_delta_physics']),int(parent['polarity']))
            ensure_permissions(used,allowed)
            write_image(folder/'augmented'/rows['paste']['image_path'],paste,255)
            src=SOURCE/'augmented'/rows['physics']['image_path'];dst=folder/'augmented'/rows['physics']['image_path']
            shutil.copy2(src,dst);assert sha(src)==sha(dst);c_identical+=1
            if pair in all_c:assert sha(dst)==all_c[pair]
            else:all_c[pair]=sha(dst)
            if not pores:
                assert np.array_equal(np.array(Image.open(folder/'augmented'/rows['paste']['image_path'])),raw[y:y+h,x:x+w])
                assert np.array_equal(np.array(Image.open(dst)),raw[y:y+h,x:x+w]);zero+=1
            provenance.append(dict(pair_id=pair,group_id=s['group_id'],pores=len(pores),
                B_donors=used,B_donor_namespace=202611250500,C_source='unchanged_first_round_C',
                physics_sha256=sha(dst),paste_sha256=sha(folder/'augmented'/rows['paste']['image_path'])))
        write_csv(folder/'augmented/records.csv',RECORD,ar);write_csv(folder/'augmented/instances.csv',INSTANCE,al)
        json_write(folder/'donor_provenance.json',provenance)
        # Reject identical image content across training and validation, including augmentations.
        images={}
        for sub,rows in [('original',orig),('augmented',ar)]:
            for r in rows:
                image=np.array(Image.open(folder/sub/r['image_path']))
                key=(image.shape,hashlib.sha256(image.tobytes()).hexdigest())
                if key in images and images[key]!=r['split']:raise ValueError('Pixel-content split leak')
                images[key]=r['split']
        rec,gt,aug,ag=prepared_inputs(folder)
        assert set(rec[rec.split.eq('train')].workpiece_id)==groups
        if set(aug.workpiece_id)!=groups:raise ValueError('Augmentation outside subset')
        progress.append(dict(n_backgrounds=n,unique_train_images=12*n,validation_images=240,
            unique_pairs=12*n,augmented_images=24*n,allowed_donors=len(allowed),actual_donors=len(donors),
            zero_pairs_checked=zero,C_pixel_identity_checks=c_identical,pair_checks_pass=True,content_split_leak=False))
        for p in folder.rglob('*'):
            if p.is_file():data_hashes[str(p.relative_to(out))]=sha(p)
        print(f'Prepared N={n}: {12*n} unique source images, {12*n} paired augmentation scenes',flush=True)
    assert protected=={str(p.relative_to(ROOT)):sha(p) for p in SOURCE.rglob('*') if p.is_file()}
    write_csv(out/'data_qc.csv',list(progress[0]),progress)
    write_csv(out/'actual_donors.csv',list(donor_log[0]),donor_log)
    json_write(out/'prepared_manifest.json',dict(status='TRAIN_VAL_DATA_PREPARED_NOT_TRAINED',
        source_spec_sha256=sha(SPEC/'spec.json'),registered_design_files_sha256=design_files,
        data_files_sha256=data_hashes,old_data_unchanged=True,new_confirmation_rendered=False,
        models_trained=0,preparation_code_sha256=sha(Path(__file__)),datasets=progress))

def validate_prepared(out):
    spec_check();manifest=json.loads((out/'prepared_manifest.json').read_text())
    if manifest['source_spec_sha256']!=sha(SPEC/'spec.json'):raise ValueError('Prepared data use another design')
    for name,h in manifest['data_files_sha256'].items():
        if sha(out/name)!=h:raise ValueError('Prepared data changed: '+name)
    return manifest

def view_arrays(n,seed,arm,out,cache=None):
    """Yield exactly 1440 feature/label view slots. Never fits a classifier."""
    if arm not in 'ABC' or len(arm)!=1:raise ValueError('Unknown arm')
    groups=selected_groups(n);rec,gt,aug,ag=prepared_inputs(out/f'N{n:02}')
    if set(rec[rec.split.eq('train')].workpiece_id)!=groups:raise ValueError('Training source mismatch')
    original={r.image_id:r for r in rec[rec.split.eq('train')].itertuples()}
    added={(r.pair_id,r.variant):r for r in aug.itertuples()};slots=checked_slots(n,seed)
    cache={} if cache is None else cache
    def cached(row,truth):
        key=(str(row.folder),row.image_id)
        if key not in cache:
            boxes,x=proposal_set(row,truth);cache[key]=(x,labels_for(boxes,truth,.15))
        return cache[key]
    for slot in slots[slots.stream.eq('base_all_arms')].sort_values('slot').itertuples():
        row=original[slot.source_id];yield cached(row,gt[row.image_id])
    for slot in slots[slots.stream.eq('extra')].sort_values('slot').itertuples():
        if arm=='A':
            row=original[slot.A_source_id]
            boxes,x=proposal_set(row,gt[row.image_id],augment_rng=np.random.default_rng(int(slot.A_augmentation_seed)))
            yield x,labels_for(boxes,gt[row.image_id],.15)
        else:
            row=added[(slot.source_id,'paste' if arm=='B' else 'physics')]
            yield cached(row,ag[row.image_id])

def preflight(out):
    manifest=validate_prepared(out)
    if (out/'implementation_freeze.json').exists():raise ValueError('Do not overwrite completed preflight')
    budgets=[]
    for n in [15,30,60]:
        cache={}
        for seed in [42,142,242]:
            for arm in 'ABC':
                counts={-1:0,0:0,1:0};views=0
                for x,y in view_arrays(n,seed,arm,out,cache):
                    if x.ndim!=2 or x.shape[1]!=7 or len(x)!=len(y):raise ValueError('Feature/label mismatch')
                    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
                    views+=1
                    for label in counts:counts[label]+=int(np.count_nonzero(y==label))
                if views!=1440 or not counts[0] or not counts[1]:raise ValueError('Unavailable class or incorrect view budget')
                budgets.append(dict(n_backgrounds=n,seed=seed,arm=arm,base_views=720,extra_views=720,
                    available_negative=counts[0],available_positive=counts[1],ignored=counts[-1],
                    planned_negative_draws=2500,planned_positive_draws=2500,
                    negative_replacement=counts[0]<2500,positive_replacement=counts[1]<2500,fit_calls=0))
                print(f'Preflight N{n} seed{seed} {arm}: views={views}, pos={counts[1]}, neg={counts[0]}',flush=True)
    write_csv(out/'candidate_budget_preflight.csv',list(budgets[0]),budgets)
    validate_prepared(out)
    impl={name:sha(ROOT/name) for name in IMPLEMENTATION_FILES}
    json_write(out/'implementation_freeze.json',dict(status='G1_PREFLIGHT_COMPLETE_NOT_TRAINED',
        spec_sha256=sha(SPEC/'spec.json'),spec_checksums_sha256=sha(SPEC/'SPEC_SHA256SUMS.txt'),
        prepared_manifest_sha256=sha(out/'prepared_manifest.json'),budget_sha256=sha(out/'candidate_budget_preflight.csv'),
        implementation_sha256=impl,runs_checked=27,view_slots_checked=27*1440,fit_calls=0,
        new_confirmation_rendered=False,models_trained=0))

def train_one(n,seed,arm,data,out,authorize):
    """Optional future G2 command, disabled unless explicitly requested with authorization switch."""
    if not authorize:raise ValueError('Explicit --authorize-training is required; preflight never trains')
    frozen=json.loads((data/'implementation_freeze.json').read_text())
    for name,h in frozen['implementation_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Implementation changed after preflight')
    validate_prepared(data)
    if sha(data/'prepared_manifest.json')!=frozen['prepared_manifest_sha256']:raise ValueError('Data manifest changed')
    if sha(SPEC/'spec.json')!=frozen['spec_sha256']:raise ValueError('Design changed')
    if out.exists():raise ValueError('Fresh run output required')
    out.mkdir(parents=True)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    views=list(view_arrays(n,seed,arm,data));X=np.vstack([x for x,y in views]);y=np.concatenate([y for x,y in views])
    rng=np.random.default_rng(seed+19);sample=[];available={}
    for label in [0,1]:
        ix=np.flatnonzero(y==label)
        if not len(ix):raise ValueError('Empty training class')
        available[str(label)]=len(ix);sample.append(rng.choice(ix,2500,replace=len(ix)<2500))
    chosen=rng.permutation(np.concatenate(sample))
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=800,solver='lbfgs',random_state=seed))
    model.fit(X[chosen],y[chosen])
    rec,gt,aug,ag=prepared_inputs(data/f'N{n:02}');val=list(rec[rec.split.eq('val')].itertuples());pred={};arrays={}
    for row in val:
        box,features=proposal_set(row,gt[row.image_id]);score=model.predict_proba(features)[:,1] if len(box) else np.array([])
        pred[row.image_id]=(box,score);arrays[row.image_id+'__boxes']=box;arrays[row.image_id+'__scores']=score
    th=choose_thresholds(pred,val,gt,[1.,.5,.25],.15);thresholds=[];metrics=[]
    for budget,(threshold,selection) in th.items():
        thresholds.append(dict(budget=budget,threshold=float(threshold) if np.isfinite(threshold) else None,selection=selection))
        counts=dict.fromkeys(COUNTS,0)
        for row in val:
            box,score=pred[row.image_id];c=count_image(box[score>=threshold],gt[row.image_id],.15)
            for key in counts:counts[key]+=c[key]
        metrics.append(dict(budget=budget,**counts,**rates(counts)))
    scale=model.steps[0][1];lr=model.steps[1][1]
    parameters=dict(scaler_mean=scale.mean_.tolist(),scaler_scale=scale.scale_.tolist(),
        class1_coef=lr.coef_[0].tolist(),class1_intercept=float(lr.intercept_[0]))
    json_write(out/'model.json',parameters);json_write(out/'thresholds.json',thresholds)
    json_write(out/'run.json',dict(status='ONE_MODEL_TRAINED_VAL_FROZEN',n_backgrounds=n,seed=seed,arm=arm,
        fitted_classes=available,fit_samples=5000,base_views=720,extra_views=720,
        spec_sha256=sha(SPEC/'spec.json'),implementation_freeze_sha256=sha(data/'implementation_freeze.json'),
        model_sha256=sha(out/'model.json'),thresholds_sha256=sha(out/'thresholds.json'),new_confirmation_evaluated=False))
    np.savez_compressed(out/'validation_predictions.npz',**arrays)
    write_csv(out/'validation_metrics.csv',list(metrics[0]),metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    for name in ['prepare','preflight']:
        q=sub.add_parser(name);q.add_argument('--data',type=Path,default=DEFAULT_DATA)
    q=sub.add_parser('train-one');q.add_argument('--data',type=Path,default=DEFAULT_DATA)
    q.add_argument('--n',type=int,choices=[15,30,60],required=True);q.add_argument('--seed',type=int,choices=[42,142,242],required=True)
    q.add_argument('--arm',choices=list('ABC'),required=True);q.add_argument('--out',type=Path,required=True)
    q.add_argument('--authorize-training',action='store_true')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.data)
    elif a.command=='preflight':preflight(a.data)
    else:train_one(a.n,a.seed,a.arm,a.data,a.out,a.authorize_training)
