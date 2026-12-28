"""Use original reference classifier; train and calibrate on train/val ONLY."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from benchmark import (load_data,prepare_references,check_pairs,train_detectors,
    choose_thresholds,count_image,rates,COUNTS,proposal_set)
from dataset import write_csv


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_partitions(records,aug):
    if set(records.split)!={'train','val'} or set(records.variant)!={'original'}:
        raise ValueError('This entry point accepts original train/val ONLY; no test or placeholder rows')
    if records.groupby('workpiece_id').split.nunique().gt(1).any():
        raise ValueError('Background groups cross splits')
    if records.groupby('film_id').split.nunique().gt(1).any():
        raise ValueError('Source film crosses splits')


def serialize_threshold(t):return float(t) if np.isfinite(t) else None


def run(data,spec_path,out):
    if out.exists():raise ValueError('Fresh output directory required')
    spec=json.loads(spec_path.read_text())
    if spec['status']!='FROZEN_BEFORE_TRAINING' or spec['test_images_rendered']!=0:
        raise ValueError('Need unexposed frozen test definition')
    if spec['data_design_sha256']!=digest(data/'design.json'):
        raise ValueError('Dataset design changed after specification freeze')
    for name,h in spec['source_sha256'].items():
        if digest(name)!=h:raise ValueError('Source changed after test specification freeze: '+name)
    rec,gt=load_data(data/'original',data/'strata/instances.csv')
    aug,aug_gt=load_data(data/'augmented')
    validate_partitions(rec,aug)
    prepare_references(rec,gt);check_pairs(rec,aug,aug_gt)
    master=json.loads((data/'design.json').read_text())
    mapping={g['group_id']:g['split'] for g in master['groups']}
    if any(mapping[r.workpiece_id]!=r.split for r in rec.itertuples()):raise ValueError('Register mismatch')
    val=list(rec[rec.split.eq('val')].itertuples(index=False))
    assert len(val)==240
    out.mkdir(parents=True)
    run_spec=dict(stage='TRAIN_VAL_ONLY',test_spec_sha256=digest(spec_path),
        original_manifest_sha256=digest(data/'original/records.csv'),
        measured_labels_sha256=digest(data/'strata/instances.csv'),
        augmentation_manifest_sha256=digest(data/'augmented/records.csv'),
        seeds=[42,142,242],positive_candidates=2500,negative_candidates=2500,
        budgets=[1.,.25,.5],primary_budget=1.,primary_iou=.15,
        iou_sensitivity=[.30,.50],forbidden='No test dataset or test placeholder',
        validation_warning='Thresholds optimized on this validation set. Validation differences are not independent efficacy evidence.')
    (out/'run_spec.json').write_text(json.dumps(run_spec,indent=2),encoding='utf-8')
    metrics=[];per_image=[];models={};freeze_rows=[];checks=[]
    for seed in run_spec['seeds']:
        start=time.perf_counter();print(f'Training A/B/C with seed {seed}',flush=True)
        predictions,parameters=train_detectors(rec,aug,gt,aug_gt,.15,2500,seed)
        models[str(seed)]=parameters
        arrays={}
        for method,pred in predictions.items():
            workpoints=choose_thresholds(pred,val,gt,run_spec['budgets'],.15)
            for budget,(threshold,selection) in workpoints.items():
                counts=Counter(dict.fromkeys(COUNTS,0))
                for row in val:
                    boxes,scores=pred[row.image_id]
                    c=count_image(boxes[scores>=threshold],gt[row.image_id],.15)
                    counts.update(c)
                    per_image.append(dict(seed=seed,method=method,budget=budget,
                        image_id=row.image_id,group_id=row.workpiece_id,**c))
                assert counts['tp']==selection['val_tp'] and counts['fp']==selection['val_fp']
                assert counts['fp']<=budget*len(val)+1e-9
                metrics.append(dict(seed=seed,method=method,budget=budget,**counts,**rates(counts)))
                freeze_rows.append(dict(seed=seed,method=method,budget=budget,
                    threshold=serialize_threshold(threshold),threshold_none_means='no detections',
                    selection=selection))
            # Exact score reconstruction from exported coefficients using original feature pipeline.
            row=val[0];boxes,features=proposal_set(row,gt[row.image_id]);par=parameters[method]
            scores=expit(((features-np.array(par['scaler_mean']))/np.array(par['scaler_scale']))
                        @np.array(par['class1_coef'])+par['class1_intercept'])
            err=float(np.max(abs(scores-pred[row.image_id][1]))) if len(scores) else 0.
            if err>1e-12:raise ValueError('Exported model reconstruction failed')
            checks.append(dict(seed=seed,method=method,reconstruction_max_error=err))
            for row in val:
                boxes,scores=pred[row.image_id]
                arrays[f'{method}__{row.image_id}__boxes']=boxes
                arrays[f'{method}__{row.image_id}__scores']=scores
        np.savez_compressed(out/f'validation_predictions_seed{seed}.npz',**arrays)
        print(f'Completed seed {seed} in {time.perf_counter()-start:.1f}s',flush=True)
    write_csv(out/'validation_metrics.csv',list(metrics[0]),metrics)
    write_csv(out/'validation_per_image.csv',list(per_image[0]),per_image)
    (out/'models.json').write_text(json.dumps(models,indent=2),encoding='utf-8')
    (out/'frozen_thresholds.json').write_text(json.dumps(freeze_rows,indent=2,allow_nan=False),encoding='utf-8')
    final=dict(status='TRAINED_VALIDATION_FROZEN',test_spec_sha256=digest(spec_path),
        models_sha256=digest(out/'models.json'),thresholds_sha256=digest(out/'frozen_thresholds.json'),
        seeds=run_spec['seeds'],models=9,validation_images=240,test_images_rendered=0,test_evaluated=False,
        checks=checks,source_sha256=spec['source_sha256'],
        primary_validation_results=[r for r in metrics if r['budget']==1.],
        caution=run_spec['validation_warning'])
    (out/'model_freeze.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print(json.dumps(final,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--test-spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.data,a.test_spec,a.out)
