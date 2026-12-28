"""Reconstruct all exported scores, reconcile validation metrics, freeze all 27 runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import round2_runtime as r

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'round2_training_v1'

def reconstructed_scores(features,parameters):
    return expit(((features-np.array(parameters['scaler_mean']))/np.array(parameters['scaler_scale']))
        @np.array(parameters['class1_coef'])+parameters['class1_intercept'])

def main():
    if (OUT/'all_models_freeze.json').exists():raise ValueError('Do not overwrite final model freeze')
    r.validate_prepared(r.DEFAULT_DATA)
    start=json.loads((OUT/'execution_start.json').read_text())
    assert start['spec_sha256']==r.sha(r.SPEC/'spec.json')
    assert start['runner_sha256']==r.sha(ROOT/'run_round2_training.py')
    assert start['implementation_freeze_sha256']==r.sha(r.DEFAULT_DATA/'implementation_freeze.json')
    grid=pd.read_csv(r.SPEC/'model_runs_27.csv');progress=pd.read_csv(OUT/'execution_progress.csv')
    budgets=pd.read_csv(r.DEFAULT_DATA/'candidate_budget_preflight.csv')
    assert len(progress)==27 and progress.returncode.eq(0).all() and set(progress.run_id)==set(grid.run_id)
    rec,gt,aug,ag=r.prepared_inputs(r.DEFAULT_DATA/'N60')
    val=list(rec[rec.split.eq('val')].itertuples());assert len(val)==240
    features={row.image_id:r.proposal_set(row,gt[row.image_id]) for row in val}
    checks=[];per_image=[];aggregates=[];thresholds_all=[];models={};artifacts={}
    for row in grid.itertuples(index=False):
        folder=OUT/row.run_id;run=json.loads((folder/'run.json').read_text())
        fit=json.loads((folder/'fit_audit.json').read_text());obs=fit['observations']
        assert len(obs)==1 and not obs[0]['convergence_warning'] and max(obs[0]['n_iter'])<800
        assert obs[0]['fit_rows']==5000 and obs[0]['negative_rows']==obs[0]['positive_rows']==2500
        planned=budgets[budgets.n_backgrounds.eq(row.n_backgrounds)&budgets.seed.eq(row.training_seed)&budgets.arm.eq(row.arm)].iloc[0]
        assert run['fitted_classes']['0']==int(planned.available_negative)
        assert run['fitted_classes']['1']==int(planned.available_positive)
        assert run['n_backgrounds']==row.n_backgrounds and run['seed']==row.training_seed and run['arm']==row.arm
        assert not run['new_confirmation_evaluated'] and run['model_sha256']==r.sha(folder/'model.json')
        assert run['thresholds_sha256']==r.sha(folder/'thresholds.json')
        assert run['spec_sha256']==start['spec_sha256']
        par=json.loads((folder/'model.json').read_text());ths=json.loads((folder/'thresholds.json').read_text())
        assert set(float(x['budget']) for x in ths)=={1.,.5,.25}
        cached=np.load(folder/'validation_predictions.npz');maximum=0.
        for v in val:
            boxes,x=features[v.image_id];oldbox=cached[v.image_id+'__boxes'];oldscore=cached[v.image_id+'__scores']
            np.testing.assert_array_equal(boxes,oldbox)
            err=float(np.max(np.abs(reconstructed_scores(x,par)-oldscore))) if len(x) else 0.
            maximum=max(maximum,err)
        assert maximum<=1e-12
        archived=pd.read_csv(folder/'validation_metrics.csv')
        for th in ths:
            budget=float(th['budget']);cut=np.inf if th['threshold'] is None else th['threshold']
            totals=dict.fromkeys(r.COUNTS,0);pairs=both=0
            for v in val:
                boxes=cached[v.image_id+'__boxes'];score=cached[v.image_id+'__scores'];detail=[]
                counts=r.count_image(boxes[score>=cut],gt[v.image_id],.15,group_detail=detail)
                pairs+=sum(x['n_ref']==2 for x in detail)
                both+=sum(x['n_ref']==2 and x['n_matched']==2 for x in detail)
                for c in totals:totals[c]+=counts[c]
                per_image.append(dict(run_id=row.run_id,n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,
                    budget=budget,image_id=v.image_id,group_id=v.workpiece_id,**counts))
            old=archived[archived.budget.eq(budget)].iloc[0]
            assert all(int(old[c])==totals[c] for c in r.COUNTS)
            assert totals['fp']<=budget*240+1e-9 and totals['gt']==420
            assert totals['weak_gt']==104 and totals['weak_unknown_gt']==125 and pairs==80
            assert th['selection']['val_tp']==totals['tp'] and th['selection']['val_fp']==totals['fp']
            aggregates.append(dict(run_id=row.run_id,n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,
                budget=budget,**totals,**r.rates(totals),pairs=pairs,both_hit_pairs=both,double_hit_rate=both/pairs))
            thresholds_all.append(dict(run_id=row.run_id,n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,**th))
        models[row.run_id]=dict(n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,parameters=par)
        checks.append(dict(run_id=row.run_id,n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,
            score_reconstruction_max_error=maximum,validation_images=240,fit_rows=5000,
            n_iter_max=max(obs[0]['n_iter']),convergence_warning=False,
            distinct_numeric_positive_vectors=obs[0]['distinct_numeric_positive_vectors'],elapsed_seconds=fit['elapsed_seconds']))
        for name in ['model.json','thresholds.json','run.json','fit_audit.json','validation_metrics.csv']:
            artifacts[str((folder/name).relative_to(OUT))]=r.sha(folder/name)
        print('Audited '+row.run_id,flush=True)
    assert len(per_image)==19440 and len(aggregates)==81 and len(thresholds_all)==81
    table=pd.DataFrame(aggregates)
    table.to_csv(OUT/'validation_all_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(per_image).to_csv(OUT/'validation_per_image.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(checks).to_csv(OUT/'model_checks.csv',index=False,encoding='utf-8-sig')
    mean=table.groupby(['n_backgrounds','arm','budget'],sort=True)[['recall','weak_recall','double_hit_rate',
        'fp_per_film','dense_instance_recall','group_count_mae','merge_group_rate']].mean().reset_index()
    mean.to_csv(OUT/'validation_mean_metrics.csv',index=False,encoding='utf-8-sig')
    r.json_write(OUT/'models_27.json',models);r.json_write(OUT/'frozen_thresholds_81.json',thresholds_all)
    r.validate_prepared(r.DEFAULT_DATA)
    state=dict(status='ALL_27_MODELS_VALIDATION_FROZEN_CONFIRMATION_UNRENDERED',models=27,thresholds=81,
        source_spec_sha256=r.sha(r.SPEC/'spec.json'),G1_manifest_sha256=r.sha(r.DEFAULT_DATA/'prepared_manifest.json'),
        G1_implementation_freeze_sha256=r.sha(r.DEFAULT_DATA/'implementation_freeze.json'),
        training_runner_sha256=r.sha(ROOT/'run_round2_training.py'),audit_code_sha256=r.sha(Path(__file__)),
        models_sha256=r.sha(OUT/'models_27.json'),thresholds_sha256=r.sha(OUT/'frozen_thresholds_81.json'),
        validation_summary_sha256=r.sha(OUT/'validation_all_metrics.csv'),individual_artifacts_sha256=artifacts,
        validation_images=240,validation_background_groups=20,new_confirmation_images=0,new_confirmation_evaluated=False,
        all_runs_converged=True,exported_score_checks=27*240,per_image_rows_checked=19440,
        max_score_reconstruction_error=max(c['score_reconstruction_max_error'] for c in checks),
        validation_warning='Threshold selection uses this same validation set; not independent method efficacy evidence',
        no_model_or_seed_excluded=True)
    r.json_write(OUT/'all_models_freeze.json',state)
    print(mean[mean.budget.eq(1.)].to_string(index=False));print(json.dumps({k:v for k,v in state.items() if k!='individual_artifacts_sha256'},indent=2))

if __name__=='__main__':main()
