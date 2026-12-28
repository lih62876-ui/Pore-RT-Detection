"""Independent tabular reconciliation of the read-only development diagnostics."""
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import numpy as np
import pandas as pd
import check_effective_augmentation as d
import round2_runtime as r


def main():
    out=d.OUT
    state=json.loads((out/'input_audit.json').read_text())
    assert state['status']=='PASSED_READ_ONLY_DEVELOPMENT_DIAGNOSTIC'
    seen=set();d.audit_access(seen);d.install_no_fit_guards()
    for name,h in state['protected_inputs_sha256'].items():assert r.sha(Path(name))==h,name
    freeze=json.loads((out/'execution_entry_freeze.json').read_text())
    assert freeze['implementation_sha256']==r.sha(d.ROOT/'check_effective_augmentation.py')
    assert freeze['test_code_sha256']==r.sha(d.ROOT/'test_effective_augmentation.py')
    for name in state['accessed_project_input_files']:
        assert d.permitted_read(name),name
    images=pd.read_csv(out/'train_image_coverage.csv')
    assert len(images)==2700 and images.stream.eq('aug').sum()==1800
    assert not images.duplicated(['n_backgrounds','stream','image_id']).any()
    assert images.matched_covered.le(images.any_covered).all()
    assert images.any_covered.le(images['gt']).all()
    group=images.groupby(['n_backgrounds','arm','stream'])
    expected=group[['gt','positive','negative','ignored','matched_covered','pairs','both_covered']].sum().sort_index()
    summary=pd.read_csv(out/'train_coverage_by_condition.csv')
    actual=summary[summary.dimension.eq('all')].set_index(['n_backgrounds','arm','stream'])[expected.columns].sort_index()
    np.testing.assert_array_equal(expected,actual)
    # Every marginal must contain the same complete data, including zero-target scenes.
    for dimension,t in summary.groupby('dimension'):
        observed=t.groupby(['n_backgrounds','arm','stream'])[expected.columns].sum().sort_index()
        np.testing.assert_array_equal(observed,expected)
    replay=pd.read_csv(out/'fit_sampling_replay.csv')
    assert len(replay)==12 and replay.positive_draws.eq(2500).all() and replay.negative_draws.eq(2500).all()
    assert replay.matches_original_fit_audit.all()
    sample=pd.read_csv(out/'fit_sampling_by_image.csv')
    for run,t in sample.groupby('run_id'):
        s=replay[replay.run_id.eq(run)].iloc[0]
        assert t.sampled_positive_draws.sum()==t.sampled_negative_draws.sum()==2500
        assert t.unique_positive_candidates.sum()==s.unique_positive_candidates
        assert t.any_gt_with_sampled_positive.sum()==s.gt_with_any_sampled_positive
        fit=json.loads((d.TRAIN/run/'fit_audit.json').read_text())['observations'][0]
        assert s.distinct_numeric_fit_vectors==fit['distinct_numeric_fit_vectors']
        assert s.distinct_numeric_positive_vectors==fit['distinct_numeric_positive_vectors']
    vals=pd.read_csv(out/'validation_per_image.csv')
    totals=pd.read_csv(out/'validation_stage_metrics.csv')
    assert len(vals)==19440 and len(totals)==81
    key=['run_id','n_backgrounds','seed','arm','budget']
    cols=d.b.COUNTS+d.EXTRA
    np.testing.assert_array_equal(vals.groupby(key)[cols].sum().sort_index(),totals.set_index(key)[cols].sort_index())
    old=pd.read_csv(d.TRAIN/'validation_per_image.csv')
    keys=['run_id','budget','image_id']
    np.testing.assert_array_equal(vals.set_index(keys)[d.b.COUNTS].sort_index(),old.set_index(keys)[d.b.COUNTS].sort_index())
    assert totals['gt'].eq(420).all() and totals.weak_gt.eq(104).all() and totals.weak_unknown_gt.eq(125).all()
    assert totals.pairs.eq(80).all() and totals.low_gt.eq(156).all()
    for m,(a,b) in d.RATIOS.items():np.testing.assert_allclose(totals[m],totals[a]/totals[b],atol=1e-12,equal_nan=True)
    inst=pd.read_csv(out/'validation_instance_details.csv')
    assert len(inst)==27*420
    main=totals[totals.budget.eq(1)].set_index('run_id')
    np.testing.assert_array_equal(inst.groupby('run_id').hit.sum().sort_index(),main.tp.sort_index())
    failed=inst[~inst.hit]
    np.testing.assert_array_equal(failed.groupby('run_id').has_candidate.sum().sort_index(),main.miss_with_candidate.sort_index())
    assert ((totals.miss_no_candidate+totals.miss_with_candidate)==totals['gt']-totals.tp).all()
    assert not d.CALLS
    paths=sorted(p for p in out.iterdir() if p.suffix=='.csv')
    r.json_write(out/'independent_tabular_audit.json',dict(status='PASSED',
        train_image_rows=len(images),replay_runs=len(replay),validation_image_rows=len(vals),
        validation_workpoints=len(totals),source_model_and_data_hashes_unchanged=True,
        all_marginal_training_tables_reconciled=True,all_validation_workpoints_reconciled=True,
        all_sampling_counts_reconciled=True,no_test_set_inputs=True,no_training_or_tuning=True,
        code_sha256=r.sha(Path(__file__)),tables_sha256={p.name:r.sha(p) for p in paths}))
    print('Independent tabular reconciliation PASSED',flush=True)


if __name__=='__main__':main()
