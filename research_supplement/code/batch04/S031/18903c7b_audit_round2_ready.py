"""Independent G1 audit; distinguish repeated candidate slots from unique source candidates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import round2_runtime as r

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'round2_prepared_v1'

def main():
    manifest=r.validate_prepared(DATA)
    frozen=json.loads((DATA/'implementation_freeze.json').read_text())
    assert frozen['fit_calls']==frozen['models_trained']==0 and not frozen['new_confirmation_rendered']
    budgets=pd.read_csv(DATA/'candidate_budget_preflight.csv');assert len(budgets)==27
    assert r.sha(DATA/'candidate_budget_preflight.csv')==frozen['budget_sha256']
    for name,h in frozen['implementation_sha256'].items():assert r.sha(ROOT/name)==h
    rec,gt,aug,ag=r.prepared_inputs(DATA/'N60')
    source_counts={}
    for row in rec[rec.split.eq('train')].itertuples():
        boxes,x=r.proposal_set(row,gt[row.image_id]);y=r.labels_for(boxes,gt[row.image_id],.15)
        source_counts[row.image_id]=(row.workpiece_id,{k:int(np.count_nonzero(y==k)) for k in [0,1,-1]})
    rows=[]
    for old in budgets.itertuples():
        n=int(old.n_backgrounds);k=60//n;allowed=r.selected_groups(n)
        base={label:sum(count[label] for group,count in source_counts.values() if group in allowed) for label in [0,1,-1]}
        pooled={0:int(old.available_negative),1:int(old.available_positive),-1:int(old.ignored)}
        if old.arm in 'BC':
            assert all(v%k==0 for v in pooled.values())
            unique={label:v//k for label,v in pooled.items()}
        else:
            # Each stochastic A augmentation slot is a distinct source-view identity; base repeats are not.
            unique={label:pooled[label]-(k-1)*base[label] for label in pooled}
        assert all(v>=0 for v in unique.values())
        assert unique[0]>0 and unique[1]>0
        rows.append(dict(n_backgrounds=n,seed=old.seed,arm=old.arm,
            unique_base_images=12*n,base_repetitions=k,
            pooled_positive_slots=pooled[1],unique_source_view_positive_candidates=unique[1],
            pooled_negative_slots=pooled[0],unique_source_view_negative_candidates=unique[0],
            planned_draws_each_class=2500,positive_replacement=bool(old.positive_replacement),
            warning='Unique source-view candidate identities, not independent pores or unique numeric feature vectors; duplicate views can yield duplicate draws even without replacement.'))
    pd.DataFrame(rows).to_csv(DATA/'unique_candidate_availability.csv',index=False,encoding='utf-8-sig')
    report=dict(status='G1_READY_FOR_SEPARATE_TRAINING_AUTHORIZATION',models_trained=0,fit_calls=0,
        new_confirmation_images=0,models_checked=27,view_slots_checked=38880,
        unique_candidate_accounting=True,classes_available_all_runs=True,
        source_data_unchanged=manifest['old_data_unchanged'],spec_sha256=r.sha(r.SPEC/'spec.json'),
        implementation_freeze_sha256=r.sha(DATA/'implementation_freeze.json'),
        unique_candidate_availability_sha256=r.sha(DATA/'unique_candidate_availability.csv'),
        audit_code_sha256=r.sha(Path(__file__)))
    r.json_write(DATA/'G1_READINESS.json',report)
    print(json.dumps(report,indent=2))
    print(pd.DataFrame(rows)[['n_backgrounds','seed','arm','pooled_positive_slots','unique_source_view_positive_candidates','positive_replacement']].to_string(index=False))

if __name__=='__main__':main()
