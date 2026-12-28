"""Validate design metadata only. Does not execute the experiment."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def main():
    s=json.loads((HERE/'spec.json').read_text())
    sets=pd.read_csv(HERE/'training_subsets.csv');donors=pd.read_csv(HERE/'allowed_donors.csv')
    slots=pd.read_csv(HERE/'view_slots.csv');runs=pd.read_csv(HERE/'model_runs_27.csv')
    held=pd.read_csv(HERE/'heldout_backgrounds.csv');val=pd.read_csv(HERE/'common_validation_groups.csv')
    assert s['status']=='DESIGN_FIXED_EXECUTION_NOT_AUTHORIZED'
    assert len(runs)==27 and len(held)==60 and len(val)==20 and len(slots)==12960
    assert not runs.duplicated(['n_backgrounds','arm','training_seed']).any()
    groups={n:set(sets[sets.n_backgrounds.eq(n)].group_id) for n in [15,30,60]}
    assert groups[15]<groups[30]<groups[60] and all(len(groups[n])==n for n in groups)
    assert all(groups[n].isdisjoint(set(val.group_id)) for n in groups)
    for n in groups:
        assert set(donors[donors.n_backgrounds.eq(n)].group_id)==groups[n]
        for (seed,stream),part in slots[slots.n_backgrounds.eq(n)].groupby(['training_seed','stream']):
            assert len(part)==720 and part.source_id.nunique()==12*n
            assert part.source_id.value_counts().eq(60//n).all()
            if stream=='extra':
                assert part.A_source_id.nunique()==12*n and part.A_augmentation_seed.nunique()==720
    assert slots[slots.stream.eq('extra')].A_augmentation_seed.nunique()==6480
    for name,h in s['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    assert all(abs(a-b)<1e-12 for a,b in zip(s['primary_quantiles'],
        [(1-s['primary_two_sided_interval'])/2,1-(1-s['primary_two_sided_interval'])/2]))
    assert s['round2_images_rendered']==s['round2_models_trained']==0 and not s['new_test_evaluated']
    result=dict(status='PASS',registered_models=27,registered_view_slots=12960,
        donor_permissions=105,nested_subsets_checked=True,budget_multiplicities_checked=True,
        shared_validation_disjoint_from_train=True,source_fingerprints_match=True,
        test_registered_not_rendered=True,new_training_not_started=True)
    (HERE/'design_check.json').write_text(json.dumps(result,indent=2))
    files=sorted(p for p in HERE.iterdir() if p.is_file() and p.name!='SPEC_SHA256SUMS.txt')
    (HERE/'SPEC_SHA256SUMS.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
