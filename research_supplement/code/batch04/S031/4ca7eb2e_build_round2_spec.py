"""Register an auditable round-2 design. Never renders, trains, scores, or reads test outcomes."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'round2_spec_v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')

def main():
    if (OUT/'spec.json').exists():raise ValueError('Do not overwrite a registered design')
    OUT.mkdir(exist_ok=True)
    register=pd.read_csv(ROOT/'main_simulation_v1_1/background_register.csv')
    train=register[register.split.eq('train')].sort_values('group_id')
    order=np.random.default_rng(202611250400).permutation(train.group_id.to_numpy()).tolist()
    assert len(order)==60 and len(set(order))==60
    origins=pd.read_csv(ROOT/'main_simulation_v1_1/original/records.csv',keep_default_na=False)
    originals=origins[origins.split.eq('train')]
    pairs=pd.read_csv(ROOT/'main_simulation_v1_1/augmented/records.csv',keep_default_na=False)
    pairs=pairs[pairs.variant.eq('physics')]
    subsets=[];donors=[];slots=[];runs=[]
    for n in [15,30,60]:
        groups=set(order[:n]);k=60//n
        for rank,g in enumerate(order[:n],1):
            r=train[train.group_id.eq(g)].iloc[0]
            subsets.append(dict(n_backgrounds=n,subset_rank=rank,group_id=g,background_seed=int(r.background_seed),split='train'))
            donors.append(dict(n_backgrounds=n,donor_image_id=g+'_single_donor',group_id=g,split='train',role='only_allowed_simulated_donor'))
        base=originals[originals.workpiece_id.isin(groups)].sort_values('image_id').image_id.tolist()
        extra=pairs[pairs.workpiece_id.isin(groups)].sort_values('pair_id').pair_id.tolist()
        assert len(base)==len(extra)==12*n
        for seed in [42,142,242]:
            # Lists include duplicates intentionally: no hidden increase of unique source data.
            baselist=base*k;extralist=extra*k
            rng=np.random.default_rng(np.random.SeedSequence([202611250600,n,seed]))
            bs=rng.permutation(len(baselist));es=rng.permutation(len(extralist))
            for pos in range(720):
                slots.append(dict(n_backgrounds=n,training_seed=seed,stream='base_all_arms',slot=pos,
                    source_id=baselist[int(bs[pos])],source_is_existing_pair=False,repeat_per_unique_source=k,
                    A_augmentation_seed='',BC_generation_namespace=202611250500))
                slots.append(dict(n_backgrounds=n,training_seed=seed,stream='extra',slot=pos,
                    source_id=extralist[int(es[pos])],source_is_existing_pair=True,repeat_per_unique_source=k,
                    A_source_id=baselist[int(bs[pos])],
                    A_augmentation_seed=202611250700000+n*100000+seed*1000+pos,
                    BC_generation_namespace=202611250500))
            for arm in 'ABC':
                runs.append(dict(run_id=f'R2_N{n:02}_{arm}_S{seed}',n_backgrounds=n,arm=arm,training_seed=seed,
                    base_view_slots=720,extra_view_slots=720,positive_candidates=2500,negative_candidates=2500,
                    unique_base_images=12*n,unique_extra_sources=12*n,source_repeat=k,status='PLANNED_NOT_TRAINED'))
    write(subsets,'training_subsets.csv');write(donors,'allowed_donors.csv');write(slots,'view_slots.csv');write(runs,'model_runs_27.csv')
    heldout=[dict(group_id=f'R2_HOLDOUT_{j:03}',background_seed=202611250300+j,scene_index=1000+j,
        split='test_registered_not_rendered',images_per_group=12) for j in range(60)]
    oldseeds=set(register.background_seed)
    oldseeds.update(range(202611250100,202611250120))
    assert not oldseeds.intersection(r['background_seed'] for r in heldout)
    write(heldout,'heldout_backgrounds.csv')
    write(register[register.split.eq('val')].to_dict('records'),'common_validation_groups.csv')
    fields=[('family','fixed_gaussian_primary'),('n_backgrounds','15/30/60'),('seed','42/142/242'),
        ('arm','A/B/C'),('budget','1/0.5/0.25'),('iou','0.15/0.30/0.50'),('background_groups','60'),
        ('weak_gt','measured-only, common frozen cut'),('weak_unknown_gt','explicit'),('weak_recall','primary'),
        ('pair_total','all n_ref=2 scenes'),('double_hit_rate','primary one-to-one'),('fp_per_image','report actual'),
        ('blank_fp_per_image','report actual'),('dense_instance_recall','secondary'),('group_count_mae','secondary'),
        ('group_deficit_per_group','secondary'),('merge_group_rate','secondary'),('low_expected_index_recall','secondary not observed weak')]
    write([dict(field=a,definition=b) for a,b in fields],'planned_result_schema.csv')
    source_names=['projection.py','dataset.py','benchmark.py','measure_annotations.py','prepare_main_simulation.py',
        'main_simulation_v1_1/design.json','main_simulation_v1_1/original/records.csv',
        'main_simulation_v1_1/strata/instances.csv','main_simulation_v1_1/strata/stratum.json',
        'development_checks_v1_2/complement_cut_frozen.json']
    hashes={n:sha(ROOT/n) for n in source_names}
    (OUT/'source_fingerprints.json').write_text(json.dumps(hashes,indent=2))
    spec=dict(version='ROUND2_DATA_AMOUNT_AUGMENTATION_V1',status='DESIGN_FIXED_EXECUTION_NOT_AUTHORIZED',
        prior_test_exposed=True,round2_images_rendered=0,round2_models_trained=0,new_test_evaluated=False,
        n_backgrounds=[15,30,60],arms=['A','B','C'],training_seeds=[42,142,242],planned_models=27,
        subsets=order,subset_selection_seed=202611250400,base_slots=720,extra_slots=720,
        candidates_per_class=2500,donor_policy='subset_only_rebuild_B_never_filter_old_B',
        rendering_seed_namespace=202611250500,view_order_seed_namespace=202611250600,
        detector='unchanged fixed proposals, seven features, StandardScaler, LogisticRegression',
        primary_iou=.15,primary_budget=1.,secondary_iou=[.30,.50],secondary_budgets=[.5,.25],
        common_observed_weak_cut=.8275460247153593,common_generator_index_cut=.7458507504723151,
        fixed_historical_calibration_reference=True,weak_unknown_excluded_only_from_measured_weak_denominator=True,
        validation_groups=20,validation_images=240,new_confirmation_groups=60,new_confirmation_images=720,
        confirmation_family='gaussian_primary_only',confirmation_planned_gt=1260,
        primary_endpoints=['observed_weak_recall','double_hit_rate'],primary_comparison='C_minus_B',
        confirmatory_contrasts=['weak_D15','double_D15','weak_D15_minus_D60','double_D15_minus_D60'],
        paired_bootstrap_replicates=10000,paired_bootstrap_seed=202611250900,
        bootstrap_unit='background_group_same_indices_across_all_arms_and_sizes',
        primary_two_sided_interval=.9875,primary_quantiles=[.00625,.99375],
        confidence_note='Approximate percentile bootstrap; Bonferroni-style 4 contrast family; conditional on fixed subset and three models',
        zero_denominator_policy='invalid bootstrap replicate; if valid<9500 mark CI unavailable; no replacement/tuning',
        false_positive_noninferiority_margin=None,no_no_cost_claim=True,
        new_orchestration_code_status='NOT_IMPLEMENTED_REQUIRES_PRE_EXECUTION_VALIDATION_AND_HASH_FREEZE',
        no_real_data=True,source_sha256=hashes)
    # Explicit tie to both original human-readable specification and generated registries.
    (OUT/'spec.json').write_text(json.dumps(spec,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(status=spec['status'],registered_models=len(runs),view_slots=len(slots),
        new_test_backgrounds=len(heldout),images_rendered=0,models_trained=0),indent=2))

if __name__=='__main__':main()
