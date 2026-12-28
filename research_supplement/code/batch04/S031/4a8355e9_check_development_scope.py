"""Two bounded development diagnostics; no fitting, test reads or output-image generation."""
import json
import hashlib
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
from PIL import Image

from prepare_main_simulation import background, gaussian_increment
from projection import Pore
from benchmark import load_data, prepare_references, proposal_set, match_boxes, BOX, MODEL_ARMS

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'main_simulation_v1_1'
TRAIN=ROOT/'main_training_v1'
OUT=ROOT/'development_checks_v1_2'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def snapshot():
    paths=[p for folder in [DATA,TRAIN] for p in folder.rglob('*') if p.is_file()]
    paths += [ROOT/n for n in ['benchmark.py','dataset.py','projection.py','prepare_main_simulation.py','measure_annotations.py']]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}

def save(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')

def expected_index(pores,recipe,sigma,sign):
    return [float(np.max(np.abs(gaussian_increment((128,128),[p],recipe['input_reference_cnr'],sigma,recipe['sigma_px'],sign))))/sigma for p in pores]

def run():
    if OUT.exists():raise ValueError('Fresh output required')
    rules=json.loads((ROOT/'DEV_CHECK_RULES_V1.json').read_text())
    OUT.mkdir()
    (OUT/'execution_start.json').write_text(json.dumps(dict(rules=rules,rules_sha256=digest(ROOT/'DEV_CHECK_RULES_V1.json'),code_sha256=digest(Path(__file__))),indent=2),encoding='utf-8')
    before=snapshot()
    scenes=[json.loads(s) for s in (DATA/'source_scenes.jsonl').read_text().splitlines()]
    assert len(scenes)==960 and set(s['split'] for s in scenes)=={'train','val'}
    rec,gt=load_data(DATA/'original',DATA/'strata/instances.csv');prepare_references(rec,gt)
    assert set(rec.split)=={'train','val'}
    registry=rec.set_index('image_id');metadata={s['image_id']:s for s in scenes}
    rows=[];pixel_checks=0;clipped=0
    # Training complement is completed before computing validation complement or inspecting its distribution.
    for split in ['train','val']:
        for s in scenes:
            if s['split']!=split:continue
            iid=s['image_id'];r=registry.loc[iid];bg,sigma=background(s['background_seed'])
            assert np.isclose(sigma,s['sigma']);pores=[Pore(**p) for p in s['pores']]
            delta=gaussian_increment(bg.shape,pores,s['recipe']['input_reference_cnr'],sigma,s['recipe']['sigma_px'],int(r.polarity))
            raw=np.rint(np.clip(bg+delta,0,1)*255).astype(np.uint8)
            assert np.array_equal(raw,np.array(Image.open(DATA/'original'/r.image_path)))
            pixel_checks+=1;clipped+=s['clipped_fraction']>0
            values=expected_index(pores,s['recipe'],sigma,int(r.polarity))
            refs=gt[iid];assert len(refs)==len(values)
            for k,(ref,value) in enumerate(zip(refs.itertuples(),values)):
                assert np.isfinite(value) and value>=0
                rows.append(dict(split=split,image_id=iid,group_id=s['group_id'],instance_id=str(ref.instance_id),
                    generated_radius_px=s['recipe']['radius_px'],scene=s['recipe']['name'],
                    nominal_amplitude_noise_ratio=s['recipe']['input_reference_cnr'],psf_sigma_px=s['recipe']['sigma_px'],
                    expected_component_peak_noise_index=value,
                    observed_cnr=float(ref.cnr) if str(ref.cnr).strip() else np.nan,
                    observed_weak=bool(ref.weak) if not pd.isna(ref.weak) else None,
                    observed_unknown=pd.isna(ref.weak),clipped_fraction=s['clipped_fraction']))
        if split=='train':
            cut=float(np.quantile([x['expected_component_peak_noise_index'] for x in rows],1/3))
            (OUT/'complement_cut_frozen.json').write_text(json.dumps(dict(cut=cut,source='train_only',role='complementary_generator_index_not_observed_CNR',original_weak_cut_unchanged=True),indent=2))
    frame=pd.DataFrame(rows);frame['low_expected_index']=frame.expected_component_peak_noise_index.le(cut)
    assert frame[frame.split.eq('train')].observed_cnr.count()==867
    assert frame[frame.split.eq('val')].observed_cnr.count()==295
    save(frame,'01_complement_per_instance.csv')
    coverage=frame.groupby(['split','generated_radius_px']).agg(total=('instance_id','size'),
        observed_measured=('observed_cnr','count'),observed_unknown=('observed_unknown','sum'),
        observed_weak=('observed_weak',lambda x:x.eq(True).sum()),
        complementary_measured=('expected_component_peak_noise_index','count'),
        complementary_low=('low_expected_index','sum')).reset_index()
    save(coverage,'02_coverage_by_size.csv')
    cross=frame.groupby(['split','observed_unknown','low_expected_index'],dropna=False).size().rename('instances').reset_index()
    save(cross,'03_complement_unknown_cross_table.csv')
    print('Completed coverage and exact reconstruction checks',flush=True)
    # Only cached validation scores; proposals are read from caches, no new scoring/model calls.
    thresholds=json.loads((TRAIN/'frozen_thresholds.json').read_text())
    cuts={(r['seed'],r['method']):np.inf if r['threshold'] is None else r['threshold'] for r in thresholds if r['budget']==1.}
    caches={seed:np.load(TRAIN/f'validation_predictions_seed{seed}.npz') for seed in [42,142,242]}
    diagnostics=[]
    for s in scenes:
        if s['split']!='val':continue
        name=s['recipe']['name']
        categories=[]
        if name=='single_donor':categories.append('strong_single_reference')
        if name=='pair155':
            categories.append('wide_pair_all_conditions')
            q=s['recipe']
            if q['input_reference_cnr']>=3.2 and q['radius_px']>=3 and q['sigma_px']<=1:
                categories.append('clear_wide_pair_subset')
        if not categories:continue
        iid=s['image_id'];refs=gt[iid][BOX].to_numpy(float)
        baseboxes=caches[42][MODEL_ARMS[0]+'__'+iid+'__boxes']
        oracle=match_boxes(baseboxes,refs,.15)
        for category in categories:
            for seed,z in caches.items():
                for arm,method in zip('ABC',MODEL_ARMS):
                    boxes=z[method+'__'+iid+'__boxes'];scores=z[method+'__'+iid+'__scores']
                    assert np.array_equal(boxes,baseboxes)
                    chosen=boxes[scores>=cuts[(seed,method)]]
                    matches=match_boxes(chosen,refs,.15)
                    diagnostics.append(dict(category=category,image_id=iid,group_id=s['group_id'],seed=seed,arm=arm,
                        gt=len(refs),oracle_hits=len(oracle),oracle_all_hit=int(len(oracle)==len(refs)),
                        final_hits=len(matches),final_all_hit=int(len(matches)==len(refs)),fp=len(chosen)-len(matches)))
    d=pd.DataFrame(diagnostics);save(d,'04_validation_basic_cases.csv')
    summaries=[]
    for (cat,arm),part in d.groupby(['category','arm']):
        groups=part.group_id.nunique();oracle=part.oracle_all_hit.mean();final=part.final_all_hit.mean()
        sufficient=groups>=rules['detector']['min_background_groups_for_gate']
        summaries.append(dict(category=cat,arm=arm,background_groups=groups,
            oracle_all_hit_rate=oracle,final_all_hit_rate=final,fp_per_image=part.fp.mean(),
            decision='INSUFFICIENT_SUBSET' if not sufficient else 'MEETS_DIAGNOSTIC_GATE' if oracle>=.9 and final>=.8 else 'BELOW_DIAGNOSTIC_GATE',
            warning='All-wide subset mixes conditions; only clear subset tests conditional easy-pair hypothesis'))
    summary=pd.DataFrame(summaries);save(summary,'05_validation_basic_summary.csv')
    expected_categories={'strong_single_reference','wide_pair_all_conditions','clear_wide_pair_subset'}
    missing=sorted(expected_categories-set(d.category.unique()))
    print(summary.to_string(index=False),flush=True)
    # All paired training augmentations; no labels/scores from test ever read.
    aug,ag=load_data(DATA/'augmented');assert set(aug.split)=={'train'}
    armpar=json.loads((TRAIN/'models.json').read_text())['42'][MODEL_ARMS[0]]
    scale=np.array(armpar['scaler_scale'])
    features=[];pairrows=[]
    for pair,part in aug.groupby('pair_id',sort=True):
        results={}
        for row in part.itertuples():
            boxes,x=proposal_set(row,ag[row.image_id]);truth=ag[row.image_id]
            matches=match_boxes(boxes,truth[BOX].to_numpy(float),.15)
            inverse={int(truth.iloc[j].instance_id):k for k,j in matches.items()}
            results[row.variant]=(boxes,x,inverse,np.array(Image.open(Path(row.folder)/row.image_path)),len(truth))
        b,c=results['paste'],results['physics'];common=sorted(set(b[2])&set(c[2]));assert b[4]==c[4]
        equal_pixels=np.array_equal(b[3],c[3])
        if b[4]==0:
            assert equal_pixels and np.array_equal(b[0],c[0]) and np.array_equal(b[1],c[1])
        pairrows.append(dict(pair_id=pair,pores=b[4],pixels_equal=equal_pixels,paste_eligible=len(b[2]),physics_eligible=len(c[2]),jointly_eligible=len(common)))
        for j in common:
            v=(b[1][b[2][j]]-c[1][c[2][j]])/scale
            features.append(dict(pair_id=pair,instance_id=j,scaled_l2=float(np.linalg.norm(v)),
                features_equal=bool(np.allclose(v,0,atol=1e-10,rtol=0))))
    pairs=pd.DataFrame(pairrows);f=pd.DataFrame(features)
    save(pairs,'06_training_pair_eligibility.csv');save(f,'07_training_paired_features.csv')
    nonzero=pairs[pairs.pores.gt(0)]
    feature_summary=dict(pairs=len(pairs),zero_pairs=int(pairs.pores.eq(0).sum()),nonzero_pairs=len(nonzero),
        nonzero_pixel_identical=int(nonzero.pixels_equal.sum()),
        generated_instances_per_arm=int(nonzero.pores.sum()),jointly_eligible_instances=int(nonzero.jointly_eligible.sum()),
        feature_comparisons=len(f),identical_feature_vectors=int(f.features_equal.sum()) if len(f) else 0,
        scaled_l2_median=float(f.scaled_l2.median()) if len(f) else None,
        scaled_l2_q25=float(f.scaled_l2.quantile(.25)) if len(f) else None,
        scaled_l2_q75=float(f.scaled_l2.quantile(.75)) if len(f) else None,
        limitation='Matched-candidate selection may favor noise peaks; numerical differences are not evidence of useful class separation or physical superiority.')
    (OUT/'feature_summary.json').write_text(json.dumps(feature_summary,indent=2))
    assert before==snapshot(),'Protected train/val inputs changed'
    result=dict(status='COMPLETE',train_pores=int(frame.split.eq('train').sum()),val_pores=int(frame.split.eq('val').sum()),
        exact_original_pixel_reconstructions=pixel_checks,scenes_with_clipping=int(clipped),complement_cut=cut,
        missing_case_categories=missing,feature_summary=feature_summary,
        rules_sha256=digest(ROOT/'DEV_CHECK_RULES_V1.json'),code_sha256=digest(Path(__file__)),
        no_test_results_read=True,no_fitting=True,no_model_threshold_changes=True,no_new_observed_images=True,
        protected_inputs_unchanged=True,input_sha256=before)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    print(coverage.to_string(index=False));print(json.dumps(feature_summary,indent=2))

if __name__=='__main__':run()
