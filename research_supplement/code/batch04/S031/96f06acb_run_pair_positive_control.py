"""One fixed developer positive control using 9 existing models; no fitting."""
import json
import hashlib
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit

from prepare_main_simulation import background, gaussian_increment, labels
from projection import layout_pores
from dataset import RECORD, INSTANCE, write_csv, write_image
from benchmark import load_data, prepare_references, proposal_set, match_boxes, BOX, MODEL_ARMS
from audit_generation_candidates import center_matches

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'pair_positive_control_v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def protected():
    paths=[ROOT/'PAIR_POSITIVE_CONTROL_SPEC_V1.json']
    for folder in ['main_training_v1','main_simulation_v1_1','main_test_spec_v1','main_test_v1']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    freeze=json.loads((ROOT/'main_training_v1/model_freeze.json').read_text())
    paths.extend(ROOT/n for n in freeze['source_sha256'])
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def save(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')

def matched_errors(boxes,refs,matches):
    centers=(boxes[:,:2]+boxes[:,2:]-1)/2
    truth=refs[['cx_px','cy_px']].to_numpy(float)
    return [float(np.linalg.norm(centers[k]-truth[j])) for k,j in matches.items()]

def run():
    if OUT.exists():raise ValueError('Fresh output required')
    spec_path=ROOT/'PAIR_POSITIVE_CONTROL_SPEC_V1.json';spec=json.loads(spec_path.read_text())
    freeze=json.loads((ROOT/'main_training_v1/model_freeze.json').read_text())
    assert sha(ROOT/'main_training_v1/models.json')==freeze['models_sha256']
    assert sha(ROOT/'main_training_v1/frozen_thresholds.json')==freeze['thresholds_sha256']
    for n,h in freeze['source_sha256'].items():assert sha(ROOT/n)==h
    before=protected();OUT.mkdir()
    (OUT/'execution_start.json').write_text(json.dumps(dict(spec=spec,spec_sha256=sha(spec_path),
        code_sha256=sha(Path(__file__)),status='FIXED_BEFORE_RENDER_AND_SCORE'),indent=2))
    data=OUT/'data';(data/'images').mkdir(parents=True);(data/'roi').mkdir()
    Image.fromarray(np.full((128,128),255,np.uint8)).save(data/'roi/full.png')
    (data/'SYNTHETIC_DEMO.txt').write_text('Development positive control, not independent efficacy test or real RT.\n')
    old=json.loads((ROOT/'main_simulation_v1_1/design.json').read_text())
    oldseeds={g['background_seed'] for g in old['groups']}
    assert oldseeds.isdisjoint(range(spec['background_seed_start'],spec['background_seed_start']+20))
    records=[];objects=[];scenes=[];raw_hashes=[];pores_by_image={}
    for n in range(spec['backgrounds']):
        bgseed=spec['background_seed_start']+n;geoseed=spec['geometry_seed_start']+n
        rng=np.random.default_rng(geoseed);cx,cy=64+rng.uniform(-8,8,2);angle=float(rng.uniform(0,180));sign=1 if n%2==0 else -1
        bg,sigma=background(bgseed);group=f'PC_DEV_{n:03}'
        for name in spec['scenes']:
            iid=f'{group}_{name}';pores=layout_pores('zero' if name=='blank' else name,cx,cy,
                radius_px=spec['radius_px'],spacing_ratio=spec['pair_spacing_ratio'],angle_deg=angle,seed=geoseed)
            delta=gaussian_increment(bg.shape,pores,spec['input_amplitude_noise_ratio'],sigma,spec['psf_sigma_px'],sign)
            write_image(data/'images'/f'{iid}.png',bg+delta,255)
            records.append(dict(image_id=iid,workpiece_id=group,film_id=iid,split='val',domain='demo',variant='original',
                image_path=f'images/{iid}.png',roi_path='roi/full.png',normal_reviewed=str(int(name=='blank')),
                region='development_positive_control',polarity=str(sign),white_level='255',parent_image_id='',pair_id='',
                calibration_ref='',pixel_pitch_mm='',delta_mu_per_mm=''))
            obj=labels(iid,pores,bg.shape,basis='known_geometry_development_control_not_weak_stratum')
            for o in obj:o['weak']='';o['cnr']=''
            objects.extend(obj);pores_by_image[iid]=pores
            scenes.append(dict(image_id=iid,group_id=group,scene=name,background_seed=bgseed,geometry_seed=geoseed,
                sigma=sigma,polarity=sign,center_x=cx,center_y=cy,angle_deg=angle,
                clipped_fraction=float(np.mean((bg+delta<0)|(bg+delta>1))),pores=[asdict(p) for p in pores]))
            raw_hashes.append(dict(group_id=group,scene=name,background_seed=bgseed,
                raw_background_sha256=hashlib.sha256(bg.tobytes()).hexdigest()))
    assert len(records)==60 and len(objects)==60
    for group in {r['group_id'] for r in raw_hashes}:
        assert len({r['raw_background_sha256'] for r in raw_hashes if r['group_id']==group})==1
    write_csv(data/'records.csv',RECORD,records);write_csv(data/'instances.csv',INSTANCE,objects)
    (OUT/'geometry_and_backgrounds.json').write_text(json.dumps(scenes,indent=2));save(raw_hashes,'shared_background_checks.csv')
    rec,refs=load_data(data);prepare_references(rec,refs)
    models=json.loads((ROOT/'main_training_v1/models.json').read_text())
    tr=json.loads((ROOT/'main_training_v1/frozen_thresholds.json').read_text())
    thresholds={(r['seed'],r['method']):np.inf if r['threshold'] is None else r['threshold'] for r in tr if r['budget']==1.}
    metadata={s['image_id']:s for s in scenes};rows=[];local=[];saved={};oracle_rows=[]
    for row in rec.itertuples():
        boxes,x=proposal_set(row,refs[row.image_id]);truth=refs[row.image_id]
        ideal=match_boxes(boxes,truth[BOX].to_numpy(float),.15);errs=matched_errors(boxes,truth,ideal)
        m=metadata[row.image_id];nref=len(truth)
        oracle_rows.append(dict(image_id=row.image_id,group_id=m['group_id'],scene=m['scene'],gt=nref,
            candidates=len(boxes),candidate_hits=len(ideal),candidate_all_hit=int(len(ideal)==nref) if nref else None,
            candidate_center_hits=center_matches(boxes,pores_by_image[row.image_id])))
        saved[row.image_id+'__candidate_boxes']=boxes
        for seed in spec['training_seeds']:
            for arm,method in zip('ABC',MODEL_ARMS):
                par=models[str(seed)][method]
                score=expit(((x-np.array(par['scaler_mean']))/np.array(par['scaler_scale']))@np.array(par['class1_coef'])+par['class1_intercept'])
                chosen=boxes[score>=thresholds[(seed,method)]]
                matches=match_boxes(chosen,truth[BOX].to_numpy(float),.15)
                errors=matched_errors(chosen,truth,matches)
                rows.append(dict(image_id=row.image_id,group_id=m['group_id'],scene=m['scene'],seed=seed,arm=arm,
                    gt=nref,tp=len(matches),fp=len(chosen)-len(matches),
                    all_hit=int(len(matches)==nref) if nref else None,
                    center_hits=center_matches(chosen,pores_by_image[row.image_id]),
                    any_fp=int(len(chosen)>len(matches)),matched_center_error_mean=np.mean(errors) if errors else None))
                for k,j in matches.items():
                    local.append(dict(image_id=row.image_id,group_id=m['group_id'],scene=m['scene'],seed=seed,arm=arm,
                        instance_id=truth.iloc[j].instance_id,center_error_px=matched_errors(chosen,truth,{k:j})[0]))
                if seed==42:saved[row.image_id+'__'+arm+'__final_boxes']=chosen
    save(rows,'per_image_metrics.csv');save(oracle_rows,'candidate_metrics.csv');save(local,'matched_localization.csv')
    np.savez_compressed(OUT/'seed42_boxes.npz',**saved)
    frame=pd.DataFrame(rows);oracle=pd.DataFrame(oracle_rows);loc=pd.DataFrame(local)
    aggregates=[]
    for (name,seed,arm),part in frame.groupby(['scene','seed','arm']):
        o=oracle[oracle.scene.eq(name)];l=loc[loc.scene.eq(name)&loc.seed.eq(seed)&loc.arm.eq(arm)]
        aggregates.append(dict(scene=name,seed=seed,arm=arm,background_groups=part.group_id.nunique(),
            candidate_all_hit_rate=o.candidate_all_hit.mean(),candidate_center_recall=o.candidate_center_hits.sum()/o['gt'].sum() if o['gt'].sum() else None,
            all_hit_rate=part.all_hit.mean(),recall=part.tp.sum()/part['gt'].sum() if part['gt'].sum() else None,
            fp_per_image=part.fp.mean(),any_fp_fraction=part.any_fp.mean(),
            center_recall=part.center_hits.sum()/part['gt'].sum() if part['gt'].sum() else None,
            matched_center_error_mean=l.center_error_px.mean() if len(l) else None,
            matched_center_error_median=l.center_error_px.median() if len(l) else None))
    agg=pd.DataFrame(aggregates);save(agg,'per_seed_summary.csv')
    mean=agg.groupby(['scene','arm'],sort=False)[[c for c in agg.columns if c not in ['scene','seed','arm']]].mean().reset_index()
    save(mean,'mean_summary.csv')
    gates=[]
    for r in mean[mean.scene.eq('pair')].itertuples():
        gates.append(dict(arm=r.arm,background_groups=int(r.background_groups),candidate_all_hit_rate=r.candidate_all_hit_rate,
            final_all_hit_rate=r.all_hit_rate,fp_per_pair_image=r.fp_per_image,
            decision='MEETS_DIAGNOSTIC_GATE' if r.background_groups>=10 and r.candidate_all_hit_rate>=.9 and r.all_hit_rate>=.8 else 'BELOW_DIAGNOSTIC_GATE',
            warning='Conditional developer positive control only. No FP pass claim, no C-superiority claim.'))
    save(gates,'diagnostic_decision.csv')
    assert before==protected()
    final=dict(status='COMPLETE',images=60,background_groups=20,unique_pores=60,models=9,
        spec_sha256=sha(spec_path),no_refitting=True,no_threshold_changes=True,source_inputs_unchanged=True,
        no_old_test_outcomes_used_for_selection=True,old_test_files_hash_only=True,
        old_background_seeds_disjoint=True,shared_background_per_triplet=True,
        clipped_scenes=sum(r['clipped_fraction']>0 for r in scenes),
        protected_input_sha256=before,decisions=gates,means=mean.to_dict('records'))
    (OUT/'summary.json').write_text(json.dumps(final,indent=2,allow_nan=True))
    print(mean.to_string(index=False));print(json.dumps(gates,indent=2))

if __name__=='__main__':run()
