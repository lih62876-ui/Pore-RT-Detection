"""Frozen, single-image detector scoring for H0/H/I and six archived controls.
All PPDS training-only states are excluded from the strict E1 detector load.
"""
import argparse,hashlib,sys
from pathlib import Path
import numpy as np
from eval_rows import KIT, need, sha, read, put, dev_tables, SUFFIX, load_confirmation, export_rows
from evaluate_e import sources, rows
from eval_prereq import HISTORY, REPLAY, JOBS, PANEL, SIGNATURES

def panel_forward(src,root,folder,seed,weight,info,arm):
    folder.mkdir(exist_ok=True,parents=True)
    identity = dict(arm=arm,seed=seed,implementation_sha256=sha(KIT/"arm_models.py"),weights=str(weight),model_sha256=info["model_sha256"],
                    panel_sha256=src["panel_digest"],threshold=info["threshold"],frozen=True,
                    engine_sha256=sha(Path(src["engine"].__file__)),independent_wide_forward=29)
    side,target = folder/"identity.json",folder/"predictions.npz"
    if side.is_file() and target.is_file():
        saved = read(side)
        need(all(saved.get(k)==v for k,v in identity.items()) and saved["prediction_sha256"]==sha(target)
             and saved.get("status")=="complete" and saved["n_images"]==2200,"Existing panel identity differs")
        return target
    primary = src["primary"]
    phases = (("primary",list(primary)),("wide_independent",[w for _,w in src["independent"]]))
    raw = {}
    apply_model = None
    for phase,ids in phases:
        for start in range(0,len(ids),512):
            wanted = ids[start:start+512]
            part = folder/"chunks"/f"{phase}_{start}"
            part.mkdir(exist_ok=True,parents=True)
            ordered_hash = hashlib.sha256(("\n".join(wanted)+"\n").encode()).hexdigest()
            chunk_id = dict(identity,role=phase,index=start,keys_sha256=ordered_hash)
            cached = src["forward"].verified_part(part,chunk_id,wanted,src["engine"])
            if cached is None:
                if apply_model is None:
                    apply_model = prepare_model(root, src, seed, weight, arm)
                batch = apply_model(wanted)
                need(set(batch)==set(wanted),"Incomplete panel forward batch")
                cached = {iid+suffix:array for iid,pred in batch.items() for suffix,array in zip(SUFFIX,pred,strict=True)}
                src["engine"].save(part,cached,chunk_id)
            raw.update(cached)
            print(arm,"panel",seed,phase,start+len(wanted),"/",len(ids),flush=True)
    full = {}
    for first,group in primary.items():
        for iid in group:
            source = iid if iid+"__boxes" in raw else first
            for suffix in SUFFIX:
                full[iid+suffix] = raw[source+suffix]
    src["engine"].save(folder,full,dict(identity,n_images=len(src["ids"]),n_unique_inputs=len(primary),status="complete"))
    return target


def prepare_model(root, src, seed, weight, arm, dataset='panel', *, device='cuda'):
    """Same head, decode, padding and native input transforms as the frozen panel forward."""
    import torch
    from arm_models import install
    engine = src["engine"]
    ref = root/"Pore_RT_N15_SimBC384_S42"
    for path, signature in engine.REF.items():
        need(sha(ref/path)==signature, "Historical inference source changed: "+path)
    sys.path[:0] = [str(ref/"reference"),str(ref/"score_reference")]
    import benchmark
    from train_resolution import configure_trainer
    trainer=configure_trainer(384)
    trainer.benchmark=benchmark
    repo=root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    files=sorted(p for sub in ("src","configs") for p in (repo/sub).rglob("*")
                 if p.is_file() and p.suffix in (".py",".yml",".yaml"))
    identity=hashlib.sha256("".join(f"{p.relative_to(repo).as_posix()} {sha(p)}\n" for p in files).encode()).hexdigest()
    need(identity==engine.TREE,"Historical D-FINE source mismatch")
    sys.path.insert(0,str(repo))
    from src.core import YAMLConfig
    need(device=="cpu" or (device=="cuda" and torch.cuda.device_count()==1 and "P40" in torch.cuda.get_device_name(0)), "Expose one Tesla P40")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    folder={'panel':src['panel'],'confirmation':root/'Pore_RT_N60_B384_S42/confirmation_cohort'}.get(dataset)
    if dataset=='development':
        data=development(root)
        records,truth=benchmark.load_data(data,data.parent/'strata/instances.csv')
        records=records[records.split.eq("val")]
        need(set(records.image_id)==set(src['co']['films']),'Development IDs changed')
        truth={row.image_id:truth[row.image_id] for row in records.itertuples()}
    else:
        records,truth=benchmark.load_data(folder)
        need(set(records.split)=={"test"} and set(records.domain)=={"demo"},"Evaluation split changed")
    need(set(records.domain)=={'demo'},'Expected simulations only')
    lookup={r.image_id:r for r in records.itertuples()}
    config=YAMLConfig(str(repo/"configs/dfine/dfine_hgnetv2_n_coco.yml"),num_classes=1,
                      eval_spatial_size=[384,384],remap_mscoco_category=False,**trainer.ablation.model_overrides(False))
    model=config.model
    if arm in ('E1','F','H0','H','I'):
        install(model,'E1',seed)
    else:
        need(arm in ('B','C','D','N60B'),'Unknown detector')
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.to(device).eval()
    post=config.postprocessor.to(device).eval()
    def infer(wanted):
        ordered=[lookup[i] for i in wanted]
        ordered += [ordered[-1]]*((-len(ordered)) % trainer.BATCH)
        return trainer.predict(model,post,ordered,truth,device)
    return infer



def development(root):
    s3=next(x for x in (root/'Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3',root/'Pore_RT_Checkpoint_S3')
            if (x/'03_Current').is_dir())
    return s3/'03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15/original'


def other_images(src,root,so,seed,arm,weight,dataset,co,alias=None,panel=None):
    # Confirmation reuses only already predicted native inputs attested by pixel/ROI signatures.
    # New images use original postprocessing and no reference-dependent cropping.
    ids=list(co['films'])
    aliases=alias or {}
    need(set(aliases)<=set(ids),'Incorrect native simulation aliases')
    folder=so/'eval_cache'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/'predictions.npz'
    identity=dict(seed=seed,arm=arm,cohort=dataset,weight_sha256=sha(weight),
                  lock_sha256=src['dev'].CLOCK if dataset=='confirmation' else src['dev'].DLOCK,
                  reuse_count=len(aliases),panel_prediction_sha256=sha(panel) if panel else None)
    if (folder/'identity.json').is_file():
        cached=read(folder/'identity.json')
        need(all(cached[k]==v for k,v in identity.items()) and cached['prediction_sha256']==sha(target),
             'Cached prediction mismatch: '+str(folder))
        return target
    inputs={}
    if aliases:
        with np.load(panel,allow_pickle=False) as bundle:
            for iid,cached_id in aliases.items():
                for suffix in SUFFIX:inputs[iid+suffix]=bundle[cached_id+suffix]
    missing=[iid for iid in ids if iid not in aliases]
    if missing:
        predict=prepare_model(root,src,seed,weight,arm,dataset)
        pred=predict(missing)
        need(set(missing)==set(pred),'Wrong forward coverage')
        for iid,(b,s) in pred.items():
            inputs[iid+'__boxes']=b
            inputs[iid+'__scores']=s
    need(len(inputs)==2*len(ids),"Wrong number of cached predictions")
    src['engine'].save(folder,inputs,identity)
    return target


def registered(paths,reg,key):
    if key not in paths:return None
    path=Path(paths[key])
    need(path.is_file() and sha(path)==reg[SIGNATURES[key]],'Changed registered input '+str(path))
    return path


def trained(folder,seed):
    weight=folder/'model.pth'
    pred=folder/'validation_predictions.npz'
    info=read(folder/'summary.json')
    need(info['trained_epochs']==60 and info['optimizer_updates']==10800 and int(info['seed'])==seed
         and info['model_sha256']==sha(weight) and info['prediction_sha256']==sha(pred),
         'Incomplete training or changed final predictions: '+str(folder))
    return weight,pred


def counts(dest,arm):
    panel=rows(dest/'per_scene.csv')
    films=rows(dest/'dev_films.csv')
    weak=rows(dest/'weak104.csv')
    need(len(panel)==1080 and len(films)==240 and len(weak)==104,'Removed evaluation rows')
    pc={k:sum(int(r[arm+'_'+k]) for r in panel) for k in
            ('pair_two','wide_correct_single','wide_local_split','pair_correct','exact_joint','strict_joint')}
    dev={k:sum(int(r[arm+'_'+k]) for r in films) for k in ['tp','fp','abs_error']}
    dev['weak']=sum(int(r[arm+'_hit']) for r in weak)
    return dev,pc


def check(out,seed,arm,old):
    so=out/arm/f'S{seed}'
    dest=so/'Evaluation'
    cal=read(dest/'calibration.json')
    need(cal['status']=='complete' and cal['seed']==seed and set(cal['models'])=={arm}, 'Wrong scoring manifest')
    info=cal['models'][arm]
    need(info['n_blanks']==20 and info['blank_fp']==sum(info['fp_by_blank'].values())==max(info['attainable_counts'])
         and info['blank_fp']<=20, 'Wrong calibration population or threshold')
    for key,digest in SIGNATURES.items():
        if key=='confirmation_predictions' and arm not in REPLAY:continue
        file=Path(info[key])
        need(sha(file)==info[digest],'Changed scoring artifact '+str(file))
    required={'per_scene','blank_fp','dev_films','weak104','froc_points','froc_films','pore420'}
    if arm in REPLAY:
        required.update({'confirmation_films','confirmation_pores','confirmation_pairs'})
        need(info['confirmation_threshold']==info['threshold'],'Confirmation threshold was changed')
    need({name+'.csv' for name in required}<=set(cal['csv_hashes']) and
         f'froc_state_{arm}.npz' in cal['froc_curve_hashes'],'Missing required scoring files')
    for name,token in {**cal['csv_hashes'],**cal['froc_curve_hashes']}.items():
        need(sha(dest/name)==token,'Scoring checksum mismatch: '+name)
    dev,panel=counts(dest,arm)
    if old:
        need(info['model_sha256']==old['model_sha256'] and info['threshold']==old['threshold']
             and info['fp_by_blank']==old['fp_by_blank'],'Changed historical model or operating point')
        need(dev==old['dev_counts'] and panel==old['panel_counts'],
             f'Historical replay disagrees for {arm} S{seed}: {dev}, {panel}')
    else:
        weight,pred=trained(so/arm,seed)
        need(sha(weight)==info['model_sha256'] and sha(pred)==info['prediction_sha256'],
             'Final model or predictions differ from scored data')


def score(src,root,out,seed,arm,paths,old,co,aliases):
    so=out/arm/f'S{seed}'
    panel=cn=None
    if old:
        weight=registered(paths,old,'weights')
        need(weight is not None,'Historical training is prohibited; restore registered weights')
        dev=registered(paths,old,'development_predictions')
        panel=registered(paths,old,'panel_predictions')
        cn=registered(paths,old,'confirmation_predictions')
        if dev is None:
            dev=other_images(src,root,so,seed,arm,weight,'development',src['co'])
    else:
        weight,dev=trained(so/arm,seed)
    info=dict(weights=str(weight),model_sha256=sha(weight),prediction_sha256=sha(dev),
              source='registered' if old else 'trained',panel_sha256=src['panel_digest'],
              development_reused=bool(paths.get('development_predictions')),panel_reused=bool(panel),
              confirmation_reused=bool(cn))
    # Recover the historical operating point from the actual confirmed negatives.
    reg,films,weak=dev_tables(src,arm,dev,info)
    need(set(reg['fp_by_blank'])==set(src['co']['blanks']) and reg['n_blanks']==20,'Calibration rows changed')
    if old:
        need(reg['threshold']==old['threshold'] and reg['fp_by_blank']==old['fp_by_blank'],
             'Historical development threshold drifted: '+arm)
    if panel is None:
        panel=panel_forward(src,root,so/'panel'/arm,seed,weight,reg,arm)
    if arm in REPLAY and cn is None:
        cn=other_images(src,root,so,seed,arm,weight,'confirmation',co,aliases,panel)
        reg['confirmation_panel_reuse']=len(aliases)
    export_rows(src,so,arm,seed,dev,panel,reg,films,weak,cn,co,old.get('confirmation_metrics') if old else None)
    check(out,seed,arm,old)


def run(root,out,seed,arm,verify=False):
    lock=read(KIT/'eval_lock.json')[str(seed)]
    if verify:
        for a in JOBS[arm]:check(out,seed,a,lock.get(a))
        return
    catalog=read(out/'eval_sources.json')
    need(catalog['lock_sha256']==sha(KIT/'eval_lock.json') and catalog['panel_sha256']==PANEL,
         'Re-run the evaluation registration for this package')
    src=sources(root)
    need(src['panel_digest']==PANEL and src['dev'].DLOCK==catalog['development_sha256'] and
         src['dev'].CLOCK==catalog['confirmation_sha256'],'Frozen dataset identity drift')
    co=load_confirmation(src,root)
    for a in JOBS[arm]:
        old=lock.get(a)
        if (out/a/f'S{seed}/Evaluation/calibration.json').exists():
            check(out,seed,a,old)
            print('Cached complete scoring',a,seed,flush=True)
            continue
        score(src,root,out,seed,a,catalog['historical'][str(seed)].get(a,{}),old,co,catalog['confirmation_to_panel'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--arm',choices=list(JOBS),required=True)
    ap.add_argument('--seed',type=int,choices=(42,142,242),required=True)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    run(a.root.resolve(),a.out.resolve(),a.seed,a.arm,a.check)
