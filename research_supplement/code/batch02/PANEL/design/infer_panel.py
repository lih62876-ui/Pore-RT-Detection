"""Frozen gray-384 N15/N60 forward inference. Reuse identical registered native inputs."""
import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from register_models import REF, csv_rows, require, sha, signature

KIT=Path(__file__).resolve().parent
TREE='b458bbfb6e500cfe53fc2b47bcd39b28f0c7acf38d8b1f33c383cab806d5a1d5'

def read(path):
    return json.loads(path.read_bytes())

def inputs(panel,registry):
    lock=read(panel/'lock.json')
    require(sha(panel/'lock.json')==registry['panel_sha256'],'Panel identity mismatch')
    for rel,d in lock['files'].items():
        require(sha(panel/rel)==d,'Changed panel source '+rel)
    rows=csv_rows(panel/'records.csv')
    image_hash={r['image_id']:r['sha256'] for r in csv_rows(panel/'image_manifest.csv')}
    groups=defaultdict(list)
    for r in rows:
        iid=r['image_id']
        require(sha(panel/r['image_path'])==image_hash[iid],'Changed native input: '+iid)
        groups[signature(panel,r)].append(iid)
    require(len(groups)==lock['n_unique_input_signatures'] and len(rows)==len(image_hash)==lock['n_images'],'Wrong input inventory')
    return rows,groups

def load_outputs(path,ids):
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={i+sfx for i in ids for sfx in ('__boxes','__scores')},'Incomplete output archive')
        return dict(z)

def equal_output(data, one, two):
    return all(np.array_equal(data[one+s],data[two+s]) for s in ('__boxes','__scores'))

def prepare_gpu(root,panel):
    import hashlib
    import torch
    ref=root/'Pore_RT_N15_SimBC384_S42'
    for f,expected in REF.items():
        require(sha(ref/f)==expected,'Different registered inference code: '+f)
    sys.path[:0]=[str(ref/'reference'),str(ref/'score_reference')]
    import benchmark
    from train_resolution import configure_trainer
    trainer=configure_trainer(384)
    trainer.benchmark=benchmark
    source=root/'Pore_RT_DFINE_N15_P40_Check/D-FINE'
    files=sorted(f for folder in ('src','configs') for f in (source/folder).rglob('*') if f.is_file() and f.suffix in ('.py','.yml','.yaml'))
    digest=hashlib.sha256(''.join(f'{f.relative_to(source).as_posix()} {sha(f)}\n' for f in files).encode()).hexdigest()
    require(digest==TREE,'D-FINE model/config source changed')
    sys.path.insert(0,str(source))
    from src.core import YAMLConfig
    require(torch.cuda.device_count()==1 and 'P40' in torch.cuda.get_device_name(0),'Expose one Tesla P40')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    rec,truth=benchmark.load_data(panel)
    require(set(rec.split)=={'test'} and set(rec.domain)=={'demo'},'Expected simulated evaluation only')
    rows={r.image_id:r for r in rec.itertuples()}
    def run(model_path,wanted):
        config=YAMLConfig(str(source/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
                          eval_spatial_size=[384,384],remap_mscoco_category=False,**trainer.ablation.model_overrides(False))
        model=config.model
        model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True),strict=True)
        # The archived 480 predictions used full batches. Pad only the final forward batch;
        # duplicate rows have identical inputs and are discarded in the keyed output.
        ordered=[rows[i] for i in wanted]
        ordered += [ordered[-1]]*((-len(ordered)) % trainer.BATCH)
        pred=trainer.predict(model.to('cuda'),config.postprocessor.to('cuda'),ordered,truth,'cuda')
        require(set(pred)==set(wanted),'Missing GPU predictions')
        return pred
    return run

def save(folder,data,identity):
    for key in list(data):
        if not key.endswith('__boxes'):
            continue
        boxes=data[key]; scores=data[key[:-7]+'__scores']
        require(boxes.ndim==2 and boxes.shape[1]==4 and scores.shape==(len(boxes),) and
                np.isfinite(boxes).all() and np.isfinite(scores).all(),'Invalid predictions '+key)
    temp=folder/'predictions.tmp.npz';np.savez_compressed(temp,**data)
    identity['prediction_sha256']=sha(temp)
    os.replace(temp,folder/'predictions.npz')
    side=folder/'identity.tmp.json'
    side.write_bytes((json.dumps(identity,indent=2,allow_nan=False)+'\n').encode())
    os.replace(side,folder/'identity.json')

def execute(root,panel,out,seed,cache_only):
    reg=read(KIT/'model_registry.json')
    rows,groups=inputs(panel,reg)
    mapping_file=KIT/'archive_cache/mapping.json'
    require(sha(mapping_file)==reg['mapping_sha256'],'Cache mapping changed')
    mapping=read(mapping_file)
    all_ids={r['image_id'] for r in rows}
    require(set(mapping)<=all_ids,'Cache references images outside panel')
    forward=None
    for arm in ('N15','N60'):
        settings=reg['models'][arm][str(seed)]
        cache=KIT/settings['cache']
        require(sha(cache)==settings['cache_sha256'],'Frozen archive cache changed')
        weight=root/settings['weights']
        identity=dict(seed=seed,arm=arm,threshold=settings['threshold'],panel_sha256=reg['panel_sha256'],
                      model_sha256=settings['model_sha256'],weights=settings['weights'],
                      historical_prediction_sha256=settings['original_prediction_sha256'],
                      cache_sha256=settings['cache_sha256'],n_expected=len(all_ids))
        folder=out/arm/f'S{seed}';folder.mkdir(exist_ok=True,parents=True)
        target=folder/'predictions.npz';side=folder/'identity.json'
        if side.exists():
            old=read(side)
            require(all(old.get(key)==val for key,val in identity.items()) and sha(target)==old['prediction_sha256'],'Existing output identity mismatch: '+str(folder))
            if old['status']=='complete' or cache_only:
                ids=all_ids if old['status']=='complete' else set(mapping)
                load_outputs(target,ids)
                print('Validated existing',old['status'],arm,seed,old['n_images'],flush=True)
                continue
        data=load_outputs(cache,mapping.keys())
        missing=[]
        for grp in groups.values():
            hits=[iid for iid in grp if iid in mapping]
            if hits:
                require(len(hits)==len(grp) and all(equal_output(data,hits[0],iid) for iid in hits),'Duplicate source input gives different archived outputs')
            else:
                missing.append(grp)
        inferred=0
        if not cache_only and missing:
            require(weight.exists() and sha(weight)==identity['model_sha256'],'Missing or wrong checkpoint: '+str(weight))
            if forward is None:
                forward=prepare_gpu(root,panel)
            representatives=[grp[0] for grp in missing]
            pred=forward(weight,representatives)
            for gid in missing:
                for iid in gid:
                    data[iid+'__boxes'],data[iid+'__scores']=pred[gid[0]]
            inferred=len(representatives)
        n=len(data)//2
        require(cache_only or n==len(all_ids),'Incomplete full model evaluation')
        identity.update(n_images=n,reused=len(mapping),inferred=inferred,identical_new_input_aliases=n-len(mapping)-inferred,
                        status='complete' if n==len(all_ids) else 'partial',frozen=True)
        save(folder,data,identity)
        print(f"{arm} S{seed} {identity['status']}: {n}/{len(all_ids)} images, {inferred} GPU inputs",flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/path/to/rt_root'))
    p.add_argument('--panel',type=Path,default=KIT/'panel')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True,choices=(42,142,242))
    p.add_argument('--cache-only',action='store_true')
    a=p.parse_args();execute(a.root.resolve(),a.panel.resolve(),a.out.resolve(),a.seed,a.cache_only)
