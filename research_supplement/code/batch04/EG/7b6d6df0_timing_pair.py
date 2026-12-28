"""Frozen P40 FP32 detection timings, paired with B on the same GPU and background."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from arm_models import install
from preflight_pair import HERE, environment, ensure


def main(root,out,seed,arm,history):
    pilot,source,_,tr,YAMLConfig,prior = environment(root,history,'cuda')
    import benchmark
    s = out/arm/f'S{seed}'
    perf = s/'Performance'
    perf.mkdir(parents=True,exist_ok=True)
    registered_b = json.loads((out/'inputs.json').read_bytes())['historical'][str(seed)]['B']
    historic_b = json.loads((HERE/f'history/S{seed}/Evaluation/calibration.json').read_bytes())['models']['B']
    ensure(historic_b['model_sha256']==registered_b['sha256'],'Unmatched historical B registration')
    reg = json.loads((s/'Evaluation/calibration.json').read_bytes())['models'][arm]
    init = json.loads((s/'preflight/summary.json').read_bytes())
    ensure((init['arm'],init['device'],init['seed'],init['status'])==(arm,'cuda',seed,'passed'),'Incorrect P40 preflight')
    sources = {'B': (Path(registered_b['weight']), registered_b['sha256']),
               arm: (s/arm/'model.pth', reg['model_sha256'])}
    models = {}
    for key,(file,expected_hash) in sources.items():
        ensure(prior.sha(file)==expected_hash, f'Incorrect frozen weight: {file}')
        cfg = YAMLConfig(str(source/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
                eval_spatial_size=[384,384],remap_mscoco_category=False,**tr.ablation.model_overrides(False))
        model = cfg.model
        if key != 'B':
            install(model,key,seed)
        model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
        models[key]=model.eval().to('cuda')
    ids = sorted(reg['fp_by_blank'])
    ensure(len(ids)==20 and ids==sorted(historic_b['fp_by_blank']),'Changed blank timing cohort')
    data = pilot/'inputs/N15'
    records,truth = benchmark.load_data(data/'original',data/'strata/instances.csv')
    rec = {r.image_id:r for r in records[records.split.eq('val')].itertuples()}
    expected = json.loads((data/'e2_input_audit.json').read_bytes())['expected_sha256']
    imgs=[]
    for iid in ids:
        r=rec[iid]
        ensure(prior.sha(data/'original'/r.image_path)==expected['original/'+r.image_path] and truth[iid].empty,
               f'Incorrect calibration blank {iid}')
        imgs.append(tr.batch_input([tr.encode(r,truth[iid])],'cuda')[0])
    ensure(len(set(rec[i].workpiece_id for i in ids))==20,'Changed background pairing')
    rows = []
    with torch.inference_mode():
        for i in range(12):
            for m in models.values():
                m(imgs[i%len(imgs)])
        torch.cuda.synchronize()
        for idx,(iid,image) in enumerate(zip(ids,imgs,strict=True)):
            samples={k:[] for k in models}
            for repeat in range(8):
                order=('B',arm) if (idx+repeat)%2==0 else (arm,'B')
                for k in order:
                    t0=torch.cuda.Event(enable_timing=True)
                    t1=torch.cuda.Event(enable_timing=True)
                    t0.record()
                    models[k](image)
                    t1.record()
                    t1.synchronize()
                    samples[k].append(float(t0.elapsed_time(t1)))
            row=dict(group_id=rec[iid].workpiece_id,image_id=iid)
            for k,values in samples.items():
                ensure(np.isfinite(values).all() and min(values)>0,'Invalid synchronized latency')
                row[k+'_ms']=float(np.median(values))
                row[k+'_repeats_ms']=json.dumps(values)
            rows.append(row)
    temp=perf/'timing_by_background.tmp'
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp,perf/'timing_by_background.csv')
    st=init['metrics'][arm]
    info=dict(seed=seed,arm=arm,gpu=torch.cuda.get_device_name(),parameters=st['parameters'],
              trainable=st['trainable_parameters'],active_inference_parameters=st['active_inference_parameters'],
              estimated_gflops=st['estimated_flops']/1e9,
              training_only_auxiliary_conv_forward_gflops=st.get('auxiliary_training_only_forward_conv_flops',0)/1e9,
              model_ms=float(np.mean([r[arm+'_ms'] for r in rows])),
              paired_B_ms=float(np.mean([r['B_ms'] for r in rows])),
              train_peak_mib=st['peak_train_mib'],inference_peak_mib=st['peak_inference_mib'],
              checkpoint_sha256=reg['model_sha256'],paired_B_sha256=registered_b['sha256'],
              timing_method='FP32 PyTorch detection model only, batch 1. Mean of 20 background medians; each median of 8 alternating paired CUDA events after 12 warmups. PCAS omitted during G inference.',
              flop_method='Parameter counts include resident training-only PCAS weights; active inference count excludes those. B/G FLOPs use registered PyTorch ops; E1 adds analytical MLCE pooling and elementwise operations. Training-only PCAS convolution cost excludes normalization, activation, losses and backward.',
              memory_method='Maximum allocated MiB in independent P40 preflight with one resident model. Training measures first production-sized mixed batch with AdamW; inference measures single-image forward.')
    tr.write_json(perf/'efficiency.json',info)
    print(f'{arm} S{seed}: frozen paired P40 timings on 20 backgrounds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=[42,142,242])
    p.add_argument('--arm',required=True,choices=['E1','G'])
    p.add_argument('--history-kit',type=Path)
    a=p.parse_args()
    main(a.root.resolve(),a.out.resolve(),a.seed,a.arm,a.history_kit)
