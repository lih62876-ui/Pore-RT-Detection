"""Paired four-model GPU timing. No backward pass, data loading or postprocessing in timed section."""
import argparse
from pathlib import Path
import gc
import json
import numpy as np
import torch
from visual_pair import assets,environment,build,read,save,save_json,js,ensure,sha,ARMS,VH,SEEDED

@torch.inference_mode()
def main(root,out,seed):
    visual,repo=environment(root)
    ensure(torch.cuda.device_count()==1 and 'P40' in torch.cuda.get_device_name(0),'Expose one Tesla P40')
    src=assets(root,out,seed)
    sv=out/'F'/f'S{seed}'
    perf=sv/'Performance';perf.mkdir(exist_ok=True,parents=True)
    history=visual.history
    original=history.original_data(root)
    check=js(original/'e2_input_audit.json')['expected_sha256']
    records={r['image_id']:r for r in read(original/'original/records.csv') if r['split']=='val'}
    ids=sorted(src['B'][0]['fp_by_blank'])
    ensure(len(ids)==20 and all(sorted(src[k][0]['fp_by_blank'])==ids for k in ARMS),'Mismatched timing controls')
    ensure(len({records[i]['workpiece_id'] for i in ids})==20,'Expected 20 different development backgrounds')
    imgs=[]
    for iid in ids:
        r=records[iid];p=original/'original'/r['image_path']
        ensure(sha(p)==check['original/'+r['image_path']] and iid.endswith('_blank'),'Changed timing input '+iid)
        imgs.append(history.encode(p,int(r['polarity']))[None,None].repeat(1,3,1,1))
    stats=js(VH/'index.json')[str(seed)]
    fpre=js(sv/'preflight/summary.json')['metrics']['F']
    info={};models={};memory={}
    # Peak allocated memory includes one resident model and one FP32 input. No other
    # archived model, criterion, training state or H2D copy is resident in this pass.
    for arm in ARMS:
        st=fpre if arm=='F' else stats['B' if arm=='C' else arm]['metrics']
        reg,w,_,_=src[arm]
        gc.collect()
        torch.cuda.synchronize();torch.cuda.empty_cache()
        idle=torch.cuda.memory_allocated()
        model,head,post=build(repo,w,arm,seed,'cuda')
        del head,post
        parameters=sum(p.numel() for p in model.parameters())
        ensure(parameters==st['parameters'],'Incorrect parameter count '+arm)
        for im in imgs[:3]:
            model(im.to('cuda'))
        torch.cuda.synchronize()
        memory[arm]=[]
        for im in imgs:
            torch.cuda.reset_peak_memory_stats()
            model(im.to('cuda'))
            torch.cuda.synchronize()
            memory[arm].append((torch.cuda.max_memory_allocated()-idle)/2**20)
        info[arm]=dict(arm=arm,seed=seed,parameters=parameters,active_inference_parameters=parameters,
            trainable=st['trainable_parameters'],estimated_gflops=st['estimated_flops']/1e9,
            training_peak_source='not recorded for C' if arm=='C' else 'historical preflight' if arm!='F' else 'F preflight',
            train_peak_mib=None if arm=='C' else st['peak_train_mib'],inference_peak_mib=max(memory[arm]),
            checkpoint_sha256=reg['model_sha256'])
        del model
    gc.collect();torch.cuda.empty_cache()
    imgs=[im.cuda() for im in imgs]
    for arm in ARMS:
        models[arm]=build(repo,src[arm][1],arm,seed,'cuda')[0]
    for i in range(12):
        for model in models.values():model(imgs[i%len(imgs)])
    torch.cuda.synchronize()
    rows=[]
    for j,(iid,im) in enumerate(zip(ids,imgs,strict=True)):
        samples={k:[] for k in ARMS}
        for repeat in range(8):
            first=(j+repeat)%4
            seq=ARMS[first:]+ARMS[:first]
            if repeat>=4:seq=seq[::-1]
            for k in seq:
                t0=torch.cuda.Event(enable_timing=True)
                t1=torch.cuda.Event(enable_timing=True)
                t0.record();models[k](im);t1.record();t1.synchronize()
                samples[k].append(float(t0.elapsed_time(t1)))
        row=dict(seed=seed,group_id=records[iid]['workpiece_id'],image_id=iid)
        for a,vs in samples.items():
            ensure(min(vs)>0 and np.isfinite(vs).all(),'Nonfinite timing')
            row[a+'_ms']=float(np.median(vs))
            row[a+'_repeats_ms']=json.dumps(vs)
            row[a+'_peak_mib']=memory[a][j]
        rows.append(row)
    for arm,m in info.items():m['model_ms']=float(np.mean([r[arm+'_ms'] for r in rows]))
    save(perf/'timing_by_background.csv',rows)
    result=dict(**info['F'],models=info,gpu=torch.cuda.get_device_name(),
        timing_method='Paired CUDA FP32 batch 1, same card per seed, 12 warmups, balanced cyclic and reverse-cyclic order. Per-image median of 8 CUDA events. Neither I/O nor postprocessing timed.',
        flop_method='B and C share profiled B graph. E1 and F use separate fixed-graph profiles including MLCE analytic estimates.',
        memory_method='Peak allocated over idle for each isolated forward, including model and single image. Training preflight values are separate and unavailable for original C.')
    save_json(perf/'efficiency.json',result)
    print('P40 paired B/C/E1/F timing complete',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=SEEDED)
    p.add_argument('--arm',required=True,choices=['F'])
    args=p.parse_args()
    main(args.root.resolve(),args.out.resolve(),args.seed)
