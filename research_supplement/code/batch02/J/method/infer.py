from p3 import *
from eval_j import sources, dev_tables, calculate, SUFFIX, need, read
KIT=K
def panel_forward(src,root,folder,seed,weight,info,arm):
    folder.mkdir(exist_ok=True,parents=True)
    identity = dict(arm=arm,seed=seed,implementation_sha256=sha(KIT/"infer.py"),weights=str(weight),model_sha256=info["model_sha256"],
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



def restore(ctx,arm,weight,device):
    _,t,data,repo,cls,_=ctx
    m,cfg=recipe(t,cls,repo,arm)
    m.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
    anchors,mask=m.decoder._generate_anchors()
    need(torch.equal(m.decoder.anchors,anchors) and torch.equal(m.decoder.valid_mask,mask),'Checkpoint prior mismatch')
    return m.to(device).eval(),cfg

def prepare_model(root, src, seed, weight, arm, device='cuda',ctx=None):
    ctx=ctx or setup(root,device)
    t=ctx[1]
    records,truth=t.benchmark.load_data(src['panel'])
    need(set(records.split)=={'test'} and set(records.domain)=={'demo'} and len(records)==2200,'Panel split')
    lookup={r.image_id:r for r in records.itertuples()}
    m,cfg=restore(ctx,arm,weight,device)
    post=cfg.postprocessor.to(device).eval()
    def infer(wanted):
        ordered=[lookup[i] for i in wanted]
        ordered += [ordered[-1]]*((-len(ordered)) % t.BATCH)
        return t.predict(m,post,ordered,truth,device)
    return infer

def main(root,out,seed,arm,visual=False):
    from run_records import train_check,cal
    state=train_check(out,'J',seed)
    folder=out/'J'/f'S{seed}'
    if visual:
        import mechanism
        ctx=setup(root,'cuda')
        models={};assets={}
        for key in ('N60B','J'):
            r=cal(out,key,seed)
            need(sha(Path(r['weights']))==r['model_sha256'],'Checkpoint mismatch')
            models[key]=restore(ctx,key,Path(r['weights']),'cuda')[0]
            assets[key]=r
        # Measure trained models on the same P40, alternated to reduce drift.
        dev,_=mechanism.sources(root)
        blanks=sorted(assets['N60B']['fp_by_blank'])
        require(len(blanks)==20 and set(blanks)==set(assets['J']['fp_by_blank']),'Different blanks')
        outdir=out/'Visual'/f'S{seed}'
        outdir.mkdir(parents=True,exist_ok=True)
        times=[]
        with torch.inference_mode():
            inputs={k:mechanism.image(dev,k).unsqueeze(0).to('cuda') for k in blanks}
            for _ in range(8):
                for m in models.values():m(inputs[blanks[0]])
            for i,k in enumerate(blanks):
                elapsed={a:[] for a in models}
                for rep in range(9):
                    for a in list(models)[::(-1 if (i+rep)%2 else 1)]:
                        torch.cuda.synchronize()
                        start=time.perf_counter();models[a](inputs[k]);torch.cuda.synchronize()
                        elapsed[a].append(1000*(time.perf_counter()-start))
                for a,samples in elapsed.items():
                    times.append(dict(seed=seed,arm=a,image_id=k,ms=statistics.median(samples),repeats=9,all_ms=str(samples)))
        write(outdir/'timing.csv',times)
        mechanism.run(root,out,seed,models,assets)
        return
    src=sources(root)
    dev=folder/'J/validation_predictions.npz'
    weight=folder/'J/model.pth'
    info=dict(weights=str(weight),model_sha256=state['model_sha256'],prediction_sha256=state['prediction_sha256'],source='trained')
    reg,_,_=dev_tables(src,arm,dev,dict(info))
    freeze=folder/'frozen_threshold.json'
    if freeze.is_file():need(load(freeze)['threshold']==reg['threshold'],'Threshold drift')
    else:put(freeze,reg)
    panel=panel_forward(src,root,folder/'panel',seed,weight,reg,arm)
    info['threshold']=reg['threshold']
    calculate(src,out,seed,arm,dev,panel,info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=NEW,default='J')
    p.add_argument('--visual',action='store_true')
    args=p.parse_args()
    main(args.root.resolve(),args.out.resolve(),args.seed,args.arm,args.visual)
