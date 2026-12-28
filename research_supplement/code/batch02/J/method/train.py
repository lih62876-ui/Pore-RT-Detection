"""One production P3 training invocation, separate from disposable preflight."""
from p3 import *
from contextlib import nullcontext
def validate(history,orders):
    require(len(history)<=60,'Extra epochs')
    for i,r in enumerate(history):
        require([r[k] for k in ('epoch','batches','views','positive_views','blank_views')]==[i+1,180,1440,1200,240]
                and (r['parent_order_sha256'],r['order_sha256'])==orders[i]
                and math.isfinite(r['mean_loss']) and math.isfinite(r['last_loss']),'Invalid epoch ledger at '+str(i+1))


def run(root,out,arm,s,device):
    ctx=setup(root,device)
    lock,t,data,repo,cls,co=ctx
    cfg=lock['original'].copy()
    cfg['stride8']=True
    dest=out/arm/f'S{s}'
    folder=dest/arm
    folder.mkdir(parents=True,exist_ok=True)
    views,slots,orig=data_views(ctx,s,folder)
    orders=list(zip(orig,orig))
    manifest=folder/'training_view_manifest.csv'
    model,config,criterion,opt,report=initialize(ctx,s,device,folder)
    initial=state_sha(model)
    proof=load(dest/'preflight/summary.json')
    require(proof['status']=='passed' and proof['manifest']==sha(manifest) and
            proof['initial']==initial and proof['device']=='cuda' and proof['package']==sha(K/'PACKAGE.sha256'),
            'Missing valid matched P40 preflight')
    put(folder/'initialization.json',dict(full_initial_sha256=initial,seed=s,device=device,arm=arm))
    grads=[]
    def record(g):
        grads.append(g.detach().norm())
    hook=model.encoder.input_proj[0].conv.weight.register_hook(record)
    offload=os.environ.get('PORE_OFFLOAD')=='1' or load(dest/'preflight/J.json')['activation_offload']
    frozen=dict(**cfg,arm=arm,seed=s,backgrounds=60,donors=15,head=report['overrides'],anchor_wh=report['anchor_wh'],
        source='N60-B same views and 60 epoch permutations',augmentation='frozen B; no online augmentation',
        initialization_state_sha256=initial,manifest_sha256=sha(manifest),architecture='D-FINE-N + P3',
        data_registration=sha(K/'data_registration/summary.json'),package=sha(K/'PACKAGE.sha256'),
        updates=10800,lr_schedule='constant',checkpoint_frequency=1)
    spec=folder/'frozen_config.json'
    if spec.exists():require(load(spec)==frozen,'Different run configuration')
    else:put(spec,frozen)
    cp=folder/'resume.pth'
    best=folder/'best.pth'
    history=[]
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        require(state['config_sha256']==sha(spec),'Checkpoint belongs to different experiment')
        history=state['history'];validate(history,orders)
        model.load_state_dict(state.pop('model'),strict=True)
        opt.load_state_dict(state.pop('optimizer'))
        torch.set_rng_state(state.pop('cpu_rng'))
        torch.cuda.set_rng_state(state.pop('cuda_rng'))
        del state
        print('Resuming after epoch',len(history),flush=True)
    measured=ObservedViews(views)
    snap=folder/'checkpoints';snap.mkdir(exist_ok=True)
    def weights():
        return {n:p.detach().cpu() for n,p in model.state_dict().items()}
    for epoch in range(len(history),60):
        measured.indices.clear()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        grads.clear()
        with (torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext()):
            entry=t.train_epoch(model,criterion,opt,measured,s,epoch,'cuda',False)
        g=torch.stack(grads)
        require(len(g)==180 and torch.isfinite(g).all() and g.max()>0,'Invalid P3 gradients')
        entry.update(P3_grad_mean=g.mean().item(),P3_grad_max=g.max().item(),P3_nonzero_steps=int((g>0).sum()),activation_offload=offload)
        torch.cuda.synchronize()
        duration=time.perf_counter()-start
        indices=measured.indices
        require(indices==order(s,epoch),'Draw order changed')
        npos=sum(int(slots[i]['reference_count'])>0 for i in indices)
        entry.update(views=len(indices),positive_views=npos,blank_views=len(indices)-npos,
             backgrounds=len({slots[i]['workpiece_id'] for i in indices}),
             parent_order_sha256=orders[epoch][0],order_sha256=orders[epoch][1],
             peak_train_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             training_seconds=duration,backbone_lr=opt.param_groups[0]['lr'],head_lr=opt.param_groups[1]['lr'])
        if not history or entry['mean_loss']<min(r['mean_loss'] for r in history):
            t.save_state(best,weights())
        if epoch+1 in (10,20,30,40,50):
            t.save_state(snap/f'epoch_{epoch+1:02d}.pth',weights())
        history.append(entry)
        validate(history,orders)
        t.save_state(cp,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,
                             cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),config_sha256=sha(spec)))
        write_csv(folder/'loss.csv',history)
        print(f'{arm} S{s} epoch {epoch+1}/60 mean loss={entry["mean_loss"]:.5f}, {duration:.1f}s',flush=True)
    validate(history,orders)
    write_csv(folder/'loss.csv',history)
    weight=folder/'model.pth'
    t.save_state(weight,weights())
    hook.remove()
    del views,measured,criterion,opt
    gc.collect();torch.cuda.empty_cache()
    records,truth,_,_=t.runtime.prepared_inputs(data)
    dev=records[records.split.eq('val')]
    require(len(dev)==240 and dev.workpiece_id.nunique()==20,'Unexpected validation split')
    predictions=t.predict(model,config.postprocessor.to('cuda'),list(dev.itertuples()),truth,'cuda')
    require(set(predictions)==set(dev.image_id),'Missing predictions')
    arrays={iid+'__'+k:v for iid,pair in predictions.items() for k,v in zip(('boxes','scores'),pair,strict=True)}
    tmp=folder/'development.tmp.npz'
    np.savez_compressed(tmp,**arrays)
    raw=folder/'validation_predictions.npz';os.replace(tmp,raw)
    require(len(list(snap.glob('epoch_*.pth')))==5,'Missing snapshots')
    put(folder/'summary.json',dict(status='development_complete',seed=s,arm=arm,config=frozen,
        main_checkpoint='final epoch',trained_epochs=len(history),optimizer_updates=sum(r['batches'] for r in history),
        best_train_loss_epoch=min(history,key=lambda x:x['mean_loss'])['epoch'],weights=str(weight),
        manifest_sha256=sha(manifest),model_sha256=sha(weight),prediction_sha256=sha(raw),config_sha256=sha(spec),
        loss_sha256=sha(folder/'loss.csv'),best_sha256=sha(best),additional_sha256={
        p.relative_to(folder).as_posix():sha(p) for p in [*sorted(snap.glob('epoch_*.pth')),cp]}))
    print('TRAINING COMPLETE',arm,s,weight,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=NEW,required=True)
    args=p.parse_args()
    try:run(args.root.resolve(),args.out.resolve(),args.arm,args.seed,'cuda')
    except torch.cuda.OutOfMemoryError:
        if os.environ.get('PORE_OFFLOAD')=='1':raise
        print('CUDA OOM. Retrying from last committed epoch with saved tensors on CPU, still FP32 batch 8',flush=True)
        os.environ['PORE_OFFLOAD']='1'
        os.execv(sys.executable,[sys.executable,'-Bu']+sys.argv)
