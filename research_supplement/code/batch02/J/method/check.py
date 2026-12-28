"""Separate B/J disposable training probe. No completed weights used for the update."""
from p3 import *
import tempfile
def sync(dev):
    if dev=='cuda':torch.cuda.synchronize()
def shape(x):return list(x.shape[1:])
def trace(model,x,y,arm):
    sizes={}; hooks=[]; d=model.decoder
    def on(mod,fn,pre=False):
        hooks.append((mod.register_forward_pre_hook if pre else mod.register_forward_hook)(fn))
    def first(module,args,out):
        sizes['backbone'].append(shape(out))
    sizes['backbone']=[]
    for q in model.backbone.stages:on(q,first)
    def enc(m,args,out):
        sizes.update(encoder_input=list(map(shape,args[0])),encoder_out=list(map(shape,out)))
    def dec(m,args):
        sizes['decoder_in']=list(map(shape,args[0]))
        if y is not None:
            for n,z in enumerate(args[0]):
                def grad(g,n=n):sizes['decoder_grad_'+str(n)]=float(g.detach().norm())
                z.register_hook(grad)
    def layers(m,args):
        sizes['memory']=shape(args[2]);sizes['spatial_shapes']=[list(z) for z in args[3]]
        sizes['reference_points']=shape(args[1])
        require(bool(torch.isfinite(args[1][:,-300:]).all()),'Nonfinite top-300 reference')
    def qscore(m,args,out):
        idx=out.max(-1).values.topk(300).indices
        lim=np.cumsum([0]+[a*b for _,a,b in sizes['decoder_in']])
        sizes['level_starts_derived']=lim[:-1].tolist()
        sizes['top300_counts']=[int(((idx>=int(i))&(idx<int(j))).sum()) for i,j in zip(lim,lim[1:])]
    on(model.encoder,enc);on(d,dec,True);on(d.decoder,layers,True);on(d.enc_score_head,qscore)
    try:
        result=model(x,targets=y) if y is not None else model(x)
    finally:
        for h in hooks:h.remove()
    full=sizes['backbone'];skip=1 if arm=='J' else 2
    require(full==[[64,96,96],[256,48,48],[512,24,24],[1024,12,12]],'Backbone shapes '+str(full))
    expected=[[128,h,h] for c,h,_ in full[skip:]]
    require(sizes['encoder_input']==full[skip:] and sizes['decoder_in']==sizes['encoder_out']==expected and
        sizes['spatial_shapes']==[s[1:] for s in expected] and sizes['memory']==[sum(a*b for _,a,b in expected),128],
        'Wrong decoder input '+str(sizes))
    i=len(expected)-1
    require(model.encoder.use_encoder_idx==[i] and list(getattr(model.encoder,'pos_embed'+str(i)).shape)==[1,144,128]
        and d.num_queries==300 and d.query_select_method=='default' and len(d.decoder.layers)==3 and
        all(q.cross_attn.num_points_list==[6]*(i+1) for q in d.decoder.layers),'Encoder scale or query configuration')
    anchors,mask=d._generate_anchors(sizes['spatial_shapes'],device=x.device)
    require(torch.equal(mask,d.valid_mask) and torch.allclose(d.anchors,anchors,atol=1e-5),'Train eval prior mismatch')
    require(sum(sizes['top300_counts'])==300*len(x),'Missing topk')
    return result,sizes

def probe(ctx,views,slots,s,device,folder,arm):
    lock,t,data,repo,cls,co=ctx
    if device=='cuda':
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    if arm=='J':
        m,cfg,lossfn,opt,rep=initialize(ctx,s,device,folder)
    else:
        m,cfg,lossfn,opt,_=build_model(t,cls,repo,co,s,device)
    init=state_sha(m)
    m.train();lossfn.train()
    p=m.encoder.input_proj[0].conv.weight
    batch=order(s,0)
    results=[]
    from contextlib import nullcontext
    offload=os.environ.get('PORE_OFFLOAD')=='1'
    for k in range(4 if device=='cuda' else 3):
        sync(device);start=time.perf_counter()
        x,y=t.batch_input([views[i] for i in batch[8*k:8*k+8]],device)
        require(len(x)==8 and torch.equal(x[:,0],x[:,1]) and torch.equal(x[:,1],x[:,2]) and torch.isfinite(x).all(),'Grayscale')
        opt.zero_grad(set_to_none=True)
        before=p.detach().clone()
        with (torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext()):
            if k==0:pred,ts=trace(m,x,y,arm)
            else:pred=m(x,targets=y)
            loss=lossfn(pred,y,epoch=0,step=k,global_step=k,epoch_step=180)
            value=sum(loss.values())
            require(all(torch.isfinite(v).all() for v in loss.values()),'Nonfinite loss')
            value.backward()
        g=float(p.grad.norm());norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True))
        opt.step();delta=float((p.detach()-before).norm())
        require(math.isfinite(g) and math.isfinite(delta) and g>0 and delta>0 and ts['decoder_grad_0']>0,'No fine gradient/update')
        sync(device);dt=time.perf_counter()-start
        results.append(dict(batch=k+1,total=float(value.detach()),terms={n:float(v.detach()) for n,v in loss.items()},
            grad=norm,input_proj_grad=g,projection_update=delta,seconds=dt))
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
    require(all(torch.isfinite(v).all() for v in m.parameters()),'Nonfinite updated model')
    ids=[next(i for i,q in enumerate(slots) if tag in q['image_id']) for tag in ('_blank','_single_weak','_pair055')]
    examples=[slots[i]['image_id'] for i in ids]
    x,_=t.batch_input([views[i] for i in ids],device)
    m.eval()
    with torch.no_grad():
        out,es=trace(m,x,None,arm)
        require(all(ts[key]==es[key] for key in ('backbone','decoder_in','memory','spatial_shapes')),'Train eval layout drift')
        require(list(out['pred_boxes'].shape)==[3,300,4] and torch.isfinite(out['pred_boxes']).all() and
            torch.isfinite(out['pred_logits']).all(),'Invalid eval')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            cp=Path(tmp)/'probe.pth';t.save_state(cp,m.state_dict());size=cp.stat().st_size/2**20
            mm,_=recipe(t,cls,repo,arm)
            mm.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True),strict=True)
            out2=mm.to(device).eval()(x)
            for key in ('pred_boxes','pred_logits'):torch.testing.assert_close(out[key],out2[key],rtol=1e-5,atol=2e-6)
            del mm
        hooks=[];mac=[]
        def count(layer,args,v):
            if isinstance(layer,torch.nn.Conv2d):mac.append(v.numel()*layer.weight[0].numel())
            else:mac.append(v.numel()*layer.in_features)
        for layer in m.modules():
            if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear)):hooks.append(layer.register_forward_hook(count))
        m(x[:1])
        for h in hooks:h.remove()
        for _ in range(3):m(x[:1])
        sync(device);start=time.perf_counter()
        repeats=25 if device=='cuda' else 4
        for i in range(repeats):m(x[i%3:i%3+1])
        sync(device);ms=(time.perf_counter()-start)*1000/repeats
    epoch=statistics.median(r['seconds'] for r in results[1:])*180
    result=dict(arm=arm,seed=s,device=device,model_mib=size,params=sum(z.numel() for z in m.parameters()),
        init_sha256=init,train=ts,evaluation=es,examples=examples,checkpoints='strict reloaded',steps=results,
        activation_offload=offload,peak_train_mib=peak,inference_ms=ms,macs_G=sum(mac)/1e9,macs_definition='Conv2d + Linear only; one 384 RGB-repeated image',
        decoder_levels=len(es['decoder_in']),positions=es['memory'][0],epoch_seconds=epoch,
        epoch_source='preflight batch extrapolation',train_hours=epoch/60)
    put(folder/(arm+'.json'),result)
    print('PASS',arm,s,device,'losses',[round(v['total'],3) for v in results],ts,flush=True)
    return result

def check(root,out,s,device):
    ctx=setup(root,device)
    folder=out/'J'/f'S{s}'/'preflight';folder.mkdir(parents=True,exist_ok=True)
    views,slots,orders=data_views(ctx,s,folder)
    both=[]
    for arm in ('N60B','J'):
        both.append(probe(ctx,views,slots,s,device,folder,arm));gc.collect()
    require(both[0]['init_sha256']==ctx[0]['initialization_sha256' if device=='cuda' else 'cpu_init_local'][str(s)],'Reference init mismatch')
    write(folder/'structure.csv',[{k:v for k,v in r.items() if k not in ('train','evaluation','steps','examples')} for r in both])
    put(folder/'summary.json',dict(status='passed',seed=s,arm='J',device=device,manifest=sha(folder/'training_view_manifest.csv'),
        initial=both[1]['init_sha256'],registered_epochs=len(orders),package=sha(K/'PACKAGE.sha256') if device=='cuda' else None))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=NEW)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=p.parse_args()
    try:check(args.root,args.out,args.seed,args.device)
    except torch.cuda.OutOfMemoryError:
        if os.environ.get('PORE_OFFLOAD')=='1':raise
        print('Preflight OOM, retrying with autograd tensors stored on host, same batch size.')
        os.environ['PORE_OFFLOAD']='1'
        os.execv(sys.executable,[sys.executable,'-Bu']+sys.argv)
