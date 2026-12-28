"""Run an actual C mini-batch through the exact E1 initialization, criterion and optimizer."""
import argparse,hashlib,sys,os,types,collections
from pathlib import Path
import torch
from audit_f import KIT,read,need,put,sha,SEEDS
from train_pair import paths
import bench_e
from verify_init import initialize_and_check
from arm_models import make_optimizer
import epoch_pair

def prepare(root,device):
    if os.name=='nt':sys.modules.setdefault('fcntl',types.ModuleType('fcntl'))
    s3,source,weights,engine=paths(root)
    pilot=s3/'03_Current/Pore_RT_S1/work/e2_pilot'
    repo=source/'D-FINE'
    sys.path[:0]=[str(repo),str(engine),str(pilot)]
    import benchmark,round2_runtime as runtime,training_engine as tr
    from src.core import YAMLConfig
    tr.benchmark=benchmark;tr.runtime=runtime
    torch.set_num_threads(2 if device=='cuda' else 4)
    if device=='cuda':
        need(torch.cuda.device_count()==1 and 'P40' in torch.cuda.get_device_name(0) and
             torch.cuda.get_device_capability()==(6,1),'Expected one P40')
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
    inputs=runtime.prepared_inputs(pilot/'inputs/N15')
    benchmark.prepare_references(inputs[2],inputs[3])
    return tr,inputs,weights,repo,YAMLConfig

def verify(context,out,seed,device):
    tr,inputs,weights,repo,YAMLConfig=context
    dest=out/'F'/f'S{seed}'/'preflight'
    dest.mkdir(exist_ok=True,parents=True)
    lock=read(KIT/'training_lock.json')
    torch.manual_seed(seed)
    views,manifest=tr.training_views(*inputs,'C',seed)
    raw=manifest.to_csv(index=False,lineterminator="\n").encode()
    need(raw==(KIT/f'reference/S{seed}/C_views.csv').read_bytes(),'C/F view mismatch')
    need(hashlib.sha256(raw).hexdigest()==lock["C_manifest_sha256"][str(seed)],'C manifest digest')
    need(len(views)==1440 and sum(int(len(v[1]['labels'])>0) for v in views)==1200,'Exposure change')
    need(all(torch.isfinite(v[0]).all() for v in views),'Bad input')
    orders=[epoch_pair.sample_order(1440,seed,i) for i in range(60)]
    digests=[epoch_pair.order_hash(order) for order in orders]
    need(all(sorted(z)==list(range(1440)) for z in orders),'Invalid epoch sampler')
    subset=[views[i] for i in orders[0][:8]]
    chosen=manifest.iloc[orders[0][:8]].image_id.tolist()
    cfg=YAMLConfig(str(repo/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
                   eval_spatial_size=[384,384],remap_mscoco_category=False,**tr.ablation.model_overrides(False))
    model=cfg.model
    identity=initialize_and_check(model,seed,weights,tr.load_initial_weights,device)
    need(identity['parameters']==3735979,'Expected E1 parameter count')
    # Compare on the same platform. CPU-only and CUDA builds have distinct E1 base digests.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        e1_config=YAMLConfig(str(repo/'configs/dfine/dfine_hgnetv2_n_coco.yml'),num_classes=1,
                     eval_spatial_size=[384,384],remap_mscoco_category=False,**tr.ablation.model_overrides(False))
        twin=e1_config.model
        tr.load_initial_weights(twin,weights)
        from arm_models import install
        install(twin,'E1',seed)
        need(bench_e.fingerprint(twin)==identity['full_initial_sha256'],'Replayed E1 and initial F mismatch')
        del twin,e1_config
    if device=='cuda':
        local=read(KIT/f'engineering_checks/S{seed}.json')
        need(local['epoch_order_sha256']==digests,'Local/P40 view permutation mismatch')
    model.to(device)
    mod=model.backbone.mlce
    opt=make_optimizer(model)
    need([g['lr'] for g in opt.param_groups]==[1e-5,1e-4] and all(g['weight_decay']==1e-4 for g in opt.param_groups),'AdamW config mismatch')
    slots=collections.Counter(id(p) for g in opt.param_groups for p in g['params'])
    first={id(p) for p in opt.param_groups[0]['params']}
    need(all(p.requires_grad and id(p) in first and slots[id(p)]==1 for p in mod.parameters()),'MLCE optimizer registration')
    (dest/'architecture_F.txt').write_text(str(model)+'\n',encoding='utf-8')
    model.eval()
    img=tr.batch_input(subset[:1],device)[0]
    with torch.inference_mode():
        seen=[]
        handle=model.backbone.stages[0].register_forward_hook(lambda m,i,o:seen.append(list(o.shape)))
        result=bench_e.capture_tensors(model(img))
        handle.remove()
        need(seen==[[1,64,96,96]] and all(torch.isfinite(x).all() for x in result.values()),'Feature or prediction error')
    stats=bench_e.bench(model,img,device)
    extra=bench_e.module_extra_flops(seen[0])
    stats.update(parameters=identity['parameters'],active_inference_parameters=identity['parameters'],added_params=sum(p.numel() for p in mod.parameters()),
                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 estimated_flops=stats['torch_registered_flops']-extra['conv']+extra['total'],additional_inference_flops=extra['total'])
    criterion=cfg.criterion.to(device)
    grad={};scales={};first_alpha=mod.alpha.detach().item()
    original=mod.components
    def record(x,fn):
        def read_grad(g): fn[x]=float(g.detach().float().norm())
        return read_grad
    def check(t):
        val=original(t)
        for label,x in zip(('c3','c5','c7','fusion','gate'),(*val[0],val[1],val[2]),strict=True):
            need(torch.isfinite(x).all(),label+' nonfinite')
            x.register_hook(record(label,scales))
        return val
    mod.components=check
    handles=[p.register_hook(record(n,grad)) for n,p in mod.named_parameters()]
    if device=='cuda':
        torch.cuda.empty_cache()
        available=torch.cuda.mem_get_info()[0]+torch.cuda.memory_allocated()
    probe=epoch_pair.train_epoch(tr,model,criterion,opt,subset,seed,0,device,'F',None)
    for h in handles:h.remove()
    del mod.components
    need(len(scales)==5 and len(grad)==5 and all(0<v<float('inf') for v in [*scales.values(),*grad.values()]),'Missing/nonfinite branch gradients')
    need(all(torch.isfinite(x).all() for x in model.parameters()),'Nonfinite after optimizer update')
    need(probe['batches']==1 and abs(probe['alpha']-first_alpha)>0,'No first-step alpha update')
    stats['peak_train_mib']=probe.get('peak_train_mib')
    if device=='cuda':
        need(stats['peak_train_mib']*1048576<available,'Insufficient GPU memory for full batch')
        stats['available_mib']=available/1048576
    metrics=dict(status='passed',device=device,arm='F',seed=seed,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
        torch=str(torch.__version__),dtype='float32',initialization=identity,shared_state_sha256=identity['shared_state_sha256'],
        original_COCO_sha256=sha(weights),coco_entries=identity['coco_entries'],rng_unchanged=True,optimizer_lr=1e-5,stride=4,
        insertion='backbone.stages.0 output',input_output_shape=seen[0],metrics={'F':stats},
        checks=dict(gradient_norms=grad,branch_gradient_norm=scales,production_one_batch=probe),
        training_input_ids=chosen,manifest_sha256=hashlib.sha256(raw).hexdigest(),epoch_order_sha256=digests)
    put(dest/'summary.json',metrics)
    print('PASS F',seed,device,'step loss',probe['train_loss'],'MLCE',probe['branch_grad_l2'],'peak MiB',stats['peak_train_mib'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',default='F',choices=['F'])
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    a=p.parse_args()
    ctx=prepare(a.root.resolve(),a.device)
    for seed in ([a.seed] if a.seed else SEEDS): verify(ctx,a.out.resolve(),seed,a.device)
