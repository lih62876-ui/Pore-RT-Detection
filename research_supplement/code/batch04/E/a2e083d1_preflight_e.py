"""Run on the assigned P40 before the production seed; exercise real train images, loss and optimizer."""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import types
from pathlib import Path

import torch
from mlce import install_mlce
from train_e import paths, sha, KIT


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture_tensors(output, key=""):
    if torch.is_tensor(output):
        return {key:output.detach().cpu().clone()}
    found = {}
    if isinstance(output,dict):
        for k,v in output.items():
            found.update(capture_tensors(v, key+"/"+str(k)))
    elif isinstance(output,(tuple,list)):
        for i,v in enumerate(output):
            found.update(capture_tensors(v,key+"/"+str(i)))
    return found


def synchronize(device):
    if device=="cuda":
        torch.cuda.synchronize()


def mib(device):
    return torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None


def train_batch(trainer, s3):
    code=s3/"03_Current/Pore_RT_S1/work/e2_pilot"
    sys.path.insert(0,str(code))
    import benchmark
    trainer.benchmark = benchmark
    data=code/"inputs/N15"
    records,truth=benchmark.load_data(data/"original",data/"strata/instances.csv")
    benchmark.prepare_references(records,truth)
    solid=[]
    blank=[]
    for r in records[records.split.eq("train")].itertuples():
        (solid if len(truth[r.image_id]) else blank).append(r)
    subset=solid[:7]+blank[:1]
    require(len(subset)==8,"Expected a mixed B training batch")
    return [trainer.encode(r, truth[r.image_id]) for r in subset],[r.image_id for r in subset]


def module_extra_flops(shape):
    # Direct naive arithmetic equivalents per spatial map including valid clipped windows.
    _, c, h, w = shape
    def axis(n,k):
        radius=k//2
        return sum(min(n, i+radius+1)-max(0,i-radius) for i in range(n))
    pool = sum(2*c*axis(h,k)*axis(w,k) for k in (3,5,7))
    spatial = h*w
    conv = 2*spatial*(3*c*16+16*c+c)
    # F^2 once. Per scale: mu^2,subtract,max,+epsilon,rsqrt,subtract,multiply,clip(low/high).
    # Gate bias and sigmoid treated as one op each; fusion ReLU, gate/alpha mul and residual add.
    elt = c*spatial*(1+3*9+3) + spatial*(2+16)
    return dict(pool=int(pool),conv=int(conv),elementwise=int(elt),total=int(pool+conv+elt))


def bench(model,img,device):
    with torch.inference_mode():
        for _ in range(4):
            model(img)
        synchronize(device)
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        samples=[]
        for _ in range(15 if device=="cuda" else 5):
            synchronize(device)
            begin=time.perf_counter()
            model(img)
            synchronize(device)
            samples.append(1000*(time.perf_counter()-begin))
        peak=mib(device)
        counters={"macs":0}
        def count(mod,inputs,out):
            operations = mod.in_features if isinstance(mod,torch.nn.Linear) else mod.weight[0].numel()
            counters["macs"] += out.numel()*operations
        handles=[m.register_forward_hook(count) for m in model.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as profile:
                model(img)
        finally:
            for h in handles:h.remove()
    return dict(conv_linear_macs=counters["macs"],torch_registered_flops=profile.get_total_flops(),
                latency_ms=statistics.median(samples),latency_ms_samples=samples,peak_inference_mib=peak)


def check(root,out,seed,device):
    if os.name=="nt" and device=="cpu":
        sys.modules.setdefault("fcntl",types.ModuleType("fcntl"))
    s3,source,weights,engine=paths(root)
    sys.path[:0]=[str(source/"D-FINE"),str(engine)]
    from src.core import YAMLConfig
    import training_engine_e as trainer
    require(sha(weights)==trainer.COCO_SHA256,"Unregistered COCO weights")
    torch.set_num_threads(2 if device=="cuda" else 4)
    if device=="cuda":
        require(torch.cuda.device_count()==1 and "P40" in torch.cuda.get_device_name(0),"Expected one Tesla P40")
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
    views,ids=train_batch(trainer,s3)
    images,targets=trainer.batch_input(views,device)
    reference={}
    stats={}
    gradients={}
    comparisons={}
    output_shapes={}
    checkpoint_count={}
    for arm in ("B","E"):
        torch.manual_seed(seed)
        conf=YAMLConfig(str(source/"D-FINE/configs/dfine/dfine_hgnetv2_n_coco.yml"),num_classes=1,
                eval_spatial_size=[384,384],remap_mscoco_category=False,**trainer.ablation.model_overrides(False))
        model=conf.model
        entries=trainer.load_initial_weights(model,weights)
        baseline_hash=fingerprint(model)
        checkpoint_count[arm]=entries
        state=torch.get_rng_state().clone()
        cuda_state=torch.cuda.get_rng_state().clone() if device=="cuda" else None
        if arm=="B":
            reference["baseline_hash"]=baseline_hash
            reference["rng"]=state
        else:
            require(reference["baseline_hash"]==baseline_hash and torch.equal(reference["rng"],state),"Original initialized parameters or RNG changed")
            module=install_mlce(model,seed)
            require(torch.equal(torch.get_rng_state(),state) and (cuda_state is None or torch.equal(cuda_state,torch.cuda.get_rng_state())),"Module consumed baseline RNG")
        dest=out/f"S{seed}/preflight"
        dest.mkdir(parents=True,exist_ok=True)
        (dest/f"architecture_{arm}.txt").write_text(str(model)+"\n",encoding="utf-8")
        model.to(device).eval()
        criteria=conf.criterion.to(device)
        optimizer=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=1e-5),
                         dict(params=list(model.encoder.parameters())+list(model.decoder.parameters()),lr=1e-4)],weight_decay=1e-4)
        if arm=="E":
            registered={id(p) for p in optimizer.param_groups[0]["params"]}
            require(all(p.requires_grad and id(p) in registered for p in module.parameters()),"Missing MLCE parameter in backbone optimizer")
            before=float(module.alpha.detach())
            module.alpha.data.zero_()
        hook=model.backbone.stages[0].register_forward_hook(lambda m,i,o:output_shapes.update({arm:list(o.shape)}))
        with torch.inference_mode():
            outputs=capture_tensors(model(images[:1]))
        hook.remove()
        require(output_shapes[arm]==[1,64,96,96],"Unexpected stage 0 geometry")
        if arm=="B":
            reference["outputs"]=outputs
        else:
            expected=reference["outputs"]
            require(expected.keys()==outputs.keys() and len(outputs)>0,"Unexpected detector output")
            for key,val in outputs.items():
                require(torch.equal(expected[key],val),"Alpha=0 changes "+key)
                comparisons[key]=0.0
            module.alpha.data.fill_(before)
            with torch.inference_mode():
                feature_delta={}
                def check_delta(mod,inputs,out):
                    raw=inputs[0]
                    residual=(out-raw).float()
                    feature_delta.update(max_abs=residual.abs().max().item(),rms=residual.square().mean().sqrt().item(),
                        relative_l2=(residual.norm()/raw.float().norm().clamp_min(1e-12)).item())
                handle=module.register_forward_hook(check_delta)
                changed=capture_tensors(model(images[:1]))
                handle.remove()
                require(feature_delta["relative_l2"]<1e-3,"Initial residual exceeds near-identity engineering tolerance")
                close_init={k:float((v-expected[k]).abs().max()) for k,v in changed.items()}
                const=torch.full((1,64,16,16),0.5,device=device)
                contrast,_,_=module.components(const)
                require(all(torch.count_nonzero(c)==0 for c in contrast),"Constant regions produced contrast at padding")
        result=bench(model,images[:1],device)
        result.update(parameters=sum(p.numel() for p in model.parameters()),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        model.train()
        criteria.train()
        branch={}
        if arm=="E":
            original=module.components
            def inspect(inp):
                contrast,fused,gate=original(inp)
                for key,t in zip(("c3","c5","c7","fusion","gate"),(*contrast,fused,gate),strict=True):
                    require(torch.isfinite(t.detach()).all(),key+" nonfinite")
                    if t.requires_grad:
                        t.register_hook(lambda g,key=key:branch.update({key:float(g.detach().norm())}))
                return contrast,fused,gate
            module.components=inspect
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        out_train=model(images,targets=targets)
        losses=criteria(out_train,targets,epoch=0,step=0,global_step=0,epoch_step=180)
        loss=sum(losses.values())
        require(torch.isfinite(loss),"Nonfinite training loss")
        loss.backward()
        if arm=="E":
            gradients={n:float(p.grad.detach().norm()) for n,p in module.named_parameters() if p.grad is not None}
            require(len(gradients)==len(list(module.parameters())) and all(math.isfinite(v) and v>0 for v in gradients.values()),"New parameters have missing, zero or invalid gradients: "+repr(gradients))
            require(set(branch)=={"c3","c5","c7","fusion","gate"} and all(math.isfinite(v) and v>0 for v in branch.values()),"Invalid branch gradients: "+repr(branch))
            del module.components
        torch.nn.utils.clip_grad_norm_(model.parameters(),0.1,error_if_nonfinite=True)
        optimizer.step()
        synchronize(device)
        result["peak_train_mib"]=mib(device)
        result["preflight_train_loss"]=float(loss.detach())
        stats[arm]=result
        del loss,losses,out_train,optimizer,criteria,model,conf
        if arm=="E":
            del module, original
        import gc
        gc.collect()
        if device=="cuda":torch.cuda.empty_cache()
    extra=module_extra_flops(output_shapes["E"])
    stats["B"]["estimated_flops"]=stats["B"]["torch_registered_flops"]
    stats["E"]["estimated_flops"]=stats["B"]["estimated_flops"]+extra["total"]
    report=dict(status="passed",device=device,seed=seed,mlce_sha256=sha(KIT/"mlce.py"),original_COCO_sha256=sha(weights),
        gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,torch=str(torch.__version__),training_input_ids=ids,
        insertion="output of backbone.stages.0; before backbone.stages.1 downsampling",stride=4,input_output_shape=output_shapes["E"],
        dtype="float32",shared_state_sha256=baseline_hash,rng_unchanged=True,sampling_order="independent torch.Generator(seed+epoch)",
        coco_entries=checkpoint_count,alpha_zero_max_abs_diff=comparisons,near_identity_initial_output_max_abs_diff=close_init,near_identity_initial_feature_delta=feature_delta,
        new_param_gradient_norm=gradients,branch_gradient_norm=branch,new_param_optimizer_lr=1e-5,
        metrics=stats,module_added_ops=extra,
        flop_method="One 384 image. B is torch registered operator arithmetic FLOPs (multiply-add=2); E adds analytical MLCE convolution, valid-window average pooling and elemental operations. Baseline unregistered ops excluded in both. Benchmarks FP32 model only, no preprocessing or postprocessing.",
        timing_method="median synchronized single-image inference after 4 warmups; training peak includes mixed B batch8 with AdamW first step, MiB allocated; CPU GPU memory not applicable")
    dest=out/f"S{seed}/preflight"
    dest.mkdir(parents=True,exist_ok=True)
    trainer.write_json(dest/"summary.json",report)
    print("Passed actual COCO / stride4 / identity / optimizer / finite gradient preflight",dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int,choices=[42,142,242])
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a=p.parse_args()
    check(a.root.resolve(),a.out.resolve(),a.seed,a.device)
