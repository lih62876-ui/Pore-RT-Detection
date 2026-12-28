"""Exact E1 optimization with passive per-component, exposure, GPU and timing logs."""
from collections import defaultdict
import hashlib,time
import numpy as np
import torch
import ppds
from register_train import plan

def order_hash(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()

def sample_order(n,seed,epoch):
    return torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()

def grad_norm(grads):
    return torch.stack([g.detach().float().norm() for g in grads if g is not None]).norm()


def train_epoch(engine, model, criterion, optimizer, views, seed, epoch, device, arm, pairs,
                head=None, gradient_rows=None, probe=False):
    if arm not in ('H0','H','I') or (head is not None)!=(arm=='H') or hasattr(model,'pcas'):
        raise ValueError("Unexpected PPDS or detector graph")
    if (arm=='I')!= (len(pairs)==0):raise ValueError('Pair sampler disagreement')
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    order,links=plan(seed,epoch,pairs)
    batches = len(order)//engine.BATCH
    paired_steps=sorted(k for k,v in links.items() if v['valid'])
    sampled={paired_steps[0],paired_steps[len(paired_steps)//2],paired_steps[-1]} if paired_steps else set()
    steps=list(range(batches))
    if probe:
        # One paired update then a negative control with no PPDS call. Same schedule for H0/H.
        steps=[paired_steps[0],next(i for i in steps if i not in links)] if links else [0,1]
        sampled=set(steps).intersection(paired_steps)
    metrics = defaultdict(list)
    stage = model.backbone.stages[0]
    module = stage.mlce
    model.train()
    criterion.train()

    def observe(feature, residual, gate, branches):
        main_norm, res_norm = feature.float().norm(), residual.float().norm()
        stat = dict(shallow_l2=main_norm, residual_l2=res_norm, residual_to_shallow=res_norm/main_norm.clamp_min(1e-12),
                    gate_mean=gate.mean(),gate_min=gate.min(), gate_max=gate.max())
        for j,(lo,hi) in enumerate(((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.))):
            inside = (gate>=lo) & ((gate<hi) if j<4 else (gate<=hi))
            stat[f"gate_bin_{j}"] = inside.float().mean()
        for size, branch in zip((3,5,7), branches, strict=True):
            stat[f"branch_{size}_rms"] = branch.float().norm() / branch.numel()**.5
        for key, value in zip(stat,torch.stack(list(stat.values())).cpu().tolist(),strict=True):
            metrics[key].append(value)

    try:
        for step in steps:
            idx = order[step*engine.BATCH:(step+1)*engine.BATCH]
            images, targets = engine.batch_input([views[i] for i in idx], device)
            optimizer.zero_grad(set_to_none=True)
            module.observer = observe if probe or step==0 or (step+1)%30==0 else None
            link=links.get(step)
            use=head is not None and link and link['valid']
            feat=[]
            tap=None
            if use:
                if torch.equal(images[link['d']],images[link['w']]):
                    raise ValueError("Paired input equality changed after data registration")
                # The install_mlce forward hook has already replaced the stage tensor.
                tap=stage.register_forward_hook(lambda m,inputs,y:feat.append(y))
            try:
                outputs = model(images, targets=targets)
            finally:
                if tap is not None:tap.remove()
            parts = criterion(outputs, targets, epoch=epoch,step=step,
                              global_step=epoch*batches+step,epoch_step=batches)
            det = sum(parts.values())
            stat = dict(detection_loss=det.detach())
            stat.update({k:v.detach() for k,v in parts.items()})
            total = det
            grads=None
            if use:
                if len(feat)!=1:raise RuntimeError("Missing attached stride-4 features")
                aux,stats=ppds.loss(head,feat.pop(),link)
                total = det+aux
                stat.update(stats)
                if step in sampled:
                    grads=ppds.compare_gradients(det,aux,model)
                    stat.update(grads)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}, step {step+1}")
            total.backward()
            stat["branch_grad_l2"] = grad_norm(p.grad for p in module.parameters())
            if use:
                stat["ppds_head_grad"]=grad_norm(p.grad for p in head.parameters())
            if head is not None and not use and any(p.grad is not None for p in head.parameters()):
                raise RuntimeError("Unpaired batch has auxiliary gradients")
            if arm in ("H0","H","I"):
                stat["alpha_grad_abs"] = module.alpha.grad.detach().abs()
            stat["train_loss"] = total.detach()
            vals = torch.stack(list(stat.values())).detach().cpu().tolist()
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"Nonfinite diagnostics at epoch {epoch+1}, step {step+1}")
            for key,value in zip(stat,vals,strict=True):
                metrics[key].append(value)
            if grads is not None and gradient_rows is not None:
                gradient_rows.append(dict(epoch=epoch+1,batch=step+1,wide_id=link['wide_id'],double_id=link['double_id'],
                                          **{k:metrics[k][-1] for k in grads}))
            # Preserve the exact registered clipping of detector parameters; clip private PPDS separately.
            if use:torch.nn.utils.clip_grad_norm_(head.parameters(),.1,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step+1)%30 == 0:
                print(f"{arm} S{seed} epoch {epoch+1} batch {step+1}/{batches} loss={vals[-1]:.4f}",flush=True)
    finally:
        module.observer=None
    result = {k:float(np.mean(v)) for k,v in metrics.items()}
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError("Nonfinite epoch diagnostics")
    batches=len(steps)
    result.update(valid_pairs=len([i for i in steps if i in paired_steps]),gradient_batches=len(metrics["grad_ratio"]),
                  ppds_batches=len(metrics["ppds_loss"]),paired_batches=len([i for i in steps if i in links]))
    if head is not None and (result['gradient_batches']!=len(sampled) or result['ppds_batches']!=result['valid_pairs']):
        raise ValueError("PPDS gradient sampling mismatch")
    if head is None and result['ppds_batches']:raise ValueError('Control has PPDS')
    if probe:order=[i for step in steps for i in order[step*engine.BATCH:(step+1)*engine.BATCH]]
    result.update(epoch=epoch+1,batches=batches,last_loss=metrics["train_loss"][-1],mean_loss=result["train_loss"])
    if arm in ("H0","H","I"):
        result.update(alpha=module.alpha.detach().item(),gate_weight_norm=module.spatial_gate.weight.detach().norm().item(),
                      gate_bias=module.spatial_gate.bias.detach().item(),
                      feature_samples=len(metrics["shallow_l2"]),gate_min=min(metrics["gate_min"]),gate_max=max(metrics["gate_max"]))
    # Criterion terms are already weighted by the unchanged D-FINE criterion.
    cls=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_vfl","loss_focal","loss_ce")))
    box=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_bbox","loss_giou")))
    loc=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_fgl","loss_ddf")))
    if not np.isclose(cls+box+loc,result["detection_loss"],rtol=2e-5,atol=2e-5):
        raise ValueError("Unrecognized criterion keys: "+str(list(parts)))
    result.update(classification_loss=cls,box_l1_giou=box,distribution_loss=loc,localization_loss=box+loc,
                  lr_backbone=optimizer.param_groups[0]["lr"],lr_head=optimizer.param_groups[1]["lr"],
                  exposure_order_sha256=order_hash(order),views=len(order),
                  positive_views=sum(bool(len(views[i][1]["labels"])) for i in order))
    result["blank_views"]=len(order)-result["positive_views"]
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize()
        result.update(peak_train_mib=torch.cuda.max_memory_allocated()/1048576,peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576)
    result["training_seconds"]=time.monotonic()-start
    if not np.isclose(result["train_loss"],result["detection_loss"]+ppds.CONFIG["lambda_ppds"]*
                      result.get("ppds_loss",0)*result["ppds_batches"]/batches,rtol=2e-5,atol=2e-5):
        raise ValueError("Loss reduction mismatch")
    return result
