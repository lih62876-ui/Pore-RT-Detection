"""Exact E1 optimization with passive per-component, exposure, GPU and timing logs."""
from collections import defaultdict
import hashlib,time
import numpy as np
import torch

def order_hash(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()

def sample_order(n,seed,epoch):
    return torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()

def grad_norm(grads):
    return torch.stack([g.detach().float().norm() for g in grads if g is not None]).norm()


def train_epoch(engine, model, criterion, optimizer, views, seed, epoch, device, arm, heatmaps):
    if arm!="F" or heatmaps is not None or hasattr(model,"pcas"):raise ValueError("Only F using E1 MLCE allowed")
    if torch.device(device).type=="cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    order=sample_order(len(views),seed,epoch)
    batches = len(order)//engine.BATCH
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
        for step in range(batches):
            idx = order[step*engine.BATCH:(step+1)*engine.BATCH]
            images, targets = engine.batch_input([views[i] for i in idx], device)
            optimizer.zero_grad(set_to_none=True)
            if arm == "F":
                module.observer = observe if step==0 or (step+1)%30==0 else None
            outputs = model(images, targets=targets)
            parts = criterion(outputs, targets, epoch=epoch,step=step,
                              global_step=epoch*batches+step,epoch_step=batches)
            det = sum(parts.values())
            stat = dict(detection_loss=det.detach())
            stat.update({k:v.detach() for k,v in parts.items()})
            total = det
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}, step {step+1}")
            total.backward()
            stat["branch_grad_l2"] = grad_norm(p.grad for p in module.parameters())
            if arm=="F":
                stat["alpha_grad_abs"] = module.alpha.grad.detach().abs()
            stat["train_loss"] = total.detach()
            vals = torch.stack(list(stat.values())).detach().cpu().tolist()
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"Nonfinite diagnostics at epoch {epoch+1}, step {step+1}")
            for key,value in zip(stat,vals,strict=True):
                metrics[key].append(value)
            torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step+1)%30 == 0:
                print(f"{arm} S{seed} epoch {epoch+1} batch {step+1}/{batches} loss={vals[-1]:.4f}",flush=True)
    finally:
        module.observer=None
    result = {k:float(np.mean(v)) for k,v in metrics.items()}
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError("Nonfinite epoch diagnostics")
    result.update(epoch=epoch+1,batches=batches,last_loss=metrics["train_loss"][-1],mean_loss=result["train_loss"])
    if arm=="F":
        result.update(alpha=module.alpha.detach().item(),gate_weight_norm=module.spatial_gate.weight.detach().norm().item(),
                      gate_bias=module.spatial_gate.bias.detach().item(),
                      feature_samples=len(metrics["shallow_l2"]),gate_min=min(metrics["gate_min"]),gate_max=max(metrics["gate_max"]))
    # Criterion terms are already weighted by the unchanged D-FINE criterion.
    cls=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_vfl","loss_focal","loss_ce")))
    box=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_bbox","loss_giou")))
    loc=sum(sum(vals)/batches for k,vals in metrics.items() if k.startswith(("loss_fgl","loss_ddf")))
    if not np.isclose(cls+box+loc,result["train_loss"],rtol=2e-5,atol=2e-5):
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
    return result
