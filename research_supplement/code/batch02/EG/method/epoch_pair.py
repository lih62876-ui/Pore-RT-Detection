"""Historical B optimization loop with instrumented E1 or train-only G auxiliary supervision."""
from collections import defaultdict

import numpy as np
import torch

from arm_models import focal_loss


def grad_norm(grads):
    return torch.stack([g.detach().float().norm() for g in grads if g is not None]).norm()


def train_epoch(engine, model, criterion, optimizer, views, seed, epoch, device, arm, heatmaps):
    order = torch.randperm(len(views), generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    batches = len(order)//engine.BATCH
    metrics = defaultdict(list)
    stage = model.backbone.stages[0]
    module = stage.mlce if arm == "E1" else stage.pcas
    captured = []
    model.train()
    criterion.train()
    shared = [p for p in stage.parameters() if p.requires_grad]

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

    hook = stage.register_forward_hook(lambda m, a, f: captured.append(f)) if arm=="G" else None
    try:
        for step in range(batches):
            idx = order[step*engine.BATCH:(step+1)*engine.BATCH]
            images, targets = engine.batch_input([views[i] for i in idx], device)
            optimizer.zero_grad(set_to_none=True)
            if arm == "E1":
                module.observer = observe if step==0 or (step+1)%30==0 else None
            outputs = model(images, targets=targets)
            det = sum(criterion(outputs, targets, epoch=epoch,step=step,
                      global_step=epoch*batches+step,epoch_step=batches).values())
            stat = dict(detection_loss=det.detach())
            total = det
            if arm=="G":
                if len(captured)!=1:
                    raise RuntimeError("Expected exactly one stride-4 feature for PCAS")
                logits = module(captured.pop())
                y = torch.stack([heatmaps[i] for i in idx]).to(device)
                aux = focal_loss(logits,y)
                weighted = .1*aux
                total = det+weighted
                stat.update(center_loss=aux.detach(),weighted_center_loss=weighted.detach(),
                            weighted_center_to_det=weighted.detach()/det.detach().abs().clamp_min(1e-12))
                if step==0:
                    # True parameter-space gradient contribution, pre-clip, on a fixed scheduled batch.
                    gd = torch.autograd.grad(det, shared, retain_graph=True, allow_unused=True)
                    ga = torch.autograd.grad(weighted, shared, retain_graph=True, allow_unused=True)
                    nd, na = grad_norm(gd), grad_norm(ga)
                    dot = sum((d.detach()*a.detach()).sum() for d,a in zip(gd,ga) if d is not None and a is not None)
                    stat.update(stage0_det_grad_l2=nd,stage0_weighted_center_grad_l2=na,
                                stage0_weighted_center_to_det_grad=na/nd.clamp_min(1e-12),
                                stage0_grad_cosine=dot/(nd*na).clamp_min(1e-12))
                    del gd, ga
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}, step {step+1}")
            total.backward()
            stat["branch_grad_l2"] = grad_norm(p.grad for p in module.parameters())
            if arm=="E1":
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
        if hook is not None:
            hook.remove()
        if arm=="E1":
            module.observer=None
    result = {k:float(np.mean(v)) for k,v in metrics.items()}
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError("Nonfinite epoch diagnostics")
    result.update(epoch=epoch+1,batches=batches,last_loss=metrics["train_loss"][-1],mean_loss=result["train_loss"])
    if arm=="E1":
        result.update(alpha=module.alpha.detach().item(),gate_weight_norm=module.spatial_gate.weight.detach().norm().item(),
                      gate_bias=module.spatial_gate.bias.detach().item(),
                      feature_samples=len(metrics["shallow_l2"]),gate_min=min(metrics["gate_min"]),gate_max=max(metrics["gate_max"]))
    return result
