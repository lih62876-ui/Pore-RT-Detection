"""Single-variable E1/G models. The auxiliary G head is called only by training/diagnostics."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mlce import MLCE, install_mlce


class ObservedMLCE(MLCE):
    def forward(self, feature):
        branches, fused, gate = self.components(feature)
        residual = (self.alpha * gate * fused).to(feature.dtype)
        observer = getattr(self, "observer", None)
        if observer is not None:
            with torch.no_grad():
                observer(feature.detach(), residual.detach(), gate.detach(), tuple(b.detach() for b in branches))
        return feature + residual


class PCAS(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.constant_(self[-1].bias, -2.19)


def install(model, arm, seed):
    stage = model.backbone.stages[0]
    if arm == "E1":
        module = install_mlce(model, seed)
        module.__class__ = ObservedMLCE
        with torch.no_grad():
            module.alpha.fill_(0.1)
        object.__setattr__(stage, "mlce", module)
        return module
    if arm != "G" or hasattr(model, "pcas") or hasattr(model.backbone, "mlce"):
        raise ValueError("Expected an unmodified D-FINE-N for arm G")
    if model.backbone._out_channels[0] != 64 or len(model.backbone.stages) != 4:
        raise ValueError("Unexpected HGNetv2 stages or channels")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        module = PCAS()
    model.add_module("pcas", module)
    object.__setattr__(stage, "pcas", module)
    return module


def make_optimizer(model):
    head = list(model.encoder.parameters()) + list(model.decoder.parameters())
    if hasattr(model, "pcas"):
        head.extend(model.pcas.parameters())
    return torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=1e-5),
                              dict(params=head, lr=1e-4)], weight_decay=1e-4)


def heatmap_target(centers, radii, h, w):
    """Continuous Gaussians plus a 1 at the nearest real grid cell; no target is moved."""
    xy = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    r = np.asarray(radii, dtype=np.float64).reshape(-1)
    if len(xy) != len(r) or not np.isfinite(xy).all() or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Invalid pore center/radius")
    q = np.floor(xy + .5).astype(np.int64)
    if np.any(q < 0) or np.any(q[:,0] >= w) or np.any(q[:,1] >= h):
        raise ValueError("Center outside feature grid")
    heat = np.zeros((h,w), np.float32)
    yy, xx = np.ogrid[:h, :w]
    details = []
    for i, (x,y) in enumerate(xy):
        distances = np.linalg.norm(xy - xy[i], axis=1)
        distances[i] = np.inf
        distance = float(distances.min())
        base = float(np.clip(r[i] / 3., .5, 2.))
        # Coincident centers share one peak: use the radius-based width.
        sigma = min(base, distance / 3.) if 0 < distance < math.inf else base
        np.maximum(heat, np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sigma*sigma)), out=heat)
        gx, gy = map(int, q[i])
        same = int((q == q[i]).all(1).sum())
        details.append(dict(index=i, x=float(x), y=float(y), radius=float(r[i]), sigma=sigma,
                            col=gx, row=gy, pores_in_cell=same,
                            nearest_distance=None if not np.isfinite(distance) else distance))
    # Avoid unintended center positives from FP32 rounding of Gaussian samples.
    np.minimum(heat, np.nextafter(np.float32(1), np.float32(0)), out=heat)
    if len(q):
        heat[q[:,1], q[:,0]] = 1.
    return torch.from_numpy(heat[None]), details


def focal_loss(logits, target):
    """CenterNet alpha=2,beta=4. Per-image effective-peak normalization, blanks mean over pixels."""
    z, y = logits.float(), target.float()
    if z.shape != y.shape or z.ndim != 4 or z.shape[1] != 1:
        raise ValueError(f"PCAS logits/target mismatch: {z.shape}, {y.shape}")
    p = torch.sigmoid(z)
    positive = y.eq(1)
    pos = (F.softplus(-z) * (1-p).square() * positive).flatten(1).sum(1)
    neg = (F.softplus(z) * p.square() * (1-y).pow(4) * (~positive)).flatten(1).sum(1)
    count = positive.flatten(1).sum(1)
    denom = torch.where(count > 0, count, torch.full_like(count, y.shape[-2] * y.shape[-1]))
    return ((pos+neg)/denom).mean()
