"""E: multi-scale local contrast inserted at the output of HGNetv2 B0 stage 0."""
import torch
from torch import nn
from torch.nn import functional as F


class MLCE(nn.Module):
    kernels = (3, 5, 7)
    epsilon = 1e-4
    contrast_bound = 5.0

    def __init__(self, channels=64, hidden=16):
        super().__init__()
        self.compress = nn.Conv2d(3*channels, hidden, 1, bias=False)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=False)
        self.spatial_gate = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)
        self.alpha = nn.Parameter(torch.tensor(1e-4))

    def components(self, feature):
        with torch.autocast(device_type=feature.device.type, enabled=False):
            feature = feature.float()
            squared = feature.square()
            contrast = []
            for k in self.kernels:
                opts = dict(kernel_size=k, stride=1, padding=k//2, count_include_pad=False)
                mean = F.avg_pool2d(feature, **opts)
                variance = (F.avg_pool2d(squared, **opts)-mean.square()).clamp_min(0)
                normalized = (feature-mean)*torch.rsqrt(variance+self.epsilon)
                contrast.append(normalized.clamp(-self.contrast_bound,self.contrast_bound))
            fused = self.expand(F.relu(self.compress(torch.cat(contrast,1))))
            gate = self.spatial_gate(feature).sigmoid()
        return tuple(contrast), fused, gate

    def forward(self, feature):
        _, fused, gate = self.components(feature)
        return feature + (self.alpha*gate*fused).to(dtype=feature.dtype)


def _enhance_stage(stage, args, out):
    return stage._apply_mlce(out)


def install_mlce(model, seed=42):
    """All original state_dict keys survive. Install before moving to GPU or loading an E state."""
    backbone = model.backbone
    if hasattr(backbone,"mlce"):
        raise ValueError("MLCE already installed")
    if len(backbone.stages)!=4 or backbone._out_channels[0]!=64:
        raise ValueError("Unexpected HGNetv2 stage configuration")
    # Only CPU RNG is used by these CPU layers. Private fork preserves every baseline RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        module = MLCE(channels=64, hidden=16)
    backbone.add_module("mlce", module)
    # Avoid registering a second copy of the module under stage0.*.
    object.__setattr__(backbone.stages[0], "_apply_mlce", module)
    backbone.stages[0].register_forward_hook(_enhance_stage)
    return module
