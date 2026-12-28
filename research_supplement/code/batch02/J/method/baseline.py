"""N60 background diversity on the registered gray-384 simulated ordinary-paste B recipe."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

KIT = Path(__file__).resolve().parent
def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    temp = path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(temp, index=False, lineterminator="\n")
    temp.replace(path)


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ObservedViews:
    """Count the exact view IDs returned to the unchanged original training loop."""
    def __init__(self, views):
        self.views = views
        self.indices = []

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        self.indices.append(i)
        return self.views[i]


def load_recipe(root, original):
    reference = root / "Pore_RT_N15_SimBC384_S42/reference"
    sys.path.insert(0, str(reference))
    sys.path.insert(0, str(reference/'engine'))
    import train_ablation as trainer
    trainer.SIZE, trainer.SCALE = 384, 3
    cfg = original["config"]
    require(sha(Path(trainer.__file__)) == cfg["training_code_sha256"] and
            sha(Path(trainer.ablation.__file__)) == cfg["ablation_code_sha256"],
            "Original B detector/training source differs")
    keys = ("Pore_RT_Checkpoint_20261127_S3/Pore_RT_Checkpoint_S3", "Pore_RT_Checkpoint_S3")
    code = next((root/key/"03_Current/Pore_RT_S1/work/e2_pilot" for key in keys
                 if (root/key/"03_Current/Pore_RT_S1/work/e2_pilot/inputs/N15").is_dir()), None)
    require(code, "Cannot find S3 N15 input")
    data = code/"inputs/N15"
    lock = reference/"engine/source_lock.json"
    require(sha(lock) == cfg["s3_source_lock_sha256"], "Original S3 engine lock differs")
    for parent, entries in ((code,read(lock)),(data,read(data/"e2_input_audit.json")["expected_sha256"])):
        for rel, digest in entries.items():
            require(sha(parent/rel) == digest, f"Input or source changed: {parent/rel}")
    source = root/"Pore_RT_DFINE_N15_P40_Check/D-FINE"
    tree = sorted(f for folder in ("src","configs") for f in (source/folder).rglob("*")
                  if f.is_file() and f.suffix in {".py",".yaml",".yml"})
    digest = hashlib.sha256("".join(f"{f.relative_to(source).as_posix()} {sha(f)}\n" for f in tree).encode()).hexdigest()
    require(digest == cfg["source_tree_sha256"] and
            (source.parent/"SOURCE_COMMIT.txt").read_text().strip()==cfg["source_commit"], "D-FINE source mismatch")
    sys.path[:0] = [str(code), str(source)]
    import benchmark
    import round2_runtime
    from src.core import YAMLConfig
    trainer.benchmark, trainer.runtime = benchmark, round2_runtime
    return trainer, data, source, YAMLConfig


def build_model(trainer, yaml_class, source, coco, seed, device):
    # Original B seeds torch before building YAMLConfig; loading COCO preserves
    # the seed-specific new one-class head and its denoising embedding.
    torch.manual_seed(seed)
    config = yaml_class(str(source / "configs/dfine/dfine_hgnetv2_n_coco.yml"),
                        num_classes=1, eval_spatial_size=[384, 384],
                        remap_mscoco_category=False, **trainer.ablation.model_overrides(False))
    model = config.model
    loaded = trainer.load_initial_weights(model, coco)
    model.to(device)
    criterion = config.criterion.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": list(model.encoder.parameters()) + list(model.decoder.parameters()), "lr": 1e-4},
    ], weight_decay=1e-4)
    return model, config, criterion, optimizer, loaded


def sequence_digest(ids, indices):
    return hashlib.sha256("\n".join(ids[i] for i in indices).encode()).hexdigest()


def order(seed, epoch):
    return torch.randperm(1440, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


