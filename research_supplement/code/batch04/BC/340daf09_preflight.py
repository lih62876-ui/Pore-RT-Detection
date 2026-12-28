"""Verify shared evaluation dependencies and the original panel B outputs before GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import panel_bc
from dev_eval import engine


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(root,out):
    panel,*_=panel_bc.sources(root)
    if sha(panel/"lock.json")!=panel_bc.PANEL:
        raise ValueError("Changed evaluation panel")
    engine.cohort(root)
    kit=Path(__file__).resolve().parent
    frozen=json.loads((kit/"training_registry.json").read_bytes())
    for name,digest in frozen["historical_files"].items():
        if sha(root/"Pore_RT_N15_SimBC384_S42"/name)!=digest:
            raise ValueError("Training dependency changed: "+name)
    old=root/"Pore_RT_NearPair_Spacing_Blur_Results"
    for seed,digest in panel_bc.B_PRED.items():
        candidates=[out/f"S{seed}/panel/B",old/f"N15/S{seed}"]
        if any((p/"identity.json").is_file() and (p/"predictions.npz").is_file()
               and sha(p/"predictions.npz")==digest for p in candidates):
            continue
        name="Pore_RT_NearPair_Spacing_Blur_return.tar.gz"
        archive=next((p for p in [old/name,root/name] if p.is_file()),None)
        if archive is None:
            raise FileNotFoundError(f"Expected {old}/N15/S{seed}/predictions.npz or {old/name}")
        with tarfile.open(archive) as tar:
            prefix=f"N15/S{seed}/"
            with tar.extractfile(prefix+"predictions.npz") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError("Historical B panel archive differs: "+str(seed))
            ident=json.load(tar.extractfile(prefix+"identity.json"))
            if ident["seed"]!=seed or ident["prediction_sha256"]!=digest:
                raise ValueError("Unexpected historical panel identity")
    print("Preflight passed: S42 archived, registered B panel for both new seeds, original 20 development blanks and frozen panel.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.out)
