"""Reproduce the same already-developed analysis, not new evidence; never overwrite."""
import sys
sys.dont_write_bytecode=True
import argparse
from pathlib import Path
import check_effective_augmentation as d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise ValueError('Fresh output required')
    spec=d.ROOT/'development_effective_augmentation_v1/DEVELOPMENT_SPEC_V1.md'
    if not spec.exists():raise FileNotFoundError(spec)
    missing=[]
    for n in [15,60]:
        for sub in ['original','augmented']:
            import pandas as pd
            folder=d.r.DEFAULT_DATA/f'N{n:02}'/sub
            rows=pd.read_csv(folder/'records.csv')
            missing += [str(folder/x) for x in rows.image_path if not (folder/x).exists()]
    if missing:raise FileNotFoundError(f'{len(missing)} required image registrations missing; restore exact pixels separately, never refit models. First: '+missing[0])
    d.SPEC=spec;d.OUT=args.out.resolve()
    permitted=d.permitted_read
    d.permitted_read=lambda path:Path(path).resolve()==spec.resolve() or permitted(path)
    d.main()
    print('Same development analysis recomputed; not independent confirmation.')


if __name__=='__main__':main()
