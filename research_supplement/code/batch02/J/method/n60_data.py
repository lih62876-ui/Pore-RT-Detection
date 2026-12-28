"""Bind registered N60 native frames and unchanged N15 labels to the actual gray-384 input pipeline."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

REGISTER = Path(__file__).resolve().parent/'data_registration'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def build_views(trainer,data,baseline_manifest,out):
    data,out=Path(data),Path(out)
    lock=json.loads((REGISTER/'summary.json').read_bytes())
    for filename,expected in lock['inputs'].items():
        if sha(REGISTER/filename)!=expected:
            raise ValueError('Frozen training input changed: '+filename)
    n15=baseline_manifest.to_csv(index=False,lineterminator='\n').encode()
    if hashlib.sha256(n15).hexdigest()!=lock['n15_slot_sha256']:
        raise ValueError('Baseline manifest passed to N60 is not the frozen N15 B')
    original,truth,aug,aug_truth=trainer.runtime.prepared_inputs(data)
    source={r.image_id:r for r in original[original.split.eq('train')].itertuples()}
    source.update({r.image_id:r for r in aug[aug.variant.eq('paste')].itertuples()})
    labs={**truth,**aug_truth}
    with (REGISTER/'scenes.csv').open(encoding='utf8',newline='') as f:
        scenes={r['image_id']:r for r in csv.DictReader(f)}
    manifest=pd.read_csv(REGISTER/'training_view_manifest.csv',dtype=str,keep_default_na=False)
    manifest['reference_count']=manifest.reference_count.astype(int)
    manifest['slot']=manifest.slot.astype(int)
    if len(manifest)!=1440 or manifest.image_id.nunique()!=1440 or set(manifest.workpiece_id.value_counts())!={24}:
        raise ValueError('N60 training slots differ')
    out.mkdir(parents=True,exist_ok=True)
    views=[]; background_counts=Counter()
    with TemporaryDirectory(dir=out,prefix='.encoding_') as temp, zipfile.ZipFile(REGISTER/'new_images.zip') as imgs:
        tmp=Path(temp)
        for i,s in enumerate(manifest.itertuples(index=False)):
            rec=scenes[s.image_id]
            anchor=rec['anchor_image_id']
            b=baseline_manifest.iloc[i]
            if (anchor!=b.image_id or rec['parent_group_id']!=b.workpiece_id or s.stream!=b.stream
                or s.slot!=int(b.slot) or s.variant!=b.variant or len(labs[anchor])!=s.reference_count
                or int(rec['instance_count'])!=s.reference_count or s.workpiece_id!=rec['workpiece_id']
                or s.augmentation_seed):
                raise ValueError('Lens, label, or original exposure changed at '+s.image_id)
            row=source[anchor]
            if s.image_id!=anchor:
                name=s.image_id+'.png'
                raw=imgs.read(name)
                (tmp/name).write_bytes(raw)
                row=row._replace(image_id=s.image_id,workpiece_id=s.workpiece_id,image_path=name,folder=str(tmp),
                                 roi_path=str(Path(source[anchor].folder)/source[anchor].roi_path))
            with Image.open(Path(row.folder)/row.image_path) as im:
                if hashlib.sha256(np.asarray(im).tobytes()).hexdigest()!=rec['pixel_sha256']:
                    raise ValueError('Native pixel verification failed: '+s.image_id)
            views.append(trainer.encode(row,labs[anchor],None))
            background_counts[s.workpiece_id]+=1
    if len(background_counts)!=60 or set(background_counts.values())!={24}:
        raise ValueError('N60 independent background exposure error')
    manifest.to_csv(out/'training_view_manifest.csv',index=False,lineterminator='\n')
    if sha(out/'training_view_manifest.csv')!=lock['inputs']['training_view_manifest.csv']:
        raise ValueError('Effective training manifest differs')
    return views,manifest
