"""Independent assertions for main synthetic preparation. No test rendering."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def audit(root):
    design=json.loads((root/'design.json').read_text())
    register=rows(root/'background_register.csv')
    membership={r['group_id']:r['split'] for r in register}
    assert len(membership)==100 and Counter(membership.values())=={'train':60,'val':20,'test':20}
    source=rows(root/'original/records.csv');aug=rows(root/'augmented/records.csv')
    src={r['image_id']:r for r in source};ann=rows(root/'original/instances.csv')
    aug_ann=rows(root/'augmented/instances.csv')
    assert len(src)==960 and len({r['image_id'] for r in aug})==1440
    assert not set(src)&{r['image_id'] for r in aug}
    all_hashes={};pair_rows=defaultdict(list);pairs=defaultdict(dict)
    source_counts=Counter()
    for folder,records,objects in [('original',source,ann),('augmented',aug,aug_ann)]:
        known={r['image_id']:r for r in records}
        assert len({(o['image_id'],o['instance_id']) for o in objects})==len(objects)
        for r in records:
            assert r['split']==membership[r['workpiece_id']] and r['split']!='test'
            assert r['domain']=='demo'
            image=np.asarray(Image.open(root/folder/r['image_path']))
            assert image.ndim==2 and image.dtype==np.uint8
            h=hashlib.sha256(image.tobytes()).hexdigest()
            if h in all_hashes:assert all_hashes[h]==r['workpiece_id']
            all_hashes[h]=r['workpiece_id']
            if folder=='original':source_counts[r['split']]+=1
            else:
                parent=src[r['parent_image_id']]
                assert parent['split']=='train' and r['split']=='train'
                assert parent['workpiece_id']==r['workpiece_id']
                pair_rows[r['pair_id']].append(r)
        for o in objects:
            r=known[o['image_id']];img=np.asarray(Image.open(root/folder/r['image_path']))
            x0,y0,x1,y1=[int(o[k]) for k in ['x_min','y_min','x_max','y_max']]
            x,y=[float(o[k]) for k in ['cx_px','cy_px']]
            assert 0<=x0<=x<x1<=img.shape[1] and 0<=y0<=y<y1<=img.shape[0]
            if folder=='augmented':
                pairs[r['pair_id']].setdefault(r['variant'],[]).append(o)
    compare=['instance_id','cx_px','cy_px','radius_px','x_min','y_min','x_max','y_max','cluster_id']
    for pair,rs in pair_rows.items():
        assert len(rs)==2 and {r['variant'] for r in rs}=={'physics','paste'}
        assert rs[0]['parent_image_id']==rs[1]['parent_image_id']
        assert all(r['film_id']==src[r['parent_image_id']]['film_id'] for r in rs)
        a=pairs.get(pair,{})
        if not a:continue
        assert set(a)=={'paste','physics'}
        left=sorted(a['paste'],key=lambda o:int(o['instance_id']))
        right=sorted(a['physics'],key=lambda o:int(o['instance_id']))
        assert [[o[k] for k in compare] for o in left]==[[o[k] for k in compare] for o in right]
    with (root/'pair_scenes.jsonl').open() as f:logs=[json.loads(line) for line in f]
    for pair in logs:
        assert pair['group_id'] in membership and membership[pair['group_id']]=='train'
        for d in pair['donors']:
            assert src[d['image_id']]['split']=='train'
            assert d['image_id'].endswith('_single_donor')
    for q in rows(root/'pair_qc.csv'):
        if q['kind']=='zero':assert int(q['changed_paste'])==int(q['changed_physics'])==0
    # No files named for any test group may have been created in the image roots.
    test_ids={g for g,s in membership.items() if s=='test'}
    assert not any(any(p.name.startswith(g+'_') for g in test_ids)
        for folder in ['original','augmented'] for p in (root/folder/'images').glob('*.png'))
    measured=rows(root/'strata/instances.csv')
    assert len(measured)==len(ann)
    assert {(r['image_id'],r['instance_id']) for r in measured}=={(r['image_id'],r['instance_id']) for r in ann}
    strata=json.loads((root/'strata/stratum.json').read_text())
    result=dict(status='PASS',checks=['disjoint registered groups','no test images',
        'train-only donors and augmentation','image bounds and IDs','no cross-background identical pixels',
        'paired label geometry','quantized zero-signal identity','measured strata complete'],
        original_image_counts=dict(source_counts),original_instances=len(ann),augmented_instances=len(aug_ann),
        paired_scenes=len(pair_rows),test_groups_registered=len(test_ids),test_images_created=0,
        source_strata=strata,
        caveat='Prepared data only. No A/B/C training, validation threshold calibration, or test result exists.')
    (root/'independent_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    audit(p.parse_args().data)
