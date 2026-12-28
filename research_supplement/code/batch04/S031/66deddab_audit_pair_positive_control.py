"""Read-only audit and fixed first-group illustration of the positive control."""
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image
from benchmark import load_data, match_boxes, BOX
from audit_generation_candidates import center_matches

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'pair_positive_control_v1'

def main():
    summary=json.loads((OUT/'summary.json').read_text())
    for name,h in summary['protected_input_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    rows=pd.read_csv(OUT/'per_image_metrics.csv');seeds=pd.read_csv(OUT/'per_seed_summary.csv')
    assert len(rows)==540 and len(seeds)==27
    assert rows[rows.scene.ne('blank')].all_hit.eq(1).all()
    assert rows[rows.scene.ne('blank')].tp.eq(rows[rows.scene.ne('blank')]['gt']).all()
    assert seeds[seeds.scene.ne('blank')].all_hit_rate.eq(1).all()
    saved=np.load(OUT/'seed42_boxes.npz');rec,refs=load_data(OUT/'data')
    checks=0
    for r in rec.itertuples():
        for arm in 'ABC':
            boxes=saved[r.image_id+'__'+arm+'__final_boxes']
            matches=match_boxes(boxes,refs[r.image_id][BOX].to_numpy(float),.15)
            old=rows[rows.image_id.eq(r.image_id)&rows.seed.eq(42)&rows.arm.eq(arm)].iloc[0]
            assert len(matches)==old.tp and len(boxes)-len(matches)==old.fp
            checks+=1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(3,4,figsize=(12,9.5),layout='constrained')
    selected=[]
    for n,name in enumerate(['blank','single','pair']):
        iid='PC_DEV_000_'+name;r=rec[rec.image_id.eq(iid)].iloc[0]
        image=np.array(Image.open(OUT/'data'/r.image_path));truth=refs[iid]
        lo,hi=np.quantile(image,[.02,.98]);selected.append(iid)
        for j,ax in enumerate(axes[n]):
            ax.imshow(image,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
            for b in truth[BOX].to_numpy(float):
                ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,color='red',lw=.8))
            if j:
                arm='ABC'[j-1];boxes=saved[iid+'__'+arm+'__final_boxes']
                for b in boxes:ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,color='lime',lw=.8))
                old=rows[rows.image_id.eq(iid)&rows.seed.eq(42)&rows.arm.eq(arm)].iloc[0]
                ax.set_title(f'{arm}: TP={int(old.tp)}, FP={int(old.fp)}',fontsize=10)
            else:ax.set_title('Original + truth');ax.set_ylabel(name)
            ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Fixed first background, seed42 | Same display per row\nRed: truth; green: detections | Development positive control only',fontsize=12)
    fig.savefig(OUT/'positive_control_examples.png',dpi=150);plt.close(fig)
    report=dict(status='PASS',per_image_rows=540,per_seed_rows=27,independent_seed42_count_checks=checks,
        all_9_models_all_20_single_and_pair_hits=True,protected_inputs_unchanged=True,
        example_selection='Fixed first background PC_DEV_000 for all three scenes; no success-based selection',
        examples=selected,undefined_blank_recall='NaN/empty means not applicable, not zero recall')
    (OUT/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
