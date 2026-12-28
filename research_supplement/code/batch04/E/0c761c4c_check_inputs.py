import argparse
import json
from pathlib import Path
from b_assets import KIT, digest, resolve_baseline
from evaluate_e import sources
from train_e import paths


def main(root, out):
    out.mkdir(parents=True,exist_ok=True)
    s3, source, init, engine = paths(root)
    if digest(init)!="41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c":
        raise ValueError("Registered COCO initialization differs")
    study=sources(root)
    plan=json.loads((KIT/"training_lock.json").read_bytes())
    rec=dict(data=str(s3),model_source=str(source),reference_engine=str(engine),coco=str(init),
             coco_sha256=digest(init),panel_sha256=study["panel_digest"],baselines={})
    for seed in (42,142,242):
        base=resolve_baseline(root,out,seed)
        r=base["registration"]
        if r["model_sha256"]!=plan["B_weights_sha256"][str(seed)] or (r["blank_fp"],r["n_blanks"])!=(20,20):
            raise ValueError(f"B arm differs for {seed}")
        rec["baselines"][seed]=dict(weight=str(base["weight"]),weight_sha256=r["model_sha256"],
                dev=str(base["dev"]),dev_sha256=r["prediction_sha256"],
                panel_prediction_sha256=r["panel_prediction_sha256"],
                panel_source=r["panel_prediction_source"],manifest_sha256=plan["B_manifest_sha256"][str(seed)])
    (out/"reused_inputs.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("Registered N15 training source, three B models and predictions, frozen panel and development cohort verified.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    main(args.root,args.out)
