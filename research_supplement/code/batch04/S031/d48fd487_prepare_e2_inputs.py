"""Rebuild registered N15 train/validation inputs into a fresh directory."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import round2_runtime as runtime
from dataset import collect_donors, ordinary_paste, read_csv, write_image
from prepare_main_simulation import background, gaussian_increment
from projection import Pore, render
ROOT = Path(__file__).resolve().parent

def prepare(out):
    if out.exists():
        raise ValueError("A fresh output directory is required")
    runtime.spec_check()
    source = ROOT / "round2_prepared_v1/N15"
    manifest = json.loads((ROOT / "round2_prepared_v1/prepared_manifest.json").read_text())
    expected = {name[4:]: value for name, value in manifest["data_files_sha256"].items()
                if name.startswith("N15/")}
    out.mkdir(parents=True)
    for name in expected:
        origin = source / name
        if origin.exists():
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)
    original = read_csv(out / "original/records.csv")
    if len(original) != 420 or sum(r["split"] == "train" for r in original) != 180:
        raise ValueError("Only N15 and shared validation data allowed")
    ids = {r["image_id"] for r in original}
    scenes = {r["image_id"]: r for r in
              map(json.loads, (runtime.SOURCE / "source_scenes.jsonl").read_text().splitlines())
              if r["image_id"] in ids}
    for row in original:
        scene = scenes[row["image_id"]]
        bg, sigma = background(scene["background_seed"])
        if sigma != scene["sigma"]:
            raise ValueError("Noise metadata mismatch")
        pores = [Pore(**p) for p in scene["pores"]]
        recipe = scene["recipe"]
        delta = gaussian_increment(bg.shape, pores, recipe["input_reference_cnr"],
                                   sigma, recipe["sigma_px"], int(row["polarity"]))
        target = out / "original" / row["image_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        write_image(target, bg + delta, 255)
    for folder, size in [("original", 128), ("augmented", 96)]:
        p = out / folder / "roi/full.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((size, size), 255, np.uint8)).save(p)
    allowed = {g + "_single_donor" for g in runtime.selected_groups(15)}
    donors_rec = sorted([r for r in original if r["image_id"] in allowed],
                        key=lambda r: r["workpiece_id"])
    objects = read_csv(out / "original/instances.csv")
    annotations = {r["image_id"]: [o for o in objects if o["image_id"] == r["image_id"]]
                   for r in donors_rec}
    donors = collect_donors(out / "original", donors_rec, annotations)
    if {d[0] for d in donors} != allowed:
        raise ValueError("Donor permission mismatch")
    pair_scenes = {r["pair_id"]: r for r in
                   map(json.loads, (runtime.SOURCE / "pair_scenes.jsonl").read_text().splitlines())}
    provenance = {r["pair_id"]: r for r in json.loads((source / "donor_provenance.json").read_text())}
    groups = {g["group_id"]: g for g in
              json.loads((runtime.SOURCE / "design.json").read_text())["groups"]}
    pairs = {}
    for row in read_csv(out / "augmented/records.csv"):
        pairs.setdefault(row["pair_id"], {})[row["variant"]] = row
    for pair_id, rows in sorted(pairs.items()):
        s = pair_scenes[pair_id]
        index = groups[s["group_id"]]["index"]
        sign = 1 if index % 2 == 0 else -1
        raw = np.asarray(Image.open(out / "original/images" / (s["group_id"] + "_blank.png")))
        x, y, w, h = s["crop_xywh"]
        bg = raw[y:y+h, x:x+w].astype(float) / 255
        pores = [Pore(**p) for p in s["pores"]]
        result = render(bg, pores, bg_sigma=s["sigma"], target_cnr=s["input_reference_cnr"],
                        reference_chord_px=s["reference_chord_px"], sigma_px=s["sigma_px"],
                        polarity=sign, supersample=9)
        rep = int(pair_id.rsplit("A", 1)[1])
        pasted, used = ordinary_paste(bg, pores, donors, runtime.paired_rng(index, rep),
                                     float(np.max(np.abs(result["expected_delta"]))), sign)
        if used != provenance[pair_id]["B_donors"]:
            raise ValueError("Historical donor sequence differs")
        for variant, image in [("paste", pasted), ("physics", result["image"])]:
            p = out / "augmented" / rows[variant]["image_path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            write_image(p, image, 255)
    for name, digest in expected.items():
        if not (out / name).exists() or runtime.sha(out / name) != digest:
            raise ValueError("Historical file mismatch: " + name)
    runtime.json_write(out / "e2_input_audit.json", {
        "status": "N15_INPUTS_BYTE_VERIFIED", "files_verified": len(expected),
        "png_files_verified": sum(name.endswith(".png") for name in expected),
        "expected_sha256": expected, "training_images": 180,
        "validation_images": 240, "augmentation_images": 360, "fit_calls": 0,
        "confirmation_inputs": 0})
    print("Verified N15 inputs:", len(expected), "files")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
