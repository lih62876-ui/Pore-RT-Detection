"""Per-pore replay. Never rematch within a stratum or alter the registered weak label."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "frozen"))
from evaluate_e import need, write_rows

CNR_CUT = 0.8275460247153593  # N15 registered training-only cut, frozen labels remain authoritative.


def cnr_bin(g):
    if not g["cnr"]:
        need(g["weak"] == "", "Unmeasured local CNR was not marked unknown")
        return "unknown"
    v = float(g["cnr"])
    need(np.isfinite(v) and g["weak"] in ("0", "1"), "Invalid local CNR")
    if g["weak"] == "1":
        return "weak <0.5" if v < 0.5 else "weak >=0.5"
    return "nonweak <1.5" if v < 1.5 else "nonweak >=1.5"


def matched_pores(src, arm, dev, dest, registration, films, weak, points, events):
    """Retain all 420 IDs at the registered threshold plus each of the four FROC points."""
    co = src["co"]
    pred = src["dev"].load_pred(dev, co)
    labels = {r["image_id"]: r for r in films}
    weak_by_id = {(x["image_id"], x["instance_id"]): x for x in weak}
    obs = {(float(x["budget"]), x["image_id"]): x for x in events}
    thresholds = [(None, float(registration["threshold"]))] + [
        (float(x["budget"]), float(x["threshold"])) for x in points]
    need(len(labels) == 240 and len(weak_by_id) == 104 and len(obs) == 960 and
         {x[0] for x in thresholds} == {None, 0.25, 0.5, 1., 2.}, "Incorrect replay denominators")
    matched = []
    for iid, film in sorted(co["films"].items()):
        boxes, scores = src["ev"].sorted_valid(pred, iid)
        gt = co["truth"][iid]
        records = []
        for g in gt:
            gid = (iid, g["instance_id"])
            radius = float(g["radius_px"])
            records.append(dict(group_id=film["workpiece_id"], image_id=iid, instance_id=g["instance_id"],
                                scene=film["scene"], n_gt=len(gt), cluster_id=g["cluster_id"],
                                cx_px=g["cx_px"], cy_px=g["cy_px"], radius_px=radius,
                                diameter_px=2*radius, cnr=g["cnr"], cnr_bin=cnr_bin(g),
                                weak=g["weak"], isolated=int(gid in co["isolated"]),
                                signal_cnr=film["signal_cnr"], spacing_ratio=film["spacing_ratio"],
                                spacing_stratum=film["spacing_stratum"], blur_sigma_px=film["blur_sigma_px"]))
        for budget, threshold in thresholds:
            hits = src["dev"].match(boxes, scores, gt, threshold)
            n_fp = int(np.sum(scores >= threshold)) - len(hits)
            if budget is None:
                expected = labels[iid]
                need(len(hits) == int(expected[arm+"_tp"]) and n_fp == int(expected[arm+"_fp"]),
                     "Frozen per-pore replay differs on " + iid)
            else:
                expected = obs[budget, iid]
                ids = {(iid, gt[i]["instance_id"]) for i in hits}
                actual = (len(hits), n_fp, len(ids & co["weak"]), len(ids & co["isolated"]))
                need(actual == tuple(int(expected[k]) for k in ("tp", "fp", "weak_tp", "isolated_tp")),
                     "FROC per-pore replay differs on " + iid)
            prefix = arm+"_" if budget is None else arm+f"_froc{budget:g}_"
            for j, record in enumerate(records):
                identity = (iid, record["instance_id"])
                if budget is None and identity in weak_by_id:
                    need(int(j in hits) == int(weak_by_id[identity][arm+"_hit"]), "Different weak match")
                record[prefix+"hit"] = int(j in hits)
                for key in ("rank", "score", "distance_r"):
                    record[prefix+key] = hits.get(j, {}).get(key)
        matched.extend(records)
    need(len(matched) == 420 and sum(x["weak"] == "1" for x in matched) == 104 and
         sum(x["weak"] == "" for x in matched) == 125, "Weak/unknown strata drift")
    write_rows(dest/"pore420.csv", matched)
