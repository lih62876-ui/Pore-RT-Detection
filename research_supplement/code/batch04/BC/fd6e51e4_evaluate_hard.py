"""Evaluation of the N15 blank-slot sampler using frozen pore centers in original pixel coordinates."""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


KIT = Path(__file__).resolve().parent
ARMS = ("B", "variant")


def sorted_valid(pred, image_id):
    """Return only positive-area candidates; tied scores retain decoder archive order."""
    boxes = np.asarray(pred[image_id + "__boxes"], dtype=np.float64)
    scores = np.asarray(pred[image_id + "__scores"], dtype=np.float64)
    if scores.ndim != 1 or boxes.shape != (scores.size, 4):
        raise ValueError(f"Invalid candidate shape for {image_id}")
    if not (np.isfinite(scores).all() and np.isfinite(boxes).all()):
        raise ValueError(f"Nonfinite candidates for {image_id}")
    valid = np.flatnonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    order = valid[np.argsort(-scores[valid], kind="stable")]
    return boxes[order], scores[order]


def at_site(boxes, scores, case):
    """Half-open pixel boxes as in the original 21-case audit; r is equivalent radius."""
    x, y, radius = (float(case[k]) for k in ("cx_px", "cy_px", "radius_px"))
    if not np.isfinite([x, y, radius]).all() or radius <= 0:
        raise ValueError(f"Invalid pore coordinates/radius {case}")
    centers = (boxes[:, :2] + boxes[:, 2:] - 1.0) / 2
    distances = np.hypot(centers[:, 0] - x, centers[:, 1] - y)
    inside = np.flatnonzero(distances <= radius)
    idx = int(inside[0]) if inside.size else None
    top = int(np.argmin(distances[:10])) if len(distances) else None
    return {
        "rank": idx + 1 if idx is not None else None,
        "score": float(scores[idx]) if idx is not None else None,
        "d_px": float(distances[idx]) if idx is not None else None,
        "d_r": float(distances[idx] / radius) if idx is not None else None,
        "nearest_top10_rank": top + 1 if top is not None else None,
        "nearest_top10_d_px": float(distances[top]) if top is not None else None,
        "nearest_top10_d_r": float(distances[top] / radius) if top is not None else None,
    }


def is_top10(site):
    return site["rank"] is not None and site["rank"] <= 10


def passes(site, threshold):
    return site["score"] is not None and site["score"] >= threshold


def operating_points(blank_scores, budget):
    """Return attainable FP counts at/below budget without splitting a score tie."""
    scores = np.concatenate(blank_scores)
    above_all = float(np.nextafter(scores.max(), np.inf)) if scores.size else 2.0
    attainable = {0: above_all}
    distinct, counts = np.unique(scores, return_counts=True)
    total = 0
    for score, count in zip(distinct[::-1], counts[::-1]):
        total += int(count)
        if total > budget:
            break
        attainable[total] = float(score)
    return attainable


def evaluate_sites(pred, cases):
    output = []
    for case in cases:
        near = at_site(*sorted_valid(pred, case["image_id"]), case)
        blank = at_site(*sorted_valid(pred, case["blank_id"]), case)
        output.append((near, blank))
    return output


def metrics_from_sites(sites, blank_scores, threshold):
    fp = sum(int(np.count_nonzero(scores >= threshold)) for scores in blank_scores)
    return {
        "blank_fp": fp,
        "n_blanks": len(blank_scores),
        "blank_fp_per_image": fp / len(blank_scores),
        "blank_images_with_alarm": sum(bool(np.any(scores >= threshold)) for scores in blank_scores),
        "weak_retained": sum(passes(near, threshold) for near, _ in sites),
        "weak_top10": sum(is_top10(near) for near, _ in sites),
        "paired_blank_retained": sum(passes(blank, threshold) for _, blank in sites),
        "paired_blank_top10": sum(is_top10(blank) for _, blank in sites),
        "n_cases": len(sites),
    }


def fixed_metrics(pred, blank_ids, cases, threshold):
    """Apply a previously frozen threshold on a distinct cohort; do not calibrate here."""
    if not blank_ids or len(set(blank_ids)) != len(blank_ids):
        raise ValueError("Must supply distinct confirmed blank images")
    return metrics_from_sites(evaluate_sites(pred, cases),
                              [sorted_valid(pred, iid)[1] for iid in blank_ids], threshold)


def rank_change(old, new):
    if old is None and new is None:
        return "absent_both"
    if old is None:
        return "appeared"
    if new is None:
        return "disappeared"
    if old == new:
        return "tied"
    return "improved" if new < old else "declined"


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(predictions, cohort, out):
    cases = cohort["cases"]
    blank_ids = cohort["blank_ids"]
    image_ids = cohort["image_ids"]
    if len(set(blank_ids)) != len(blank_ids) or not set(blank_ids).issubset(image_ids):
        raise ValueError("Invalid development blank inventory")
    expected = {iid + suffix for iid in image_ids for suffix in ("__boxes", "__scores")}
    for label, pred in predictions.items():
        if set(pred.files) != expected:
            raise ValueError(f"{label}: predictions do not match the frozen full development cohort")
    sites = {a: evaluate_sites(predictions[a], cases) for a in ARMS}
    blank_scores = {a: [sorted_valid(predictions[a], iid)[1] for iid in blank_ids] for a in ARMS}
    available = {a: operating_points(blank_scores[a], len(blank_ids)) for a in ARMS}
    common = max(set(available["B"]) & set(available["variant"]))
    thresholds = {a: available[a][common] for a in ARMS}
    metrics = {a: metrics_from_sites(sites[a], blank_scores[a], thresholds[a]) for a in ARMS}
    if any(item["blank_fp"] != common for item in metrics.values()):
        raise ValueError("Realized blank count differs from locked operating point")
    rows = []
    for i, case in enumerate(cases):
        if (sites["B"][i][0]["rank"] != case["historical_B_rank"] or
                sites["B"][i][1]["rank"] != case["historical_B_blank_rank"]):
            raise ValueError(f"Archived B rank mismatch on {case['image_id']}")
        row = {k: case[k] for k in ("image_id", "instance_id", "workpiece_id", "blank_id",
                                    "cx_px", "cy_px", "radius_px", "previous_both_outside_top10")}
        for arm in ARMS:
            near, blank = sites[arm][i]
            for prefix, obs in [("", near), ("blank_", blank)]:
                row.update({f"{arm}_{prefix}{k}": v for k, v in obs.items()})
                row[f"{arm}_{prefix}retained"] = passes(obs, thresholds[arm])
                row[f"{arm}_{prefix}top10"] = is_top10(obs)
        row["rank_change"] = rank_change(row["B_rank"], row["variant_rank"])
        row["blank_rank_change"] = rank_change(row["B_blank_rank"], row["variant_blank_rank"])
        for k in ("nearest_top10_d_r", "nearest_top10_d_px", "d_r", "d_px"):
            old, new = row["B_" + k], row["variant_" + k]
            row["change_" + k] = new-old if new is not None and old is not None else None
        rows.append(row)
    if metrics["B"]["weak_top10"] != 14 or metrics["B"]["paired_blank_top10"] != 3:
        raise ValueError("Failed historical baseline top-ten reproduction")
    fields = list(rows[0])
    splits = {
        "all_21.csv": rows,
        "historical_six.csv": [r for r in rows if r["previous_both_outside_top10"]],
        "lost_from_top10.csv": [r for r in rows if r["B_top10"] and not r["variant_top10"]],
    }
    if len(rows) != 21 or len(splits["historical_six.csv"]) != 6:
        raise ValueError("Historical frozen cohort mismatch")
    for name, subset in splits.items():
        write_csv(out/name, subset, fields)
    blank_rows = []
    for j, iid in enumerate(blank_ids):
        row = {"blank_id": iid}
        for a in ARMS:
            scores = blank_scores[a][j]
            row.update({
                f"{a}_highest_score": float(scores[0]) if scores.size else None,
                f"{a}_fp_at_own_threshold": int(np.count_nonzero(scores >= thresholds[a])),
                f"{a}_fp_at_B_threshold": int(np.count_nonzero(scores >= thresholds["B"])),
            })
        blank_rows.append(row)
    write_csv(out/"all_development_blanks.csv", blank_rows, list(blank_rows[0]))
    reasons = ("improved", "declined", "tied", "appeared", "disappeared", "absent_both")
    counts = Counter(r["rank_change"] for r in rows)
    sets = {c: [r for r in rows if r["rank_change"] == c] for c in reasons}
    for group, key in (("top10", "top10"), ("retained", "retained")):
        sets[group+"_gained"] = [r for r in rows if r["variant_"+key] and not r["B_"+key]]
        sets[group+"_lost"] = [r for r in rows if r["B_"+key] and not r["variant_"+key]]
    categories = {c: {"count": len(z), "pores": [f"{r['image_id']}#{r['instance_id']}" for r in z],
                      "background_counts": dict(Counter(r["workpiece_id"] for r in z))}
                  for c, z in sets.items()}
    b_fixed_variant = metrics_from_sites(sites["variant"], blank_scores["variant"], thresholds["B"])
    gain = metrics["variant"]["weak_retained"] - metrics["B"]["weak_retained"]
    blank_peaks = {}
    for arm in ARMS:
        # A true no-candidate blank has zero peak, including it in the full denominator.
        peaks = [float(s[0]) if s.size else 0.0 for s in blank_scores[arm]]
        blank_peaks[arm] = {"mean": float(np.mean(peaks)), "median": float(np.median(peaks))}
    return {
        "status":"development_complete", "confirm": gain > 0,
        "primary_rule":"Highest jointly attainable count <= one FP per unique confirmed blank. Include all boxes with score >= arm threshold; no tie splitting.",
        "confirmation_rule":"Strictly more retained isolated weak pores at identical attained blank FP burden; exploratory seed 42 only.",
        "blank_target_fp_count":len(blank_ids), "blank_attained_common_fp_count": common,
        "thresholds":thresholds, "metrics":metrics,
        "best_separate_fp_at_or_below_target":{a:max(available[a]) for a in ARMS},
        "variant_at_frozen_B_threshold":b_fixed_variant,
        "blank_highest_score_per_image":blank_peaks,
        "paired_blanks_unique":len({r["blank_id"] for r in rows}),
        "rank_counts":{c:counts[c] for c in reasons},
        "rank_gain_loss_tie_including_missing_as_last":{
            "higher":counts["improved"]+counts["appeared"],
            "lower":counts["declined"]+counts["disappeared"],
            "tied":counts["tied"]+counts["absent_both"]},
        "categories":categories, "net_retained":gain,
    }


def markdown(result, directory):
    lines = ["# N15 空白训练图抽样的开发集配对结果", "",
             "种子 42 · 仅模拟开发图 · 共 21 个孤立弱孔，来自 16 个背景。"
             "每一病例同时在配对空白图同一位置核查候选，共用空白图的不同坐标分别计数。",
             "", "| 模型 | 自身阈值 | 实际误报框 / 全部确认空白图 | 误报/空白图 | 弱孔有附近前十框 | 配对空白同坐标有附近前十框 | 弱孔在本模型阈值下有附近框 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        m = result["metrics"][a]
        lines.append(f"| {'原 B' if a=='B' else '改动版'} | {result['thresholds'][a]:.9g} | "
                     f"{m['blank_fp']}/{m['n_blanks']} | {m['blank_fp_per_image']:.3f} | "
                     f"{m['weak_top10']}/21 | {m['paired_blank_top10']}/21 | {m['weak_retained']}/21 |")
    c = result["rank_counts"]
    net = result["net_retained"]
    aggregate = result["rank_gain_loss_tie_including_missing_as_last"]
    lines += ["", f"将没有附近框记在所有有效名次之后，全部 21 孔提高 {aggregate['higher']} 个，"
              f"降低 {aggregate['lower']} 个，持平 {aggregate['tied']} 个。"
              f"其中两版均有附近框的孔，提高 {c['improved']} 个，降低 {c['declined']} 个，"
              f"相同 {c['tied']} 个。从无到有 {c['appeared']} 个，从有到无 {c['disappeared']} 个，"
              f"两者均无 {c['absent_both']} 个。",
              "", f"在原 B 的同一数值阈值上，两个模型在空白图上的高分框为原 B "
              f"{result['metrics']['B']['blank_fp']} 个、改动版 {result['variant_at_frozen_B_threshold']['blank_fp']} 个。"
              f"按各自阈值达到同一实际误报负担后，改动版较原 B 的附近保留孔数变化为 {net:+d} 个。",
              "", "下列病例以图像和孔实例编号标识，括号中按模拟背景汇总。", ""]
    for key, label in [("improved","两版都有附近框且名次提高"),("appeared","新增附近框"),
                       ("declined","两版都有附近框且名次下降"),("disappeared","失去所有附近框"),
                       ("top10_gained","新进前十"),("top10_lost","跌出前十"),
                       ("retained_gained","等误报下新增保留"),("retained_lost","等误报下不再保留")]:
        z=result["categories"][key]
        distribution="、".join(f"{bg}（{n}）" for bg,n in z["background_counts"].items())
        lines.append(f"- {label} {z['count']} 孔。{'、'.join(z['pores']) or '无'}。"
                     + (f"背景分布为 {distribution}。" if distribution else ""))
    peaks=result["blank_highest_score_per_image"]
    lines += ["", f"全部开发空白图的最高候选分数中位数：原 B {peaks['B']['median']:.4f}，"
              f"改动版 {peaks['variant']['median']:.4f}。", "",
              "### 历史两模型都未把附近框排进前十的 6 个孔", "",
              "名次取 1r 内最高分框；距离取前十框中心到孔心的最小距离，以等效孔半径 r 为单位。"
              "每个孔使用完全相同的中心，负的距离变化表示改动版更靠近孔心。", "",
              "| 孔 ID | 附近框名次 B / 改动版 | 前十最近距离 B / 改动版（r） | 距离变化（r） |",
              "|---|---:|---:|---:|"]
    with (directory/"historical_six.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            old,new=(r[a+"_nearest_top10_d_r"] for a in ARMS)
            diff=r["change_nearest_top10_d_r"]
            loc=lambda v: format(float(v), ".3f") if v else "—"
            lines.append(f"| {r['image_id']}#{r['instance_id']} | {r['B_rank'] or '—'} / "
                         f"{r['variant_rank'] or '—'} | {loc(old)} / {loc(new)} | {loc(diff)} |")
    conclusion = ("等误报下有弱孔净收益，按已冻结阈值进入新模拟背景确认。" if result["confirm"]
                  else "等误报下未显示弱孔净收益，保留原 B。")
    lines += ["", conclusion, ""]
    lines += ["[全部 21 孔](all_21.csv) · [历史共同未进前十的 6 例及距离变化](historical_six.csv) · "
              "[改动后跌出前十](lost_from_top10.csv) · [逐张开发空白图](all_development_blanks.csv)。"]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cohort_path=KIT/"evaluation_cohort.json"
    cohort=json.loads(cohort_path.read_text(encoding="utf8"))
    baseline=args.root/"Pore_RT_N15_Resolution_Results/384/S42/validation_predictions.npz"
    variant=args.model_run/"validation_predictions.npz"
    paths={"B":baseline,"variant":variant}
    hashes={a:hashlib.sha256(path.read_bytes()).hexdigest() for a,path in paths.items()}
    if hashes["B"]!=cohort["baseline_prediction_sha256"]:
        raise ValueError("Archived reference B prediction fingerprint mismatch")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"Evaluation output already exists: {args.out}")
    with tempfile.TemporaryDirectory(dir=args.out.parent,prefix=".dev_eval_") as temp:
        staged=Path(temp)/"output"
        staged.mkdir()
        with np.load(baseline,allow_pickle=False) as old, np.load(variant,allow_pickle=False) as new:
            result=compare({"B":old,"variant":new},cohort,staged)
        result.update(predictions={a:str(path.resolve()) for a,path in paths.items()},
                      predictions_sha256=hashes,
                      cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest())
        (staged/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,
                                                      allow_nan=False)+"\n",encoding="utf8")
        (staged/"开发结果.md").write_text(markdown(result,staged),encoding="utf8")
        staged.rename(args.out)
    print("development_complete",args.out/"summary.json", flush=True)


if __name__=="__main__":
    main()
