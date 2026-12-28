"""Audit saved preflight artifacts without invoking the sampler or fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import round2_runtime as runtime

ROOT = Path(__file__).resolve().parent

def audit(folder):
    frozen = json.loads((folder / "freeze.json").read_text())
    for name, digest in frozen["files_sha256"].items():
        if runtime.sha(ROOT / name) != digest:
            raise ValueError("Frozen bytes differ: " + name)
    results = []
    for arm in "BC":
        for seed in [42, 142, 242]:
            frames = {}
            arrays = {}
            for kind in ["baseline", "improved"]:
                stem = f"{arm}_S{seed}_{kind}"
                table = pd.read_csv(folder / (stem + "_draws.csv"))
                if len(table) != 5000 or table.final_position.tolist() != list(range(5000)):
                    raise ValueError("Final row count/order differs")
                if table.label.value_counts().to_dict() != {0: 2500, 1: 2500}:
                    raise ValueError("Label budget differs")
                table["identity"] = list(zip(table.stream, table.image_id, table.candidate_row))
                with np.load(folder / (stem + ".npz"), allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["expanded_slots"], table.expanded_slot_index)
                    np.testing.assert_array_equal(saved["y"], table.label)
                    arrays[kind] = {key: saved[key].copy() for key in saved.files}
                frames[kind] = table
            old, new = frames["baseline"], frames["improved"]
            old_pos, new_pos = old[old.label.eq(1)], new[new.label.eq(1)]
            for column in ["final_position", "expanded_slot_index", "identity"]:
                if old_pos[column].tolist() != new_pos[column].tolist():
                    raise ValueError("Positive identity/order changed")
            np.testing.assert_array_equal(arrays["baseline"]["X"][old.label.eq(1)],
                                          arrays["improved"]["X"][new.label.eq(1)])
            np.testing.assert_array_equal(arrays["baseline"]["permutation"], arrays["improved"]["permutation"])
            hard, random = [new[new.draw_path.eq(route)] for route in ["hard", "random"]]
            if len(hard) != 1250 or len(random) != 1250:
                raise ValueError("Negative route budget differs")
            if hard.identity.nunique() != 1250 or random.expanded_slot_index.nunique() != 1250:
                raise ValueError("Unexpected replacement")
            if set(hard.identity) & set(random.identity):
                raise ValueError("Selected hard identities leaked into random route")
            if not hard.in_hard_pool.all() or not np.isfinite(new[new.label.eq(0)].selector_score).all():
                raise ValueError("Invalid hard-pool membership or score")
            results.append(dict(arm=arm, seed=seed, saved_rows_verified=10000,
                                unique_positive_identities=old_pos.identity.nunique(),
                                unique_negative_identities=new[new.label.eq(0)].identity.nunique(),
                                positive_features_and_order_preserved=True))
    report = dict(status="SAVED_PREFLIGHT_AUDIT_PASSED", runs=results,
                  fit_calls=0, score_threshold_selection_calls=0,
                  frozen_files_verified=len(frozen["files_sha256"]))
    runtime.json_write(folder / "saved_selection_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    audit(ROOT / "preflight_e2")
