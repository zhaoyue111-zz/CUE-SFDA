from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

from cue_sfda.data import load_split


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def audit(config: dict, output: Path) -> tuple[list[dict], list[dict]]:
    settings = config["p3a_stage2"]
    train, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    root = Path(settings["supervision_cache_dir"])
    visual_root = Path(settings["s2_mask_cache_dir"])
    gt_root = Path(settings["gt_path"])
    reader = NibabelIOWithReorient()
    prompts = ["liver tumor", "HCC", "hepatocellular carcinoma"]
    rows: list[dict] = []

    for case in train:
        cid = case.name[:-7] if case.name.endswith(".nii.gz") else Path(case.name).stem
        with np.load(root / f"{cid}.npz", allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"].item()))
            roi = tuple(slice(int(a), int(b)) for a, b in metadata["roi_slicer"])
            uf = z["uf"].astype(bool, copy=False)[0][roi]
            ub = z["ub"].astype(bool, copy=False)[0][roi]
            s1_fn = z["s1_fn"].astype(bool, copy=False)[0][roi]
            s1_fp = z["s1_fp"].astype(bool, copy=False)[0][roi]
            s4 = z["s4_mask"].astype(bool, copy=False)[..., roi[0], roi[1], roi[2]]

        image, _ = reader.read_images([str(case.image_path)])
        _, _, crop_box = crop_to_nonzero(image.astype(np.float32, copy=False), None)
        crop = tuple(slice(int(a), int(b)) for a, b in crop_box)
        truth, _ = reader.read_seg(str(gt_root / case.name))
        truth = np.squeeze(truth)[crop] == int(config["evaluation"]["label_value"])
        if truth.shape != uf.shape:
            raise ValueError(f"Candidate audit geometry mismatch for {case.name}: {truth.shape} vs {uf.shape}")

        candidates = [
            ("S1", "prompt_consensus", "FN_recovery", ub, s1_fn),
            ("S1", "prompt_consensus", "FP_removal", uf, s1_fp),
        ]
        visual_path = visual_root / f"{cid}.npz"
        if visual_path.is_file():
            with np.load(visual_path, allow_pickle=False) as z:
                s2_fn = z["s2_fn"].astype(bool, copy=False)[0][roi]
                s2_fp = z["s2_fp"].astype(bool, copy=False)[0][roi]
            candidates.extend([
                ("S2", "visual_similarity", "FN_recovery", ub, s2_fn),
                ("S2", "visual_similarity", "FP_removal", uf, s2_fp),
            ])
        for prompt_index, prompt in enumerate(prompts):
            candidates.extend([
                ("S4", prompt, "FN_recovery", ub, s4[prompt_index, 0]),
                ("S4", prompt, "FP_removal", uf, s4[prompt_index, 1]),
            ])

        for method, prompt, direction, base_region, selected in candidates:
            if np.any(selected & ~base_region):
                raise ValueError(f"{method} selected supervision escaped U for {case.name} {prompt} {direction}")
            is_recovery = direction == "FN_recovery"
            original_error = base_region & truth if is_recovery else base_region & ~truth
            correct = selected & truth if is_recovery else selected & ~truth
            incorrect = selected & ~truth if is_recovery else selected & truth
            rows.append({
                "method": method, "prompt": prompt, "direction": direction,
                "case_id": case.name, "candidate_voxels": int(selected.sum()),
                "correct_voxels": int(correct.sum()), "incorrect_voxels": int(incorrect.sum()),
                "original_error_voxels": int(original_error.sum()),
                "precision": float(correct.sum() / selected.sum()) if selected.any() else float("nan"),
                "error_coverage": float(correct.sum() / original_error.sum()) if original_error.any() else float("nan"),
                "gt_role": "offline_candidate_audit_only",
            })

    summary: list[dict] = []
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["method"], row["prompt"], row["direction"]), []).append(row)
    for (method, prompt, direction), cases in sorted(grouped.items()):
        candidate = sum(row["candidate_voxels"] for row in cases)
        correct = sum(row["correct_voxels"] for row in cases)
        incorrect = sum(row["incorrect_voxels"] for row in cases)
        errors = sum(row["original_error_voxels"] for row in cases)
        valid_precision = [row["precision"] for row in cases if np.isfinite(row["precision"])]
        valid_coverage = [row["error_coverage"] for row in cases if np.isfinite(row["error_coverage"])]
        summary.append({
            "method": method, "prompt": prompt, "direction": direction,
            "candidate_voxels_micro": candidate, "correct_voxels_micro": correct,
            "incorrect_voxels_micro": incorrect, "original_error_voxels_micro": errors,
            "precision_micro": correct / candidate if candidate else float("nan"),
            "error_coverage_micro": correct / errors if errors else float("nan"),
            "precision_macro": float(np.mean(valid_precision)) if valid_precision else float("nan"),
            "error_coverage_macro": float(np.mean(valid_coverage)) if valid_coverage else float("nan"),
            "cases": len(cases), "gt_role": "offline_candidate_audit_only",
        })
    write_csv(output / "candidate_offline_gt_audit_per_case.csv", rows)
    write_csv(output / "candidate_offline_gt_audit.csv", summary)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/p3a_stage2_s0.yaml")
    parser.add_argument("--output-dir", default="outputs/p3a_stage2_low_confidence")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    rows, summary = audit(config, Path(args.output_dir))
    print(json.dumps({"per_case_rows": len(rows), "summary_rows": len(summary)}, sort_keys=True))


if __name__ == "__main__":
    main()
