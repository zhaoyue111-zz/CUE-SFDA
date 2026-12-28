"""Validation-only D5 cross-substitution and frozen-region output protection."""
from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from acvl_utils.cropping_and_padding.padding import pad_nd_image

from cue_sfda.data import TargetVolumeStore
from cue_sfda.evaluation import binary_metrics_full
from cue_sfda.modeling.lora import lora_state_dict


def _atomic_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def _probability(logits, normalizer, roi_slicer):
    fused = logits / normalizer.clamp_min(1e-6)
    return torch.sigmoid(fused.float())[roi_slicer].cpu().numpy().astype(np.float32)


def _predict_four(runtime, store, case, embedding, config, w_reference, want_components):
    volume, slicers, geometry = store.sliding_window_with_geometry(
        case, float(config["evaluation"]["tile_step_size"])
    )
    padded_shape = tuple(int(x) for x in geometry["padded_shape"])
    roi_slicer = tuple(geometry["roi_slicer"])
    use_amp = bool(config["model"].get("amp", True)) and runtime.device.type == "cuda"
    dtype = torch.float16 if use_amp else torch.float32
    gaussian = compute_gaussian(tuple(config["data"]["patch_size"]), sigma_scale=1 / 8,
                                value_scaling_factor=10, dtype=dtype, device=runtime.device)
    norm = torch.zeros(padded_shape, dtype=dtype, device=runtime.device)
    source = runtime.model.source_model
    runtime.model.clear_forward_context()

    current_state = lora_state_dict(runtime.model)

    # Pair W/A features on the same input windows and build four logits plus the
    # exact additive three-term FP32 decomposition.
    runtime.model._replace_lora_subset(source, w_reference)
    a00_identity_error = 0.0
    a11_identity_error = 0.0
    decomposition_residual = 0.0
    a00_acc = torch.zeros(padded_shape, dtype=dtype, device=runtime.device)
    a11_acc = torch.zeros_like(a00_acc); a10_acc = torch.zeros_like(a00_acc); a01_acc = torch.zeros_like(a00_acc)
    components = [torch.zeros_like(a00_acc) for _ in range(3)] if want_components else None
    for slicer in slicers:
        patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            native_w, diagnostics_w = runtime.model(
                patch, embedding, return_features=True, return_diagnostics=True
            )
        fw_native = diagnostics_w["d5_pre_head"][:, 0]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            ww_native = source.project_to_decoder_channels[0](diagnostics_w["mask_embedding"])[:, 0]
        w_native_reconstructed = torch.einsum("bcdhw,bc->bdhw", fw_native, ww_native)[0]
        w_error = float((w_native_reconstructed - native_w[0, 0]).abs().max().detach().cpu())
        a00_identity_error = max(a00_identity_error, w_error)
        if w_error > 1e-4:
            raise RuntimeError("W D5 feature/vector reconstruction differs from native logits")
        # D5 features are much larger than the final logits. Keep the exact
        # native values on CPU between the W and adapted forwards, then restore
        # small channel chunks as FP32. This preserves the decomposition while
        # avoiding simultaneous full-volume W/A feature tensors on 11 GiB GPUs.
        fw_cpu = fw_native[0].detach().to(device="cpu")
        ww_cpu = ww_native[0].detach().to(device="cpu")
        del diagnostics_w, native_w, fw_native, ww_native, w_native_reconstructed
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()

        runtime.model._replace_lora_subset(source, current_state)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            native_a, diagnostics_a = runtime.model(
                patch, embedding, return_features=True, return_diagnostics=True
            )
        fa_native = diagnostics_a["d5_pre_head"][:, 0]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            wa_native = source.project_to_decoder_channels[0](diagnostics_a["mask_embedding"])[:, 0]
        a_native_reconstructed = torch.einsum("bcdhw,bc->bdhw", fa_native, wa_native)[0]
        a11_identity_error = max(a11_identity_error,
                                 float((a_native_reconstructed - native_a[0, 0]).abs().max().detach().cpu()))
        fa_cpu = fa_native[0].detach().to(device="cpu")
        wa_cpu = wa_native[0].detach().to(device="cpu")
        del diagnostics_a, native_a, fa_native, wa_native, a_native_reconstructed
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()

        output_shape = tuple(int(x) for x in config["data"]["patch_size"])
        z00 = torch.zeros(output_shape, dtype=torch.float32, device=runtime.device)
        z11 = torch.zeros_like(z00); z10 = torch.zeros_like(z00); z01 = torch.zeros_like(z00)
        term_spatial = torch.zeros_like(z00) if want_components else None
        term_classifier = torch.zeros_like(z00) if want_components else None
        term_interaction = torch.zeros_like(z00) if want_components else None
        for channel_start in range(0, int(fw_cpu.shape[0]), 2):
            channel_end = min(channel_start + 2, int(fw_cpu.shape[0]))
            fw = fw_cpu[channel_start:channel_end].to(device=runtime.device, dtype=torch.float32)
            fa = fa_cpu[channel_start:channel_end].to(device=runtime.device, dtype=torch.float32)
            ww = ww_cpu[channel_start:channel_end].to(device=runtime.device, dtype=torch.float32)
            wa = wa_cpu[channel_start:channel_end].to(device=runtime.device, dtype=torch.float32)
            z00.add_(torch.einsum("cdhw,c->dhw", fw, ww))
            z11.add_(torch.einsum("cdhw,c->dhw", fa, wa))
            z10.add_(torch.einsum("cdhw,c->dhw", fa, ww))
            z01.add_(torch.einsum("cdhw,c->dhw", fw, wa))
            if want_components:
                d_f = fa - fw
                d_w = wa - ww
                term_spatial.add_((d_f * ww[:, None, None, None]).sum(0))
                term_classifier.add_((fw * d_w[:, None, None, None]).sum(0))
                term_interaction.add_((d_f * d_w[:, None, None, None]).sum(0))
        for target, value in zip((a00_acc, a11_acc, a10_acc, a01_acc), (z00, z11, z10, z01), strict=True):
            target[slicer] += value.to(dtype) * gaussian
        if want_components:
            terms = (term_spatial, term_classifier, term_interaction)
            for target, value in zip(components, terms, strict=True):
                target[slicer] += value.to(dtype) * gaussian
            residual = z11 - z00 - terms[0] - terms[1] - terms[2]
            decomposition_residual = max(decomposition_residual,
                                         float(residual.abs().max().detach().cpu()))
            del d_f, d_w, term_spatial, term_classifier, term_interaction, terms, residual
        del value
        norm[slicer] += gaussian
        runtime.model._replace_lora_subset(source, w_reference)
        del fw_cpu, fa_cpu, ww_cpu, wa_cpu, fw, fa, ww, wa, z00, z11, z10, z01
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()
    runtime.model._replace_lora_subset(source, current_state)

    probs = {"A00": _probability(a00_acc, norm, roi_slicer),
             "A11": _probability(a11_acc, norm, roi_slicer),
             "A10": _probability(a10_acc, norm, roi_slicer),
             "A01": _probability(a01_acc, norm, roi_slicer)}
    component_values = [((value / norm.clamp_min(1e-6))[roi_slicer].cpu().numpy().astype(np.float32))
                        for value in components] if want_components else None
    return probs, geometry, {"a00_identity_max_abs": a00_identity_error,
                             "a11_identity_max_abs": a11_identity_error,
                             "decomposition_residual_max_abs": decomposition_residual,
                             "components": component_values}


def _ground_truth_for_geometry(case, store, geometry, gt_root, label_value):
    reader = store.reader
    image, _ = reader.read_images([str(case.image_path)])
    label, _ = reader.read_seg(str(Path(gt_root) / case.name))
    _, crop_label, _ = crop_to_nonzero(image, label)
    if crop_label is None:
        raise RuntimeError(f"Crop did not preserve labels for {case.name}")
    label_tensor = torch.from_numpy(np.ascontiguousarray(crop_label)).float()
    padded, _ = pad_nd_image(label_tensor, store.patch_size, "constant", {"value": 0}, True, None)
    roi = tuple(geometry["roi_slicer"])
    return (padded[0][roi].numpy() == int(label_value))


def _metric_row(case, name, probability, gt, spacing):
    pred = probability >= 0.5
    return {"case_id": case.name, "model": name,
            **binary_metrics_full(pred, gt, spacing=spacing),
            "predicted_voxels": int(pred.sum()), "ground_truth_voxels": int(gt.sum()),
            "predicted_volume_ml": float(pred.sum() * np.prod(spacing) / 1000.0),
            "ground_truth_volume_ml": float(gt.sum() * np.prod(spacing) / 1000.0),
            "empty_prediction": int(not pred.any()), "nonempty_zero_overlap": int(bool(pred.any() and gt.any() and not np.logical_and(pred, gt).any()))}


def _save_b0_representatives(output: Path, cases, case_rows, audit_rows):
    metric = {(row["case_id"], row["model"]): row for row in case_rows}
    selected = {}
    high = [row for row in audit_rows if row["group"] == "high"]
    low = [row for row in audit_rows if row["group"] == "low"]
    if high:
        deltas = [(metric[(row["case_id"], "A_U_only")]["dice"] - metric[(row["case_id"], "W")]["dice"], row["case_id"]) for row in high]
        selected["high_protection_success"] = max(deltas)[1] if max(deltas)[0] > 0 else None
        selected["high_protection_failure"] = min(deltas)[1] if min(deltas)[0] < 0 else None
    recoveries = []
    empty_failures = []
    pure_fp = []
    for row in low:
        full = metric[(row["case_id"], "A_full")]
        if row["w_empty"] and full["dice"] > 0:
            recoveries.append((full["dice"], row["case_id"]))
        elif row["w_empty"] and full["predicted_voxels"] > 0 and full["dice"] == 0:
            pure_fp.append((full["predicted_voxels"], row["case_id"]))
        elif row["w_empty"]:
            empty_failures.append((full["dice"], row["case_id"]))
    selected["low_recovery_success"] = max(recoveries)[1] if recoveries else None
    selected["low_recovery_failure"] = min(empty_failures)[1] if empty_failures else None
    selected["empty_to_pure_fp"] = max(pure_fp)[1] if pure_fp else None
    selected = {key: value for key, value in selected.items() if value is not None}
    if not selected:
        return {"status": "no_rule_matched", "categories": {}}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scratch = output / ".representative_slice_cache"
    figure_dir = output / "representatives"
    scratch.mkdir(parents=True, exist_ok=True); figure_dir.mkdir(parents=True, exist_ok=True)
    cases_by_name = {case.name: index for index, case in enumerate(sorted(cases, key=lambda item: item.name), start=1)}
    export_rows = []
    try:
        for category, case_id in selected.items():
            cid = case_id.removesuffix(".nii.gz")
            path = scratch / f"{cid}.npz"
            with np.load(path, allow_pickle=False) as archive:
                image = archive["image"].astype(np.float32)
                gt = archive["gt"].astype(bool)
                w = archive["w"].astype(bool)
                full = archive["full"].astype(bool)
                u_only = archive["u_only"].astype(bool)
                r = archive["reliable"].astype(bool)
                u = archive["uncertain"].astype(bool)
                slice_index = int(archive["slice_index"])
            lo, hi = np.quantile(image, (.01, .99))
            if not np.isfinite(lo + hi) or hi <= lo: lo, hi = float(image.min()), float(image.max() + 1)
            panels = [("DWI", image, "gray"), ("GT", gt, "gray"),
                      ("W", w, "gray"), ("A full", full, "gray"), ("A on U", u_only, "gray")]
            fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
            for axis, (title, array, cmap) in zip(axes, panels, strict=True):
                axis.imshow(array, cmap=cmap, vmin=lo if title == "DWI" else None,
                            vmax=hi if title == "DWI" else None, interpolation="nearest")
                if title in {"W", "A full", "A on U"}:
                    axis.contour(r, levels=[.5], colors=["cyan"], linewidths=.45)
                    axis.contour(u, levels=[.5], colors=["yellow"], linewidths=.45)
                if title == "GT": axis.contour(gt, levels=[.5], colors=["lime"], linewidths=.65)
                axis.set_title(title); axis.axis("off")
            anon = cases_by_name[case_id]
            fig.suptitle(f"{category.replace('_', ' ')} · Validation case {anon:03d} · slice {slice_index}")
            fig.tight_layout()
            name = f"{category}.png"
            fig.savefig(figure_dir / name, dpi=150); plt.close(fig)
            full_row = metric[(case_id, "A_full")]
            w_row = metric[(case_id, "W")]
            audit = next(row for row in audit_rows if row["case_id"] == case_id)
            export_rows.append({"category": category, "anonymous_case": f"Validation-{anon:03d}",
                                "case_id": case_id, "route": audit["group"],
                                "w_dice": w_row["dice"], "a_full_dice": full_row["dice"],
                                "a_u_only_dice": metric[(case_id, "A_U_only")]["dice"],
                                "empty_to_nonempty_fp_only": audit["empty_to_nonempty_fp_only"],
                                "figure": name})
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=False)
    _atomic_csv(output / "representatives.csv", export_rows)
    return {"status": "complete", "categories": selected}


def run_b_protection(config, runtime, validation_cases, w_reference, view_dir, asset_dir,
                     output: Path, step: int, group: str, *, include_a=False,
                     forward_context_callback=None, progress_callback=None):
    output.mkdir(parents=True, exist_ok=True)
    store = TargetVolumeStore(tuple(int(x) for x in config["data"]["patch_size"]), cache_size=1)
    route = {}
    with (asset_dir / "case_route.csv").open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "validation": route[row["case_id"]] = row["assigned_branch"]
    case_rows = []
    summary_rows = []
    representative_cache = output / ".representative_slice_cache"
    if group == "B0" and int(step) == 60:
        representative_cache.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(validation_cases, start=1):
        cid = case.name.removesuffix(".nii.gz")
        view_path = view_dir / "probabilities" / f"{cid}.npz"
        if not view_path.is_file():
            view_path = view_dir / f"{cid}.npz"
        with np.load(view_path, allow_pickle=False) as archive:
            w_prob = archive["original"].astype(np.float32, copy=False).squeeze()
            meta = json.loads(str(archive["metadata"].item()))
        arrays = np.load(asset_dir / "supervision" / f"{case.name.removesuffix('.nii.gz')}.npz", allow_pickle=False)
        try:
            reliable = arrays["reliable"].astype(bool)
            valid = arrays["valid"].astype(bool)
            roi = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
            r_roi = reliable[roi]
            u_roi = valid[roi] & ~r_roi
            # Standard frozen inference for A, using the same sliding windows.
            from cue_sfda.evaluation import predict_volume
            normalizer = store.normalizer
            original_image, properties = store.reader.read_images([str(case.image_path)])
            runtime.model.clear_forward_context()
            a_full = predict_volume(runtime, original_image, normalizer, config, case=case,
                                    forward_context_callback=forward_context_callback)
            image_crop, _, bbox = crop_to_nonzero(original_image, None)
            a_crop = a_full[tuple(slice(int(x[0]), int(x[1])) for x in bbox)]
            # predict_volume restores the prediction into the original image,
            # then bbox selects the unpadded cropped image. W probabilities and
            # GT below are already represented on that ROI, so the padded
            # roi_slicer must not be applied a second time here.
            a_prob = a_crop
            if a_prob.shape != w_prob.shape:
                raise ValueError(f"W/adapted ROI shapes differ for {case.name}: {w_prob.shape} vs {a_prob.shape}")
            gt = _ground_truth_for_geometry(case, store, {
                "roi_slicer": roi}, config["evaluation"]["gt_path"], config["evaluation"]["label_value"])
            spacing = tuple(float(x) for x in meta["spacing"])
            high = route.get(case.name, "low") == "high"
            variants = {
                "W": w_prob,
                "A_full": a_prob,
                "A_U_only": np.where(r_roi, w_prob, a_prob),
                "A_R_only": np.where(r_roi, a_prob, w_prob),
                "High_U_Low_full": np.where(r_roi, w_prob, a_prob) if high else a_prob,
                "High_full_Low_U": a_prob if high else np.where(r_roi, w_prob, a_prob),
            }
            for name, prob in variants.items():
                case_rows.append(_metric_row(case, name, prob, gt, spacing))
            if group == "B0" and int(step) == 60:
                image_roi = np.asarray(image_crop, dtype=np.float32).squeeze()
                if image_roi.shape != gt.shape:
                    raise ValueError(f"Image/GT ROI shape mismatch for representative case {case.name}")
                slice_index = (int(np.argmax(gt.sum(axis=(1, 2)))) if gt.any()
                               else int(gt.shape[0] // 2))
                np.savez_compressed(representative_cache / f"{cid}.npz",
                                    image=image_roi[slice_index], gt=gt[slice_index],
                                    w=w_prob[slice_index] >= .5, full=a_prob[slice_index] >= .5,
                                    u_only=variants["A_U_only"][slice_index] >= .5,
                                    reliable=r_roi[slice_index], uncertain=u_roi[slice_index],
                                    slice_index=np.asarray(slice_index))
            w_binary, a_binary = w_prob >= 0.5, a_prob >= 0.5
            background = ~gt
            summary_rows.append({
                "case_id": case.name, "group": route.get(case.name, "low"),
                "w_empty": int(not w_binary.any()), "w_volume_voxels": int(w_binary.sum()),
                "r_voxels": int(r_roi.sum()), "u_voxels": int(u_roi.sum()),
                "fp_net_delta": int((a_binary & background).sum() - (w_binary & background).sum()),
                "new_fp": int((a_binary & ~w_binary & background).sum()),
                "cleared_fp": int((w_binary & ~a_binary & background).sum()),
                "restored_tp": int((a_binary & ~w_binary & gt).sum()),
                "lost_tp": int((w_binary & ~a_binary & gt).sum()),
                "w_fp_per_10000_background": float((w_binary & background).sum() / max(int(background.sum()), 1) * 10000),
                "a_fp_per_10000_background": float((a_binary & background).sum() / max(int(background.sum()), 1) * 10000),
                "empty_to_nonempty_overlap": int(not w_binary.any() and a_binary.any() and (a_binary & gt).any()),
                "empty_to_nonempty_fp_only": int(not w_binary.any() and a_binary.any() and not (a_binary & gt).any()),
                "u_oracle_upper_bound_dice": float(2 * ((w_binary & gt & r_roi).sum() + (gt & u_roi).sum()) /
                                                      max(int((w_binary & r_roi).sum() + (gt & u_roi).sum() + gt.sum()), 1)),
            })
        finally:
            arrays.close()
        if include_a:
            raise RuntimeError("A cross-substitution requires run_a_cross_analysis; call separately")
        atomic_json = output / "progress.json"
        atomic_json.write_text(json.dumps({"step": step, "case_id": case.name,
                                           "case_index": index, "case_count": len(validation_cases)}), encoding="utf-8")
        if progress_callback is not None:
            progress_callback({"phase": "region_output_analysis", "step": step,
                               "case_id": case.name, "case_index": index,
                               "case_count": len(validation_cases)})
    _atomic_csv(output / "b_case_metrics.csv", case_rows)
    _atomic_csv(output / "b_region_audit.csv", summary_rows)
    representative_result = (_save_b0_representatives(output, validation_cases, case_rows, summary_rows)
                             if group == "B0" and int(step) == 60 else None)
    return {"cases": len(validation_cases), "group": group, "step": step,
            "variants": sorted({row["model"] for row in case_rows}),
            "representatives": representative_result}


def run_a_cross_analysis(config, runtime, validation_cases, w_reference, output: Path, step: int,
                         progress_callback=None):
    output.mkdir(parents=True, exist_ok=True)
    gc.collect()
    if runtime.device.type == "cuda":
        torch.cuda.empty_cache()
    store = TargetVolumeStore(tuple(int(x) for x in config["data"]["patch_size"]), cache_size=1)
    current_state = lora_state_dict(runtime.model)
    rows, contribution_rows = [], []
    try:
        for index, case in enumerate(validation_cases, start=1):
            probs, geometry, details = _predict_four(runtime, store, case, runtime.embedding,
                                                     config, w_reference, True)
            gt = _ground_truth_for_geometry(case, store, geometry, config["evaluation"]["gt_path"],
                                            config["evaluation"]["label_value"])
            spacing = tuple(float(x) for x in geometry["spacing"])
            for name, probability in probs.items():
                metric = _metric_row(case, name, probability, gt, spacing)
                metric.update({"a00_identity_max_abs": details["a00_identity_max_abs"],
                               "a11_identity_max_abs": details["a11_identity_max_abs"],
                               "decomposition_residual_max_abs": details["decomposition_residual_max_abs"]})
                rows.append(metric)
            roi = tuple(geometry["roi_slicer"])
            asset_path = Path(config["local_dice"]["cache_dir"]) / f"{case.name.removesuffix('.nii.gz')}.npz"
            with np.load(asset_path, allow_pickle=False) as archive:
                valid = archive["valid"].astype(bool)[roi]
                reliable = archive["reliable"].astype(bool)[roi]
                reliable_bg = archive["reliable_bg"].astype(bool)[roi]
            regions = {"R": reliable, "U": valid & ~reliable,
                       "RB": reliable_bg,
                       "new_prediction": (probs["A11"] >= .5) & (probs["A00"] < .5),
                       "new_fp": (probs["A11"] >= .5) & (probs["A00"] < .5) & ~gt,
                       "restored_tp": (probs["A11"] >= .5) & (probs["A00"] < .5) & gt}
            terms = details["components"]
            for term_name, values in zip(("spatial", "classifier", "interaction"), terms, strict=True):
                for region_name, mask in regions.items():
                    selected = values[mask]
                    contribution_rows.append({"case_id": case.name, "term": term_name,
                                              "region": region_name, "voxel_count": int(mask.sum()),
                                              "signed_mean": float(selected.mean()) if selected.size else None,
                                              "absolute_mean": float(np.abs(selected).mean()) if selected.size else None})
            atomic = output / "progress.json"
            atomic.write_text(json.dumps({"step": step, "case_id": case.name,
                                          "case_index": index, "case_count": len(validation_cases),
                                          "a11_identity_max_abs": details["a11_identity_max_abs"]}), encoding="utf-8")
            if progress_callback is not None:
                progress_callback({"phase": "d5_cross_analysis", "step": step,
                                   "case_id": case.name, "case_index": index,
                                   "case_count": len(validation_cases)})
    finally:
        runtime.model._replace_lora_subset(runtime.model.source_model, current_state)
    _atomic_csv(output / "a_case_metrics.csv", rows)
    _atomic_csv(output / "a_logit_contributions.csv", contribution_rows)
    result = {"step": step, "cases": len(validation_cases),
              "mean_dice": {name: float(np.mean([row["dice"] for row in rows if row["model"] == name]))
                            for name in ("A00", "A11", "A10", "A01")},
              "a00_identity_max_abs": max(float(row["a00_identity_max_abs"]) for row in rows),
              "a11_identity_max_abs": max(float(row["a11_identity_max_abs"]) for row in rows),
              "decomposition_residual_max_abs": max(float(row["decomposition_residual_max_abs"]) for row in rows)}
    (output / "a_summary.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result
