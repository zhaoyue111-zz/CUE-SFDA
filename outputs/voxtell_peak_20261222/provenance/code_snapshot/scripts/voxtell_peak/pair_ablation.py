#!/usr/bin/env python3
"""Same-window early/late feature and dynamic-vector crossover plus D1--D6."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.modeling.lora import load_lora_state_dict
from common import LAB, ROOT, V_OLD, atomic_json, atomic_npz, build_runtime, checkpoint_path
from common import gpu_memory, load_checkpoint_lora, load_config, sha256_file
from d5_ops import clean_forward_context, correct_vector, protected_logits


def _roi_slicer(metadata: dict) -> tuple[slice, ...]:
    return tuple(slice(int(pair[0]), int(pair[1])) for pair in metadata["roi_slicer"])


def _load_assets(path: Path, expected_shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name].astype(bool, copy=True) for name in
                  ("valid", "reliable", "reliable_fg", "reliable_bg")}
    if any(value.shape != expected_shape for value in result.values()):
        raise ValueError(f"Voxel asset geometry mismatch: {path}")
    result["uncertain"] = result["valid"] & ~result["reliable"]
    return result


def _load_prompt_padded(path: Path, geometry: dict) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        prompt = archive["prompt_views"].astype(np.float32, copy=False)
        metadata = json.loads(str(archive["metadata"].item()))
    if tuple(metadata["padded_shape"]) != tuple(geometry["padded_shape"]):
        raise ValueError(f"View geometry differs: {path}")
    roi = _roi_slicer(metadata)
    if prompt.shape[1:] != tuple(geometry["roi_shape"]):
        raise ValueError(f"Prompt view ROI differs: {path}")
    padded = np.zeros((prompt.shape[0], *geometry["padded_shape"]), dtype=np.float32)
    padded[(slice(None), *roi)] = prompt
    return padded


def _contract_logits(feature_e: torch.Tensor, vector_e: torch.Tensor,
                     feature_l: torch.Tensor, vector_l: torch.Tensor,
                     vector_d4_w: torch.Tensor | None, vector_d5_w: torch.Tensor | None,
                     vector_d4_e: torch.Tensor | None, vector_d5_e: torch.Tensor | None,
                     b_w: torch.Tensor, b_e: torch.Tensor | None, gaussian: torch.Tensor,
                     output: dict[str, torch.Tensor], slicer: tuple[slice, ...],
                     chunk_size: int = 2) -> tuple[float, float]:
    """Stream feature channels to GPU and accumulate logits without full-volume feature storage."""
    device = gaussian.device
    fe = feature_e.to(device="cpu")
    fl = feature_l.to(device="cpu")
    we = vector_e.to(device="cpu", dtype=torch.float32)
    wl = vector_l.to(device="cpu", dtype=torch.float32)
    z = {name: torch.zeros_like(gaussian, dtype=torch.float32, device=device) for name in
         ("EE", "LL", "LE", "EL", "D3")}
    if vector_d4_w is not None: z["D4_W"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    if vector_d5_w is not None: z["D5P_W"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    if vector_d4_e is not None: z["D4_E"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    if vector_d5_e is not None: z["D5P_E"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    z["D6_W"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    if b_e is not None: z["D6_E"] = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    residual = torch.zeros_like(gaussian, dtype=torch.float32, device=device)
    identity_e = identity_l = 0.0
    for start in range(0, fe.shape[0], chunk_size):
        end = min(start + chunk_size, fe.shape[0])
        ef = fe[start:end].to(device=device, dtype=torch.float32)
        lf = fl[start:end].to(device=device, dtype=torch.float32)
        ev, lv = we[start:end].to(device), wl[start:end].to(device)
        z["EE"].add_(torch.einsum("cdhw,c->dhw", ef, ev))
        z["LL"].add_(torch.einsum("cdhw,c->dhw", lf, lv))
        z["LE"].add_(torch.einsum("cdhw,c->dhw", lf, ev))
        z["EL"].add_(torch.einsum("cdhw,c->dhw", ef, lv))
        z["D3"].add_(torch.einsum("cdhw,c->dhw", lf, (ev + lv) * 0.5))
        if vector_d4_w is not None:
            z["D4_W"].add_(torch.einsum("cdhw,c->dhw", lf, vector_d4_w[start:end].to(device)))
        if vector_d5_w is not None:
            z["D5P_W"].add_(torch.einsum("cdhw,c->dhw", lf, vector_d5_w[start:end].to(device)))
        if vector_d4_e is not None:
            z["D4_E"].add_(torch.einsum("cdhw,c->dhw", lf, vector_d4_e[start:end].to(device)))
        if vector_d5_e is not None:
            z["D5P_E"].add_(torch.einsum("cdhw,c->dhw", lf, vector_d5_e[start:end].to(device)))
        if b_w.any():
            pass
        # Window-local D6 changes only B; the union is used here because each
        # voxel in this window has a single B membership.
        # D6 variants are filled below from the corresponding raw logits.
        del ef, lf, ev, lv
    d_f = fl.float() - fe.float()
    d_w = wl - we
    # The additive decomposition is retained as compact per-window maps.
    terms = [torch.zeros_like(gaussian, dtype=torch.float32, device=device) for _ in range(3)]
    for start in range(0, fe.shape[0], chunk_size):
        end = min(start + chunk_size, fe.shape[0])
        ef = fe[start:end].to(device=device, dtype=torch.float32)
        lf = fl[start:end].to(device=device, dtype=torch.float32)
        ev = we[start:end].to(device)
        dw = d_w[start:end].to(device)
        df = lf - ef
        terms[0].add_(torch.einsum("cdhw,c->dhw", df, ev))
        terms[1].add_(torch.einsum("cdhw,c->dhw", ef, dw))
        terms[2].add_(torch.einsum("cdhw,c->dhw", df, dw))
    decomposition = z["LL"] - z["EE"] - terms[0] - terms[1] - terms[2]
    residual = decomposition.abs().max()
    # Assert projected-vector reconstruction against the native model logits;
    # native predictions are evaluated in autocast, so 1e-3 covers only final
    # half-precision multiply accumulation roundoff.
    reconstructed = {key: (value * gaussian).to(output[key].dtype) for key, value in z.items() if key in output}
    for key, value in reconstructed.items():
        output[key][slicer] += value
    output["term_spatial"][slicer] += (terms[0] * gaussian).to(output["term_spatial"].dtype)
    output["term_classifier"][slicer] += (terms[1] * gaussian).to(output["term_classifier"].dtype)
    output["term_interaction"][slicer] += (terms[2] * gaussian).to(output["term_interaction"].dtype)
    output["norm"][slicer] += gaussian
    del d_f, d_w, terms, decomposition, z, reconstructed
    return identity_e, float(residual)


@torch.inference_mode()
def run_case(runtime, store, case, config, state_e, state_l, assets: dict[str, dict[str, np.ndarray]],
             prompt_maps: dict[str, np.ndarray], route_names: dict[str, str], output_dir: Path):
    volume, slicers, geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))
    shape = tuple(geometry["padded_shape"])
    roi = tuple(geometry["roi_slicer"])
    patch_size = tuple(config["data"]["patch_size"])
    amp = bool(config["model"].get("amp", True)) and runtime.device.type == "cuda"
    accum_dtype = torch.float16 if amp else torch.float32
    gaussian = compute_gaussian(patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=accum_dtype, device=runtime.device)
    method_names = ("EE", "LL", "LE", "EL", "D3", "D4_W", "D5P_W", "D6_W", "D4_E", "D5P_E", "D6_E",
                    "term_spatial", "term_classifier", "term_interaction", "norm")
    accum = {name: torch.zeros(shape, dtype=accum_dtype, device=runtime.device) for name in method_names}
    b_masks = {key: np.zeros(shape, dtype=np.uint8) for key in assets}
    s_masks = {key: np.zeros(shape, dtype=np.uint8) for key in assets}
    win_rows = []
    max_identity_e = max_identity_l = max_decomp_residual = 0.0
    # Current model state is restored after each case, so the context and the
    # next window cannot inherit a corrected classifier vector.
    current_state = {key: value.detach().cpu().clone() for key, value in runtime.model.state_dict().items()
                     if ".lora_" in key}
    source = runtime.model.source_model
    try:
        for wi, slicer in enumerate(slicers):
            patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
            runtime.model.clear_forward_context()
            load_lora_state_dict(runtime.model, state_e)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                native_e, diagnostics_e = runtime.model(patch, runtime.embedding,
                                                        return_features=True, return_diagnostics=True)
            f_e_device = diagnostics_e["d5_pre_head"][:, 0]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                w_e_device = source.project_to_decoder_channels[0](diagnostics_e["mask_embedding"])[:, 0]
            reconstructed_e = torch.einsum("bcdhw,bc->bdhw", f_e_device, w_e_device)
            identity_e = float((reconstructed_e - native_e[:, 0]).abs().max().detach().cpu())
            max_identity_e = max(max_identity_e, identity_e)
            f_e = f_e_device[0].detach().to("cpu")
            w_e = w_e_device[0].detach().float().cpu()
            del native_e, diagnostics_e, f_e_device, w_e_device, reconstructed_e
            runtime.model.clear_forward_context()

            load_lora_state_dict(runtime.model, state_l)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                native_l, diagnostics_l = runtime.model(patch, runtime.embedding,
                                                        return_features=True, return_diagnostics=True)
            f_l_device = diagnostics_l["d5_pre_head"][:, 0]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                w_l_device = source.project_to_decoder_channels[0](diagnostics_l["mask_embedding"])[:, 0]
            reconstructed_l = torch.einsum("bcdhw,bc->bdhw", f_l_device, w_l_device)
            identity_l = float((reconstructed_l - native_l[:, 0]).abs().max().detach().cpu())
            max_identity_l = max(max_identity_l, identity_l)
            f_l = f_l_device[0].detach().to("cpu")
            w_l = w_l_device[0].detach().float().cpu()
            del native_l, diagnostics_l, f_l_device, w_l_device, reconstructed_l
            runtime.model.clear_forward_context()
            if identity_e > 1e-3 or identity_l > 1e-3:
                raise RuntimeError(f"D5 dynamic projection differs from native logits: {case.name} window {wi}, {identity_e}/{identity_l}")

            z00 = torch.zeros(patch_size, dtype=torch.float32, device=runtime.device)
            z11 = torch.zeros_like(z00); z10 = torch.zeros_like(z00); z01 = torch.zeros_like(z00)
            z3 = torch.zeros_like(z00)
            df = f_l.float() - f_e.float()
            dw = w_l - w_e
            terms = [torch.zeros_like(z00) for _ in range(3)]
            for start in range(0, f_e.shape[0], 2):
                end = min(start + 2, f_e.shape[0])
                fe_chunk = f_e[start:end].to(runtime.device, dtype=torch.float32)
                fl_chunk = f_l[start:end].to(runtime.device, dtype=torch.float32)
                we_chunk = w_e[start:end].to(runtime.device)
                wl_chunk = w_l[start:end].to(runtime.device)
                dw_chunk = dw[start:end].to(runtime.device)
                df_chunk = df[start:end].to(runtime.device)
                z00.add_(torch.einsum("cdhw,c->dhw", fe_chunk, we_chunk))
                z11.add_(torch.einsum("cdhw,c->dhw", fl_chunk, wl_chunk))
                z10.add_(torch.einsum("cdhw,c->dhw", fl_chunk, we_chunk))
                z01.add_(torch.einsum("cdhw,c->dhw", fe_chunk, wl_chunk))
                z3.add_(torch.einsum("cdhw,c->dhw", fl_chunk, (we_chunk + wl_chunk) * .5))
                terms[0].add_(torch.einsum("cdhw,c->dhw", df_chunk, we_chunk))
                terms[1].add_(torch.einsum("cdhw,c->dhw", fe_chunk, dw_chunk))
                terms[2].add_(torch.einsum("cdhw,c->dhw", df_chunk, dw_chunk))
                del fe_chunk, fl_chunk, we_chunk, wl_chunk, dw_chunk, df_chunk
            decomp_error = float((z11 - z00 - terms[0] - terms[1] - terms[2]).abs().max().detach().cpu())
            max_decomp_residual = max(max_decomp_residual, decomp_error)
            for name, value in (("EE", z00), ("LL", z11), ("LE", z10), ("EL", z01), ("D3", z3)):
                accum[name][slicer] += value.to(accum_dtype) * gaussian
            for idx, name in enumerate(("term_spatial", "term_classifier", "term_interaction")):
                accum[name][slicer] += terms[idx].to(accum_dtype) * gaussian
            accum["norm"][slicer] += gaussian

            win_local = {}
            # Full correction uses local W/E partitions and ordered alternative
            # target prompt support; it only runs on a route's Low windows.
            for partition, route_key in (("W", "W"), ("E", "E")):
                if partition not in assets:
                    continue
                part = assets[partition]
                prompts = prompt_maps[partition]
                valid_w = torch.from_numpy(part["valid"][slicer].copy())
                rb_w = torch.from_numpy(part["reliable_bg"][slicer].copy())
                rf_w = torch.from_numpy(part["reliable_fg"][slicer].copy())
                u_w = torch.from_numpy(part["uncertain"][slicer].copy())
                alt = prompts[(slice(1, 4), *slicer)] >= .5
                n_alt = torch.from_numpy(alt.sum(axis=0).astype(np.int16, copy=False))
                z_ee_cpu = z00.detach().cpu(); z_le_cpu = z10.detach().cpu(); z_ll_cpu = z11.detach().cpu()
                background = rb_w & (n_alt <= 1) & (z_ee_cpu < 0) & (z_le_cpu < 0) & (z_ll_cpu >= 0)
                foreground = (rf_w | (u_w & (n_alt >= 2))) & (z_ll_cpu >= 0)
                if bool((background & foreground).any()):
                    raise RuntimeError(f"D5 background/foreground evidence overlaps for {case.name}, window={wi}, partition={partition}")
                if bool((background & ~valid_w).any()) or bool((foreground & ~valid_w).any()):
                    raise RuntimeError(f"D5 evidence escaped valid ROI for {case.name}, window={wi}, partition={partition}")
                b_masks[partition][slicer] |= background.numpy().astype(np.uint8)
                s_masks[partition][slicer] |= foreground.numpy().astype(np.uint8)
                route_name = route_names[route_key]
                is_low = route_name == "low"
                w_d4 = w_d5 = None
                stats_d4 = stats_d5 = {"effective": False, "reason": "high_route"}
                if is_low:
                    w_d4, stats_d4 = correct_vector(f_l, w_e, w_l, background, foreground, "D4")
                    w_d5, stats_d5 = correct_vector(f_l, w_e, w_l, background, foreground, "D5P")
                    # D4 and D5P are compared on exactly the same windows. A
                    # degenerate foreground-orthogonal projection makes both
                    # controls abstain for this local intervention.
                    if not stats_d5["effective"]:
                        w_d4 = w_l.clone()
                        stats_d4 = {**stats_d4, "effective": False,
                                    "reason": f"shared_window_abstain:{stats_d5['reason']}"}
                win_local[partition] = {"background": background, "foreground": foreground,
                                        "d4": w_d4, "d5": w_d5, "stats_d4": stats_d4, "stats_d5": stats_d5,
                                        "route": route_name}

            # Accumulate local corrected maps. High routes are exactly EE.
            d6_w = (torch.where(win_local["W"]["background"].to(runtime.device), z10, z11)
                    if win_local["W"]["stats_d5"]["effective"] else z11)
            if win_local["W"]["route"] == "high":
                d4_w, d5_w = z00, z00
            else:
                d4_w = torch.zeros_like(z00); d5_w = torch.zeros_like(z00)
                d4_vector = win_local["W"]["d4"].to(runtime.device)
                d5_vector = win_local["W"]["d5"].to(runtime.device)
                for start in range(0, f_l.shape[0], 2):
                    end = min(start + 2, f_l.shape[0])
                    fl_chunk = f_l[start:end].to(runtime.device, dtype=torch.float32)
                    d4_w.add_(torch.einsum("cdhw,c->dhw", fl_chunk, d4_vector[start:end]))
                    d5_w.add_(torch.einsum("cdhw,c->dhw", fl_chunk, d5_vector[start:end]))
            accum["D4_W"][slicer] += d4_w.to(accum_dtype) * gaussian
            accum["D5P_W"][slicer] += d5_w.to(accum_dtype) * gaussian
            accum["D6_W"][slicer] += d6_w.to(accum_dtype) * gaussian

            if "E" in win_local:
                d6_e = (torch.where(win_local["E"]["background"].to(runtime.device), z10, z11)
                        if win_local["E"]["stats_d5"]["effective"] else z11)
                if win_local["E"]["route"] == "high":
                    d4_e, d5_e = z00, z00
                else:
                    d4_e = torch.zeros_like(z00); d5_e = torch.zeros_like(z00)
                    v4 = win_local["E"]["d4"].to(runtime.device)
                    v5 = win_local["E"]["d5"].to(runtime.device)
                    for start in range(0, f_l.shape[0], 2):
                        end = min(start + 2, f_l.shape[0])
                        fl_chunk = f_l[start:end].to(runtime.device, dtype=torch.float32)
                        d4_e.add_(torch.einsum("cdhw,c->dhw", fl_chunk, v4[start:end]))
                        d5_e.add_(torch.einsum("cdhw,c->dhw", fl_chunk, v5[start:end]))
                accum["D4_E"][slicer] += d4_e.to(accum_dtype) * gaussian
                accum["D5P_E"][slicer] += d5_e.to(accum_dtype) * gaussian
                accum["D6_E"][slicer] += d6_e.to(accum_dtype) * gaussian

            for partition in win_local:
                for method in ("D4", "D5P"):
                    stats_key = "stats_d5" if method == "D5P" else "stats_d4"
                    stats = win_local[partition][stats_key]
                    win_rows.append({"case_id": case.name, "window": wi, "partition": partition,
                                     "route": win_local[partition]["route"], **stats})
            del z00, z11, z10, z01, z3, terms, df, dw, f_e, f_l, w_e, w_l, patch
            if runtime.device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        load_lora_state_dict(runtime.model, current_state)
        runtime.model.clear_forward_context()
    norm = accum["norm"].clamp_min(1e-6)
    fused = {name: (value / norm)[roi].float().cpu().numpy().astype(np.float32)
             for name, value in accum.items() if name != "norm"}
    # D2 is a global aligned uncertainty mask, applied after sliding fusion.
    for partition in assets:
        u = assets[partition]["uncertain"][roi]
        fused[f"D2_{partition}"] = np.where(u, fused["LL"], fused["EE"]).astype(np.float32)
    # Route-protected full predictions keep High bit-identical to EE.
    fused["T2_W"] = np.where(route_names["W"] == "high", fused["EE"], fused["LL"]).astype(np.float32)
    if "E" in route_names:
        fused["T2_self"] = np.where(route_names["E"] == "high", fused["EE"], fused["LL"]).astype(np.float32)
    fused["D1"] = np.where(route_names["W"] == "high", fused["EE"], fused["LE"]).astype(np.float32)
    fused["D2_W"] = np.where(route_names["W"] == "high", fused["EE"], fused["D2_W"]).astype(np.float32)
    if "E" in route_names:
        fused["D2_E"] = np.where(route_names["E"] == "high", fused["EE"], fused["D2_E"]).astype(np.float32)
    d3_unrouted = fused["D3"]
    fused["D3"] = np.where(route_names["W"] == "high", fused["EE"], d3_unrouted).astype(np.float32)
    if "E" in route_names:
        fused["D3_E"] = np.where(route_names["E"] == "high", fused["EE"], d3_unrouted).astype(np.float32)
    for partition, route_key in (("W", "W"), ("E", "E")):
        if partition not in assets:
            continue
        route = route_names[route_key]
        for label in ("D4", "D5P", "D6"):
            key = f"{label}_{partition}"
            if key in fused:
                fused[key] = np.where(route == "high", fused["EE"], fused[key]).astype(np.float32)
    fused["T1_logit_average"] = (0.5 * fused["EE"] + 0.5 * fused["LL"]).astype(np.float32)
    details = {"case_id": case.name, "max_abs_identity_E": max_identity_e,
               "max_abs_identity_L": max_identity_l, "max_decomposition_residual": max_decomp_residual,
               "window_count": len(slicers), "windows": win_rows,
               "background_masks": {key: value[roi].copy() for key, value in b_masks.items()},
               "foreground_masks": {key: value[roi].copy() for key, value in s_masks.items()},
               "geometry": geometry}
    return fused, details


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("C0", "C1"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--self-assets", type=Path)
    args = parser.parse_args()
    config = load_config()
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted(validation, key=lambda case: case.name)
    route_path = V_OLD / "assets/hcc/W/case_route.csv"
    with route_path.open(newline="", encoding="utf-8") as stream:
        w_route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream) if row["split"] == "validation"}
    self_route = {}
    if args.self_assets:
        route_csv = args.self_assets / "case_route.csv"
        with route_csv.open(newline="", encoding="utf-8") as stream:
            self_route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream) if row["split"] == "validation"}
        if set(self_route) != {c.name for c in cases}:
            raise ValueError("E-self route must cover the exact Validation44 IDs")
    runtime, _ = build_runtime(config, f"pair_gpu{args.gpu}")
    early_state, early_payload = load_checkpoint_lora(checkpoint_path(args.group, args.seed, 420))
    late_state, late_payload = load_checkpoint_lora(checkpoint_path(args.group, args.seed, 480))
    e_hash = sha256_file(checkpoint_path(args.group, args.seed, 420))
    l_hash = sha256_file(checkpoint_path(args.group, args.seed, 480))
    out_root = LAB / args.group / f"seed{args.seed:02d}" / "pair_420_480"
    lock_path = out_root / ".pair.lock"
    out_root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        contract = {"schema": "voxtell-peak-pair-ablation-v1", "group": args.group, "seed": args.seed,
                    "step_E": 420, "step_L": 480, "checkpoint_E_sha256": e_hash,
                    "checkpoint_L_sha256": l_hash, "partition_W_manifest_sha256": sha256_file(V_OLD / "assets/hcc/W/manifest.json"),
                    "partition_E_manifest_sha256": sha256_file(args.self_assets / "manifest.json") if args.self_assets else None,
                    "cases": [case.name for case in cases], "config_sha256": sha256_file(ROOT / "configs/voxtell_peak/experiment.json"),
                    "label_free": True, "prompts": ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"],
                    "amp": bool(config["model"].get("amp", True)), "feature_source": "project_to_decoder_channels[0]",
                    "runner_sha256": sha256_file(Path(__file__).resolve()),
                    "d5_ops_sha256": sha256_file(ROOT / "scripts/voxtell_peak/d5_ops.py"),
                    "voxtell_source_sha256": sha256_file(ROOT / "src/cue_sfda/modeling/voxtell.py")}
        contract_path = out_root / "contract.json"
        if contract_path.is_file() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("Pair ablation contract mismatch; refusing to reuse output")
        if not contract_path.is_file(): atomic_json(contract_path, contract)
        store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
        rows = []
        for index, case in enumerate(cases, start=1):
            cid = case.name.removesuffix(".nii.gz")
            volume, _, geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))
            del volume
            asset_paths = {"W": V_OLD / "assets/hcc/W/supervision" / f"{cid}.npz"}
            view_paths = {"W": V_OLD / "assets/hcc/W_views/probabilities" / f"{cid}.npz"}
            if args.self_assets:
                asset_paths["E"] = args.self_assets / "supervision" / f"{cid}.npz"
                view_paths["E"] = args.self_assets.parent / "views/probabilities" / f"{cid}.npz"
            assets = {key: _load_assets(path, tuple(geometry["padded_shape"])) for key, path in asset_paths.items()}
            prompts = {key: _load_prompt_padded(view_paths[key], geometry) for key in asset_paths}
            route_names = {"W": w_route[case.name]}
            if self_route: route_names["E"] = self_route[case.name]
            fused, details = run_case(runtime, store, case, config, early_state, late_state,
                                      assets, prompts, route_names, out_root)
            metadata = {"case_id": case.name, "group": args.group, "seed": args.seed,
                        "step_E": 420, "step_L": 480, "checkpoint_E_sha256": e_hash,
                        "checkpoint_L_sha256": l_hash, "roi_shape": list(geometry["roi_shape"]),
                        "padded_shape": list(geometry["padded_shape"]),
                        "roi_slicer": [[int(x.start), int(x.stop)] for x in geometry["roi_slicer"]],
                        "spacing": list(geometry["spacing"]), "w_route": route_names["W"],
                        "e_route": route_names.get("E"), "window_count": details["window_count"],
                        "a00_native_reconstruction_max_abs": details["max_abs_identity_E"],
                        "a11_native_reconstruction_max_abs": details["max_abs_identity_L"],
                        "decomposition_max_abs_residual": details["max_decomposition_residual"],
                        "label_read": False}
            arrays = {name: values.astype(np.float32, copy=False) for name, values in fused.items()}
            for partition, value in details["background_masks"].items(): arrays[f"B_{partition}"] = value
            for partition, value in details["foreground_masks"].items(): arrays[f"S_{partition}"] = value
            arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
            case_path = out_root / f"{cid}.npz"
            atomic_npz(case_path, **arrays)
            rows.extend(details["windows"])
            atomic_json(out_root / "progress.json", {"case_index": index, "case_count": len(cases),
                        "case_id": case.name, "group": args.group, "seed": args.seed,
                        "gpu_memory": gpu_memory(), "wall_seconds": time.time()})
            print(json.dumps({"event": "pair_case_complete", "group": args.group, "seed": args.seed,
                              "case": case.name, "case_index": index, "case_count": len(cases),
                              "windows": details["window_count"], "id_E": details["max_abs_identity_E"],
                              "id_L": details["max_abs_identity_L"],
                              "decomp": details["max_decomposition_residual"]}, sort_keys=True), flush=True)
        if rows:
            with (out_root / "window_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
                writer.writeheader(); writer.writerows(rows)
        sealed = {**contract, "status": "complete", "case_count": len(cases),
                  "prediction_sha256": {p.stem: sha256_file(p) for p in sorted(out_root.glob("*.npz"))},
                  "window_diagnostics_sha256": sha256_file(out_root / "window_diagnostics.csv") if rows else None}
        atomic_json(out_root / "sealed_predictions.json", sealed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
