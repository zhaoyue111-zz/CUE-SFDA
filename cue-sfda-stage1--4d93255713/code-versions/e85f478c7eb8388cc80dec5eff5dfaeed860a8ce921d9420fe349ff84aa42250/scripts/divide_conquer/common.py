"""Shared protocol and atomic persistence. Run from repository root."""

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "outputs/divide_conquer"
CACHE = OUT / "shared_cache"
SUMMARY = OUT / "summary"
EMBED = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
NAMES = dict(
    zip(
        "D0 uniform D1 D2a D2b D2 gate D3 pair D4 capacity D5 D6".split(),
        """
D0_UNIFIED_N1 D0_uniform D1_BASIC_DIVIDE_CONQUER D2a D2b
D2_QUALITY_CONDITIONED_SUPERVISION D2_INDEPENDENT_FN_GATE
D3_RELIABLE_GRADIENT_GUIDANCE D3_CONTROL_PAIRED_NO_PROJECTION
D4_DUAL_LORA D4_capacity_control D5_HIERARCHICAL_CURRICULUM
D6_COLLABORATIVE_DIVIDE_CONQUER""".split(),
        strict=True,
    )
)


def config():
    import yaml

    old = yaml.safe_load(
        (ROOT / "configs/101_44_fair_rerun/C2_NEW_PIXEL_IMAGE_N1.yaml").read_text()
    )
    c = {k: old[k] for k in ("data", "model", "evaluation")}
    c["experiment"] = dict(seed=42, gpu_id=0)
    c["method"] = {
        k: old["method"][k]
        for k in "num_views mixup_alpha style_mix_probability noise_std gamma_range min_pseudo_foreground_voxels".split()
    }
    c["method"].update(
        uncertainty_view_mode="combined", routing_prompts=old["p3a_stage2"]["prompts"]
    )
    c["train"] = dict(
        learning_rate=1e-5,
        weight_decay=1e-4,
        max_grad_norm=1.0,
        tile_step_size=0.5,
        iterations=600,
        interval=30,
        ema_decay=0.99,
        ema_every=100,
    )
    return c


def split():
    from cue_sfda.data import load_split

    d = config()["data"]
    a, b = load_split(d["image_dir"], d["split_json"])
    assert len(a) == 101 and len(b) == 44 and len({i.name for i in a + b}) == 145
    return a, b


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False)
    )
    tmp.replace(path)


def guard_labels():
    """Fail closed if an adaptation worker tries to open the label directory."""

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = os.fsdecode(args[0])
            if "labels" in Path(path).parts or "metrics_per_case.csv" in path:
                raise PermissionError("No labels or metric files in adaptation workers")

    sys.addaudithook(guard)
