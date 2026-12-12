"""Lock all arms and selection rules before any outcome data are opened."""

import json
import numpy as np
import pandas as pd
import yaml
from common import CACHE, OUT, SUMMARY, NAMES, config, read, sha, split, write
from views import contract, fingerprint


def settings(key):
    paired = key in ("D3", "pair", "D6")
    return dict(
        arm=key,
        experiment_name=NAMES[key],
        sampling="paired" if paired else ("uniform" if key == "uniform" else "75/25"),
        high_directions=key in ("D0", "uniform"),
        high_weak=key not in ("D0", "uniform", "D1", "D2b"),
        low_protect=key not in ("D0", "uniform", "D1", "D2a"),
        fn_gate=key == "gate",
        projection=key in ("D3", "D6"),
        curriculum=key in ("D5", "D6"),
        dual=key == "D4",
        rank=16 if key == "capacity" else 8,
        needs="D2 D3 D5" if key == "D6" else "",
    )


def assign(rows):
    tr = sorted(
        rows[:101], key=lambda r: (r["empty"], -r["quality_score"], r["case_id"])
    )
    threshold = tr[58]["quality_score"]
    assert not tr[58]["empty"]
    for i, r in enumerate(tr):
        r.update(quality_rank=i + 1, group="high" if i < 59 else "low")
    # Test rank is insertion position in the training distribution only.
    for r in rows[101:]:
        score = r["quality_score"]
        r.update(
            quality_rank=1
            + sum((t["empty"], -t["quality_score"]) < (r["empty"], -score) for t in tr),
            group="high" if not r["empty"] and score >= threshold else "low",
        )
    assert not any(r["empty"] and r["group"] == "high" for r in rows)
    return threshold


def lock(path, s):
    if path.exists() and path.read_text() != s:
        raise RuntimeError(f"Protocol change: {path}")
    write(path, s)


def main():
    c = config()
    source = contract(c)
    key = fingerprint(source)
    rows = []
    train, test = split()
    for j, case in enumerate(train + test):
        m = read(CACHE / f"{j:03}.json")
        path = CACHE / f"{j:03}.npz"
        assert m["index"] == j and m["key"] == key and m["case_id"] == case.name
        assert m["image_sha"] == sha(case.image_path) and m["sha256"] == sha(path)
        assert m["split"] == ("train" if j < 101 else "test")
        with np.load(path) as z:
            fg, r, fn, fp, u = [z[k] for k in ("fg", "r", "fn", "fp", "u")]
            assert 0 <= u.min() <= u.max() <= 1 and 0 <= m["quality_score"] <= 1
            assert not (fn & (fg | r)).any() and not (fp & (~fg | r)).any()
            assert not (z["protect"] & (~r | fg)).any()
            assert sum(m[k] for k in ("r_fg", "r_bg", "u_fg", "u_bg")) == fg.size
            if m["all_views_empty"]:
                assert not fn.any()
        rows.append(m)
    threshold = assign(rows)
    lock(CACHE / "quality.csv", pd.DataFrame(rows).to_csv(index=False))
    lock(
        CACHE / "manifest.json",
        json.dumps(dict(source=source, threshold=threshold, rows=rows), indent=2),
    )
    print("validated", len(rows), "threshold", threshold)
    matrix = []
    for arm, name in NAMES.items():
        s = settings(arm)
        matrix.append(s)
        cfg = config()
        cfg["model"].update(lora_rank=s["rank"], lora_alpha=2 * s["rank"])
        cfg.update(
            intervention=s,
            threshold_from_train=threshold,
            source=source,
            manifest=sha(CACHE / "manifest.json"),
            selection="max Train101 macro Dice vs fixed soft view consensus >=0.5 over 30..600, earliest tie; GT peaks over 0..600",
            weak="0.1 BCE to 0.2 image mean + 0.8 prompt mean within U",
            protection="exclude R_BG within 5 * min spacing mm of FN",
            bce="N1 clamped forward, stable logit gradient for all BCE terms",
            stages="fixed initial masks, single stage, student only",
            patch_gate="initial teacher raw >=8 and reliable foreground >=8 per patch; EMA soft targets; FN-only exception on low gate arm",
            amp="autocast FP16; explicit FP32 unscale from 256 with bounded overflow retries",
            augmentation_seed="43 + iteration*10000 + split_index*64 + patch_index",
            pairing="one High and one Low per paired step; A protects direction, B added separately; lambda=1 eps=1e-12",
            schedule="t=(i-1)/599, A=1 B=.1*(.2+.8t) C=.25+.75t D=clip((t-.1)/.4)",
            distance="symmetric 6-connected surface mm, both empty=0, one empty=inf",
            analysis="abs(delta)<=1e-5 unchanged, lesion volume <10/10-50/>=50 mL; late=450..600; stable within .01 of peak",
        )
        d = OUT / name
        d.mkdir(exist_ok=True)
        body = yaml.safe_dump(cfg, sort_keys=False)
        lock(OUT / "configs" / f"{name}.yaml", body)
        lock(d / "resolved_config.yaml", body)
        lock(d / "experiment_contract.json", json.dumps(cfg, indent=2))
        if not (d / "status.json").exists():
            write(d / "status.json", dict(phase="pending"))
    lock(SUMMARY / "EXPERIMENT_MATRIX.csv", pd.DataFrame(matrix).to_csv(index=False))


if __name__ == "__main__":
    main()
