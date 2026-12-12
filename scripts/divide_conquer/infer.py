"""Replay the saved student at every node. Inputs are images and fixed training rules only."""

import os
import sys
import time
import numpy as np
import torch
from common import OUT, CACHE, NAMES, guard_labels, read, sha, split, write
from train import runtime
from method import route
from cue_sfda.evaluation import predict_volume
from cue_sfda.data import TargetVolumeStore


def run(arm):
    guard_labels()
    d = OUT / NAMES[arm]
    cfg = read(d / "experiment_contract.json")
    meta = read(CACHE / "manifest.json")["rows"]
    assert cfg["manifest"] == sha(CACHE / "manifest.json")
    rt = runtime(cfg)
    rt.model.eval().requires_grad_(False)
    store = TargetVolumeStore(rt.patch_size)
    train, test = split()
    images = [store.reader.read_images([str(c.image_path)])[0] for c in train + test]
    results = []
    folder = d / "predictions"
    folder.mkdir(exist_ok=True)
    for i in range(0, 601, 30):
        ck = d / "checkpoints" / f"{i:04}.pt"
        digest = sha(ck)
        assert digest == ck.with_suffix(".sha256").read_text()
        state = torch.load(ck, map_location="cpu", weights_only=False)
        assert state["iteration"] == i and state["contract"] == sha(
            d / "experiment_contract.json"
        )
        for p, x in zip(rt.trainable_parameters, state["student"], strict=True):
            p.copy_(x)
        del state
        for mode in ["shared", "combined"] if arm == "D4" else ["single"]:
            path = folder / f"{i:04}_{mode}.npz"
            marker = path.with_suffix(".json")
            if marker.exists() and path.exists():
                record = read(marker)
                if record["checkpoint_sha256"] == digest and record["sha256"] == sha(
                    path
                ):
                    results.append(record)
                    continue
                raise RuntimeError(f"Prediction binding mismatch: {path}")
            route(rt.model, mode == "combined")
            masks = {}
            seconds = []
            for j, img in enumerate(images):
                start = time.monotonic()
                prob = predict_volume(rt, img, store.normalizer, cfg)
                assert np.isfinite(prob).all()
                masks[str(j)] = np.packbits(prob >= 0.5)
                seconds.append(time.monotonic() - start)
                if j % 10 == 0 or j == 144:
                    write(
                        d / "heartbeat.json",
                        dict(
                            pid=os.getpid(),
                            phase="infer",
                            iteration=i,
                            checkpoint=str(ck),
                            case_count=j + 1,
                            mode=mode,
                            time=time.time(),
                        ),
                    )
                    print(time.ctime(), "inference", i, mode, j + 1, flush=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **masks)
            tmp.replace(path)
            record = dict(
                mode=mode,
                iteration=i,
                seconds=seconds,
                sha256=sha(path),
                checkpoint_sha256=digest,
                shapes=[list(x.shape[1:]) for x in images],
            )
            write(marker, record)
            results.append(record)
    if arm == "D4":
        for i in range(0, 601, 30):
            pair = {r["mode"]: r["seconds"] for r in results if r["iteration"] == i}
            # Fixed routes permit exact replay from the two measured forward passes.
            results.append(
                dict(
                    mode="routed",
                    iteration=i,
                    seconds=[
                        pair["shared" if m["group"] == "high" else "combined"][j]
                        for j, m in enumerate(meta)
                    ],
                )
            )
    write(d / "inference.json", results)


if __name__ == "__main__":
    run(sys.argv[1])
