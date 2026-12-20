"""Regenerate immutable, label-free source views and candidate masks."""

import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from common import CACHE, EMBED, config, read, sha, split, write
from cue_sfda.data import TargetVolumeStore
from cue_sfda.engine.p3a_refreshed_supervision import (
    build_n_candidates,
    refreshed_regions,
    fingerprint,
)
from cue_sfda.modeling.voxtell import (
    build_runtime,
    load_prompt_embedding,
    _prompt_cache_path,
)
from cue_sfda.method.augmentations import StrongViewGenerator
from run_image_level_benchmark import predict_group
from prepare_101_44_fair_rerun import _global_pairwise_soft_dice
from hierarchical_cross_modal_dice.run_pointwise import soft_component, pair_indices


def contract(c):
    m = Path(c["model"]["model_dir"])
    return dict(
        config=c,
        checkpoint_sha256=sha(m / "checkpoint_final.pth"),
        plans=sha(m / "plans.json"),
        embeddings={
            p: sha(_prompt_cache_path(EMBED, p, Path(c["model"]["text_encoder"])))
            for p in c["method"]["routing_prompts"]
        },
        split_sha256=sha(c["data"]["split_json"]),
        gt_used=False,
        refresh=False,
        local=[1, 5],
        image_weights=[0.8, 0.2],
        pixel_weights=[0.2, 0.8],
        epsilon=1e-6,
        seed_rule="sha256(42:case_stem)[:8]",
        version=1,
    )


def derive(iv, pv, spacing, device):
    assert iv.shape[0] == 10 and pv.shape[0] == 4
    assert all(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (iv, pv))
    p = pv[0]
    pairs = pair_indices(10, 4, device)

    def uncertainty(views, group):
        v = torch.as_tensor(views, device=device)
        return soft_component(
            v,
            v,
            pairs[group],
            "classaware",
            torch.as_tensor(p, device=device),
            [1, 5],
            1e-6,
            2,
        )

    u = (0.2 * uncertainty(iv, "II") + 0.8 * uncertainty(pv, "TT")).cpu().numpy()
    assert np.isfinite(u).all() and 0 <= u.min() <= u.max() <= 1
    regions = refreshed_regions(p, 1 - (1 - u), np.ones_like(p, bool))
    r = regions["reliable"]
    candidates = build_n_candidates(p, pv, regions, ~r, r)
    fn, fp = candidates["n1_fn"], candidates["n1_fp"]
    radius = 5 * min(spacing)
    protect = (
        (distance_transform_edt(~fn, sampling=spacing) <= radius)
        if fn.any()
        else np.zeros_like(fn)
    )
    fg = p >= 0.5
    masks = dict(fg=fg, r=r, fn=fn, fp=fp, protect=protect & r & ~fg)
    ii, pp = map(_global_pairwise_soft_dice, (iv, pv))
    meta = dict(
        image_consistency=ii,
        prompt_consistency=pp,
        quality_score=0.8 * ii + 0.2 * pp,
        empty=not fg.any(),
        volume_mm3=float(fg.sum() * np.prod(spacing)),
        all_views_empty=bool(max(iv.max(), pv.max()) < 0.5),
        radius_mm=radius,
        uncertainty_mean=float(u.mean()),
        otsu=regions["details"],
        **{
            k: int(x.sum())
            for k, x in dict(
                **masks, r_fg=r & fg, r_bg=r & ~fg, u_fg=~r & fg, u_bg=~r & ~fg
            ).items()
        },
    )
    return meta, dict(
        **masks, soft=(0.2 * iv.mean(0) + 0.8 * pv.mean(0)).astype("f4"), u=u
    )


def main(rank, world):
    c = config()
    spec = contract(c)
    key = fingerprint(spec)
    write(CACHE / f"contract_{rank}.json", spec)
    train, test = split()
    torch.manual_seed(42)
    rt = build_runtime(c, EMBED)
    rt.model.eval().requires_grad_(False)
    embeds = [
        load_prompt_embedding(c, p, EMBED, rt.device)
        for p in c["method"]["routing_prompts"]
    ]
    store = TargetVolumeStore(rt.patch_size, cache_size=1)
    for j, case in enumerate(train + test):
        if j % world != rank:
            continue
        path = CACHE / f"{j:03}.npz"
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            old = read(meta_path)
            assert (
                old["key"] == key
                and old["sha256"] == sha(path)
                and old["image_sha"] == sha(case.image_path)
            )
            continue
        start = time.time()
        seed = int(hashlib.sha256(f"42:{case.name[:-7]}".encode()).hexdigest()[:8], 16)
        volume, slicers, geo = store.sliding_window_with_geometry(case, 0.5)

        def predict(emb, **kw):
            return predict_group(rt, store, volume, slicers, geo, emb, True, **kw)

        pv = np.concatenate([predict(e) for e in embeds])
        iv = predict(
            embeds[0], views=StrongViewGenerator(c["method"], seed), view_count=10
        )
        meta, arrays = derive(iv, pv, geo["spacing"], rt.device)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, iv=iv, pv=pv, **arrays)
        tmp.replace(path)
        meta.update(
            key=key,
            sha256=sha(path),
            image_sha=sha(case.image_path),
            case_id=case.name,
            index=j,
            split="train" if j < 101 else "test",
            seed=seed,
            spacing=geo["spacing"],
            roi=[[s.start, s.stop] for s in geo["roi_slicer"]],
            padded=geo["padded_shape"],
            patches=len(slicers),
            seconds=time.time() - start,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        )
        write(meta_path, meta)
        print(
            time.ctime(),
            rank,
            j,
            len(slicers),
            round(meta["seconds"], 2),
            round(meta["peak_mb"]),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int)
    parser.add_argument("world", type=int)
    args = parser.parse_args()
    main(args.rank, args.world)
