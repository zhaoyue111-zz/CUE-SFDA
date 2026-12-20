#!/usr/bin/env python3
"""Numerical/theoretical validation and Figures 1--2 for HCDC."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.benchmark.hcdc import (
    aggregate_pointwise_pair,
    global_pairwise_square_dice,
    local_pair_consistency,
    pointwise_pair_consistency,
)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def curves_and_validation(out: Path) -> list[dict]:
    epsilons = [1e-8, 1e-6, 1e-4, 1e-2]
    ps = [0.0, 0.01, 0.1, 0.5, 0.95, 1.0]
    q = np.linspace(0, 1, 10001, dtype=np.float64)
    rows = []
    for p in ps:
        for eps in epsilons:
            definitions = {
                "linear_no_eps": np.divide(2*p*q, p+q, out=np.zeros_like(q), where=(p+q)!=0),
                "square_no_eps": np.divide(2*p*q, p*p+q*q, out=np.ones_like(q), where=(p*p+q*q)!=0),
                "A_denominator_eps": 2*p*q/(p*p+q*q+eps),
                "B_symmetric_eps": (2*p*q+eps)/(p*p+q*q+eps),
            }
            expected = {
                "linear_no_eps": 1.0 if p > 0 else 0.0,
                "square_no_eps": p,
                "A_denominator_eps": min(1.0, np.sqrt(p*p+eps)) if p > 0 else 0.0,
                "B_symmetric_eps": p,
            }
            for name, values in definitions.items():
                idx = int(np.nanargmax(values))
                rows.append({
                    "definition": name, "p": p, "epsilon": eps,
                    "numeric_argmax_q": float(q[idx]), "expected_argmax_q": float(expected[name]),
                    "argmax_abs_error": abs(float(q[idx])-float(expected[name])),
                    "max_similarity": float(values[idx]),
                    "similarity_at_q_equal_p": float(np.interp(p, q, values)),
                    "finite": bool(np.isfinite(values).all()),
                    "bounded_0_1": bool(np.all((values >= -1e-12) & (values <= 1+1e-12))),
                })
    atomic_csv(out / "theory_validation.csv", rows)
    return rows


def epsilon_sensitivity(out: Path) -> None:
    rng = np.random.default_rng(20261209)
    pairs = rng.random((250000, 2))
    baseline = 2*pairs[:,0]*pairs[:,1]/np.maximum(pairs[:,0]**2+pairs[:,1]**2, 1e-300)
    order0 = np.argsort(baseline, kind="stable")
    rows=[]
    for eps in [1e-8,1e-6,1e-4,1e-2]:
        a=2*pairs[:,0]*pairs[:,1]/(pairs[:,0]**2+pairs[:,1]**2+eps)
        b=(2*pairs[:,0]*pairs[:,1]+eps)/(pairs[:,0]**2+pairs[:,1]**2+eps)
        for name,values in (("A_denominator_eps",a),("B_symmetric_eps",b)):
            # Adjacent inversions in the baseline ordering are a conservative,
            # directly reproducible demonstration that value/ranking invariance
            # does not follow from argmax invariance.
            ordered=values[order0]
            rows.append({"definition":name,"epsilon":eps,
                         "mean_absolute_value_change":float(np.mean(np.abs(values-baseline))),
                         "max_absolute_value_change":float(np.max(np.abs(values-baseline))),
                         "adjacent_baseline_order_inversions":int(np.sum(np.diff(ordered)<0)),
                         "sample_pairs":len(pairs)})
    atomic_csv(out/"epsilon_sensitivity.csv",rows)


def equivalence(out: Path, cache: Path, max_real_cases: int = 5) -> None:
    rows=[]
    rng=np.random.default_rng(17)
    examples=[("random_tensor",rng.random((7,8,9)),rng.random((7,8,9)))]
    a=np.zeros((5,5));b=np.zeros((5,5));a[1:4,1:4]=.9;b[2:5,1:4]=.75
    examples.append(("constructed_5x5",a,b))
    for name,p,q in examples:
        for eps in (0.0,1e-8,1e-6,1e-4,1e-2):
            direct,reconstructed=aggregate_pointwise_pair(p,q,eps)
            rows.append({"source":name,"case_id":"","pair":"0-1","epsilon_global":eps,
                         "direct_global_dice":direct,"weighted_pointwise_dice":reconstructed,
                         "absolute_error":abs(direct-reconstructed),"voxels":p.size})
    for path in sorted(cache.glob("*.npz"))[:max_real_cases]:
        with np.load(path,allow_pickle=False) as z:
            iv=z["image_views"].astype(np.float64,copy=False)
            pv=z["prompt_views"].astype(np.float64,copy=False)
            for group,views in (("image",iv),("prompt",pv)):
                p,q=views[0],views[1]
                for eps in (0.0,1e-6):
                    direct,reconstructed=aggregate_pointwise_pair(p,q,eps)
                    rows.append({"source":"real_"+group,"case_id":path.stem,"pair":"0-1","epsilon_global":eps,
                                 "direct_global_dice":direct,"weighted_pointwise_dice":reconstructed,
                                 "absolute_error":abs(direct-reconstructed),"voxels":p.size})
    atomic_csv(out/"global_local_equivalence.csv",rows)


def figures(out: Path) -> None:
    figdir=out.parent/"figures";figdir.mkdir(parents=True,exist_ok=True)
    p=np.zeros((5,5),np.float32);q=np.zeros((5,5),np.float32)
    p[1:4,1:4]=np.array([[.2,.5,.8],[.4,.9,.7],[.1,.6,.95]])
    q[1:4,1:4]=np.array([[.1,.55,.7],[.3,.85,.8],[.2,.5,.9]])
    point=pointwise_pair_consistency(p,q,"fg",epsilon=1e-6)
    local3=local_pair_consistency(p,q,"fg",kernel_size=3,epsilon=1e-6)
    local5=local_pair_consistency(p,q,"fg",kernel_size=5,epsilon=1e-6)
    global_dice=global_pairwise_square_dice(np.stack([p,q]),epsilon=1e-6)
    fig,axes=plt.subplots(1,5,figsize=(15,3),constrained_layout=True)
    titles=["Prediction p","Prediction q","Point-wise Dice","3×3 Local Dice","5×5 Local Dice"]
    for ax,data,title in zip(axes,[p,q,point,local3,local5],titles):
        im=ax.imshow(data,vmin=0,vmax=1,cmap="viridis");ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
        for y in range(5):
            for x in range(5):ax.text(x,y,f"{data[y,x]:.2f}",ha="center",va="center",fontsize=6,color="white" if data[y,x]<.45 else "black")
    fig.suptitle(f"Global squared-denominator Soft Dice = {global_dice:.6f}")
    fig.colorbar(im,ax=axes,shrink=.75)
    for ext in ("png","svg"):fig.savefig(figdir/f"fig1_global_to_local.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)

    qline=np.linspace(0,1,1001);pfix=[.01,.1,.5,.95];eps=1e-2
    fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    names=["Linear Dice","Square Dice","A: denominator ε","B: symmetric ε"]
    funcs=[lambda p,q:np.divide(2*p*q,p+q,out=np.zeros_like(q),where=(p+q)!=0),
           lambda p,q:np.divide(2*p*q,p*p+q*q,out=np.ones_like(q),where=(p*p+q*q)!=0),
           lambda p,q:2*p*q/(p*p+q*q+eps),lambda p,q:(2*p*q+eps)/(p*p+q*q+eps)]
    for col,(name,fn) in enumerate(zip(names,funcs)):
        for p0 in pfix:axes[0,col].plot(qline,fn(p0,qline),label=f"p={p0:g}")
        axes[0,col].set(title=name,xlabel="q",ylabel="similarity",ylim=(-.02,1.02));axes[0,col].grid(alpha=.2)
        grid=np.linspace(0,1,301);pp,qq=np.meshgrid(grid,grid,indexing="ij");heat=fn(pp,qq)
        im=axes[1,col].imshow(heat,origin="lower",extent=(0,1,0,1),vmin=0,vmax=1,cmap="viridis",aspect="auto")
        axes[1,col].plot([0,1],[0,1],"w--",lw=.8);axes[1,col].set(xlabel="q",ylabel="p")
    axes[0,0].legend(fontsize=7)
    fig.suptitle(f"Epsilon theory comparison (ε={eps:g}); dashed heatmap diagonal is p=q")
    fig.colorbar(im,ax=axes[1],shrink=.75)
    for ext in ("png","svg"):fig.savefig(figdir/f"fig2_epsilon_theory.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)


def report(out: Path, rows: list[dict]) -> None:
    max_error=max(float(r["argmax_abs_error"]) for r in rows)
    eq=list(csv.DictReader((out/"global_local_equivalence.csv").open()))
    max_eq=max(float(r["absolute_error"]) for r in eq)
    text=f"""# HCDC theory and numerical validation

## Scope

These are established Soft Dice properties applied to aligned probability views; they are not claimed as a new mathematical theorem.  The proposed research contribution, if supported, must come from the hierarchical use and empirical evidence.

## Definitions and optima

For fixed `p>0`, `d_linear=2pq/(p+q)` has derivative `2p²/(p+q)²>0`; it is monotone in `q`, so its maximum on `[0,1]` is at `q=1`, not generally at `q=p`.

For `d_square=2pq/(p²+q²)`, `(p-q)²>=0` implies `2pq<=p²+q²`, hence `0<=d_square<=1`, with equality 1 at `p=q` when the denominator is nonzero.

For `d_A=2pq/(p²+q²+epsilon)`, differentiating in `q` gives an interior maximum at `sqrt(p²+epsilon)`, clipped to 1.  Thus denominator-only smoothing shifts the optimum.  For `d_B=(2pq+epsilon)/(p²+q²+epsilon)=1-(p-q)²/(p²+q²+epsilon)`, every positive epsilon preserves the unique optimum `q=p`; it also defines `d_B(0,0)=1`.

The numerical grid checks epsilons `1e-8, 1e-6, 1e-4, 1e-2`; maximum argmax discretization error was {max_error:.3g}.  Preserving the optimum location does **not** preserve numeric values or rankings across different `(p,q)` pairs; see `epsilon_sensitivity.csv`.

## Global/local link

Without smoothing, pair-specific weights `w_v=p_v²+q_v²` give `D_global=sum(w_v*C_v)/sum(w_v)`.  For global smoothing epsilon, assigning `epsilon_v=epsilon_global/N` gives `w_v=p_v²+q_v²+epsilon_v` and recovers a single global epsilon exactly.  A plain spatial average of the already pair-averaged consistency map is not this aggregation.

The random, constructed 5×5, and real-cache checks in `global_local_equivalence.csv` have maximum absolute error {max_eq:.3g}.  Kernel `1×1×1` equality is also unit-tested.  A whole-volume local window has the same pair formula as Global Dice when its support and smoothing convention match; boundary-centered output locations are not all whole-volume windows, so code should compute Global Dice directly for that endpoint.

## Important failure mode

All-empty views are perfectly consistent under symmetric smoothing, although a lesion case may be completely wrong.  Image-level use therefore retains an empty-aware gate; voxel-level detection cannot infer a missed lesion outside all view foregrounds from consistency alone.
"""
    (out/"THEORY.md").write_text(text,encoding="utf-8")


def main() -> None:
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=ROOT/"analysis/hierarchical_cross_modal_dice/theory")
    ap.add_argument("--cache",type=Path,default=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities")
    ap.add_argument("--real-cases",type=int,default=5);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=curves_and_validation(args.out);epsilon_sensitivity(args.out);equivalence(args.out,args.cache,args.real_cases);figures(args.out);report(args.out,rows)
    manifest={"status":"complete","real_cases":args.real_cases,"cache":str(args.cache.resolve()),"seed":20261209}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Wrote theory validation to {args.out}")


if __name__ == "__main__": main()
