#!/usr/bin/env python3
"""Audit the frozen Liver Cancer multiview cache contract."""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities")
    ap.add_argument("--out",type=Path,default=ROOT/"analysis/hierarchical_cross_modal_dice/runtime/cache_audit.json")
    args=ap.parse_args();files=sorted(args.cache.glob("*.npz"));rows=[];spacing=Counter();shapes=Counter();dtypes=Counter();duplicate_counts=Counter()
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            o=z["original"].astype(np.float32,copy=False);o=o[0] if o.ndim==4 else o
            iv=z["image_views"];pv=z["prompt_views"];md=json.loads(str(z["metadata"].item()))
            if iv.shape[1:]!=o.shape or pv.shape[1:]!=o.shape:raise ValueError(f"unaligned cache {path}")
            div=[i for i in range(len(iv)) if np.array_equal(iv[i],o)]
            dpv=[i for i in range(len(pv)) if np.array_equal(pv[i],o)]
            piv=[(i,j) for i in range(len(iv)) for j in range(i+1,len(iv)) if np.array_equal(iv[i],iv[j])]
            ppv=[(i,j) for i in range(len(pv)) for j in range(i+1,len(pv)) if np.array_equal(pv[i],pv[j])]
            duplicate_counts[(tuple(div),tuple(dpv),tuple(piv),tuple(ppv))]+=1
            spacing[tuple(float(x) for x in md["spacing"])]+=1;shapes[o.shape]+=1
            dtypes[(str(o.dtype),str(iv.dtype),str(pv.dtype))]+=1
            rows.append({"case_id":path.stem,"roi_shape":list(o.shape),"padded_shape":md["padded_shape"],"roi_slicer":md["roi_slicer"],
                         "spacing":md["spacing"],"image_views":len(iv),"prompt_views":len(pv),"prompts":md["prompts"],
                         "original_duplicate_image_indices":div,"original_duplicate_prompt_indices":dpv,
                         "image_internal_duplicate_pairs":piv,"prompt_internal_duplicate_pairs":ppv,
                         "finite":bool(np.isfinite(o).all() and np.isfinite(iv).all() and np.isfinite(pv).all())})
    payload={"task":"Liver Cancer only","case_count":len(files),"cache":str(args.cache.resolve()),
             "compressed_bytes":sum(p.stat().st_size for p in files),"image_view_counts":dict(Counter(r["image_views"] for r in rows)),
             "prompt_view_counts":dict(Counter(r["prompt_views"] for r in rows)),"dtype_patterns":{str(k):v for k,v in dtypes.items()},
             "roi_shape_pattern_count":len(shapes),"spacing_pattern_count":len(spacing),
             "spacing_zyx_counts":[{"spacing":list(k),"cases":v} for k,v in spacing.most_common()],
             "duplicate_patterns":[{"pattern":str(k),"cases":v} for k,v in duplicate_counts.items()],
             "standard_prompt_is_prompt_view_0_all_cases":all(0 in r["original_duplicate_prompt_indices"] for r in rows),
             "image_views_include_original_by_metadata":False,
             "incidental_image_arrays_equal_original_cases":sum(bool(r["original_duplicate_image_indices"]) for r in rows),
             "all_spatially_aligned_and_finite":all(r["finite"] for r in rows),"per_case":rows}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({k:payload[k] for k in ("case_count","image_view_counts","prompt_view_counts","standard_prompt_is_prompt_view_0_all_cases","image_views_include_original_by_metadata","incidental_image_arrays_equal_original_cases","all_spatially_aligned_and_finite")},indent=2))
if __name__=="__main__":main()
