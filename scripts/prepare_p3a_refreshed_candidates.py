#!/usr/bin/env python3
"""Build immutable N1--N4 candidate caches without reading any GT labels."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import _case_id
from cue_sfda.engine.p3a_refreshed_supervision import build_n_candidates, n3_supervision, fingerprint, roi_bounds_to_slicer
from cue_sfda.engine.ema_self_training import _write_csv

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,default=ROOT/"configs/p3a_stage2_s1.yaml"); ap.add_argument("--views",type=Path,default=ROOT/"analysis/p3a_refreshed_views"); ap.add_argument("--legacy",type=Path); ap.add_argument("--source-mask-dir",type=Path); ap.add_argument("--output",type=Path,default=ROOT/"analysis/p3a_refreshed_candidates"); ap.add_argument("--min-fn-agreement",type=int,choices=(2,3),default=2);ap.add_argument("--case-list",type=Path,help="Protocol split CSV; only rows with split=fit are processed"); args=ap.parse_args()
    import yaml
    cfg=yaml.safe_load(args.config.read_text()); train,_=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"]); train=sorted(train,key=lambda x:x.name)
    if len(train)!=101: raise ValueError(f"Expected fixed Train101 split, found {len(train)} cases")
    if args.case_list:
        with args.case_list.open(newline="",encoding="utf-8") as f:selected={r["case_id"] for r in csv.DictReader(f) if r.get("split")=="fit"}
        if len(selected)!=81 or not selected.issubset({c.name for c in train}):raise ValueError("Internal Stage2 candidate preparation requires the frozen fitting81 cases")
        train=[c for c in train if c.name in selected]
    source_masks = args.source_mask_dir or args.legacy
    if source_masks is None:
        raise ValueError("--source-mask-dir is required; cancer-task reliability masks are never implicit")
    manifest=json.loads((args.views/"manifest.json").read_text())
    if manifest.get("status")!="complete" or len(manifest.get("completed_cases",[]))!=len(train): raise RuntimeError("P_best shared view cache is incomplete")
    if set(manifest.get("completed_cases",[]))!={case.name for case in train}:raise ValueError("P_best view cache does not exactly cover Train101")
    expected_prompts=list(cfg.get("liver_n1",{}).get("prompts",[]))
    if expected_prompts and manifest.get("contract",{}).get("prompt_order")!=expected_prompts:
        raise ValueError("P_best view cache Prompt order differs from the active Liver task config")
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True); rows=[]
    for case in train:
        cid=_case_id(case.name)
        with np.load(args.views/"probabilities"/f"{cid}.npz",allow_pickle=False) as z:
            p=z["p300"].astype(np.float32); prompts=z["prompt_views"].astype(np.float32); valid=z["valid"].astype(bool); regions={k:z[k].astype(bool) for k in ("valid","reliable","uncertain","uf","ub")}; meta=json.loads(str(z["metadata"].item()))
        if meta.get("case_id")!=case.name or meta.get("contract")!=manifest.get("contract"):
            raise ValueError(f"P3a@300 view cache case/fingerprint mismatch: {case.name}")
        if p.shape!=tuple(meta.get("roi_shape",())) or valid.shape!=p.shape or prompts.shape!=(4,*p.shape):
            raise ValueError(f"P3a@300 view cache array geometry mismatch: {case.name}")
        with np.load(source_masks/f"{cid}.npz",allow_pickle=False) as z:
            oldmeta=json.loads(str(z["metadata"].item())); roi=roi_bounds_to_slicer(meta["roi_slicer"])
            if oldmeta.get("roi_slicer")!=meta["roi_slicer"] or oldmeta.get("padded_shape")!=meta.get("padded_shape"): raise ValueError(f"P0 reliability/source geometry mismatch: {cid}")
            if "mask" in z:
                r0=z["mask"].astype(bool,copy=False)[0][roi]
                u0=~r0
            else:
                r0=z["reliable"].astype(bool,copy=False)[0][roi]
                u0=z["candidate"].astype(bool,copy=False)[0][roi]
            shape=tuple(map(int,oldmeta["padded_shape"]))
        u0 &= valid
        if np.any(r0 & u0) or not np.all((r0 | u0) == valid):
            raise ValueError(f"Liver source R0/U0 do not partition valid ROI: {cid}")
        cands=build_n_candidates(p,prompts,regions,n1_u0=u0,r0=r0,min_fn_agreement=args.min_fn_agreement)
        arrays={k:np.zeros(shape,dtype=bool) for k in cands}
        for key,val in cands.items(): arrays[key][roi]=val
        # Explicit fixed high masks avoid train-time reconstruction or GT access.
        arrays["n1_reliable"]=np.zeros(shape,dtype=bool); arrays["n1_reliable"][roi]=r0
        arrays["n1_uncertain"]=np.zeros(shape,dtype=bool); arrays["n1_uncertain"][roi]=u0
        for k in ("reliable","uncertain","uf","ub","valid"): 
            arrays[f"n2_{k}"]=np.zeros(shape,dtype=bool); arrays[f"n2_{k}"][roi]=regions[k]
        fg,bg=n3_supervision(cands); arrays["n3_fg"]=np.zeros(shape,dtype=bool); arrays["n3_bg"]=np.zeros(shape,dtype=bool); arrays["n3_fg"][roi]=fg; arrays["n3_bg"][roi]=bg
        digest=hashlib.sha256()
        for key in sorted(arrays):digest.update(key.encode());digest.update(arrays[key].tobytes())
        per_key_hash={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in arrays.items()}
        metadata={"case_id":case.name,"roi_slicer":meta["roi_slicer"],"padded_shape":list(shape),"roi_shape":meta["roi_shape"],"spacing":meta.get("spacing"),"views_contract":manifest["contract"],"candidate_schema":"p3a-refreshed-candidates-v1","candidate_algorithm":"historical-s1-consensus-otsu-v1","min_fn_prompt_agreement":args.min_fn_agreement,"min_fp_prompt_agreement":2,"mask_sha256":digest.hexdigest(),"mask_sha256_by_key":per_key_hash,"gt_used":False,"candidates":{k:int(v.sum()) for k,v in cands.items()}}
        path=out/f"{cid}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                old=json.loads(str(z["metadata"].item()))
                cached={key:z[key].astype(bool,copy=False) for key in z.files if key!="metadata"}
            check=hashlib.sha256()
            for key in sorted(cached):check.update(key.encode());check.update(cached[key].tobytes())
            if check.hexdigest()!=old.get("mask_sha256"):raise ValueError(f"Existing candidate mask payload checksum mismatch: {path}")
            if old!=metadata: raise ValueError(f"Existing candidate cache fingerprint mismatch: {path}")
        else:
            tmp=path.with_suffix(f".npz.{os.getpid()}.tmp")
            with tmp.open("wb") as f: np.savez_compressed(f,**arrays,metadata=np.asarray(json.dumps(metadata,sort_keys=True)))
            tmp.replace(path)
        rows.append({"case_id":case.name,**metadata["candidates"]})
    count_keys=list(rows[0])
    count_keys.remove("case_id")
    totals={key:sum(int(row[key]) for row in rows) for key in count_keys}
    case_fingerprints=[]
    for case in train:
        with np.load(out/f"{_case_id(case.name)}.npz",allow_pickle=False) as z: case_fingerprints.append(json.loads(str(z["metadata"].item()))["mask_sha256"])
    payload={"schema":"p3a-refreshed-candidates-v1","expected_train_cases":len(train),"case_count":len(rows),"views_contract":manifest["contract"],"min_fn_prompt_agreement":args.min_fn_agreement,"min_fp_prompt_agreement":2,"totals":totals,"fingerprint":fingerprint({"cases":case_fingerprints,"contract":manifest["contract"],"min_fn_prompt_agreement":args.min_fn_agreement}),"gt_used":False,"status":"complete"}
    manifest_path=out/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=payload:raise ValueError("Existing candidate manifest differs; refusing silent cache replacement")
    selection_path=out/"candidate_selection.csv"
    if selection_path.exists():
        with selection_path.open(newline="",encoding="utf-8") as f: existing=list(csv.DictReader(f))
        if existing!=[{k:str(v) for k,v in row.items()} for row in rows]:raise ValueError("Existing candidate_selection.csv differs; refusing overwrite")
    else:_write_csv(selection_path,rows)
    if not manifest_path.exists():manifest_path.write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))
if __name__=="__main__":main()
