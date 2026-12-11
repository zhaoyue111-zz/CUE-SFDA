#!/usr/bin/env python3
"""Case-macro reliability/coverage curves for PE and selected Dice maps."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from cue_sfda.data import CaseRecord, TargetVolumeStore
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from run_pointwise import components, entropy

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities")
    ap.add_argument("--image-dir",type=Path,default=Path("/data/hilab/datasets/WCH_MRI145/DWI/images"))
    ap.add_argument("--gt-dir",type=Path,default=Path("/data/hilab/datasets/WCH_MRI145/DWI/labels"))
    ap.add_argument("--out",type=Path,default=ROOT/"analysis/hierarchical_cross_modal_dice/region_audit/reliability_coverage.csv")
    ap.add_argument("--gpu-id",type=int,default=0);ap.add_argument("--limit-cases",type=int);ap.add_argument("--patch-size",type=int,nargs=3,default=(192,192,192));ap.add_argument("--tile-step-size",type=float,default=.5);ap.add_argument("--minimum-foreground-voxels",type=int,default=8);args=ap.parse_args()
    device=torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu");reader=NibabelIOWithReorient();store=TargetVolumeStore(tuple(args.patch_size),cache_size=1);rows=[];patch_rows=[]
    coverages=np.arange(.1,1.01,.1)
    files=sorted(args.cache.glob("*.npz"));files=files[:args.limit_cases] if args.limit_cases else files
    for n,path in enumerate(files,1):
        cid=path.stem
        with np.load(path,allow_pickle=False) as z:
            p=z["original"].astype(np.float32);p=p[0] if p.ndim==4 else p
            iv=z["image_views"].astype(np.float32);pv=z["prompt_views"].astype(np.float32)
            metadata=json.loads(str(z["metadata"].item()))
        image,_=reader.read_images([str(args.image_dir/f"{cid}.nii.gz")]);gt0,_=reader.read_seg(str(args.gt_dir/f"{cid}.nii.gz"));gt0=gt0[0] if gt0.ndim==4 else gt0
        _,_,bbox=crop_to_nonzero(image,None);sl=tuple(slice(int(x[0]),int(x[1])) for x in bbox);gt=gt0[sl]>0
        if gt.shape!=p.shape:raise ValueError(f"Geometry mismatch for {cid}")
        case=CaseRecord(name=f"{cid}.nii.gz",image_path=args.image_dir/f"{cid}.nii.gz")
        _,slicers,geometry=store.sliding_window_with_geometry(case,args.tile_step_size)
        geometry_roi=[[int(s.start),int(s.stop)] for s in geometry["roi_slicer"]]
        if list(geometry["padded_shape"])!=list(metadata["padded_shape"]) or geometry_roi!=metadata["roi_slicer"]:
            raise ValueError(f"Patch gate/cache geometry mismatch for {cid}")
        pred=p>=.5;correct=pred==gt;ti=torch.as_tensor(iv,device=device);tt=torch.as_tensor(pv,device=device);t0=torch.as_tensor(p,device=device)
        pe=.5*entropy(ti.mean(0))+.5*entropy(tt.mean(0));c=components(ti,tt,t0,"classaware",1,1e-6,2);s=components(ti,tt,t0,"symmetric",1,1e-6,2)
        maps={"PE_equal":pe.detach().cpu().numpy(),"H3_classaware_equal":(.5*c["II"]+.5*c["TT"]).detach().cpu().numpy(),
              "H3_classaware_cross_0.2_0.4_0.4":(.2*c["II"]+.4*c["TT"]+.4*c["IT"]).detach().cpu().numpy(),
              "H4_symmetric_equal":(.5*s["II"]+.5*s["TT"]).detach().cpu().numpy()}
        for name,u in maps.items():
            flat=u.ravel();truth=correct.ravel();order=np.argsort(flat,kind="stable");prefix=np.cumsum(truth[order],dtype=np.int64)
            for coverage in coverages:
                count=max(1,int(np.ceil(len(flat)*coverage)));acc=float(prefix[count-1]/count)
                tp_total=int((pred & gt).sum())
                rows.append({"case_id":cid,"metric":name,"coverage":float(coverage),"retained_voxels":count,"correctness":acc,
                             "error_fraction":1-acc,"retained_tp_fraction":float(np.sum((pred & gt).ravel()[order[:count]])/tp_total) if tp_total else np.nan,
                             "case_has_true_positive":bool(tp_total)})
            reliable=np.zeros_like(pred)
            for region in (pred,~pred):
                threshold,status=otsu_threshold(u[region])
                if threshold is not None and status=="otsu":reliable|=region&(u<=threshold)
            padded_p=np.zeros(metadata["padded_shape"],dtype=bool);padded_r=np.zeros(metadata["padded_shape"],dtype=bool)
            roi=tuple(slice(int(a),int(b)) for a,b in metadata["roi_slicer"]);padded_p[roi]=pred;padded_r[roi]=reliable
            raw_pass=reliable_pass=0
            for slicer in slicers:
                raw_count=int(padded_p[slicer].sum());reliable_count=int((padded_p[slicer]&padded_r[slicer]).sum())
                raw_pass+=raw_count>=args.minimum_foreground_voxels
                reliable_pass+=raw_count>=args.minimum_foreground_voxels and reliable_count>=args.minimum_foreground_voxels
            patch_rows.append({"case_id":cid,"metric":name,"patches":len(slicers),"raw_prediction_gate_pass":raw_pass,
                               "reliable_foreground_gate_pass":reliable_pass,"raw_gate_pass_fraction":raw_pass/max(len(slicers),1),
                               "stage2_source_reliable_gate_pass_fraction":reliable_pass/max(len(slicers),1),
                               "gate":"source P0 approximation; Stage2 teacher predictions may change during training"})
        if n%10==0:print(f"{n}/{len(files)} cases",flush=True)
    frame=pd.DataFrame(rows);summary=frame.groupby(["metric","coverage"],as_index=False).agg(case_macro_correctness=("correctness","mean"),case_macro_error_fraction=("error_fraction","mean"),case_macro_tp_retention=("retained_tp_fraction","mean"),tp_valid_cases=("case_has_true_positive","sum"),cases=("case_id","nunique"))
    args.out.parent.mkdir(parents=True,exist_ok=True);summary.to_csv(args.out,index=False)
    frame.to_csv(args.out.with_name("reliability_coverage_per_case.csv"),index=False)
    patch=pd.DataFrame(patch_rows);patch.to_csv(args.out.with_name("patch_gate_estimate_per_case.csv"),index=False)
    patch.groupby("metric",as_index=False).agg(cases=("case_id","nunique"),patches=("patches","sum"),raw_prediction_gate_pass=("raw_prediction_gate_pass","sum"),reliable_foreground_gate_pass=("reliable_foreground_gate_pass","sum"),raw_gate_pass_fraction=("raw_gate_pass_fraction","mean"),stage2_source_reliable_gate_pass_fraction=("stage2_source_reliable_gate_pass_fraction","mean")).to_csv(args.out.with_name("patch_gate_estimate_summary.csv"),index=False)
    print(summary.to_string(index=False))
if __name__=="__main__":main()
