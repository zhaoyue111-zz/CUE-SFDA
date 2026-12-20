#!/usr/bin/env python3
"""Verify the new tumor GT contract against the historical correct P3a config."""
from __future__ import annotations
import argparse, json
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

ROOT=Path(__file__).resolve().parents[2]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,default=ROOT/"configs/local_dice_research/base.yaml")
    ap.add_argument("--legacy-config",type=Path,default=ROOT/"configs/p3a_stage2_n1.yaml")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--cases",nargs="+",default=["0032500938","0033330770"])
    a=ap.parse_args()
    new=yaml.safe_load(a.config.read_text()); old=yaml.safe_load(a.legacy_config.read_text())
    new_gt=Path(new["evaluation"]["gt_path"]).resolve()
    old_gt=Path(old["p3a_stage2"]["gt_path"]).resolve()
    new_value=int(new["evaluation"]["label_value"]); old_value=int(old["evaluation"]["label_value"])
    if new_gt != old_gt or new_value != old_value or new_value != 1:
        raise ValueError(f"Tumor GT contract differs: new={new_gt}/{new_value}, legacy={old_gt}/{old_value}")
    image_root=Path(new["data"]["image_dir"]).resolve(); reader=NibabelIOWithReorient(); rows=[]
    for cid in a.cases:
        image_path=image_root/f"{cid}.nii.gz"; label_path=new_gt/f"{cid}.nii.gz"
        image,properties=reader.read_images([str(image_path)])
        gt_new,_=reader.read_seg(str(new_gt/f"{cid}.nii.gz"))
        gt_old,_=reader.read_seg(str(old_gt/f"{cid}.nii.gz"))
        if not np.array_equal(gt_new,gt_old): raise AssertionError(f"Legacy/new GT arrays differ: {cid}")
        image_nib=nib.load(str(image_path)); label_nib=nib.load(str(label_path))
        if image.shape != gt_new.shape: raise AssertionError(f"Reader array geometry differs: {cid}")
        if tuple(image_nib.shape) != tuple(label_nib.shape) or not np.allclose(image_nib.affine,label_nib.affine,atol=1e-5):
            raise AssertionError(f"NIfTI image/label geometry differs: {cid}")
        liver,_=reader.read_seg(str(Path(new_gt).parent/"liver"/f"{cid}.nii.gz"))
        rows.append({"case_id":cid,"image_shape_reoriented":list(image.shape),"spacing":list(map(float,properties["spacing"])),
                     "gt_path":str(label_path),"label_value":new_value,"tumor_voxels":int((gt_new==new_value).sum()),
                     "liver_voxels":int((liver==1).sum()),"tumor_and_liver_masks_equal":bool(np.array_equal(gt_new==new_value,liver==1)),
                     "legacy_and_new_gt_identical":True,"image_label_affine_equal":True})
    report={"schema":"local-dice-correct-tumor-gt-contract-v1","new_config":str(a.config.resolve()),
            "legacy_correct_config":str(a.legacy_config.resolve()),"gt_path":str(new_gt),"label_value":new_value,
            "cases":rows}
    out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
