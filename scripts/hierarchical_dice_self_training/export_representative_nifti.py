#!/usr/bin/env python3
"""Export aligned real-case uncertainty/region/candidate NIfTIs for Fig.8."""
from pathlib import Path
import json
import sys
import numpy as np
import nibabel as nib
from nibabel.orientations import io_orientation,axcodes2ornt,ornt_transform
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

ROOT=Path(__file__).resolve().parents[2];A=ROOT/'analysis/hierarchical_dice_self_training';sys.path.insert(0,str(ROOT/'src'))
CASE='0032257210.nii.gz';STEM=CASE[:-7]
IMAGE=Path('/data/hilab/datasets/WCH_MRI145/DWI/images')/CASE;LABEL=Path('/data/hilab/datasets/WCH_MRI145/DWI/labels')/CASE

def to_original_orientation(volume,properties,out):
    ns=properties['nibabel_stuff']; image=nib.Nifti1Image(np.asarray(volume,dtype=np.float32).transpose(2,1,0),ns['reoriented_affine'])
    from_canonical=ornt_transform(axcodes2ornt('RAS'),io_orientation(ns['original_affine']))
    restored=image.as_reoriented(from_canonical);out.parent.mkdir(parents=True,exist_ok=True);nib.save(restored,str(out))

def main():
    reader=NibabelIOWithReorient();image,properties=reader.read_images([str(IMAGE)]);label,_=reader.read_seg(str(LABEL))
    crop,_,bbox=crop_to_nonzero(image,None);bbox_slices=tuple(slice(int(x[0]),int(x[1])) for x in bbox)
    source=np.load(Path('/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/analysis/hierarchical_uncertainty/stage1_image_level/probabilities')/(STEM+'.npz'))
    p0=source['prompt_views'][0]
    pe=np.load(A/'pixel_caches/pe_82'/(STEM+'.npz'));local=np.load(A/'pixel_caches/local_selected'/(STEM+'.npz'))
    meta=json.loads(str(local['metadata'].item()));roi=tuple(slice(int(x[0]),int(x[1])) for x in meta['roi_slicer'])
    pe_u=1-np.clip(pe['weight'][0][roi],0,1);local_u=1-np.clip(local['weight'][0][roi],0,1)
    reliable=np.load(ROOT/'outputs/hierarchical_dice_self_training/E3/fixed_otsu_masks'/(STEM+'.npz'))['mask'][0][roi]
    fnfp=np.load(ROOT/'outputs/hierarchical_dice_self_training/E3/refreshed_candidates'/(STEM+'.npz'))
    fn=fnfp['n4_fn'][roi];fp=fnfp['n4_fp'][roi];pred_fg=p0>=.5
    regions={'R_reliable':reliable,'UF_low_confidence_foreground':pred_fg&~reliable,'UB_low_confidence_background':~pred_fg&~reliable,'P0_prediction':pred_fg,'N1_FN_candidates':fn,'N1_FP_candidates':fp}
    arrays={'PE_2_8_uncertainty':pe_u,'Local_1_5_uncertainty':local_u,**regions}
    outdir=A/'representative_nifti'/STEM;outdir.mkdir(parents=True,exist_ok=True)
    for name,roi_array in arrays.items():
        full=np.zeros(image.shape[1:],dtype=np.float32);full[bbox_slices]=np.asarray(roi_array,dtype=np.float32)
        path=outdir/f'{name}.nii.gz';to_original_orientation(full,properties,path)
        check=nib.load(str(path));original=nib.load(str(IMAGE))
        if check.shape!=original.shape or not np.allclose(check.affine,original.affine,atol=1e-5):raise RuntimeError(f'Geometry mismatch: {path}')
    print(f'Exported {len(arrays)} original-space NIfTIs for {CASE}; restored geometry {nib.load(str(outdir/"Local_1_5_uncertainty.nii.gz")).shape}.')
if __name__=='__main__':main()
