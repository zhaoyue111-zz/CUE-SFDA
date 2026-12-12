#!/usr/bin/env python3
"""Draw a real Train101 case in the shared preprocessed model coordinate frame."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.data.volumes import CaseRecord,TargetVolumeStore
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

A=ROOT/'analysis/hierarchical_dice_self_training';
CASE='0032257210.nii.gz'; IM=Path('/data/hilab/datasets/WCH_MRI145/DWI/images')/CASE; GT=Path('/data/hilab/datasets/WCH_MRI145/DWI/labels')/CASE
def main():
 store=TargetVolumeStore((192,192,192),cache_size=1); vol=store.load(CaseRecord(CASE,IM)).cpu().numpy()[0]
 reader=NibabelIOWithReorient(); label,_=reader.read_seg(str(GT)); image,_=reader.read_images([str(IM)]); _,label,_=crop_to_nonzero(image,label); gt=label[0]>0
 if vol.shape!=gt.shape: raise SystemExit(f'Image and GT geometry mismatch: {vol.shape} vs {gt.shape}')
 z=int(np.argmax(gt.sum(axis=(1,2))))
 prob=np.load(Path('/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/analysis/hierarchical_uncertainty/stage1_image_level/probabilities')/(CASE[:-7]+'.npz'))
 p0=prob['prompt_views'][0,z]
 pe=np.load(A/'pixel_caches/pe_82'/(CASE[:-7]+'.npz')); loc=np.load(A/'pixel_caches/local_selected'/(CASE[:-7]+'.npz'))
 metadata=json.loads(str(loc['metadata'].item())); roi=tuple(slice(int(a),int(b)) for a,b in metadata['roi_slicer']);
 pe_u=1-np.clip(pe['weight'][0][roi],0,1); local_u=1-np.clip(loc['weight'][0][roi],0,1)
 fixed=np.load(Path('/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/hierarchical_dice_self_training/E3/fixed_otsu_masks')/(CASE[:-7]+'.npz'))['mask'][0][roi]
 cand=np.load(Path('/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/hierarchical_dice_self_training/E3/refreshed_candidates')/(CASE[:-7]+'.npz'))
 fn=(cand['n4_fn'][0][roi] if cand['n4_fn'].ndim==4 else cand['n4_fn'][roi]);fp=(cand['n4_fp'][0][roi] if cand['n4_fp'].ndim==4 else cand['n4_fp'][roi])
 plane=vol[z];lo,hi=np.percentile(plane,[1,99]);mri=np.clip((plane-lo)/max(hi-lo,1e-6),0,1)
 reliable=fixed[z]; regions=np.zeros_like(reliable,dtype=np.uint8); regions[reliable]=1;regions[(p0>=.5)&~reliable]=2;regions[(p0<.5)&~reliable]=3
 planes=[mri,gt[z],p0>=.5,pe_u[z],local_u[z],regions,fn[z]|fp[z]]
 names=['MRI (preprocessed)','GT overlay','P0 overlay: liver cancer','PE 2:8 uncertainty','Local 1:5 uncertainty','R green / UF orange / UB blue','N1 candidates (FN red / FP cyan)']
 fig,axs=plt.subplots(1,7,figsize=(20,4),constrained_layout=True)
 for ax,plane,name in zip(axs,planes,names):
  ax.imshow(mri.T,cmap='gray',vmin=0,vmax=1,origin='lower')
  if name.endswith('uncertainty'):
   vmax=max(float(np.quantile(plane,.995)),1e-5); ax.imshow(plane.T,cmap='magma',vmin=0,vmax=vmax,alpha=.85,origin='lower')
  if name=='GT overlay': ax.imshow(plane.T,cmap=plt.cm.colors.ListedColormap(['none','#00e676']),alpha=.75,origin='lower')
  if name.startswith('P0 overlay'): ax.imshow(plane.T,cmap=plt.cm.colors.ListedColormap(['none','#ff1744']),alpha=.75,origin='lower')
  if name.startswith('R green'): ax.imshow(plane.T,cmap=plt.cm.colors.ListedColormap(['none','#00e676','#ff9800','#03a9f4']),vmin=0,vmax=3,alpha=.75,origin='lower')
  if name.startswith('N1 candidates'):
   ax.imshow(fn[z].T,cmap=plt.cm.colors.ListedColormap(['none','#ff1744']),alpha=.75,origin='lower')
   ax.imshow(fp[z].T,cmap=plt.cm.colors.ListedColormap(['none','#00e5ff']),alpha=.75,origin='lower')
  ax.set_title(name,fontsize=9);ax.axis('off')
 fig.suptitle(f'Fig.8 Real Liver Cancer Train101 uncertainty example: {CASE}, preprocessed slice {z}; U=0.2 UII + 0.8 UPP',fontsize=12)
 out=A/'figures';fig.savefig(out/'Fig8_real_uncertainty.png',dpi=240);fig.savefig(out/'Fig8_real_uncertainty.svg');plt.close(fig)
 print(f'Wrote Fig8 for {CASE}, preprocessed shape {vol.shape}, slice {z}.')
if __name__=='__main__':main()
