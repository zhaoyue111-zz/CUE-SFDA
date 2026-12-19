#!/usr/bin/env python3
"""Cache bounded, W-best D5 decoder descriptors for Local Dice regions."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from cue_sfda.data import TargetVolumeStore,load_split
from cue_sfda.modeling import build_runtime,load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.engine.local_dice_training import masked_channel_mean

PROMPT="liver cancer"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,default=ROOT/"configs/local_dice_research/base.yaml")
    ap.add_argument("--shared-cache",type=Path,required=True);ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--gpu-id",type=int,default=0)
    ap.add_argument("--limit-cases",type=int);a=ap.parse_args()
    import yaml
    cfg=yaml.safe_load(a.config.read_text());cfg["experiment"]["gpu_id"]=a.gpu_id
    torch.cuda.set_device(a.gpu_id)
    train,_=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"])
    train=sorted(train,key=lambda c:c.name)
    if a.limit_cases is not None:train=train[:a.limit_cases]
    cp_sha=sha(a.checkpoint); shared=json.loads((a.shared_cache/"manifest.json").read_text())
    if shared.get("checkpoint_sha256")!=cp_sha:raise ValueError("W-best/shared cache binding mismatch")
    prompt_cache=a.output.resolve().parent/"prompt_cache";runtime=build_runtime(cfg,prompt_cache)
    payload=torch.load(a.checkpoint,map_location="cpu",weights_only=False);load_lora_state_dict(runtime.model,payload["student_lora_state"])
    emb=load_prompt_embedding(cfg,PROMPT,prompt_cache,runtime.device)
    for p in runtime.model.parameters():p.requires_grad_(False)
    runtime.model.eval();store=TargetVolumeStore(tuple(cfg["data"]["patch_size"]),cache_size=1)
    rng=np.random.default_rng(42);descriptors={"positive":[],"negative":[]};case_names={"positive":[],"negative":[]}
    for case in train:
        path=a.shared_cache/f"{case.name.removesuffix('.nii.gz')}.npz"
        with np.load(path,allow_pickle=False) as z:
            arrays={k:z[k].astype(bool,copy=False) for k in ("reliable_fg","fp")}
        volume,slicers=store.sliding_window(case,float(cfg["train"]["tile_step_size"]))
        selected={}
        for name,key in (("positive","reliable_fg"),("negative","fp")):
            candidates=[i for i,s in enumerate(slicers) if arrays[key][tuple(s)].any()]
            if len(candidates)>8:candidates=sorted(rng.choice(candidates,size=8,replace=False).tolist())
            selected[name]=candidates
        for name,key in (("positive","reliable_fg"),("negative","fp")):
            for ix in selected[name]:
                slicer=slicers[ix]
                mask=torch.from_numpy(np.ascontiguousarray(arrays[key][tuple(slicer)])).to(runtime.device)[None,None]
                image=store.extract_patch(volume,slicer).unsqueeze(0).to(runtime.device)
                with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16,enabled=bool(cfg["model"].get("amp",True))):
                    _,diagnostics=runtime.model.source_model(image,emb,return_features=True)
                    feature=diagnostics["d5_pre_head"][:,0].float()
                    prompt_feature=runtime.model.source_model.project_to_decoder_channels[0](diagnostics["mask_embedding"])
                    prompt_feature=F.normalize(prompt_feature[:,0].float(),dim=1)[0]
                    if tuple(feature.shape[-3:])!=tuple(mask.shape[-3:]):mask=F.adaptive_max_pool3d(mask.float(),feature.shape[-3:])>0
                    value=F.normalize(masked_channel_mean(feature,mask),dim=0)
                    # Channelwise contributions to the native final mask-head einsum.
                    descriptors[name].append(F.normalize(value*prompt_feature,dim=0).cpu().numpy().astype(np.float32))
                case_names[name].append(case.name)
        print(case.name,flush=True)
    if not descriptors["positive"] or not descriptors["negative"]:raise ValueError("W-best bank requires positive and FP-candidate descriptors")
    out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(out.suffix+".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,positive_features=np.stack(descriptors["positive"]),positive_case_names=np.asarray(case_names["positive"]),
                            negative_features=np.stack(descriptors["negative"]),negative_case_names=np.asarray(case_names["negative"]))
    tmp.replace(out)
    manifest={"schema":"voxtell_d5_evidence_bank_v1","checkpoint_sha256":cp_sha,"shared_manifest_sha256":sha(a.shared_cache/"manifest.json"),
              "feature":"normalized channelwise D5 pre-head times projected prompt query; summing channels recovers the native final mask-head einsum logit; canonical prompt=liver cancer",
              "gradient_path":"query D5 descriptor uses current image encoder/decoder and projected prompt query through project_to_decoder_channels LoRA; stored W-best references detached",
              "max_tokens_per_case_class":8,"positive_source":"Local Dice reliable foreground","negative_source":"FN/FP vote+evidence-Otsu FP candidates","gt_used":False,
              "positive_tokens":len(descriptors["positive"]),"negative_tokens":len(descriptors["negative"]),"case_count":len(train)}
    out.with_suffix(".json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":main()
