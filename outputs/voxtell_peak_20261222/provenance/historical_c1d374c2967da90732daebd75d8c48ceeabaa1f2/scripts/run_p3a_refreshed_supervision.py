#!/usr/bin/env python3
"""Run one N1--N4 continuation from the shared immutable P3a@300 checkpoint."""
from __future__ import annotations
import argparse,csv,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import torch
from cue_sfda.config import load_config,validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import PROMPTS,run_p3a_stage2
from cue_sfda.engine.p3a_refreshed_supervision import (
    sha256_file, validate_p3a300_checkpoint_payload, validate_refreshed_cache_binding,
    validate_train_test_split,
)
from cue_sfda.modeling import build_runtime,load_prompt_embedding
from cue_sfda.utils import configure_logging,seed_everything

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);ap.add_argument("--method",choices=("N1","N2","N3","N4"),required=True);ap.add_argument("--gpu-id",type=int,required=True);ap.add_argument("--checkpoint",type=Path);ap.add_argument("--output-dir",type=Path);a=ap.parse_args()
 cfg=load_config(a.config);cfg["experiment"]["gpu_id"]=a.gpu_id
 if a.checkpoint:cfg["p3a_stage2"]["base_checkpoint"]=str(a.checkpoint)
 if a.output_dir:cfg["experiment"]["output_dir"]=str(a.output_dir)
 validate_config(cfg);out=Path(cfg["experiment"]["output_dir"]).expanduser();out=out if out.is_absolute() else ROOT/out;out=out.resolve()
 baseline_path=ROOT/"outputs/p3a_stage2_low_confidence/baseline_iteration_000300/baseline_audit.json"
 train,test=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"])
 train_names,test_names=validate_train_test_split(train,test)
 checkpoint=Path(cfg["p3a_stage2"]["base_checkpoint"]).expanduser();checkpoint=checkpoint if checkpoint.is_absolute() else ROOT/checkpoint
 candidate_dir=Path(cfg["p3a_stage2"]["refreshed_candidate_dir"]).expanduser();candidate_dir=candidate_dir if candidate_dir.is_absolute() else ROOT/candidate_dir
 views_dir=Path(cfg["p3a_stage2"]["refreshed_view_cache_dir"]).expanduser();views_dir=views_dir if views_dir.is_absolute() else ROOT/views_dir
 candidate_manifest=json.loads((candidate_dir/"manifest.json").read_text())
 views_manifest=json.loads((views_dir/"manifest.json").read_text())
 checkpoint_payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
 base_iteration=int(checkpoint_payload.get("iteration",-1))
 validate_p3a300_checkpoint_payload(checkpoint_payload,expected_iteration=base_iteration)
 del checkpoint_payload
 if base_iteration==300:
  if not baseline_path.is_file():raise FileNotFoundError(f"Fresh P3a baseline audit required: {baseline_path}")
  baseline=json.loads(baseline_path.read_text())
  if int(baseline.get("checkpoint_iteration",-1))!=300:raise ValueError("Expected baseline checkpoint iteration 300")
 checkpoint_sha=sha256_file(checkpoint)
 validate_refreshed_cache_binding(checkpoint_sha,candidate_manifest,views_manifest,train_names)
 selection_path=candidate_dir/"candidate_selection.csv"
 with selection_path.open(newline="",encoding="utf-8") as f: candidate_names={row["case_id"] for row in csv.DictReader(f)}
 if candidate_names!=set(train_names):raise ValueError("Candidate selection cases differ from Train101 split")
 missing_candidate=[name for name in train_names if not (candidate_dir/f"{name[:-7] if name.lower().endswith('.nii.gz') else Path(name).stem}.npz").is_file()]
 if missing_candidate:raise FileNotFoundError(f"Candidate cache is missing Train101 cases: {missing_candidate[:5]}")
 seed_everything(int(cfg["experiment"]["seed"]))
 prompt_cache=ROOT/"analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
 alternate={p:load_prompt_embedding(cfg,p,prompt_cache,torch.device(f"cuda:{a.gpu_id}")) for p in PROMPTS[1:]}
 runtime=build_runtime(cfg,prompt_cache);runtime.stage2_prompt_embeddings=alternate
 cfg["p3a_stage2"]["method"]=a.method
 max_new=int(cfg["p3a_stage2"].get("max_new_iterations",300))
 cfg["p3a_stage2"]["full_training_iterations"]=base_iteration
 cfg["p3a_stage2"]["total_global_iteration"]=base_iteration+max_new
 config_json=json.dumps(cfg,indent=2,sort_keys=True)
 contract={"method":a.method,"base_checkpoint":str(checkpoint.resolve()),"base_checkpoint_iteration":base_iteration,"base_checkpoint_sha256":sha256_file(checkpoint),"config_sha256":hashlib.sha256(json.dumps(cfg,indent=2,sort_keys=True).encode()).hexdigest(),"global_iteration_start":base_iteration,"global_iteration_end":base_iteration+max_new,"candidate_cache":str(candidate_dir.resolve()),"candidate_cache_fingerprint":candidate_manifest.get("fingerprint"),"views_contract":candidate_manifest.get("views_contract"),"gt_used_for_training_decisions":False,"history_rng_missing":["python","numpy","torch","cuda"]}
 cp=out/"experiment_contract.json"
 out.mkdir(parents=True,exist_ok=True);logger=configure_logging(out)
 if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError("Existing experiment contract mismatch; refusing to overwrite")
 if not cp.exists() and any((out/"checkpoints").glob("iteration_*.pt")):raise ValueError("Found checkpoint files without an experiment contract; refusing ambiguous resume")
 resolved=out/"resolved_config.json"
 if resolved.exists() and json.loads(resolved.read_text())!=cfg:raise ValueError("Existing resolved config mismatch; refusing to overwrite")
 resolved.write_text(config_json,encoding="utf-8")
 candidate_selection=candidate_dir/"candidate_selection.csv"
 if candidate_selection.is_file():
  output_selection=out/"candidate_selection.csv"
  if output_selection.exists() and output_selection.read_bytes()!=candidate_selection.read_bytes():raise ValueError("Existing candidate_selection.csv differs from immutable candidate cache")
  if not output_selection.exists():shutil.copy2(candidate_selection,output_selection)
 cp.write_text(json.dumps(contract,indent=2),encoding="utf-8")
 report=run_p3a_stage2(cfg,runtime,train,test,a.method,out,logger);logger.info("Completed %s: %s",a.method,json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
