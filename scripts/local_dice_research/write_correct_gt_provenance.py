#!/usr/bin/env python3
"""Record the corrected tumor-GT run's code, data split, caches, and weights."""
from __future__ import annotations
import argparse,hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=ROOT/"analysis/local_dice_research_20261219_gt_correct/run_provenance.json");a=ap.parse_args()
    cfg=ROOT/"configs/local_dice_research/base.yaml";split=Path("/data/hilab/datasets/WCH_MRI145/DWI/split.json")
    pixel_raw=ROOT/"analysis/local_dice_research_20261219_gt_correct/raw_assets/pixel_cache/manifest.json"
    shared_raw=ROOT/"analysis/local_dice_research_20261219_gt_correct/raw_assets/shared_cache/manifest.json"
    pixel_w=ROOT/"analysis/local_dice_research_20261219_gt_correct/wbest_assets/pixel_cache/manifest.json"
    shared_w=ROOT/"analysis/local_dice_research_20261219_gt_correct/wbest_assets/shared_cache/manifest.json"
    artifacts={"gt_contract":"analysis/local_dice_research_20261219_gt_correct/gt_contract.json",
      "wbest_cache_validation":"analysis/local_dice_research_20261219_gt_correct/wbest_cache_validation.json",
      "stage_w_restore_smoke":"analysis/local_dice_research_20261219_gt_correct/stage_w_restore_smoke.json",
      "B0_restore_smoke":"analysis/local_dice_research_20261219_gt_correct/B0_restore_smoke.json",
      "legacy_reevaluation_summary":"analysis/local_dice_research_20261219_gt_correct/legacy_reevaluation_report/legacy_reevaluation_summary.csv",
      "legacy_reevaluation_per_case":"analysis/local_dice_research_20261219_gt_correct/legacy_reevaluation_report/legacy_reevaluation_per_case.csv",
      "correct_run_summary":"analysis/local_dice_research_20261219_gt_correct/correct_gt_run_summary.csv",
      "correct_run_per_case":"analysis/local_dice_research_20261219_gt_correct/correct_gt_run_per_case.csv"}
    code=["scripts/local_dice_research/train.py","scripts/local_dice_research/prepare_raw_assets.py",
          "scripts/local_dice_research/prepare_wbest_assets.py","scripts/local_dice_research/build_shared_supervision.py",
          "scripts/hierarchical_cross_modal_dice/prepare_training_cache.py","src/cue_sfda/engine/local_dice_training.py",
          "src/cue_sfda/engine/p3a_refreshed_supervision.py"]
    def optional_hash(path):return sha(path) if path.is_file() else None
    stages={}
    for name in ("stage_w","B0"):
        folder=ROOT/"outputs/local_dice_research_20261219_gt_correct"/name
        contract_path=folder/"experiment_contract.json"; summary_path=folder/"training_summary.json"
        checkpoints={}
        for which in ("best.pt","latest.pt"):
            path=folder/"checkpoints"/which
            if path.is_file():checkpoints[which]={"path":str(path.relative_to(ROOT)),"sha256":sha(path)}
        stages[name]={"experiment_contract":json.loads(contract_path.read_text()) if contract_path.is_file() else None,
                      "training_summary":json.loads(summary_path.read_text()) if summary_path.is_file() else None,
                      "checkpoints":checkpoints}
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    result={"schema":"correct-tumor-gt-run-provenance-v1","recorded_at":datetime.now(timezone.utc).isoformat(),
      "git":{"branch":branch,"head":head},"config":{"path":str(cfg.relative_to(ROOT)),"sha256":sha(cfg)},
      "split":{"path":str(split),"sha256":sha(split)},
      "evaluation":{"split":"Validation44","gt_path":"/data/hilab/datasets/WCH_MRI145/DWI/labels","label_value":1},
      "code_files_sha256":{name:sha(ROOT/name) for name in code},
      "raw_probability_manifest_sha256":optional_hash(ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/experiment_manifest.json"),
      "raw_pixel_cache_manifest_sha256":optional_hash(pixel_raw),"raw_shared_cache_manifest_sha256":optional_hash(shared_raw),
      "wbest_pixel_cache_manifest_sha256":optional_hash(pixel_w),"wbest_shared_cache_manifest_sha256":optional_hash(shared_w),
      "result_artifact_sha256":{name:optional_hash(ROOT/path) for name,path in artifacts.items()},
      "stages":stages}
    out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(out)

if __name__=="__main__":main()
