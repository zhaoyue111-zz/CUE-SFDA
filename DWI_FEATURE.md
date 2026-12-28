# DWI local relative feature round

The new groups reuse the immutable Train101/Validation44 route, raw VoxTell source, P pair cache, prompt set, augmentations, Local Dice/Pairwise Dice objective, EMA and optimizer settings. `DWI_Split_Feature` adds Train-calibrated local feature region loss on low quality cases. `DWI_Split_Feature_Conflict` uses the same cache and loss and removes positive feature candidates from low quality reliable-background supervision only.

The offline head uses reliable P cores from high quality Train cases and reliable-background voxels in their 12 mm neighborhood. It reads the two finest spatial VoxTell encoder skip levels, subtracts the nearby reliable-background mean, balances samples by case and class, and calibrates scores with leave-one-case-out Train scores. Local feature means are computed in eight-channel blocks with FP32 arithmetic and stored as FP16 on CUDA to bound peak memory on 10 GiB GPUs. The strong positive threshold is the maximum of the two class Q75 scores; the strong negative threshold is the minimum of the two class Q25 scores. The interval between them, plus unstable or raw-prompt-ineligible voxels, remains uncertain. Frozen raw `liver` and `whole liver` predictions define candidate support; no liver or tumor GT enters feature construction. The score is a ranking signal, not a probability.

Prompt embeddings are read from the existing shared frozen cache at `outputs/voxtell_dwi_empty_insert_20261227/assets/hcc/empty_insert_pairs/prompt_cache`; the builder seals each prompt file hash into its feature manifest and does not copy the embeddings.

## Pretraining asset and diagnostic commands

Run feature asset construction only after the frozen raw supervision, raw views, P pair cache and route are complete:

```bash
python scripts/voxtell_dual/dwi_feature_assets.py --config configs/voxtell_dual/dwi_feature.yaml --gpu 0
```

The builder seals `outputs/voxtell_dwi_feature_20261228/assets/hcc/local_relative_features/manifest.json` before the diagnostic opens Validation44 labels. Then run the prescribed offline comparison:

```bash
python scripts/voxtell_dual/dwi_feature_diagnostics.py --config configs/voxtell_dual/dwi_feature.yaml --gpu 0
```

The small two-window, four-prompt Recovery-only 192³ forward/backward smoke is available as:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n voxtell python scripts/voxtell_dual/dwi_feature_assets.py --config configs/voxtell_dual/dwi_feature.yaml --gpu 0 --smoke-only --output-dir outputs/voxtell_dwi_feature_20261228/preflight_smoke
```

Its result is `outputs/voxtell_dwi_feature_20261228/preflight_smoke/feature_smoke.json`.

## 一键完整流程

从头顺序执行 Train-only 特征缓存构建、Validation44 离线诊断、GPU 0/1 双组并行训练并等待两组结束，再独立复评各自最佳权重并生成汇总：

```bash
bash scripts/voxtell_dual/run_dwi_feature_all.sh
```

默认使用 `conda` 环境 `voxtell`、GPU 0/1 和 `configs/voxtell_dual/dwi_feature.yaml`。可通过 `CONFIG`、`CONDA_ENV`、`GPU_FEATURE`、`GPU_CONFLICT`、`EVAL_GPU` 调整入口参数；`RUN_ROOT` 必须与所选配置中的 `experiment.run_root` 一致。脚本拒绝覆盖已有的任一组 `LAB_DIR`，从头重跑时使用全新输出根目录；中断后的单组恢复继续使用下方的恢复命令。完整流程日志写入该输出根目录下的 `logs/run_all_*.log`。

The diagnostic reports feature AUROC/AUPRC, strong positive/negative and uncertain candidate counts, initially empty cases, raw and Split ranking, and equal-volume Top-K Dice in both full valid space and frozen predicted-liver space. Its 13 hit/8 missed low-quality groups come from the historical Split-best metrics in the original valid space and stay fixed. The Conflict group screens only the selected feature-auxiliary window, where a positive candidate overlaps reliable background and the current EMA teacher still predicts background. These diagnostics never enter the training cache.

## Training and recovery

The two independent LAB_DIRs are started in parallel on physical GPUs 0 and 1:

```bash
bash scripts/voxtell_dual/run_dwi_feature_parallel.sh
```

Resume one interrupted group on a chosen physical GPU:

```bash
bash scripts/voxtell_dual/resume_dwi_feature.sh DWI_Split_Feature 0
# or
bash scripts/voxtell_dual/resume_dwi_feature.sh DWI_Split_Feature_Conflict 1
```

The resume entry uses that group's `checkpoints/latest.ckpt`, which preserves optimizer/scheduler, EMA, RNG, case/window rotation and the nonempty-low main-gradient reference. `best.ckpt` remains the strict-improvement Validation44 selection. Cache hashes are checked before each group starts and when loading latest.

## Best evaluation and report

After both groups complete, independently reload each best checkpoint, compute the trained groups' Top-K scores at the presealed per-case Split-best K, and write the final JSON and Markdown summary:

```bash
bash scripts/voxtell_dual/evaluate_dwi_feature_best.sh
```

The script writes group best reload records under each LAB_DIR's `independent_validation/`, trained Top-K to `outputs/voxtell_dwi_feature_20261228/report/dwi_feature_trained_topk.json`, and the final summary to `outputs/voxtell_dwi_feature_20261228/report/dwi_feature_final_summary.{json,md}`. The summary includes overall/high/low/initial-empty/low-nonempty and Split-best hit/missed strata, confusion counts, precision/recall, HD95/ASD, predicted volume, R_bg/U/R_fg changes, feature and Base/Recovery gradient/update diagnostics, and Top-K comparisons.
