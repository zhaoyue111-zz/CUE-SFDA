# Reproducing the divide-and-conquer study

Run from the repository root in the local voxtell environment. The historical C2 YAML supplies data locations and augmentation parameters. The original checkpoint, Qwen prompt embeddings, split, plans and individual images are hashed. The model is external and unmodified. Outputs under outputs/divide_conquer are local only, including identifiers, checkpoints and compressed binary predictions. Use a separate worktree with the same dependencies for a fresh run.

    PYTHONPATH=src python -m pytest -q tests/test_{divide_conquer,hcdc,p3a_refreshed_supervision,p3a_stage2,hierarchical_dice_sampling,lora}.py
    mkdir -p outputs/divide_conquer/{audit,configs,summary,shared_cache}
    nohup setsid scripts/run_divide_conquer_suite.sh >>outputs/divide_conquer/runner.log 2>&1 </dev/null &

The same command resumes. Inspect suite_status.json, the runner PID and child command lines, per-arm status and training.log, then match the latest checkpoint to its SHA256 sidecar. A live scheduler holds a file lock. Training resumes every 30 iterations, inference at the first missing node. Successful stages leave completion files. The runner never uses scores to decide learning rates, sampling or duration. It scores every saved student including initialization by replay, after the full training budget. It runs each failed stage at most twice per launch. Preserve all failed logs before any repair. If changing an algorithm, use fresh output directories for all affected arms.

Views can be prepared concurrently before the runner. For each idle physical GPU i in 0 and 1 launch CUDA_VISIBLE_DEVICES=$i scripts/run_divide_conquer_suite.sh views $i 2 and record its Python PID in audit/views$i.pid. The runner can also build missing shards sequentially. Strong image views are generated independently per case. Only the initial teacher defines routes and patch eligibility. EMA updates the soft targets. See protocol.py and each resolved_config.yaml for selection rules. Only score.py and report generation open annotations.

D0 is quality sampled. uniform removes that sampling. D2a and D2b add individual permissions to D1. gate adds the independent FN exception. pair controls the D3 gradient projection. D4 uses fixed routing as its main result, alongside shared-only and combined modes. capacity uses double rank. D6 waits for D2, D3 and D5. The summary tables retain full node results as well as train peaks, exploratory test peaks, label-free selection and iteration 600.
