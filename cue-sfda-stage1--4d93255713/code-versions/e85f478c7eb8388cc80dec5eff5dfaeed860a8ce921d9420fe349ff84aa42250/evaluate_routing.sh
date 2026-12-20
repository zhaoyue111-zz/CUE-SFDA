#!/usr/bin/env bash
set -euo pipefail

bash scripts/liver_n1/run_search.sh --mode stage1 --gpus 0 1 --resume

bash scripts/liver_n1/run_search.sh --mode stage2 --gpus 0 1 --resume --stage1-checkpoint outputs/liver_n1/best/stage1_best.pt --stage1-config outputs/liver_n1/best/stage1_best.yaml
