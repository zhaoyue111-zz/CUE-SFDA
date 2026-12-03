#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/p3a_stage2_refreshed/queue_gpu0/logs
state_file="outputs/p3a_stage2_refreshed/queue_gpu0/status.tsv"
printf 'method\tstatus\texit_code\n' > "$state_file"
if ! python - <<'PY'
import json
from pathlib import Path
p=Path('analysis/p3a_refreshed_candidates/manifest.json')
assert p.is_file(), 'candidate manifest missing'
m=json.loads(p.read_text())
assert m.get('status')=='complete' and m.get('case_count')==101, 'shared candidate cache incomplete'
PY
then printf 'cache\tfailed\t1\n' >> "$state_file"; exit 1; fi
run_one() {
  local method="$1" config="configs/p3a_stage2_${1,,}.yaml" out="outputs/p3a_stage2_refreshed/$1" log="outputs/p3a_stage2_refreshed/queue_gpu0/logs/$1.log"
  if [[ -f "$out/training_summary.json" ]] && python -c 'import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if int(d.get("final_iteration",-1))==600 else 1)' "$out/training_summary.json"; then
    printf '%s\tcomplete\t0\n' "$method" >> "$state_file"; return 0
  fi
  set +e
  CUDA_VISIBLE_DEVICES=0 python scripts/run_p3a_refreshed_supervision.py --config "$config" --method "$method" --gpu-id 0 2>&1 | tee "$log"
  local code=${PIPESTATUS[0]}
  set -e
  if ((code==0)); then printf '%s\tcomplete\t0\n' "$method" >> "$state_file"; else printf '%s\tfailed\t%d\n' "$method" "$code" >> "$state_file"; return "$code"; fi
}
set -e
run_one N1
run_one N3
