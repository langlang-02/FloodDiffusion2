#!/usr/bin/env bash
set -euo pipefail
cd /data/langlang/Project/FloodDiffusion2
[[ $(id -un) == langlang ]] || exit 1
run_dir=outputs/g1_fd2_selfrollout3_from100_semantic_20261111
mkdir -p "$run_dir"
while true; do
 rank_pid=$(python3 - <<'PY'
from pathlib import Path
needle=b'--output\x00outputs/g1_fd2_selfrollout3_from100_semantic_20261111\x00'
for p in Path('/proc').glob('[0-9]*'):
 try:
  if needle in (p/'cmdline').read_bytes() and b'LOCAL_RANK=0' in (p/'environ').read_bytes().split(b'\0'):
   print(p.name);break
 except (OSError,PermissionError):pass
PY
)
 [[ -n "$rank_pid" && -f "$run_dir/wandb_run.json" ]] && break
 sleep 2
done
exec /data/langlang/envs/gentrack-momask/bin/python scripts/recover_wandb_history.py \
 --run-dir "$run_dir" --training-pid "$rank_pid" --watch-native >> "$run_dir/history_recovery.log" 2>&1
