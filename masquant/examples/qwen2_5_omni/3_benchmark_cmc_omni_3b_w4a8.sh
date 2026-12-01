#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export RUN_ID=${RUN_ID:-example}
exec bash scripts/job.sh submit eval Qwen2.5-Omni-3B W4A8 cmc
