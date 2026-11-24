#!/usr/bin/env bash
# Feature-group and shuffled-target ablations of the FA Predictor (8000 iterations, batch 24).
# Paths follow the same flags/environment variables as every script (--data-dir / RTT_DATA_DIR, --models-dir / RTT_MODELS_DIR).
set -e
cd "$(dirname "$0")/../.."
MODELS_DIR="${RTT_MODELS_DIR:-${RTT_DATA_DIR:-data}/models}"
LOG_DIR="${RTT_RESULTS_DIR:-results}/fa"
mkdir -p "$LOG_DIR"

run() {
  name=$1; shift
  if [ -f "$MODELS_DIR/fa/$name/train_log.json" ] && grep -q '"it": 8000' "$MODELS_DIR/fa/$name/train_log.json"; then
    echo "skip $name"
  else
    python scripts/fa/train.py --name "$name" --iters 8000 --batch 24 "$@" > "$LOG_DIR/train_$name.log" 2>&1
  fi
}

run abl_shuffled_targets --shuffle_targets
run abl_no_vad --drop vad
run abl_no_mel --drop mel
run abl_no_energy --drop energy
run abl_vad_only --drop mel,energy
