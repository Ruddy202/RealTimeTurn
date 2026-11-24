#!/usr/bin/env bash
# Re-score the rule baselines with the threshold-free AUROC (cached and oracle front-ends need no audio).
set -e
cd "$(dirname "$0")/../.."
for spec in "silence_threshold:fe=cache,gate=3" "release_plus_k:k=0.30,fe=cache,gate=3" "speaker_change:fe=cache,gate=3" \
            "silence_threshold:fe=oracle" "release_plus_k:k=0.30,fe=oracle" "speaker_change:fe=oracle"; do
  python -m rtt.eval.evaluator --predictor "$spec" --split dev --workers 6 --no-audio --tag "AUC__$(echo "$spec" | tr ':,=' '___')" > /dev/null
done
