#!/usr/bin/env python
"""THE single test-split evaluation"""

import sys
from pathlib import Path

from rtt.eval.evaluator import evaluate  # noqa


def main():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    evaluate("learned:name=fa_predictor", "test", workers=10, load_audio=True, tag="TEST__final_model", allow_test=True)
    for spec, tag in (
        ("silence_threshold:fe=cache,gate=3", "TEST__silence_threshold_gated"),
        ("release_plus_k:k=0.30,fe=cache,gate=3", "TEST__release_plus_k_gated"),
        ("speaker_change:fe=cache,gate=3", "TEST__speaker_change_gated"),
    ):
        evaluate(spec, "test", workers=6, load_audio=False, tag=tag, allow_test=True)
    print("done")


if __name__ == "__main__":
    main()
