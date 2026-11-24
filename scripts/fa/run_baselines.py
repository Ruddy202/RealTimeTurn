#!/usr/bin/env python
"""Dev-only baseline run"""

import argparse
import json
import sys
from pathlib import Path
from rtt.paths import RESULTS

import numpy as np  # noqa: E402
from rtt.eval.evaluator import evaluate, table, safe  # noqa: E402
from rtt.eval.metrics import DELAYS_MS  # noqa: E402

sweep = {}


def main():
    global o
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gate", type=float, default=None, help="cross-channel energy gate in dB (default: none)")
    a = ap.parse_args()
    G = "" if a.gate is None else f",gate={a.gate:g}"
    PFX = "" if a.gate is None else f"GATE{a.gate:g}__"
    for k in np.arange(0, 0.501, 0.05):
        spec = f"release_plus_k:k={k:.2f},fe=cache{G}"
        o = evaluate(spec, "dev", a.workers, load_audio=False, tag=f"{PFX}sweep__k{k:.2f}")
        bacc = [
            np.nanmean([o["groups"][f"corpus={c}"]["metrics"][f"shift_hold_bacc_{d}ms"] for d in DELAYS_MS])
            for c in ("ami", "alimeeting")
        ]
        sweep[f"{k:.2f}"] = float(np.mean(bacc))
        print(f"k={k:.2f}  dev mean bacc {sweep[f'{k:.2f}']:.4f}  (ami {bacc[0]:.4f}, ali {bacc[1]:.4f})", flush=True)
    kbest = max(sweep, key=sweep.get)
    (RESULTS / "fa").mkdir(parents=True, exist_ok=True)
    json.dump(
        dict(
            sweep=sweep,
            chosen_k=float(kbest),
            criterion="mean over corpora and delays of shift-vs-hold balanced accuracy, dev split",
        ),
        open(RESULTS / "fa" / f"{PFX}release_plus_k_sweep.json", "w"),
        indent=1,
    )
    print("chosen k =", kbest, flush=True)
    specs = ["silence_threshold", f"release_plus_k:k={kbest}", "speaker_change"]
    if a.gate is None:
        specs += ["silence_threshold:fe=oracle", f"release_plus_k:k={kbest},fe=oracle", "speaker_change:fe=oracle"]
    for spec in specs:
        if a.gate is not None:
            spec = spec + (G if ":" in spec else ":" + G[1:])
        evaluate(
            spec,
            "dev",
            a.workers,
            load_audio=True,
            tag=PFX
            + ("ORACLE_VA__" if "oracle" in spec else "")
            + safe(spec.replace(",fe=oracle", "").replace(":fe=oracle", "").replace(G, "")),
        )
        print("done", spec, flush=True)


if __name__ == "__main__":
    main()
