#!/usr/bin/env python
"""Build pseudo-agent tables for a split"""

import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

from rtt.policy.data import *

F, Y, META = [], [], []
# agent table


def main():
    global y
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default="ctrl")
    ap.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args()
    mf = pd.read_csv(PROC / a.manifest)
    mf = mf[mf.split_std == a.split]
    EV = {c: events_for(c) for c in mf.corpus.unique()}
    for r in mf.itertuples():
        va, spk, p = load_meeting(r)
        ev_m = EV[r.corpus][EV[r.corpus].meeting == r.meeting]
        for x in range(len(spk)):
            y, _ = labels_for(va, ev_m, spk, x)
            S = min(len(y), p.shape[1])
            f = features(p, x)[:S]

            oth_act = np.delete(va, x, 0)[:, [5 * (k + 1) - 1 for k in range(S)]].any(0)
            last = np.maximum.accumulate(np.where(oth_act, np.arange(S), -(10**6)))
            sil = np.minimum(np.arange(S) - last, 600)
            F.append(f)
            Y.append(y[:S])
            META.append(
                np.stack([np.full(S, len(META)), np.arange(S), oth_act, np.full(S, r.corpus == "ami"), sil], 1).astype(
                    np.int32
                )
            )
        print(r.meeting, flush=True)
    out = PROC / a.out
    out.mkdir(exist_ok=True)
    agents = [
        (r.meeting, r.corpus, x) for r in mf.itertuples() for x in range(len(np.load(data_path(r.va_path))["speakers"]))
    ]
    np.savez_compressed(
        out / f"{a.split}.npz",
        F=np.concatenate(F),
        y=np.concatenate(Y),
        meta=np.concatenate(META),
        agent_meeting=np.array([m for m, _, _ in agents]),
        agent_corpus=np.array([c for _, c, _ in agents]),
        agent_x=np.array([x for _, _, x in agents]),
    )
    y = np.concatenate(Y)
    print({NAMES.get(k, "MASK"): int((y == k).sum()) for k in (-1, 0, 1, 2, 3)})


if __name__ == "__main__":
    main()
