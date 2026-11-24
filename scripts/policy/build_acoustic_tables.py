#!/usr/bin/env python
import json
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC

C = PROC / "policy"
AC = C / "ac"


def main():
    global dSm, dm, doff, dst
    ROOT = Path(__file__).resolve().parents[2]
    mf = pd.read_csv(PROC / "manifest.csv").set_index("meeting")
    meet = json.load(open(C / "train_index.json"))["meetings"]
    meta = np.load(C / "train_meta.npy")
    arrs = [np.load(AC / f"{m}.npy") for m in meet]
    S = np.array([len(a) for a in arrs])
    off = np.r_[0, np.cumsum(S)[:-1]]
    C.mkdir(parents=True, exist_ok=True)
    np.save(C / "train_AC.npy", np.concatenate(arrs))
    np.save(C / "train_ac_off.npy", off)
    mi, st = meta[:, 2].astype(np.int64), meta[:, 1].astype(np.int64)
    assert (st < S[mi]).all() and (st >= 0).all()
    np.save(C / "train_ac_row.npy", (off[mi] + st).astype(np.int64))
    np.save(C / "train_ac_ls.npy", off[mi].astype(np.int64))
    print("TRAIN ticks", int(S.sum()), "rows", len(mi))
    z = np.load(PROC / "dev_tables/dev.npz")
    dm = z["agent_meeting"][z["meta"][:, 0]]
    dst = z["meta"][:, 1].astype(np.int64)
    dmeet = list(dict.fromkeys(dm))
    d_arrs = [np.load(AC / f"{m}.npy") for m in dmeet]
    dS = np.array([len(a) for a in d_arrs])
    doff = dict(zip(dmeet, np.r_[0, np.cumsum(dS)[:-1]]))
    dSm = dict(zip(dmeet, dS))
    assert all(dst[i] < dSm[dm[i]] for i in range(0, len(dm), 997))
    assert (dst < np.array([dSm[m] for m in dm])).all()
    np.save(C / "dev_AC.npy", np.concatenate(d_arrs))
    np.save(C / "dev_ac_row.npy", np.array([doff[m] for m in dm]) + dst)
    np.save(C / "dev_ac_ls.npy", np.array([doff[m] for m in dm]))
    print("DEV ticks", int(dS.sum()), "rows", len(dm), "meetings", len(dmeet))


if __name__ == "__main__":
    main()
