#!/usr/bin/env python
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC

from rtt.policy.gb import features3

out = PROC / "gb_policy"
a = 0


def main():
    global a
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(PROC / "dev_tables/dev.npz")
    F2, meta = z["F"], z["meta"]
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "dev"]
    F3 = np.zeros((len(F2), 46), np.float32)
    for r in mf.itertuples():
        p = np.load(PROC / "fa_outputs" / r.corpus / f"{r.meeting}.npy").astype(np.float32)
        for x in range(p.shape[0]):
            assert z["agent_meeting"][a] == r.meeting and z["agent_x"][a] == x, "agent order differs from v2 table"
            S = cnt[a]
            f = features3(p, x)[:S]
            F3[starts[a] : starts[a + 1]] = f
            assert np.array_equal(f[:, :21], F2[starts[a] : starts[a + 1]]), f"F21 mismatch {r.meeting} {x}"
            a += 1
    assert a == len(cnt)
    assert np.isfinite(F3).all()
    np.save(out / "dev_F46.npy", F3)
    print("saved", F3.shape)


if __name__ == "__main__":
    main()
