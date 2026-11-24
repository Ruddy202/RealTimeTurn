#!/usr/bin/env python
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

from rtt.policy.inputs import lane_features, D

a = 0


def main():
    global a
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    z = np.load(PROC / "dev_tables/dev.npz")
    meta = z["meta"]
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    F46 = np.load(PROC / "gb_policy/dev_F46.npy", mmap_mode="r")
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "dev"]
    X = np.zeros((len(meta), D), np.float16)
    AUX = np.zeros(len(meta), np.int8)
    for r in mf.itertuples():
        p = np.load(PROC / "fa_outputs" / r.corpus / f"{r.meeting}.npy").astype(np.float32)
        va = np.load(data_path(r.va_path), allow_pickle=True)["va"].astype(bool)
        for x in range(p.shape[0]):
            S = cnt[a]
            f = lane_features(p, x)[:S]
            assert np.array_equal(
                f[:, :46], np.asarray(F46[starts[a] : starts[a + 1]])
            ), f"F46 mismatch {r.meeting} {x}"
            X[starts[a] : starts[a + 1]] = f.astype(np.float16)
            o = np.delete(va, x, 0).any(0)
            cs = np.concatenate([[0], np.cumsum(o)])
            k = np.arange(S)
            f0 = 5 * (k + 1)
            f1 = np.minimum(f0 + 50, len(o))
            AUX[starts[a] : starts[a + 1]] = ((cs[f1] - cs[f0]) == 0).astype(np.int8)
            a += 1
        print(r.meeting, flush=True)
    assert np.isfinite(X.astype(np.float32)).all() and a == len(cnt)
    (PROC / "targets").mkdir(parents=True, exist_ok=True)
    np.save(PROC / "targets/dev_X58.npy", X)
    np.save(PROC / "targets/dev_aux.npy", AUX)
    print("saved", X.shape, "float16 max abs", float(np.abs(X.astype(np.float32)).max()))


if __name__ == "__main__":
    main()
