"""Fit the state tables on the TRAIN split only"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from rtt.eval.metrics import targets
from .frontend import CachedSilero, OracleVA
from .tables import Counts, roles_bins
from rtt.paths import PROC, data_path

ROOT = Path(__file__).resolve().parents[2]


def one(args):
    row, kind, gate = args
    z = np.load(data_path(row["va_path"]))
    va = z["va"].astype(bool)
    meta = dict(
        corpus=row["corpus"],
        meeting=row["meeting"],
        wav_paths=[str(w) for w in z["wav_paths"]],
        oracle_va=va,
        n_speakers=va.shape[0],
    )
    fe = OracleVA() if kind == "oracle" else CachedSilero(ROOT, gate)
    fe.reset(meta)
    y = targets(va)
    S = len(y)
    act = np.zeros((S, va.shape[0]), bool)
    since = np.zeros((S, va.shape[0]))
    for k in range(S):
        act[k], since[k] = fe.update(None, k)
    c = Counts()
    c.add(*roles_bins(act, since), y)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gate", type=float, default=None)
    a = ap.parse_args()
    mf = pd.read_csv(PROC / "manifest.csv")
    rows = mf[mf.split_std == "train"].to_dict("records")
    out = PROC / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    for kind in (("silero", "oracle") if a.gate is None else (f"silero_g{a.gate:g}",)):
        tot = Counts()
        with Pool(a.workers) as p:
            for c in p.imap_unordered(one, [(r, kind, a.gate) for r in rows], chunksize=2):
                tot.merge(c)
        np.savez(out / f"counts_{kind}.npz", n=tot.n, pos=tot.pos)
        print(kind, "train meetings", len(rows), "speaker-steps", int(tot.n.sum()))


if __name__ == "__main__":
    main()
