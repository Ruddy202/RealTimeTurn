#!/usr/bin/env python
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from rtt.paths import PROC, MODELS

from rtt.models.tcn import TCN


def main():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args()
    if "test" in a.splits and not a.allow_test:
        sys.exit("test split requires --allow_test")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = TCN()
    m.load_state_dict(torch.load(MODELS / "fa/fa_predictor/best.pt", map_location="cpu"))
    m.eval().to(dev)
    st = np.load(PROC / "feats/stats.npz")
    mu, sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
    mf = pd.read_csv(PROC / a.manifest)
    mf = mf[mf.split_std.isin(a.splits.split(","))]
    for r in mf.itertuples():
        out = PROC / "fa_outputs" / r.corpus / f"{r.meeting}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        x = (np.load(PROC / "feats" / r.corpus / f"{r.meeting}.npy").astype(np.float32) - mu) / sd
        with torch.no_grad():
            p = torch.sigmoid(m(torch.from_numpy(x)[None].to(dev))[0]).cpu().numpy().astype(np.float16)
        np.save(out, p)
        print(r.meeting, p.shape, flush=True)


if __name__ == "__main__":
    main()
