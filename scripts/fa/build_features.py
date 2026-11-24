#!/usr/bin/env python
import argparse, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from rtt.paths import PROC, audio_path, data_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rtt.models.features import meeting_features  # noqa
import torch

torch.set_num_threads(1)
OUT = PROC / "feats"


def job(r):
    f = OUT / r["corpus"] / f"{r['meeting']}.npy"
    z = np.load(data_path(r["va_path"]))
    wavs = [str(w) for w in z["wav_paths"]]
    if not f.exists():
        mono = lambda a: a if a.ndim == 1 else a.mean(1)
        x = [mono(sf.read(str(audio_path(w)), dtype="float32")[0]) for w in wavs]
        n = min(map(len, x))
        x = np.stack([a[:n] for a in x])
        P = [np.load(PROC / "vad_probs" / r["corpus"] / f"{r['meeting']}__{Path(w).stem}.npy") for w in wavs]
        m = min(map(len, P))
        P = np.stack([p[:m] for p in P])
        ft = meeting_features(x, P).astype(np.float16)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, ft)
    if r["split_std"] == "train":
        ft = np.load(f).astype(np.float64).reshape(-1, np.load(f).shape[-1])
        return ft.sum(0), (ft**2).sum(0), len(ft)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    mf = pd.read_csv(PROC / "manifest.csv").to_dict("records")
    mf.sort(key=lambda r: -r["n_frames"])
    s = q = 0
    n = 0
    with mp.get_context("spawn").Pool(a.workers) as p:
        for i, o in enumerate(p.imap_unordered(job, mf, chunksize=1)):
            if o:
                s = s + o[0]
                q = q + o[1]
                n += o[2]
            if i % 40 == 0:
                print(i, len(mf), flush=True)
    mu = s / n
    sd = np.sqrt(q / n - mu**2) + 1e-6
    np.savez(OUT / "stats.npz", mean=mu, std=sd, n=n)
    print("done; train speaker-steps", n)
