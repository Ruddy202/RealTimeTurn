"""Streaming evaluator: feeds each meeting chunk by chunk to a Predictor, times every step, and writes"""

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .metrics import bootstrap, event_stats, frame_stats, targets
from .predictor import CHUNK, N_BINS, SR
from rtt.paths import PROC, RESULTS, audio_path, data_path

ROOT = Path(__file__).resolve().parents[2]
PROC = PROC
_pred = {}


def load_events(corpus):
    ev = pd.read_parquet(PROC / "events" / f"{corpus}.parquet")
    return ev[(ev.event_type == "PAUSE") & ev.outcome.isin(["SHIFT", "HOLD"])]


def get_predictor(name):
    if name not in _pred:
        from rtt.baselines import REGISTRY

        _pred[name] = REGISTRY[name]()
    return _pred[name]


def stream_meeting(pred, row, load_audio=True, max_seconds=None):
    """Run one meeting. Returns (P [steps, K, 4], U [steps, K], step_times_ms [steps])"""
    z = np.load(data_path(row["va_path"]))
    va = z["va"].astype(bool)
    K, n = va.shape
    meta = dict(
        corpus=row["corpus"],
        meeting=row["meeting"],
        language=row["language"],
        n_speakers=K,
        speakers=[str(s) for s in z["speakers"]],
        sr=SR,
        n_frames=n,
        wav_paths=[str(w) for w in z["wav_paths"]],
    )
    if pred.needs_oracle_va:
        meta["oracle_va"] = va
    steps = n * 320 // CHUNK if max_seconds is None else int(max_seconds * SR) // CHUNK
    wavs = [str(w) for w in z["wav_paths"]]
    mono = lambda a: a if a.ndim == 1 else a.mean(axis=1)
    x = (
        np.stack([mono(sf.read(str(audio_path(w)), dtype="float32", frames=steps * CHUNK)[0]) for w in wavs])
        if load_audio
        else np.zeros((K, steps * CHUNK), np.float32)
    )
    x = x if x.ndim == 2 else x[None]
    pred.reset(meta)
    P = np.zeros((steps, K, N_BINS), np.float32)
    U = np.zeros((steps, K), np.float32)
    T = np.zeros(steps)
    for k in range(steps):
        chunk = np.ascontiguousarray(x[:, k * CHUNK : (k + 1) * CHUNK])
        t0 = time.perf_counter()
        p, u = pred.step(chunk, round((k + 1) * CHUNK / SR, 6))
        T[k] = (time.perf_counter() - t0) * 1e3
        P[k], U[k] = p, u
    return P, U, T


def work(job):
    name, row, load_audio, cache = job
    f = cache / f"{row['corpus']}__{row['meeting']}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    pred = get_predictor(name)
    P, U, T = stream_meeting(pred, row, load_audio)
    va = np.load(data_path(row["va_path"]))["va"].astype(bool)
    y = targets(va)
    ev = load_events(row["corpus"])
    ev = ev[ev.meeting == row["meeting"]]
    res = dict(
        corpus=row["corpus"],
        meeting=row["meeting"],
        language=row["language"],
        frame=frame_stats(P, y),
        events=event_stats(P, ev, len(P)),
        step_ms=T.astype(np.float32),
        n_steps=len(P),
    )
    cache.mkdir(parents=True, exist_ok=True)
    pickle.dump(res, open(f, "wb"))
    return res


def summarize(res, name, split, load_audio):
    groups = {"all": res}
    for c in sorted({r["corpus"] for r in res}):
        groups[f"corpus={c}"] = [r for r in res if r["corpus"] == c]
    for l in sorted({r["language"] for r in res}):
        groups[f"language={l}"] = [r for r in res if r["language"] == l]
    out = {"predictor": name, "split": split, "audio_streamed": load_audio, "groups": {}}
    for g, rs in groups.items():
        m, ci = bootstrap(rs)
        step = np.concatenate([r["step_ms"] for r in rs])
        out["groups"][g] = dict(
            meetings=len(rs),
            steps=int(sum(r["n_steps"] for r in rs)),
            metrics=m,
            ci95=ci,
            latency_ms=dict(
                median=float(np.median(step)),
                p95=float(np.percentile(step, 95)),
                max=float(step.max()),
                budget_ms=100.0,
            ),
        )
    return out


def safe(name):
    return name.replace(":", "__").replace(",", "_").replace("=", "")


def evaluate(name, split, workers=12, load_audio=True, tag=None, limit=None, allow_test=False):
    if split == "test" and not allow_test:
        raise SystemExit(
            "refusing to evaluate on the test split (dev-only phase); pass --allow-test when the choice of model is frozen"
        )
    tag = tag or safe(name)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == split]
    if limit:
        mf = mf.iloc[:limit]
    cache = PROC / "eval_cache" / tag / split
    rows = [r for r in mf.to_dict("records")]
    rows.sort(key=lambda r: -r["n_frames"])
    with Pool(workers) as p:
        res = p.map(work, [(name, r, load_audio, cache) for r in rows], chunksize=1)
    out = summarize(res, tag, split, load_audio)
    d = RESULTS / "fa" / tag
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / f"{split}.json", "w"), indent=1)
    return out


KEYS = [
    "bce",
    "auprc",
    "brier",
    "ece",
    "shift_hold_bacc_0ms",
    "shift_hold_bacc_200ms",
    "shift_hold_bacc_500ms",
    "shift_hold_bacc_1000ms",
    "next_speaker_top1_200ms",
    "next_speaker_top1_500ms",
]


def table(path_glob_split):
    """Summary table over every results/fa/*/<split>.json -> markdown string"""
    rows = []
    for f in sorted((RESULTS / "fa").glob(f"*/{path_glob_split}.json")):
        o = json.load(open(f))
        for g, v in o["groups"].items():
            r = dict(predictor=o["predictor"], group=g, meetings=v["meetings"])
            for k in KEYS:
                m, ci = v["metrics"][k], v["ci95"][k]
                r[k] = f"{m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
            r["lat_med/p95_ms"] = f"{v['latency_ms']['median']:.1f}/{v['latency_ms']['p95']:.1f}"
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args()
    o = evaluate(a.predictor, a.split, a.workers, not a.no_audio, a.tag, a.limit, a.allow_test)
    print(json.dumps({g: v["metrics"] for g, v in o["groups"].items()}, indent=1)[:3000])
