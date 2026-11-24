"""Shared loader for the label/event build"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from rtt.paths import CONFIGS, PROC, RESULTS, audio_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from transcripts import AMI_ZIP, ami_intervals, ali_intervals  # noqa: E402

AUDIT = RESULTS / "data_audit"
PROC = PROC
SR = 16000
FPS = 50  # label grid: 20 ms
FR = 1.0 / FPS
SAMP_PER_FRAME = SR // FPS  # 320
VWIN = 512  # Silero window (32 ms)
MERGE_GAP_S = 0.1


REMAP = {("ami", "IB4002"): {"A": 3, "B": 2, "C": 0, "D": 1}}

SPLIT_STD = {
    "ami": {"train": "train", "dev": "dev", "eval": "test"},
    "alimeeting": {"train": "train", "eval": "dev", "test": "test"},
}


def _excluded():
    out = {}
    for path in (CONFIGS / "exclusions.json", AUDIT / "exclusions.json"):
        if path.exists():
            for corpus, items in json.load(open(path)).items():
                out.update({(corpus.lower(), m): r for m, r in items.items()})
    return out


def load_meetings(include_excluded=False):
    """DataFrame, one row per meeting"""
    exc = _excluded()
    rows = []
    for corpus in ("ami", "alimeeting"):
        m = pd.read_csv(AUDIT / f"{corpus}_meetings.csv")
        for r in m.itertuples():
            if (corpus, r.id) in exc and not include_excluded:
                continue
            ids = r.speaker_ids.split(";")
            wavs = r.wav_paths.split(";")
            if corpus == "ami":
                keys = [x.split("=")[0] for x in ids]
                spk = [x.split("=")[1] for x in ids]  # participant ids, unique across the corpus
            else:
                keys = [x.split("(")[0] for x in ids]
                spk = list(keys)
            note = ""
            if (corpus, r.id) in REMAP:
                mp = REMAP[(corpus, r.id)]
                wavs = [wavs[mp[k]] for k in keys]
                note = "channel remap: " + ",".join(f"{k}->Headset-{mp[k]}" for k in keys)
            n_frames = min(sf.info(str(audio_path(w))).frames for w in wavs) // SAMP_PER_FRAME
            rows.append(
                dict(
                    corpus=corpus,
                    id=r.id,
                    language=r.language,
                    split=r.split,
                    split_std=SPLIT_STD[corpus].get(r.split, "unassigned"),
                    keys=keys,
                    speakers=spk,
                    wavs=wavs,
                    n_frames=int(n_frames),
                    duration_s=n_frames * FR,
                    audit_status=r.status,
                    note=note,
                )
            )
    return pd.DataFrame(rows)


def vad_cache_path(corpus, meeting, wav_rel):
    """Cache of causal stateful Silero probabilities, keyed by the audio file (not by speaker)"""
    return PROC / "vad_probs" / corpus / f"{meeting}__{Path(wav_rel).stem}.npy"


def read_mono(path):
    x, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, (path, sr)
    return x if x.ndim == 1 else x.mean(axis=1)


def intervals_to_frames(iv, n):
    d = np.zeros(n + 1, np.int32)
    for s, e in iv:
        a = max(int(np.ceil(s * FPS - 0.5)), 0)
        b = min(int(np.ceil(e * FPS - 0.5)), n)
        if b > a:
            d[a] += 1
            d[b] -= 1
    return np.cumsum(d[:n]) > 0


def merge_gaps(mask, gap_s=MERGE_GAP_S):
    """Fill inactive runs shorter than gap_s that lie between two active frames"""
    k = int(round(gap_s * FPS))
    m = mask.copy()
    idx = np.flatnonzero(m)
    if len(idx) < 2:
        return m
    for g in np.flatnonzero(np.diff(idx) > 1):
        a, b = idx[g] + 1, idx[g + 1]
        if b - a < k:
            m[a:b] = True
    return m


def window_for_frame(n):
    """Silero window index (32 ms) containing the centre of each 20 ms frame 0..n-1"""
    return ((np.arange(n) + 0.5) * FR / (VWIN / SR)).astype(int)
