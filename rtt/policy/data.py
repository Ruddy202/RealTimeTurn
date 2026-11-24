from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

ROOT = Path(__file__).resolve().parents[2]
STEP, AHEAD = 0.1, 0.5
A_STEPS = int(round(AHEAD / STEP))
WAIT, BC, SPEAK, SPEAK_OV, MASK = 0, 1, 2, 3, -1
NAMES = {0: "WAIT", 1: "BACKCHANNEL", 2: "SPEAK", 3: "SPEAK_OV"}
LOGIT = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def events_for(corpus):
    return pd.read_parquet(PROC / f"events/{corpus}.parquet")


def labels_for(va, ev_m, speakers, x):
    K, n = va.shape
    S = n // 5 - A_STEPS
    y = np.zeros(S, np.int8)
    xid = speakers[x]
    # onsets of X: run starts
    a = va[x]
    starts = np.where(a & ~np.r_[False, a[:-1]])[0]
    code = {}
    e = ev_m[ev_m.next_speaker_id == xid]
    for r in e.itertuples():
        if not np.isfinite(r.next_start):
            continue
        f = int(round(r.next_start * 50))
        if r.event_type == "BACKCHANNEL":
            code[f] = BC
        elif r.event_type == "OVERLAP_SHIFT":
            code[f] = SPEAK_OV
        elif r.event_type == "PAUSE" and r.outcome == "SHIFT":
            code[f] = MASK if r.bc_like else SPEAK
    onset_code = {
        int(f): code.get(int(f), MASK) for f in starts
    }  # unexplained onsets (own resumptions, initiative) -> masked

    lab = np.full(n + 30, 127, np.int16)  # code of an onset at frame f
    for f, c in onset_code.items():
        lab[f] = c
    for k in range(S):
        f0 = 5 * (k + 1)
        if a[f0 - 1]:
            y[k] = MASK
            continue  # X speaking at decision time
        seg = lab[f0 : f0 + 5 * A_STEPS]
        hit = np.where(seg != 127)[0]
        y[k] = WAIT if len(hit) == 0 else seg[hit[0]]
    return y, onset_code


def features(p, x):
    K, S, _ = p.shape
    oth = np.delete(p, x, axis=0)  # [K-1, S, 4]
    po_max = oth.max(0)
    po_nor = 1 - np.prod(1 - oth, 0)
    px = p[x]
    L = lambda a, d: np.concatenate([np.repeat(a[:1], d, 0), a[:-d]], 0) if d else a
    cols = [LOGIT(po_max), LOGIT(po_nor), LOGIT(px)]
    for d in (5, 10, 20):
        cols.append(LOGIT(L(po_max[:, :1], d)))
        cols.append(LOGIT(L(px[:, :1], d)))
    cs = np.cumsum(np.r_[np.zeros((1, 1)), po_max[:, :1]], 0)
    m10 = (cs[1:] - cs[np.maximum(np.arange(1, S + 1) - 10, 0)]) / np.minimum(np.arange(1, S + 1), 10)[:, None]
    cols.append(m10)  # mean other-activity over the last second
    cols.append(np.full((S, 1), K, np.float32))
    q = np.clip(p, 1e-6, 1 - 1e-6)
    cols.append((-(q * np.log2(q) + (1 - q) * np.log2(1 - q))).mean((0, 2))[:, None])
    return np.concatenate(cols, 1).astype(np.float32)


def load_meeting(row, p_dir="s1_out"):
    z = np.load(data_path(row.va_path))
    va = z["va"].astype(bool)
    spk = [str(s) for s in z["speakers"]]
    p = np.load(PROC / p_dir / row.corpus / f"{row.meeting}.npy").astype(np.float32)
    return va, spk, p
