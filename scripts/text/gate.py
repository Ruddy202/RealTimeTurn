#!/usr/bin/env python
import numpy as np

STEP, MARGIN_DB, FLOOR_DB, FLOOR_TICKS, HANG_TICKS, EPS = 1600, 0.0, 6.0, 100, 5, 1e-5


def tick_db(x, n_ticks):
    y = np.zeros(n_ticks * STEP, np.float32)
    m = min(len(x), len(y))
    y[:m] = x[:m]
    return 20 * np.log10(np.sqrt((y.reshape(n_ticks, STEP).astype(np.float64) ** 2).mean(1)) + EPS)


def gate(chans):
    """chans: list of float32 arrays (16 kHz). Returns (open_[C,K] bool, db[C,K]) with K = ceil(max_len / 1600)"""
    K = int(np.ceil(max(len(x) for x in chans) / STEP))
    db = np.stack([tick_db(x, K) for x in chans])
    C = len(chans)
    raw = np.zeros((C, K), bool)
    for c in range(C):
        other = np.delete(db, c, axis=0).max(0) if C > 1 else np.full(K, -np.inf)
        nf = np.empty(K)
        for k in range(K):
            nf[k] = db[c, max(0, k - FLOOR_TICKS) : k + 1].min()
        raw[c] = (db[c] >= other + MARGIN_DB) & (db[c] >= nf + FLOOR_DB)
    op = np.zeros_like(raw)
    for c in range(C):
        cs = np.cumsum(np.concatenate([[0], raw[c].astype(int)]))
        k = np.arange(K)
        lo = np.maximum(0, k - HANG_TICKS + 1)
        op[c] = (cs[k + 1] - cs[lo]) > 0
    return op, db


def apply(x, open_c):
    y = x.copy()
    K = len(open_c)
    m = np.repeat(open_c, STEP)[: len(y)]
    y[: len(m)] *= m
    y[len(m) :] = 0
    return y
