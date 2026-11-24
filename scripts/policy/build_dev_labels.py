#!/usr/bin/env python
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

from rtt.policy import targets as T
from rtt.policy.data import MASK as M0, BC as B0, SPEAK as S0, SPEAK_OV as O0, WAIT as W0

FPS, HIGH, MED, NONE = 50, 2, 1, 0
OUT = PROC / "policy"


def old_code(r):
    if r.event_type == "BACKCHANNEL":
        return B0
    if r.event_type == "OVERLAP_SHIFT":
        return O0
    if r.event_type == "PAUSE" and r.outcome == "SHIFT":
        return M0 if r.bc_like else S0
    return M0


def agent_onsets(va, corpus, ev_x, x, das_x, ali_x):
    """Same onset tables as rtt.policy.targets.agent_targets"""
    a = va[x]
    starts = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    by_f = {}
    for r in ev_x.itertuples():
        if np.isfinite(r.next_start) and (
            r.event_type in ("BACKCHANNEL", "OVERLAP_SHIFT") or (r.event_type == "PAUSE" and r.outcome == "SHIFT")
        ):
            by_f[int(round(r.next_start * FPS))] = r
    d = np.diff(np.r_[0, a.astype(np.int8), 0])
    rs, re_ = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs_end = {int(s_): int(e_) for s_, e_ in zip(rs, re_)}
    on4 = {}
    oldc = {}
    for f in starts:
        f = int(f)
        r = by_f.get(f)
        oldc[f] = old_code(r) if r is not None else M0
        on4[f] = T.classify_onset(corpus, r, f, (runs_end.get(f, f) - f) / FPS, das_x, ali_x, va, x, None)
    if corpus == "ami" and das_x is not None:
        for s_, e_, nm, nw in das_x:
            if nm != "bck":
                continue
            f = int(round(s_ * FPS))
            cand = [g for g in on4 if abs(g - f) <= 15 and on4[g][2] == 21]
            if cand:
                g = min(cand, key=lambda q: abs(q - f))
                others = np.delete(va, x, 0).any(0)
                ctx = bool(others[max(g - 25, 0) : g + 1].any())
                on4[g] = (T.BC, HIGH if ctx else MED, 7)
    sf = np.array(sorted(on4), int)
    return (
        sf,
        np.array([oldc[f] for f in sf], np.int8),
        np.array([on4[f][0] for f in sf], np.int8),
        np.array([on4[f][1] for f in sf], np.int8),
        np.array([on4[f][2] for f in sf], np.int8),
    )


def labels_tau(va, x, sf, oc, c4, cf4, ev4, A):
    """Tick labels for look-ahead window of A steps (0.1 s each)"""
    K, n = va.shape
    S0_ = n // 5 - 5
    a = va[x]
    yo = np.zeros(S0_, np.int8)
    y4 = np.zeros(S0_, np.int8)
    cf = np.zeros(S0_, np.int8)
    evd = np.zeros(S0_, np.int8)
    for k in range(S0_):
        f0 = 5 * (k + 1)
        if a[f0 - 1]:
            yo[k] = M0
            y4[k] = M0
            evd[k] = 20
            continue
        if k >= n // 5 - A:
            yo[k] = M0
            y4[k] = M0
            evd[k] = 30
            continue
        j = np.searchsorted(sf, f0)
        jn = np.searchsorted(sf, f0 + 5 * A)
        if jn > j:
            yo[k] = oc[j]
            y4[k], cf[k], evd[k] = c4[j], cf4[j], ev4[j]
        else:
            yo[k] = W0
            near = (j < len(sf)) and sf[j] < f0 + 75
            recent = bool(a[max(f0 - 25, 0) : f0].any())
            if near:
                y4[k], evd[k] = M0, 28
            elif recent:
                y4[k], evd[k] = M0, 29
            else:
                y4[k], cf[k], evd[k] = W0, HIGH, 1
    return yo, y4, cf


def main():
    global L, N, r, ref, types
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(PROC / "dev_tables/dev.npz")
    y2, meta = z["y"], z["meta"]
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    ref = np.load(PROC / "targets/dev_targets.npz")
    N = len(y2)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "dev"]
    evs = {c: pd.read_parquet(PROC / f"events/{c}.parquet") for c in ("ami", "alimeeting")}
    types = T.ami_da_types()
    AS = {50: 5, 70: 7, 100: 10}
    L = {f"{k}_{t}": np.zeros(N, np.int8) for t in AS for k in ("y_old", "y4", "conf")}
    ON = []
    a_i = 0
    t0 = time.time()
    for r in mf.itertuples():
        zz = np.load(data_path(r.va_path), allow_pickle=True)
        va = zz["va"].astype(bool)
        spk = [str(s) for s in zz["speakers"]]
        keys = [str(k) for k in zz["speaker_keys"]]
        ev = evs[r.corpus]
        ev = ev[ev.meeting == r.meeting]
        if r.corpus == "ami":
            DA = {k: (T.ami_dialogue_acts(r.meeting, k, types) if T.ami_has_da(r.meeting, k) else None) for k in keys}
        else:
            ALI = T.ali_intervals(r.wav_paths.split(";"), keys)
        for x in range(va.shape[0]):
            assert z["agent_meeting"][a_i] == r.meeting and z["agent_x"][a_i] == x
            sf, oc, c4, cf4, ev4 = agent_onsets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
            )
            sl = slice(starts[a_i], starts[a_i + 1])
            for t, A in AS.items():
                yo, y4, cf = labels_tau(va, x, sf, oc, c4, cf4, ev4, A)
                assert len(yo) == cnt[a_i]
                L[f"y_old_{t}"][sl], L[f"y4_{t}"][sl], L[f"conf_{t}"][sl] = yo, y4, cf
            ON.append(np.stack([np.full(len(sf), a_i), sf, oc, c4, cf4], 1))
            a_i += 1
        print(r.meeting, f"{time.time() - t0:.0f}s", flush=True)
    assert a_i == len(cnt)
    ok = all(np.array_equal(L[f"{k}_50"], ref[kk]) for k, kk in (("y_old", "y_old"), ("y4", "y4"), ("conf", "conf")))
    print("tau=0.5 labels identical to stored v4 dev_targets (y_old, y4, conf):", ok)
    assert ok
    np.savez_compressed(OUT / "dev_tau_labels.npz", **L)
    np.savez_compressed(OUT / "dev_onsets.npz", onsets=np.concatenate(ON))
    print(
        {
            t: {
                k: int((L[f"y4_{t}"] == v).sum())
                for k, v in (("WAIT", 0), ("BC", 1), ("SPEAK", 2), ("OV", 3), ("MASK", -1))
            }
            for t in AS
        }
    )


if __name__ == "__main__":
    main()
