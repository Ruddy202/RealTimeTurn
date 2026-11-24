#!/usr/bin/env python
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
from rtt.policy import targets as T
from rtt.policy.data import MASK as M0, WAIT as W0, events_for
from build_dev_labels import agent_onsets

HIGH = 2
C = PROC / "policy"


def labels_evd(va, x, sf, oc, c4, cf4, ev4, A=5):
    K, n = va.shape
    S0_ = n // 5 - 5
    a = va[x]
    yo = np.zeros(S0_, np.int8)
    y4 = np.zeros(S0_, np.int8)
    cf = np.zeros(S0_, np.int8)
    evd = np.zeros(S0_, np.int8)
    nxt = np.full(S0_, -1, np.int16)
    for k in range(S0_):
        f0 = 5 * (k + 1)
        j = np.searchsorted(sf, f0)
        if j < len(sf):
            nxt[k] = min(int(sf[j]) - f0, 500)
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
    return yo, y4, cf, evd, nxt


def main():
    global EV, r, types
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "train"]
    assert len(mf) == 327
    Y4 = np.load(C / "train_y4.npy")
    CF = np.load(C / "train_conf.npy")
    YO = np.load(C / "train_y_old.npy")
    idx = json.load(open(C / "train_index.json"))
    assert list(mf.meeting) == idx["meetings"]
    evs = {c: events_for(c) for c in ("ami", "alimeeting")}
    types = T.ami_da_types()
    EV = np.zeros(len(Y4), np.int8)
    NX = np.zeros(len(Y4), np.int16)
    pos = 0
    t0 = time.time()
    for mi, r in enumerate(mf.itertuples()):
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
            sf, oc, c4, cf4, ev4 = agent_onsets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
            )
            yo, y4, cf, evd, nxt = labels_evd(va, x, sf, oc, c4, cf4, ev4)
            S = len(yo)
            sl = slice(pos, pos + S)
            assert (
                np.array_equal(yo, YO[sl]) and np.array_equal(y4, Y4[sl]) and np.array_equal(cf, CF[sl])
            ), f"stored labels differ {r.meeting} {x}"
            EV[sl], NX[sl] = evd, nxt
            pos += S
        print(mi, r.meeting, f"{time.time() - t0:.0f}s", flush=True)
    assert pos == len(Y4)
    C.mkdir(parents=True, exist_ok=True)
    np.save(C / "train_evid.npy", EV)
    np.save(C / "train_next_onset.npy", NX)
    print("saved", {int(k): int((EV == k).sum()) for k in np.unique(EV)})


if __name__ == "__main__":
    main()
