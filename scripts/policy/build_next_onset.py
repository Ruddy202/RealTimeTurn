#!/usr/bin/env python
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
from rtt.policy import targets as T
from rtt.policy.data import events_for
from build_dev_labels import agent_onsets

C = PROC / "policy"
pos = 0


def main():
    global pos, r, types
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "train"]
    N = len(np.load(C / "train_y4.npy", mmap_mode="r"))
    NC = np.full(N, 9, np.int8)
    NF = np.zeros(N, np.int8)
    NE = np.zeros(N, np.int8)
    evs = {c: events_for(c) for c in ("ami", "alimeeting")}
    types = T.ami_da_types()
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
            sf, oc, c4, cf4, ev4 = agent_onsets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
            )
            S = va.shape[1] // 5 - 5
            f0 = 5 * (np.arange(S) + 1)
            j = np.searchsorted(sf, f0)
            ok = j < len(sf)
            sl = slice(pos, pos + S)
            NC[sl][ok] = c4[j[ok]]
            NF[sl][ok] = cf4[j[ok]]
            NE[sl][ok] = ev4[j[ok]]
            pos += S
    assert pos == N
    C.mkdir(parents=True, exist_ok=True)
    np.save(C / "train_next_cls.npy", NC)
    np.save(C / "train_next_conf.npy", NF)
    np.save(C / "train_next_evid.npy", NE)
    print("saved")


if __name__ == "__main__":
    main()
