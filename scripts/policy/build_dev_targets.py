#!/usr/bin/env python
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

from rtt.policy import targets as T
from rtt.policy.data import MASK as M0, BC as B0, SPEAK as S0, SPEAK_OV as O0


def old_code(r):
    if r.event_type == "BACKCHANNEL":
        return B0
    if r.event_type == "OVERLAP_SHIFT":
        return O0
    if r.event_type == "PAUSE" and r.outcome == "SHIFT":
        return M0 if r.bc_like else S0
    return M0


a = 0
ex = []


def main():
    global a, r, types
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    z = np.load(PROC / "dev_tables/dev.npz")
    y2, meta = z["y"], z["meta"]
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "dev"]
    evs = {c: pd.read_parquet(PROC / f"events/{c}.parquet") for c in ("ami", "alimeeting")}
    N = len(y2)
    Y4 = np.zeros(N, np.int8)
    CF = np.zeros(N, np.int8)
    EVD = np.zeros(N, np.int8)
    YO = np.zeros(N, np.int8)
    t0 = time.time()
    types = T.ami_da_types()
    for r in mf.itertuples():
        zz = np.load(data_path(r.va_path), allow_pickle=True)
        va = zz["va"].astype(bool)
        spk = [str(s) for s in zz["speakers"]]
        keys = [str(k) for k in zz["speaker_keys"]]
        ev = evs[r.corpus]
        ev = ev[(ev.meeting == r.meeting)]
        if r.corpus == "ami":
            DA = {k: (T.ami_dialogue_acts(r.meeting, k, types) if T.ami_has_da(r.meeting, k) else None) for k in keys}
        else:
            ALI = T.ali_intervals(r.wav_paths.split(";"), keys)
        for x in range(va.shape[0]):
            assert z["agent_meeting"][a] == r.meeting and z["agent_x"][a] == x
            yo, y4, cf, evd = T.agent_targets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
                old_code,
            )
            sl = slice(starts[a], starts[a + 1])
            assert len(yo) == cnt[a] and np.array_equal(yo, y2[sl]), f"old labels differ {r.meeting} {x}"
            YO[sl], Y4[sl], CF[sl], EVD[sl] = yo, y4, cf, evd
            a += 1
        print(r.meeting, f"{time.time() - t0:.0f}s", flush=True)
    assert a == len(cnt)
    (PROC / "targets").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "targets/dev_targets.npz", y_old=YO, y4=Y4, conf=CF, evid=EVD)
    print("saved; y_old identical to the stored development labels for all", N, "rows")


if __name__ == "__main__":
    main()
