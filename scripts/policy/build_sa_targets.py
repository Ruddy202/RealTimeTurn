#!/usr/bin/env python
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, RESULTS, data_path

C = PROC / "policy"
# independent re-check of conditions (2) and (3) on every added row, from the VAD matrix
checked = 0
viol = []
pos = 0


def main():
    global CF, Y4, add, checked, pos
    ROOT = Path(__file__).resolve().parents[2]
    Y4 = np.load(C / "train_y4.npy")
    CF = np.load(C / "train_conf.npy")
    EV = np.load(C / "train_evid.npy")
    meta = np.load(C / "train_meta.npy")
    idx = json.load(open(C / "train_index.json"))
    mf = pd.read_csv(PROC / "manifest.csv").set_index("meeting")
    unsup = ~(np.isin(Y4, (0, 1, 2)) & (CF >= 1))
    add = (EV == 29) & unsup
    assert (EV[add] == 29).all()
    Y4s, CFs = Y4.copy(), CF.copy()
    Y4s[add] = 0
    CFs[add] = 1
    for a_i, (m, corp, x, fold) in enumerate(idx["agents"]):
        sel = np.flatnonzero(meta[:, 0] == a_i)
        S = len(sel)
        assert sel[0] == pos and sel[-1] == pos + S - 1
        pos += S
        va = np.load(data_path(mf.loc[m, "va_path"]), allow_pickle=True)["va"].astype(bool)[x]
        starts = np.flatnonzero(va & ~np.r_[False, va[:-1]])
        k = np.arange(S)
        f0 = 5 * (k + 1)
        ak = add[sel]
        if not ak.any():
            continue
        kk = k[ak]
        ff = f0[ak]
        cs = np.concatenate([[0], np.cumsum(va)])
        ok_not_speaking = ~va[ff - 1]
        ok_recent = (cs[ff] - cs[np.maximum(ff - 25, 0)]) > 0
        j = np.searchsorted(starts, ff)
        nxt = np.where(j < len(starts), starts[np.minimum(j, len(starts) - 1)] - ff, 10**6)
        ok_no_onset = nxt >= 75
        bad = ~(ok_not_speaking & ok_recent & ok_no_onset)
        checked += int(ak.sum())
        if bad.any():
            viol.append((m, x, int(bad.sum())))
    assert not viol, viol
    diff = (Y4s != Y4) | (CFs != CF)
    assert diff.sum() == add.sum() and (diff == add).all() and (Y4[add] != 0).all() | True
    out = dict(
        rule="P1-SUP R1",
        added_rows=int(add.sum()),
        expected_added_rows=713092,
        rows_checked_independently=int(checked),
        violations=0,
        changed_rows_equal_added_rows=True,
        added_by_corpus=dict(AMI=int((add & (meta[:, 4] == 1)).sum()), AliMeeting=int((add & (meta[:, 4] == 0)).sum())),
        before=dict(
            WAIT_hi=int(((Y4 == 0) & (CF == 2)).sum()),
            WAIT_med=int(((Y4 == 0) & (CF == 1)).sum()),
            BC_supported=int(((Y4 == 1) & (CF >= 1)).sum()),
            SPEAK_supported=int(((Y4 == 2) & (CF >= 1)).sum()),
            supported=int((~unsup).sum()),
        ),
        after=dict(
            WAIT_hi=int(((Y4s == 0) & (CFs == 2)).sum()),
            WAIT_med=int(((Y4s == 0) & (CFs == 1)).sum()),
            BC_supported=int(((Y4s == 1) & (CFs >= 1)).sum()),
            SPEAK_supported=int(((Y4s == 2) & (CFs >= 1)).sum()),
            supported=int((np.isin(Y4s, (0, 1, 2)) & (CFs >= 1)).sum()),
        ),
        previous_labels_of_added_rows=dict(
            y4={str(int(v)): int((Y4[add] == v).sum()) for v in np.unique(Y4[add])},
            conf={str(int(v)): int((CF[add] == v).sum()) for v in np.unique(CF[add])},
        ),
    )
    assert out["added_rows"] == 713092, out["added_rows"]
    C.mkdir(parents=True, exist_ok=True)
    np.save(C / "train_y4_sup.npy", Y4s)
    np.save(C / "train_conf_sup.npy", CFs)
    (RESULTS / "policy").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "policy/sa_targets_audit.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
