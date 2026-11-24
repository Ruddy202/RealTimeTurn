#!/usr/bin/env python
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, RESULTS

SEED = 20261117
FRAC = 0.125
val = []


def main():
    global ctr, tr, val
    ROOT = Path(__file__).resolve().parents[2]
    mf = pd.read_csv(PROC / "manifest.csv")
    tr = mf[mf.split_std == "train"]
    assert len(tr) == 327 and set(tr.split_std) == {"train"}
    rng = np.random.default_rng(SEED)
    for c in ("ami", "alimeeting"):
        d = tr[tr.corpus == c].sort_values("meeting")
        order = rng.permutation(len(d))
        tot = d.duration_s.sum()
        acc = 0.0
        for i in order:
            if acc >= FRAC * tot:
                break
            val.append(d.iloc[i].meeting)
            acc += d.iloc[i].duration_s
    val = sorted(val)
    ctr = sorted(set(tr.meeting) - set(val))
    assert not (set(val) & set(ctr)) and len(val) + len(ctr) == 327
    dev_te = set(mf[mf.split_std != "train"].meeting)
    assert not ((set(val) | set(ctr)) & dev_te)
    H = lambda ms: float(tr[tr.meeting.isin(ms)].duration_s.sum() / 3600)
    per = {
        c: dict(
            val_meetings=int(tr[(tr.corpus == c) & tr.meeting.isin(val)].shape[0]),
            train_meetings=int(tr[(tr.corpus == c) & tr.meeting.isin(ctr)].shape[0]),
            val_hours=float(tr[(tr.corpus == c) & tr.meeting.isin(val)].duration_s.sum() / 3600),
            train_hours=float(tr[(tr.corpus == c) & tr.meeting.isin(ctr)].duration_s.sum() / 3600),
        )
        for c in ("ami", "alimeeting")
    }
    out = dict(
        seed=SEED,
        rule="per corpus: meetings shuffled with numpy default_rng(seed) over meetings sorted by id; moved to Controller-VAL until >= 12.5% of the corpus hours",
        target_val_fraction=FRAC,
        n_train=len(ctr),
        n_val=len(val),
        hours_train=H(ctr),
        hours_val=H(val),
        val_fraction_hours=H(val) / (H(val) + H(ctr)),
        per_corpus=per,
        controller_train=ctr,
        controller_val=val,
    )
    (RESULTS / "policy").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "policy/policy_split_rebuilt.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k not in ("controller_train", "controller_val")})


if __name__ == "__main__":
    main()
