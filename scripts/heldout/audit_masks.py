#!/usr/bin/env python
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, MODELS, RESULTS, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
import rtt.policy.scoring as S
from rtt.policy.decoding import refractory

F = {}


def main():
    global D, act, hours, masks, nm
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    D = S.Dev()
    z = np.load(PROC / "dev_tables/dev.npz")
    meta = D.meta
    N = D.N
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    mf = pd.read_csv(PROC / "manifest.csv").set_index("meeting")
    own = np.zeros(N, bool)
    for a in range(len(cnt)):
        va = np.load(data_path(mf.loc[str(z["agent_meeting"][a])].va_path), allow_pickle=True)["va"].astype(bool)[
            int(z["agent_x"][a])
        ]
        k = np.arange(cnt[a])
        own[starts[a] : starts[a + 1]] = va[5 * (k + 1) - 1]
    masks = {"clean": D.lab[("clean", 50)] != -1, "old": D.lab[("old", 50)] != -1, "mine": z["y"] != -1, "raw": ~own}
    print(
        "rows",
        N,
        "own-speech rows",
        int(own.sum()),
        "| own-speech rows that are MASK in old labels:",
        float((~masks["old"][own]).mean()),
        "in clean:",
        float((~masks["clean"][own]).mean()),
    )
    print(
        "valid share: clean %.3f old %.3f mine %.3f raw %.3f"
        % tuple(masks[k].mean() for k in ("clean", "old", "mine", "raw")),
        "| mine==old:",
        bool((masks["mine"] == masks["old"]).all()),
    )
    v3 = np.load(PROC / "gb_policy/dev_nested_decisions.npz")["F46_2b"].astype(np.int8)
    sc = np.load(MODELS / "policy/final/sa/dev_scores.npz")
    sel = json.load(open(RESULTS / "policy/sa_dev.json"))["selected"]
    a1 = np.zeros(N, np.int8)
    a1[sc["Pb"] > sel["tb"]] = 1
    a1[sc["Ps"] > sel["ts"]] = 2
    hours = N * 0.1 / 3600
    for nm, act in (("v3(nested)", v3), ("P1-SUP", a1)):
        F[nm] = {k: refractory(act, m, D.agent) for k, m in masks.items()}
        print(nm, {k: "%.1f/h" % (len(f) / hours) for k, f in F[nm].items()})
        for a, b in (("mine", "old"), ("old", "raw"), ("clean", "raw"), ("clean", "old")):
            A, B = set(F[nm][a].tolist()), set(F[nm][b].tolist())
            print(
                "   ",
                a,
                "vs",
                b,
                ": |A|=%d |B|=%d  A&B=%d  A-B=%d  (A subset of B: %s)"
                % (len(A), len(B), len(A & B), len(A - B), A <= B),
            )
        af = {k: act[f] for k, f in F[nm].items()}
        print(
            "    actions in each stream agree where rows are shared: ",
            all(
                (act[list(set(F[nm][a].tolist()) & set(F[nm][b].tolist()))] >= 1).all()
                for a, b in (("old", "raw"), ("clean", "raw"))
            ),
        )


if __name__ == "__main__":
    main()
