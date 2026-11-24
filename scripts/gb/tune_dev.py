#!/usr/bin/env python
import itertools, json, sys
from pathlib import Path
import numpy as np
from rtt.paths import PROC, RESULTS

from rtt.policy.decoding import *
from rtt.policy.data import *


def decide2(P, ts, tb):
    a = np.zeros(len(P), np.int8)
    a[P[:, 1] > tb] = 1
    a[P[:, 2] > ts] = 2
    return a


def key(s):
    ok = s["cutin_per_h"] <= s["human_ov_per_h"]
    return (ok, s["macro_f1"] if ok else -s["cutin_per_h"])


TS = [0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
TB = [0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.1]

# baselines
# bootstrap by meeting
KEYS = [
    "hours",
    "speak_events",
    "speak_recalled",
    "speak_fires",
    "speak_hits",
    "bc_events",
    "bc_recalled",
    "bc_fires",
    "bc_hits",
    "cutins",
    "falsestarts",
    "human_overlap_takeovers",
]


def agg(gs):
    return summarise({k: sum(per[g][k] for g in gs) for k in KEYS})


def main():
    global P, a, boot, grp, meta, per, rng, ug, y
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    z = np.load(PROC / "dev_tables/dev.npz")
    F, y, meta = z["F"], z["y"], z["meta"]
    mid = z["agent_meeting"][meta[:, 0]]
    _, grp = np.unique(mid, return_inverse=True)
    P = crossfit_probs(F, y, grp)
    np.savez_compressed(PROC / "dev_tables/dev_oof.npz", P=P.astype(np.float16))
    res = [((ts, tb), summarise(replay(decide2(P, ts, tb), y, meta))) for ts, tb in itertools.product(TS, TB)]
    (ts, tb), s = max(res, key=lambda t: key(t[1]))
    print(
        "best",
        ts,
        tb,
        {k: round(v, 3) for k, v in s.items()},
        "edge:",
        ts in (TS[0], TS[-1]),
        tb in (TB[0], TB[-2]),
        flush=True,
    )
    a = decide2(P, ts, tb)
    o = replay(a, y, meta)
    d1 = json.load(open(RESULTS / "gb_baseline/dev_results.json"))
    P1 = np.load(PROC / "pseudo_agent/dev_oof.npz")["P"].astype(np.float32)
    a1 = decide(P1, d1["best_costs"], F[:, -1], d1["unc_thr"])
    o1 = replay(a1, y, meta)
    s1 = summarise(o1)
    v1_old = d1["point"]
    base = {"always_wait": summarise(replay(np.zeros(len(y), np.int8), y, meta))}
    rk = [
        (k, summarise(replay(np.where(meta[:, 4] == k, 2, 0).astype(np.int8), y, meta))) for k in (2, 3, 4, 5, 6, 8, 10)
    ]
    kb = max(rk, key=lambda t: key(t[1]))
    base["release_plus_k_oracle_va"] = dict(kb[1], k_steps=kb[0])
    base["v1_cost_matrix"] = s1
    ug = np.unique(grp)
    rows_by = {g: np.where(grp == g)[0] for g in ug}
    per = {g: replay(a[r], y[r], meta[r]) for g, r in rows_by.items()}
    rng = np.random.default_rng(0)
    boot = [agg(rng.choice(ug, len(ug))) for _ in range(500)]
    ci = {
        k: [float(np.percentile([b[k] for b in boot], 2.5)), float(np.percentile([b[k] for b in boot], 97.5))]
        for k in boot[0]
    }
    ami = meta[:, 3] == 1
    corp = {
        n: summarise(replay(a[np.where(m)[0]], y[np.where(m)[0]], meta[np.where(m)[0]]))
        for n, m in (("ami", ami), ("alimeeting", ~ami))
    }
    ge = o["gap_err"] * 0.1
    gerr = dict(median=float(np.median(ge)), mean=float(ge.mean()), mae=float(np.abs(ge).mean()), n=int(len(ge)))
    hrs = len(y) * 0.1 / 3600
    (RESULTS / "gb_baseline").mkdir(parents=True, exist_ok=True)
    json.dump(
        dict(
            thresholds=dict(speak=ts, bc=tb),
            point=s,
            ci95=ci,
            by_corpus=corp,
            baselines=base,
            v1_on_v4_labels=s1,
            v1_old_labels=v1_old,
            gap_err=gerr,
            gap_err_s=ge.tolist(),
            gap_fire_s=(o["gap_fire"] * 0.1).tolist(),
            gap_human_s=(o["gap_human"] * 0.1).tolist(),
            dist=dict(
                ctrl_per_h=(o["act_ctrl"] / hrs).tolist(),
                human_per_h=dict(
                    speak=o["speak_events"] / hrs, bc=o["bc_events"] / hrs, speak_ov=o["human_overlap_takeovers"] / hrs
                ),
            ),
            grid=[dict(speak=a_, bc=b_, **s_) for (a_, b_), s_ in res],
            n=dict(rows=len(y), agents=int(meta[:, 0].max() + 1), meetings=len(ug), hours=hrs),
        ),
        open(RESULTS / "gb_baseline/dev_results.json", "w"),
        indent=1,
    )
    print("v1 on v4 labels", {k: round(v, 3) for k, v in s1.items()})
    print("gap err", gerr)
    print(
        "baselines",
        {
            k: {
                a_: round(b_, 3)
                for a_, b_ in v.items()
                if a_ in ("speak_f1", "bc_f1", "cutin_per_h", "falsestart_per_h")
            }
            for k, v in base.items()
        },
    )
    print(
        {k: [round(x, 3) for x in v] for k, v in ci.items() if k in ("speak_f1", "bc_f1", "cutin_per_h", "missed_open")}
    )


if __name__ == "__main__":
    main()
