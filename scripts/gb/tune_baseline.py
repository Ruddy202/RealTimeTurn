#!/usr/bin/env python
import itertools, json, sys, time
from pathlib import Path
import numpy as np
from rtt.paths import PROC, RESULTS

from rtt.policy.decoding import *
from rtt.policy.data import *

# calibration check (OOF): ECE per class
cal = {}


def score(a):
    o = replay(a, y, meta)
    s = summarise(o)
    return o, s


def feasible(s):
    return s["cutin_per_h"] <= s["human_ov_per_h"]


def key(s):
    return (feasible(s), s["macro_f1"] if feasible(s) else -s["cutin_per_h"])


MISS = [0.3, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12]
res = []
# cost sweep (c_miss) at the other chosen costs, for the trade-off figure
sweep = []
# baselines
base = {}
th = []

B = []
per = {}


def agg(gs):
    keys = [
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
    return summarise({k: sum(per[g][k] for g in gs) for k in keys})


corp = {}

# action distribution


def main():
    global b, boot, grp, meta, p, rng, sil, t, ug, y
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    z = np.load(PROC / "pseudo_agent/dev.npz")
    F, y, meta = z["F"], z["y"], z["meta"]
    mid = z["agent_meeting"][meta[:, 0]]
    _, grp = np.unique(mid, return_inverse=True)
    t0 = time.time()
    P = crossfit_probs(F, y, grp)
    print("crossfit", round(time.time() - t0), "s", flush=True)
    unc = F[:, -1]
    unc_thr = float(np.quantile(unc, 0.9))
    m3 = np.isin(y, [0, 1, 2])
    for j, nme in enumerate(["WAIT", "BC", "SPEAK"]):
        p, t = P[m3, j], (y[m3] == CLASSES[j])
        b = np.minimum((p * 15).astype(int), 14)
        ece = sum(abs(t[b == i].mean() - p[b == i].mean()) * (b == i).sum() for i in range(15) if (b == i).any()) / len(
            p
        )
        cal[nme] = dict(ece=float(ece), prevalence=float(t.mean()), mean_p=float(p.mean()))
    print(cal, flush=True)
    grid = [
        dict(miss=a, mbc=b, fbc=c)
        for a, b, c in itertools.product(MISS, [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4], [0.025, 0.05, 0.1, 0.2, 0.4, 0.8])
    ]
    for c in grid:
        o, s = score(decide(P, c, unc, unc_thr))
        res.append((c, s))
    v1 = [t for t in res if t[0]["mbc"] <= 0.8 and t[0]["fbc"] >= 0.1]
    best_v1 = max(v1, key=lambda t: key(t[1]))
    best_c, best_s = max(res, key=lambda t: key(t[1]))
    print("best", best_c, {k: round(v, 3) for k, v in best_s.items()}, flush=True)
    for cm in [0.3, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 40]:
        c = dict(best_c, miss=cm)
        sweep.append(dict(miss=cm, **score(decide(P, c, unc, unc_thr))[1]))
    base["always_wait"] = summarise(replay(np.zeros(len(y), np.int8), y, meta))
    sil = meta[:, 4]
    rk = [(k, summarise(replay(np.where(sil == k, 2, 0).astype(np.int8), y, meta))) for k in (2, 3, 4, 5, 6, 8, 10)]
    base["release_plus_k_oracle_va"] = dict(
        max(rk, key=lambda t: key(t[1]))[1], k_steps=max(rk, key=lambda t: key(t[1]))[0]
    )
    for ts in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        for tb in (0.1, 0.2, 0.3, 0.5, 1.1):
            a = np.zeros(len(y), np.int8)
            a[P[:, 1] > tb] = 1
            a[P[:, 2] > ts] = 2
            th.append(((ts, tb), summarise(replay(a, y, meta))))
    bt = max(th, key=lambda t: key(t[1]))
    base["calibrated_threshold_no_costs"] = dict(bt[1], thr_speak=bt[0][0], thr_bc=bt[0][1])
    a = decide(P, best_c, unc, unc_thr)
    o = replay(a, y, meta)
    s = summarise(o)
    gap_f = (o["gap_fire"] * 0.1).tolist()
    gap_h = (o["gap_human"] * 0.1).tolist()
    ug = np.unique(grp)
    rng = np.random.default_rng(0)
    rows_by = {g: np.where(grp == g)[0] for g in ug}
    for g in ug:
        r = rows_by[g]
        per[g] = replay(a[r], y[r], meta[r])
    boot = [agg(rng.choice(ug, len(ug))) for _ in range(500)]
    ci = {
        k: [float(np.percentile([b[k] for b in boot], 2.5)), float(np.percentile([b[k] for b in boot], 97.5))]
        for k in boot[0]
    }
    ami = meta[:, 3] == 1
    for nme, sel in (("ami", ami), ("alimeeting", ~ami)):
        r = np.where(sel)[0]
        corp[nme] = summarise(replay(a[r], y[r], meta[r]))
    fires = refractory(a, y != MASK, meta[:, 0])
    sp = fires[a[fires] == 2]
    s_, e_ = runs(y, SPEAK_OV, meta[:, 0])
    pos = np.searchsorted(sp, s_)
    rec = ((pos < len(sp)) & (sp[np.minimum(pos, len(sp) - 1)] <= e_)).mean()
    hrs = len(y) * 0.1 / 3600
    dist = dict(
        ctrl_per_h=(o["act_ctrl"] / hrs).tolist(),
        human_per_h=dict(
            speak=o["speak_events"] / hrs, bc=o["bc_events"] / hrs, speak_ov=o["human_overlap_takeovers"] / hrs
        ),
    )
    (RESULTS / "gb_baseline").mkdir(parents=True, exist_ok=True)
    json.dump(
        dict(
            calibration=cal,
            best_costs=best_c,
            best_grid_v1=dict(costs=best_v1[0], **best_v1[1]),
            unc_thr=unc_thr,
            point=s,
            ci95=ci,
            by_corpus=corp,
            baselines=base,
            sweep=sweep,
            gap_fire_s=gap_f,
            gap_human_s=gap_h,
            speak_ov_recalled=float(rec),
            dist=dist,
            n=dict(rows=len(y), agents=int(meta[:, 0].max() + 1), meetings=len(ug)),
            grid=[dict(c, **s_) for c, s_ in res],
        ),
        open(RESULTS / "gb_baseline/dev_results.json", "w"),
        indent=1,
    )
    (PROC / "pseudo_agent").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "pseudo_agent/dev_oof.npz", P=P.astype(np.float16))
    print("point", {k: round(v, 3) for k, v in s.items()})
    print("baselines", {k: {a: round(b, 3) for a, b in v.items()} for k, v in base.items()})


if __name__ == "__main__":
    main()
