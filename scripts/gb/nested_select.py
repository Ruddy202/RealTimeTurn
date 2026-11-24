#!/usr/bin/env python
import os
from rtt.paths import PROC, RESULTS

import hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np, joblib
from joblib import Parallel, delayed

from rtt.policy.decoding import replay, summarise
from rtt.policy.gb import fit_variant, predict_variant, decide3, UNC_COL
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = RESULTS / "gb_policy"
CACHE = PROC / "gb_policy/cache"

TS2 = [0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
TB2 = [0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.1]
TS3 = TS2 + [0.8, 0.9]
TB3 = TB2[:-1] + [0.8, 0.9, 1.1]
VARIANTS = {"v2": ("F21", "3c", "none")}


def cfgs_for(vid):
    if vid == "v2":
        return [(ts, tb, 1, None) for ts, tb in itertools.product(TS2, TB2)]
    return [(ts, tb, n, g) for ts, tb, n, g in itertools.product(TS3, TB3, (1, 2, 3), (None, 0.55, 0.43))]


def key(s):
    ok = s["cutin_per_h"] <= s["human_ov_per_h"]
    return (ok, s["macro_f1"] if ok else -s["cutin_per_h"], -s["falsestart_per_h"] if ok else 0.0)


def select_rule(Ps, Pb, unc, yy, mm, cfgs):
    best, bs = None, None
    for ts, tb, n, g in cfgs:
        s = summarise(replay(decide3(Ps, Pb, unc, mm[:, 0], ts, tb, n, g), yy, mm))
        if best is None or key(s) > key(bs):
            best, bs = (ts, tb, n, g), s
    return best, bs


def job(vid, i):
    fn = CACHE / f"{vid}_{i}.pkl"
    if fn.exists():
        return joblib.load(fn)
    t0 = time.time()
    feat, model, wt = VARIANTS[vid]
    F = FEAT[feat]()
    tr, te = np.where(fold != i)[0], np.where(fold == i)[0]
    gtr = grp[tr]
    ug_tr = np.unique(gtr)
    r = np.random.default_rng(1)
    s_ = ug_tr.copy()
    r.shuffle(s_)
    fi = {g: j % 5 for j, g in enumerate(s_)}
    inner = np.array([fi[g] for g in gtr])
    Ftr = np.asarray(F[tr])
    ytr, mtr = y[tr], meta[tr]
    Ps_in, Pb_in = np.zeros(len(tr), np.float32), np.zeros(len(tr), np.float32)
    for j in range(5):
        M = fit_variant(Ftr[inner != j], ytr[inner != j], model, wt)
        a, b = predict_variant(M, Ftr[inner == j])
        Ps_in[inner == j], Pb_in[inner == j] = a, b
    cfg, s_in = select_rule(Ps_in, Pb_in, Ftr[:, UNC_COL], ytr, mtr, cfgs_for(vid))
    M = fit_variant(Ftr, ytr, model, wt)
    Fte = np.asarray(F[te])
    Ps, Pb = predict_variant(M, Fte)
    a_te = decide3(Ps, Pb, Fte[:, UNC_COL], meta[te, 0], *cfg)
    res = dict(vid=vid, fold=i, te=te, a=a_te, Ps=Ps, Pb=Pb, cfg=cfg, inner=s_in, secs=time.time() - t0)
    joblib.dump(res, fn)
    print(f"{vid} fold {i}: cfg={cfg} inner macro {s_in['macro_f1']:.3f} ({res['secs']:.0f}s)", flush=True)
    return res


def main():
    global C, D, F21, F46, FEAT, KEYS, a, brng, ci, fold, fold_of, grp, idx, meta, out, rows_by, sel, summ, ug, v, vid, y
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    z = np.load(PROC / "dev_tables/dev.npz")
    F21, y, meta = z["F"], z["y"], z["meta"]
    F46 = np.load(PROC / "gb_policy/dev_F46.npy", mmap_mode="r")
    assert F46.shape == (len(y), 46) and np.array_equal(F46[:200000, :21], F21[:200000])
    mid = z["agent_meeting"][meta[:, 0]]
    _, grp = np.unique(mid, return_inverse=True)
    ug = np.unique(grp)
    rng = np.random.default_rng(0)
    sh = ug.copy()
    rng.shuffle(sh)
    fold_of = {g: i % 5 for i, g in enumerate(sh)}
    fold = np.array([fold_of[g] for g in grp])
    ami = meta[:, 3] == 1
    agent = meta[:, 0]
    for f, m in itertools.product(("F21", "F46"), ("3c", "2b")):
        VARIANTS[f"{f}_{m}"] = (f, m, "none")
    FEAT = {"F21": lambda: F21, "F46": lambda: F46}
    t0 = time.time()
    jobs = [(v, i) for v in VARIANTS for i in range(5)]
    R = Parallel(n_jobs=5, backend="loky")(delayed(job)(v, i) for v, i in jobs)
    print(f"all nested fits done in {(time.time() - t0) / 60:.1f} min", flush=True)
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
    rows_by = {g: np.where(grp == g)[0] for g in ug}
    out = {}
    C = {}
    dec = {}
    for vid in VARIANTS:
        a = np.zeros(len(y), np.int8)
        Ps = np.zeros(len(y), np.float32)
        Pb = np.zeros(len(y), np.float32)
        cfgs = []
        for r in [r for r in R if r["vid"] == vid]:
            a[r["te"]], Ps[r["te"]], Pb[r["te"]] = r["a"], r["Ps"], r["Pb"]
            cfgs.append(
                dict(
                    fold=r["fold"],
                    cfg=[r["cfg"][0], r["cfg"][1], r["cfg"][2], r["cfg"][3]],
                    inner_macro=r["inner"]["macro_f1"],
                )
            )
        dec[vid] = a
        s = summarise(replay(a, y, meta))
        v = y >= 0
        pc = {
            n: summarise(replay(a[np.where(m)[0]], y[np.where(m)[0]], meta[np.where(m)[0]]))
            for n, m in (("ami", ami), ("alimeeting", ~ami))
        }
        C[vid] = np.array([[replay(a[r_], y[r_], meta[r_])[k] for k in KEYS] for r_ in (rows_by[g] for g in ug)], float)
        out[vid] = dict(
            spec=VARIANTS[vid],
            point=s,
            by_corpus=pc,
            folds=sorted(cfgs, key=lambda c: c["fold"]),
            auprc_speak=float(average_precision_score(y[v] == 2, Ps[v])),
            auroc_speak=float(roc_auc_score(y[v] == 2, Ps[v])),
            auprc_bc=float(average_precision_score(y[v] == 1, Pb[v])),
            auroc_bc=float(roc_auc_score(y[v] == 1, Pb[v])),
            actions_per_h=[
                float((replay(a, y, meta)["act_ctrl"][k]) / s_hours)
                for s_hours in [len(y) * 0.1 / 3600]
                for k in (1, 2)
            ],
        )
        print(
            vid,
            {
                k: round(v_, 3)
                for k, v_ in s.items()
                if k in ("speak_f1", "bc_f1", "macro_f1", "cutin_per_h", "falsestart_per_h", "missed_open")
            },
            flush=True,
        )
    summ = lambda c: summarise(dict(zip(KEYS, c.sum(0))))
    cand = [v for v in VARIANTS if v != "v2" and out[v]["point"]["cutin_per_h"] <= out[v]["point"]["human_ov_per_h"]]
    sel = max(cand, key=lambda v: out[v]["point"]["macro_f1"]) if cand else None
    brng = np.random.default_rng(0)
    idx = [brng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    D = lambda a, b, k: np.array([summ(C[a][i])[k] - summ(C[b][i])[k] for i in idx])
    ci = lambda x, lo, hi: [float(np.percentile(x, lo)), float(np.percentile(x, hi))]
    deltas = {}
    for v in VARIANTS:
        if v == "v2":
            continue
        d = {
            k: D(v, "v2", k)
            for k in ("macro_f1", "speak_f1", "bc_f1", "falsestart_per_h", "missed_open", "cutin_per_h")
        }
        deltas[v] = {
            k: dict(
                point=float(summ(C[v].sum(0, keepdims=True))[k] - summ(C["v2"].sum(0, keepdims=True))[k]),
                ci95=ci(x, 2.5, 97.5),
                ci99=ci(x, 0.5, 99.5),
            )
            for k, x in d.items()
        }
    crit = None
    if sel:
        p, b = out[sel]["point"], out["v2"]["point"]
        dl = deltas[sel]
        S = {}
        S["S1"] = dict(value=dl["macro_f1"], passed=dl["macro_f1"]["ci99"][0] > 0)
        S["S2"] = dict(
            speak=[p["speak_f1"], b["speak_f1"]],
            bc=[p["bc_f1"], b["bc_f1"]],
            passed=p["speak_f1"] >= b["speak_f1"] and p["bc_f1"] >= b["bc_f1"] - 0.01,
        )
        S["S3"] = dict(
            cutin=p["cutin_per_h"], human=p["human_ov_per_h"], passed=p["cutin_per_h"] <= p["human_ov_per_h"]
        )
        fs, ms, fs0, ms0 = p["falsestart_per_h"], p["missed_open"], b["falsestart_per_h"], b["missed_open"]
        S["S4"] = dict(
            false_starts=[fs, fs0],
            missed=[ms, ms0],
            passed=(fs <= fs0 and ms <= ms0 + 0.02) or (ms <= ms0 and fs <= 1.05 * fs0),
        )
        S["S5"] = dict(
            per_corpus={
                c: [out[sel]["by_corpus"][c]["macro_f1"], out["v2"]["by_corpus"][c]["macro_f1"]]
                for c in ("ami", "alimeeting")
            },
            passed=all(
                out[sel]["by_corpus"][c]["macro_f1"] >= out["v2"]["by_corpus"][c]["macro_f1"] - 0.01
                for c in ("ami", "alimeeting")
            ),
        )
        crit = dict(selected=sel, S=S, S1_to_S5_passed=all(v["passed"] for v in S.values()))
    json.dump(
        dict(
            variants=out,
            deltas_vs_v2=deltas,
            selected=sel,
            criteria=crit,
            n=dict(rows=len(y), meetings=len(ug)),
            minutes=(time.time() - t0) / 60,
        ),
        open(OUT / "dev_results.json", "w"),
        indent=1,
    )
    np.savez_compressed(PROC / "gb_policy/dev_nested_decisions.npz", **{k: v for k, v in dec.items()})
    print("\nSELECTED:", sel)
    print(json.dumps(crit, indent=1, default=float) if crit else "no candidate satisfied S3")


if __name__ == "__main__":
    main()
