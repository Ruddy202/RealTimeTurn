import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import rtt.policy.scoring as S
from rtt.paths import CONFIGS, MODELS, PROC, RESULTS
from rtt.policy.decoding import replay, summarise

CFG = json.load(open(CONFIGS / "evaluation.json"))
GRID, TIE, BOOT = CFG["grid"], CFG["tie_width"], CFG["bootstrap"]
LIMITS = {
    r: (CFG["safety_limits"][r]["cutins_per_h_max"], CFG["safety_limits"][r]["falsestarts_per_h_max"])
    for r in ("clean", "old")
}
D = None
GB_DECISIONS = None


def decide(speak, backchannel, ts, tb):
    a = np.zeros(len(speak), np.int8)
    a[backchannel > tb] = 1
    a[speak > ts] = 2
    return a


def strict(a, ruler):
    o = replay(a, D.lab[(ruler, 50)], D.meta)
    return summarise(o), (o["speak_fires"] + o["bc_fires"]) / o["hours"]


def opportunity(speak, backchannel, ruler):
    y = D.lab[(ruler, 50)]
    valid = y != -1
    out = {}
    for name, score, pos in (("speak", speak, 2), ("bc", backchannel, 1)):
        yy = (y[valid] == pos).astype(int)
        s = score[valid].astype(np.float32)
        thresholds = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 120)))
        best = max((0.5 * ((s[yy == 1] > t).mean() + (s[yy == 0] <= t).mean()), t) for t in thresholds)
        out[name] = dict(
            auroc=float(roc_auc_score(yy, s)),
            auprc=float(average_precision_score(yy, s)),
            balanced_acc=float(best[0]),
            threshold_dev_selected=float(best[1]),
            base_rate=float(yy.mean()),
        )
    return out


def paired(a, b):
    out = {}
    for ruler in S.RULERS:
        pa = S.counts_anticipatory(D, a, ruler, 50)
        pb = S.counts_anticipatory(D, b, ruler, 50)
        rng = np.random.default_rng(BOOT["seed"])
        meetings = D.um
        A = np.stack([pa[m] for m in meetings])
        B = np.stack([pb[m] for m in meetings])
        idx = rng.integers(0, len(meetings), (BOOT["replicates"], len(meetings)))
        diffs = {}
        for key in ("macro_f1", "speak_f1", "bc_f1"):
            v = np.array([S.summ_vec(A[i].sum(0))[key] - S.summ_vec(B[i].sum(0))[key] for i in idx])
            diffs[key] = dict(
                point=S.summ_vec(A.sum(0))[key] - S.summ_vec(B.sum(0))[key],
                ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            )
        out[ruler] = diffs
    return out


def run(policy, compare):
    base = MODELS / "policy" / "final" / policy
    z = np.load(base / "dev_scores.npz")
    speak, backchannel = z["Ps"], z["Pb"]
    assert len(speak) == D.N and speak.dtype == np.float32
    params = json.load(open(base / "train_log.json"))["params"]
    grid = []
    for ts in GRID:
        for tb in GRID:
            a = decide(speak, backchannel, ts, tb)
            clean, fires = strict(a, "clean")
            old, _ = strict(a, "old")
            ok = (
                clean["cutin_per_h"] <= LIMITS["clean"][0]
                and clean["falsestart_per_h"] <= LIMITS["clean"][1]
                and old["cutin_per_h"] <= LIMITS["old"][0]
                and old["falsestart_per_h"] <= LIMITS["old"][1]
            )
            grid.append(
                dict(
                    ts=ts,
                    tb=tb,
                    eligible=bool(ok),
                    clean_macro=clean["macro_f1"],
                    old_macro=old["macro_f1"],
                    clean_cutin=clean["cutin_per_h"],
                    clean_fs=clean["falsestart_per_h"],
                    old_cutin=old["cutin_per_h"],
                    old_fs=old["falsestart_per_h"],
                    fires_per_h=fires,
                )
            )
    eligible = [g for g in grid if g["eligible"]]
    res = dict(policy=policy, params=params, grid=grid, n_eligible=len(eligible))
    if not eligible:
        res["selected"] = None
        return res
    best = max(g["clean_macro"] for g in eligible)
    sel = min([g for g in eligible if g["clean_macro"] >= best - TIE], key=lambda g: g["fires_per_h"])
    a = decide(speak, backchannel, sel["ts"], sel["tb"])
    res["selected"] = sel
    report = S.evaluate(D, a, policy, with_ci=True)
    res["report"] = report
    res["opportunity"] = {r: opportunity(speak, backchannel, r) for r in S.RULERS}
    res["paired_vs_gb"] = paired(a, GB_DECISIONS)
    for other in compare:
        ref = json.load(open(RESULTS / "policy" / f"{other}_dev.json"))["selected"]
        zr = np.load(MODELS / "policy" / "final" / other / "dev_scores.npz")
        res[f"paired_vs_{other}"] = paired(a, decide(zr["Ps"], zr["Pb"], ref["ts"], ref["tb"]))
    controls = {}
    for ruler in S.RULERS:
        for method in ("random", "periodic"):
            p_s, p_b = S.control_rates(
                D,
                ruler,
                method,
                report["safety"][ruler]["speak_fires_per_h"],
                report["safety"][ruler]["bc_fires_per_h"],
            )
            runs = [
                S.evaluate(D, S.control_draw(D, ruler, method, p_s, p_b, k), "control", with_ci=False)
                for k in range(20)
            ]
            controls[f"{method}|{ruler}"] = {
                f"{fam}|{ruler}_{t}": float(np.mean([x[fam][f"{ruler}_{t}"]["macro_f1"] for x in runs]))
                for fam in ("anticipatory", "symmetric")
                for t in S.TAUS
            }
    res["controls_macro_f1"] = controls
    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate a policy on the development meetings.")
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--compare", nargs="*", default=[], help="policies whose evaluated decisions are compared by paired bootstrap"
    )
    a = parser.parse_args()
    global D, GB_DECISIONS
    D = S.Dev()
    GB_DECISIONS = np.load(PROC / "gb_policy/dev_nested_decisions.npz")["F46_2b"]
    res = run(a.policy, a.compare)
    (RESULTS / "policy").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RESULTS / "policy" / f"{a.policy}_dev.json", "w"), indent=1, default=float)
    sel = res.get("selected")
    print(
        a.policy,
        "eligible pairs:",
        res["n_eligible"],
        "selected:",
        sel and {k: round(v, 4) if isinstance(v, float) else v for k, v in sel.items()},
    )


if __name__ == "__main__":
    main()
