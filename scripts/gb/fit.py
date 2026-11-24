#!/usr/bin/env python
import hashlib, itertools, json, os, sys
from pathlib import Path
import numpy as np, joblib
from rtt.paths import PROC, RESULTS

out = PROC / "gb_policy/frozen"
from rtt.policy.decoding import replay, summarise
from rtt.policy.gb import fit_variant, predict_variant, decide3, UNC_COL

TS2 = [0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
TB2 = [0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.1]
TS3, TB3 = TS2 + [0.8, 0.9], TB2[:-1] + [0.8, 0.9, 1.1]


def key(s_):
    ok = s_["cutin_per_h"] <= s_["human_ov_per_h"]
    return (ok, s_["macro_f1"] if ok else -s_["cutin_per_h"], -s_["falsestart_per_h"] if ok else 0.0)


best, bs = None, None


def main():
    global best, bs, fo
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    res = json.load(open(RESULTS / "gb_policy/dev_results.json"))
    assert res["selected"] == "F46_2b" and res["criteria"]["S1_to_S5_passed"], "variant not selected / S1-S5 not passed"
    z = np.load(PROC / "dev_tables/dev.npz")
    y, meta = z["y"], z["meta"]
    F = np.load(PROC / "gb_policy/dev_F46.npy")
    mid = z["agent_meeting"][meta[:, 0]]
    _, grp = np.unique(mid, return_inverse=True)
    ug = np.unique(grp)
    r = np.random.default_rng(1)
    s = ug.copy()
    r.shuffle(s)
    fo = {g: j % 5 for j, g in enumerate(s)}
    f = np.array([fo[g] for g in grp])
    Ps, Pb = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
    for j in range(5):
        M = fit_variant(F[f != j], y[f != j], "2b", "none")
        a, b = predict_variant(M, F[f == j])
        Ps[f == j], Pb[f == j] = a, b
    for ts, tb, n, g in itertools.product(TS3, TB3, (1, 2, 3), (None, 0.55, 0.43)):
        s_ = summarise(replay(decide3(Ps, Pb, F[:, UNC_COL], meta[:, 0], ts, tb, n, g), y, meta))
        if best is None or key(s_) > key(bs):
            best, bs = (ts, tb, n, g), s_
    print("rule", best, {k: round(v, 3) for k, v in bs.items()})
    M = fit_variant(F, y, "2b", "none")
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(M, out / "models.joblib")
    cfg = dict(
        variant="F46_2b",
        thresholds=dict(speak=best[0], bc=best[1]),
        persistence_steps=best[2],
        entropy_gate=best[3],
        refractory_steps=15,
        unc_col=UNC_COL,
        n_features=46,
        rule="candidate: P_speak>tau_s / P_bc>tau_b (and entropy <= gate if set), held N consecutive steps; SPEAK wins; refractory 15 steps; agent silent only",
        dev_cross_fit_point=bs,
        nested_dev_result=res["variants"]["F46_2b"]["point"],
    )
    json.dump(cfg, open(out / "controller.json", "w"), indent=1)
    print("frozen v3", cfg["thresholds"], "N", best[2], "gate", best[3])


if __name__ == "__main__":
    main()
