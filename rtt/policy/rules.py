import numpy as np
from rtt.policy.decoding import replay, summarise

KEY_UNC = 20
TS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TB = [0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1]
MS = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24]
MB = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 1e9]
LAMS = [0.0, 2.0, 6.0]


def decide_indep(Ps, Pb, unc, ts, tb, lam):
    """two independent opportunity scores; thresholds are raised with predictor uncertainty (lam=0"""
    f = 1.0 + lam * unc
    a = np.zeros(len(Ps), np.int8)
    a[Pb > np.minimum(tb * f, 1.1)] = 1
    a[Ps > np.minimum(ts * f, 1.1)] = 2
    return a


def decide_hier(P3, unc, ms, mb, lam):
    """expected-cost arbitration over WAIT / BC / SPEAK with explicit abstention"""
    f = 1.0 + lam * unc
    pw, pb, ps = P3[:, 0], P3[:, 1], P3[:, 2]
    c_wait = pb * 0.7 + ps * 1.0
    c_bc = pw * mb * f + ps * 0.5
    c_sp = pw * ms * f + pb * 1.0
    return np.argmin(np.stack([c_wait, c_bc, c_sp], 1), 1).astype(np.int8)


def objective(s):
    ok = s["cutin_per_h"] <= s["human_ov_per_h"]
    return (ok, s["macro_f1"] if ok else -s["cutin_per_h"], -s["falsestart_per_h"] if ok else 0.0)


def eval_labels(y4, conf, y_old, kind):
    """labels used for scoring"""
    if kind == "old":
        return y_old
    return np.where((conf == 2) | (y4 == 3), y4, -1).astype(np.int8)
