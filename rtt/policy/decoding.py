import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .data import WAIT, BC, SPEAK, SPEAK_OV, MASK

REFRACT = 15  # steps (1.5 s) the agent is "talking" after a fire
CLASSES = np.array([WAIT, BC, SPEAK])


def fit_probs(F, y):
    m = np.isin(y, CLASSES)
    clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0
    )
    clf.fit(F[m], y[m])
    return clf


def crossfit_probs(F, y, group, k=5, seed=0):
    """Out-of-fold P [N,3] (WAIT, BC, SPEAK) for every row, folds grouped by meeting"""
    rng = np.random.default_rng(seed)
    ug = np.unique(group)
    rng.shuffle(ug)
    fold = {g: i % k for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in group])
    P = np.zeros((len(y), 3), np.float32)
    for i in range(k):
        clf = fit_probs(F[f != i], y[f != i])
        P[f == i] = clf.predict_proba(F[f == i])
    return P


def cost_matrix(c):
    """rows = action (WAIT, BC, SPEAK), cols = outcome state (WAIT, BC, SPEAK)"""
    return np.array([[0.0, c["mbc"], c["miss"]], [c["fbc"], 0.0, 0.5 * c["miss"]], [1.0, 1.0, 0.0]])


def decide(P, c, unc=None, unc_thr=None):
    a = np.argmin(P @ cost_matrix(c).T, axis=1).astype(np.int8)  # 0 WAIT, 1 BC, 2 SPEAK (same codes as the labels)
    if unc is not None and unc_thr is not None:
        a[unc > unc_thr] = 0
    return a


def refractory(a, valid, agent):
    """Sequential dedup: after a fire the agent is silent for REFRACT steps"""
    idx = np.where((a > 0) & valid)[0]
    keep = []
    last_agent, last_i = -1, -(10**9)
    for i in idx:
        if agent[i] != last_agent:
            last_agent, last_i = agent[i], -(10**9)
        if i - last_i >= REFRACT:
            keep.append(i)
            last_i = i
    return np.array(keep, int)


def runs(y, code, agent):
    """Event runs of label `code`: returns (start, end) row index pairs (inclusive) of contiguous same-agent rows"""
    m = y == code
    d = np.diff(np.r_[0, m.astype(int), 0])
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0] - 1
    ok = agent[s] == agent[e]
    return s[ok], e[ok]


def replay(a, y, meta, pool=None):
    """Event-level metrics of decisions a [N] (0/1/2) against pseudo-agent labels y [N]"""
    ag, oth, sil = meta[:, 0], meta[:, 2].astype(bool), meta[:, 4]
    valid = y != MASK
    fires = refractory(a, valid, ag)
    fa = a[fires]
    fy = y[fires]
    out = {"n_steps": len(y), "hours": len(y) * 0.1 / 3600}
    for name, act, code in (("speak", 2, SPEAK), ("bc", 1, BC)):
        sel = fa == act
        n_f = int(sel.sum())
        hit_rows = fires[sel & (fy == code)]
        s, e = runs(y, code, ag)
        # event recalled if any fire of this action falls in [s, e]
        pos = np.searchsorted(hit_rows, s)
        rec = (
            (pos < len(hit_rows)) & (hit_rows[np.minimum(pos, max(len(hit_rows) - 1, 0))] <= e)
            if len(hit_rows)
            else np.zeros(len(s), bool)
        )
        out[f"{name}_events"] = len(s)
        out[f"{name}_recalled"] = int(rec.sum())
        out[f"{name}_fires"] = n_f
        out[f"{name}_hits"] = len(hit_rows)
    sp = fires[fa == 2]
    cut = sp[oth[sp] & (y[sp] != SPEAK) & (y[sp] != SPEAK_OV)]
    fs = sp[~oth[sp] & (y[sp] != SPEAK)]
    out["cutins"] = len(cut)
    out["falsestarts"] = len(fs)
    out["human_overlap_takeovers"] = len(runs(y, SPEAK_OV, ag)[0])

    hs = fires[(fa == 2) & (fy == SPEAK)]
    s2, e2 = runs(y, SPEAK, ag)
    pos2 = np.searchsorted(hs, s2)
    ok2 = (pos2 < len(hs)) & (hs[np.minimum(pos2, max(len(hs) - 1, 0))] <= e2) if len(hs) else np.zeros(len(s2), bool)
    out["gap_err"] = (
        (sil[hs[pos2[ok2]]].astype(int) - sil[e2[ok2]].astype(int)).astype(np.int16)
        if ok2.any()
        else np.zeros(0, np.int16)
    )
    out["gap_fire"] = sil[sp[(y[sp] == SPEAK)]].astype(
        np.int16
    )  # steps since another speaker was last active, at hit fires
    s, e = runs(y, SPEAK, ag)
    out["gap_human"] = sil[e].astype(np.int16)  # same, at the last label step before X's real onset
    out["act_ctrl"] = np.array([(fa == 0).sum(), (fa == 1).sum(), (fa == 2).sum()])
    return out


def prf(h, f, n):
    p = h / f if f else 0.0
    r = h / n if n else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarise(o):
    ps, rs, fs = prf(o["speak_hits"], o["speak_fires"], o["speak_events"])
    pb, rb, fb = prf(o["bc_hits"], o["bc_fires"], o["bc_events"])
    # event recall uses recalled events, precision uses hits
    rs = o["speak_recalled"] / max(o["speak_events"], 1)
    rb = o["bc_recalled"] / max(o["bc_events"], 1)
    fs = 2 * ps * rs / (ps + rs) if ps + rs else 0.0
    fb = 2 * pb * rb / (pb + rb) if pb + rb else 0.0
    h = o["hours"]
    return dict(
        speak_p=ps,
        speak_r=rs,
        speak_f1=fs,
        bc_p=pb,
        bc_r=rb,
        bc_f1=fb,
        macro_f1=(fs + fb) / 2,
        cutin_per_h=o["cutins"] / h,
        falsestart_per_h=o["falsestarts"] / h,
        missed_open=1 - rs,
        human_ov_per_h=o["human_overlap_takeovers"] / h,
    )
