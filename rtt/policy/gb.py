import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from .data import LOGIT, features

N_NEW, W = 25, 25
HGB = dict(
    max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0
)


def _lag(a, d):
    return np.concatenate([np.repeat(a[:1], d), a[:-d]]) if d else a


def _roll(a, w, fn):
    """causal rolling reduction over the last w steps (fewer at the start"""
    pad = np.concatenate([np.repeat(a[:1], w - 1), a])
    return fn(sliding_window_view(pad, w), axis=1)


def new_features(p, x):
    K, S, _ = p.shape
    oth = np.delete(p, x, axis=0)
    po_max = oth.max(0)
    po_nor = 1 - np.prod(1 - oth, 0)
    px = p[x]
    a0, a1, a2 = po_max[:, 0], po_max[:, 1], po_max[:, 2]
    l0, l1, l2 = LOGIT(a0), LOGIT(a1), LOGIT(a2)
    cols = []
    for d in (2, 5):
        cols.append(l0 - _lag(l0, d))  # 1-2
    for d in (2, 5):
        cols.append(l1 - _lag(l1, d))  # 3-4
    for w in (5, 10, 25):
        cols.append(_roll(a0, w, np.min))
        cols.append(_roll(a0, w, np.max))  # 5-10
    ar = np.arange(S)
    above = a0 > 0.5
    last = np.maximum.accumulate(np.where(above, ar, -(10**6)))
    cols.append(np.minimum(ar - last, W).astype(np.float32))  # 11
    chg = np.r_[True, above[1:] != above[:-1]]
    start = np.maximum.accumulate(np.where(chg, ar, 0))
    cols.append(np.minimum(ar - start + 1, W).astype(np.float32))  # 12
    cols.append((oth[:, :, 0] > 0.5).sum(0).astype(np.float32))  # 13
    cols.append(_lag(a1, 5))
    cols.append(_lag(a1, 10))
    cols.append(_lag(a2, 10))  # 14-16
    nor = po_nor[:, 0]
    cols.append(_roll(nor, 5, np.mean))
    cols.append(_roll(nor, 25, np.mean))  # 17-18
    x0 = px[:, 0]
    cols.append(_roll(x0, 10, np.mean))
    cols.append(_roll(x0, 25, np.mean))
    cols.append(_roll(x0, 10, np.max))
    cols.append(_roll(x0, 25, np.max))  # 19-22
    lx = LOGIT(x0)
    cols.append(lx - _lag(lx, 5))  # 23
    q = np.clip(p, 1e-6, 1 - 1e-6)
    unc = (-(q * np.log2(q) + (1 - q) * np.log2(1 - q))).mean((0, 2))
    cols.append(_lag(unc, 5))
    cols.append(_roll(unc, 10, np.mean))  # 24-25
    out = np.stack(cols, 1).astype(np.float32)
    assert out.shape == (S, N_NEW)
    return out


def features3(p, x):
    return np.concatenate([features(p, x), new_features(p, x)], 1)


UNC_COL = 20


def _w(yb):
    """sqrt-balanced sample weights for labels yb (any number of classes)"""
    cls, cnt = np.unique(yb, return_counts=True)
    wc = {c: np.sqrt(len(yb) / (len(cls) * n)) for c, n in zip(cls, cnt)}
    return np.array([wc[v] for v in yb], np.float32)


def fit_variant(F, y, model, weights):
    """model '3c' | '2b'; weights 'none' | 'sqrt'. Returns a dict that predict_variant understands"""
    m = np.isin(y, (0, 1, 2))
    X, yy = F[m], y[m]

    def fit(Xf, yf):
        return HistGradientBoostingClassifier(**HGB).fit(Xf, yf, sample_weight=_w(yf) if weights == "sqrt" else None)

    if model == "3c":
        return dict(kind="3c", clf=fit(X, yy))
    ms = np.isin(yy, (0, 1)) | (yy == 2)
    mb = np.isin(yy, (0, 2)) | (yy == 1)
    return dict(kind="2b", spk=fit(X[ms], (yy[ms] == 2).astype(np.int8)), bc=fit(X[mb], (yy[mb] == 1).astype(np.int8)))


def predict_variant(M, F):
    """-> (P_speak [N], P_bc [N]) float32"""
    if M["kind"] == "3c":
        P = M["clf"].predict_proba(F).astype(np.float32)
        return P[:, 2], P[:, 1]
    return M["spk"].predict_proba(F)[:, 1].astype(np.float32), M["bc"].predict_proba(F)[:, 1].astype(np.float32)


def consecutive(c, agent):
    ar = np.arange(len(c))
    newag = np.r_[True, agent[1:] != agent[:-1]]
    last = np.maximum.accumulate(
        np.where(~c, ar, np.where(newag, ar - 1, -1))
    )  # last position at which the run was broken
    return np.where(c, ar - last, 0)


def decide3(Ps, Pb, unc, agent, ts, tb, N=1, g=None):
    """per-step action codes (0 WAIT, 1 BC, 2 SPEAK) BEFORE the refractory"""
    ok = np.ones(len(Ps), bool) if g is None else unc <= g
    cs, cb = (Ps > ts) & ok, (Pb > tb) & ok
    if N > 1:
        cs, cb = consecutive(cs, agent) >= N, consecutive(cb, agent) >= N
    a = np.zeros(len(Ps), np.int8)
    a[cb] = 1
    a[cs] = 2
    return a
