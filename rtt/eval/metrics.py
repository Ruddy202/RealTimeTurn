"""Per-meeting sufficient statistics and their pooled/bootstrapped metrics"""

import numpy as np

from .predictor import BINS_MS, N_BINS, STEP_S

NH = 1000  # score histogram resolution for AUPRC
NE = 15  # ECE bins
DELAYS_MS = [0, 100, 200, 300, 500, 1000]
LEADS_MS = [200, 500, 1000]
EPS = 1e-6
FPS = 50
STEP_F = int(round(STEP_S * FPS))  # 5 frames per step
BIN_F = [(a // 20, b // 20) for a, b in BINS_MS]  # frame offsets of each bin


def targets(va):
    """va bool [K, n] -> (y [S, K, 4] bool, S = number of steps whose full 2 s horizon lies inside the audio)"""
    K, n = va.shape
    cs = np.concatenate([np.zeros((K, 1)), np.cumsum(va, axis=1)], axis=1)
    S = max(0, (n - BIN_F[-1][1]) // STEP_F)
    f = STEP_F * (np.arange(S) + 1)
    y = np.zeros((S, K, N_BINS), bool)
    for b, (lo, hi) in enumerate(BIN_F):
        frac = (cs[:, f + hi] - cs[:, f + lo]).T / (hi - lo)
        y[:, :, b] = frac >= 0.5
    return y


def frame_stats(p, y):
    """p float [S, K, 4] (steps beyond S ignored), y bool [S, K, 4]"""
    S = y.shape[0]
    p = np.clip(p[:S].astype(np.float64), 0, 1)
    out = {
        "n": np.zeros(N_BINS),
        "bce": np.zeros(N_BINS),
        "brier": np.zeros(N_BINS),
        "pos": np.zeros((N_BINS, NH)),
        "neg": np.zeros((N_BINS, NH)),
        "e_n": np.zeros((N_BINS, NE)),
        "e_p": np.zeros((N_BINS, NE)),
        "e_y": np.zeros((N_BINS, NE)),
    }
    for b in range(N_BINS):
        pb, yb = p[:, :, b].ravel(), y[:, :, b].ravel()
        pc = np.clip(pb, EPS, 1 - EPS)
        out["n"][b] = len(pb)
        out["bce"][b] = -(yb * np.log(pc) + (1 - yb) * np.log(1 - pc)).sum()
        out["brier"][b] = ((pb - yb) ** 2).sum()
        h = np.minimum((pb * NH).astype(int), NH - 1)
        out["pos"][b] = np.bincount(h[yb], minlength=NH)
        out["neg"][b] = np.bincount(h[~yb], minlength=NH)
        e = np.minimum((pb * NE).astype(int), NE - 1)
        out["e_n"][b] = np.bincount(e, minlength=NE)
        out["e_p"][b] = np.bincount(e, weights=pb, minlength=NE)
        out["e_y"][b] = np.bincount(e, weights=yb, minlength=NE)
    return out


def noisy_or(p):
    """p [..., 4] -> probability of activity in any window"""
    return 1 - np.prod(1 - np.clip(p, 0, 1), axis=-1)


def event_stats(P, ev, n_steps):
    """P float [S, K, 4] predictions at steps 0..S-1; ev"""
    out = {
        "sh": np.zeros((len(DELAYS_MS), 4)),
        "ns": np.zeros((len(LEADS_MS), 3)),
        "sc": [np.zeros((0, 2)) for _ in DELAYS_MS],
    }  # sh: tp(shift), fn, tn(hold), fp ; ns: correct, total, chance
    if len(ev) == 0 or len(P) == 0:
        return out
    S = noisy_or(P)  # [S, K]
    K = S.shape[1]
    fr = np.round(ev.t_ref.values * FPS).astype(int)
    nf = np.round(ev.next_start.values * FPS).astype(int)
    prev, nxt = ev.prev_speaker.values, ev.next_speaker.values
    shift = ev.outcome.values == "SHIFT"
    for di, d in enumerate(DELAYS_MS):
        fd = fr + d // 20
        k = -(-fd // STEP_F) - 1  # ceil(fd/5) - 1
        k = np.maximum(k, 0)
        ok = (k < len(S)) & (nf > STEP_F * (k + 1))
        sc = []
        for e in np.flatnonzero(ok):
            s = S[k[e]]
            o = np.delete(s, prev[e])
            sc.append(
                (o.mean() - s[prev[e]], float(shift[e]))
            )  # threshold-free score, independent of the number of speakers
            pred_shift = (1 - np.prod(1 - o)) > s[
                prev[e]
            ]  # P(any other speaker takes the floor) vs P(previous speaker resumes)
            if shift[e]:
                out["sh"][di, 0 if pred_shift else 1] += 1
            else:
                out["sh"][di, 3 if pred_shift else 2] += 1
        if sc:
            out["sc"][di] = np.array(sc)
    for li, L in enumerate(LEADS_MS):
        lf = L // 20
        for e in np.flatnonzero(shift):
            first = STEP_F * (-(-fr[e] // STEP_F))  # first step end at/after the pause onset
            last = nf[e] - lf
            if last < first or last < STEP_F:
                continue
            k = last // STEP_F - 1
            if k >= len(S):
                continue
            s = S[k].copy()
            s[prev[e]] = -1
            out["ns"][li] += (int(np.argmax(s)) == nxt[e], 1, 1.0 / (K - 1))
    return out


def ap_from_hist(pos, neg):
    """Average precision from score histograms (descending thresholds)"""
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    P = pos.sum()
    if P == 0:
        return np.nan
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / P
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))


def auroc(score, y):
    """Mann-Whitney AUROC with tie correction; exactly 0.5 for a constant score"""
    from scipy.stats import rankdata

    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pooled(stats):
    """List of per-meeting stat dicts -> dict of metrics"""
    fs = [s["frame"] for s in stats]
    n = sum(f["n"] for f in fs)
    out = {}
    bce = sum(f["bce"] for f in fs) / n
    brier = sum(f["brier"] for f in fs) / n
    pos, neg = sum(f["pos"] for f in fs), sum(f["neg"] for f in fs)
    ap = np.array([ap_from_hist(pos[b], neg[b]) for b in range(N_BINS)])
    en, ep, ey = sum(f["e_n"] for f in fs), sum(f["e_p"] for f in fs), sum(f["e_y"] for f in fs)
    ece = np.nansum(np.abs(ep - ey) / np.maximum(n[:, None], 1), axis=1)
    prevalence = pos.sum(1) / n
    for key, v in (("bce", bce), ("brier", brier), ("auprc", ap), ("ece", ece)):
        out[key] = float(np.nanmean(v))
        for b in range(N_BINS):
            out[f"{key}_bin{b}"] = float(v[b])
    out["prevalence_mean"] = float(prevalence.mean())
    sh = sum(s["events"]["sh"] for s in stats)
    for di, d in enumerate(DELAYS_MS):
        tp, fn, tn, fp = sh[di]
        out[f"shift_hold_bacc_{d}ms"] = (
            float(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))) if (tp + fn) and (tn + fp) else np.nan
        )
        out[f"shift_hold_n_shift_{d}ms"] = int(tp + fn)
        out[f"shift_hold_n_hold_{d}ms"] = int(tn + fp)
    for di, d in enumerate(DELAYS_MS):
        a = (
            np.concatenate([s["events"]["sc"][di] for s in stats if "sc" in s["events"]])
            if any("sc" in s["events"] for s in stats)
            else np.zeros((0, 2))
        )
        out[f"shift_hold_auroc_{d}ms"] = (
            auroc(a[:, 0], a[:, 1]) if len(a) and 0 < a[:, 1].sum() < len(a) else float("nan")
        )
    ns = sum(s["events"]["ns"] for s in stats)
    for li, L in enumerate(LEADS_MS):
        c, t, ch = ns[li]
        out[f"next_speaker_top1_{L}ms"] = float(c / t) if t else np.nan
        out[f"next_speaker_chance_{L}ms"] = float(ch / t) if t else np.nan
        out[f"next_speaker_n_{L}ms"] = int(t)
    return out


def bootstrap(stats, B=1000, seed=0):
    """Meeting-level bootstrap 95% CI for every scalar metric (not the *_n_* counts)"""
    base = pooled(stats)
    rng = np.random.default_rng(seed)
    keys = [k for k, v in base.items() if "_n_" not in k and not isinstance(v, (str, bool))]
    draws = {k: [] for k in keys}
    m = len(stats)
    for _ in range(B):
        idx = rng.integers(0, m, m)
        r = pooled([stats[i] for i in idx])
        for k in keys:
            draws[k].append(r[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}
    return base, ci
