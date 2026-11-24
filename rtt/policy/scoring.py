import sys
from pathlib import Path
import numpy as np
from rtt.paths import PROC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rtt.policy.decoding import replay, summarise, refractory, prf
from rtt.policy import rules as P

TAUS = {50: 0.5, 70: 0.7, 100: 1.0}
RULERS = ("clean", "old")
SEED = 20261116
KEYS = [
    "n_steps",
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


class Dev:
    def __init__(self):
        z = np.load(PROC / "dev_tables/dev.npz")
        self.meta = z["meta"]
        self.N = len(self.meta)
        self.mid = z["agent_meeting"][self.meta[:, 0]]
        self.um = list(np.unique(self.mid))
        self.rows = {m: np.flatnonzero(self.mid == m) for m in self.um}
        self.ami = {m: bool(self.meta[self.rows[m][0], 3] == 1) for m in self.um}
        L = np.load(PROC / "policy/dev_tau_labels.npz")
        self.lab = {
            (r, t): P.eval_labels(L[f"y4_{t}"], L[f"conf_{t}"], L[f"y_old_{t}"], r) for r in RULERS for t in TAUS
        }
        on = np.load(PROC / "policy/dev_onsets.npz")["onsets"]
        self.on = on
        self.events = {}
        for r in RULERS:
            code = on[:, 2] if r == "old" else on[:, 3]
            ok = np.ones(len(on), bool) if r == "old" else (on[:, 4] == 2)
            for c in (1, 2):
                sel = on[(code == c) & ok]
                self.events[(r, c)] = {int(a): sel[sel[:, 0] == a][:, 1] for a in np.unique(sel[:, 0])}
        self.agent = self.meta[:, 0]


def counts_anticipatory(D, act, ruler, tcode):
    """per-meeting additive count vectors (existing replay on tau-labels) -> dict meeting -> vector"""
    ev = D.lab[(ruler, tcode)]
    out = {}
    for m in D.um:
        r = D.rows[m]
        o = replay(act[r], ev[r], D.meta[r])
        out[m] = np.array([o[k] for k in KEYS], float)
    return out


def summ_vec(vec):
    o = dict(zip(KEYS, vec))
    s = summarise(o)
    h = o["hours"]
    s["speak_fires_per_h"] = o["speak_fires"] / h
    s["bc_fires_per_h"] = o["bc_fires"] / h
    s["action_rate"] = (o["speak_fires"] + o["bc_fires"]) / max(o["n_steps"], 1)
    s["wait_rate"] = 1 - s["action_rate"]
    s["unmatched_bc_fires_per_h"] = (o["bc_fires"] - o["bc_hits"]) / h
    return s


def greedy(tf, fe, lo, hi):
    if len(tf) == 0 or len(fe) == 0:
        return np.zeros(0, int)
    d = fe[None, :] - tf[:, None]
    ii, jj = np.nonzero((d >= lo) & (d <= hi))
    if len(ii) == 0:
        return np.zeros(0, int)
    order = np.lexsort((jj, ii, np.abs(d[ii, jj])))
    used_i = np.zeros(len(tf), bool)
    used_j = np.zeros(len(fe), bool)
    res = []
    for q in order:
        i, j = ii[q], jj[q]
        if used_i[i] or used_j[j]:
            continue
        used_i[i] = used_j[j] = True
        res.append(d[i, j])
    return np.array(res, int)


def counts_eventtime(D, act, ruler, tau_frames, mode):
    """mode 'sym' (|d| <= tau) or 'ant' (0 <= d <= tau), d = t_ref - t_fire in 50 Hz frames"""
    valid = D.lab[(ruler, 50)] != -1
    fires = refractory(act, valid, D.agent)
    fa = act[fires]
    fag = D.agent[fires]
    ftick = 5 * (D.meta[fires, 1].astype(int) + 1)
    lo, hi = (-tau_frames, tau_frames) if mode == "sym" else (0, tau_frames)
    out = {}
    diffs = []
    agent_of_meeting = {m: np.unique(D.agent[D.rows[m]]) for m in D.um}
    for m in D.um:
        v = np.zeros(6)
        for a in agent_of_meeting[m]:
            for ci, c in enumerate((2, 1)):
                fe = D.events[(ruler, c)].get(int(a), np.zeros(0, int))
                sel = (fag == a) & (fa == c)
                tf = ftick[sel]
                d = greedy(tf, fe, lo, hi)
                v[3 * ci] += len(fe)
                v[3 * ci + 1] += len(d)
                v[3 * ci + 2] += len(tf)
                if c == 2:
                    diffs.append(d)
        out[m] = v
    return out, (np.concatenate(diffs) if diffs else np.zeros(0, int))


def prf_vec(v):
    ps, rs, fs = prf(v[1], v[2], v[0])
    pb, rb, fb = prf(v[4], v[5], v[3])
    return dict(
        speak_p=ps, speak_r=rs, speak_f1=fs, bc_p=pb, bc_r=rb, bc_f1=fb, macro_f1=(fs + fb) / 2, missed_open=1 - rs
    )


def boot_ci(pm, ms, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    A = np.stack([pm[m] for m in ms])
    idx = rng.integers(0, len(ms), (B, len(ms)))
    v = np.array([fn(A[i].sum(0)) for i in idx])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def evaluate(D, act, name, with_ci=True):
    """full contract table for one decision vector"""
    R = dict(system=name, anticipatory={}, symmetric={}, eventtime_anticipatory={}, safety={}, notes={})
    for ruler in RULERS:
        for t, tau in TAUS.items():
            pm = counts_anticipatory(D, act, ruler, t)
            tot = np.stack([pm[m] for m in D.um]).sum(0)
            s = summ_vec(tot)
            if with_ci:
                s["macro_f1_ci95"] = boot_ci(pm, D.um, lambda v: summ_vec(v)["macro_f1"])
            gap = []
            R["anticipatory"][f"{ruler}_{t}"] = s
            if t == 50:
                R["safety"][ruler] = {
                    k: s[k]
                    for k in (
                        "cutin_per_h",
                        "falsestart_per_h",
                        "missed_open",
                        "speak_fires_per_h",
                        "bc_fires_per_h",
                        "wait_rate",
                        "unmatched_bc_fires_per_h",
                        "human_ov_per_h",
                    )
                }
            for mode, key in (("sym", "symmetric"), ("ant", "eventtime_anticipatory")):
                pmv, diffs = counts_eventtime(D, act, ruler, int(round(tau * 50)), mode)
                tv = np.stack([pmv[m] for m in D.um]).sum(0)
                s2 = prf_vec(tv)
                if with_ci:
                    s2["macro_f1_ci95"] = boot_ci(pmv, D.um, lambda v: prf_vec(v)["macro_f1"])
                s2.update(
                    speak_events=tv[0],
                    speak_matched=tv[1],
                    speak_fires=tv[2],
                    bc_events=tv[3],
                    bc_matched=tv[4],
                    bc_fires=tv[5],
                )
                s2["speak_timing_error_s_median"] = (
                    float(np.median(-diffs) / 50) if len(diffs) else None
                )  # median (fire time - reference time), s; negative = fire before the onset
                s2["speak_matched_late_fraction"] = float((diffs < 0).mean()) if len(diffs) else None
                R[key][f"{ruler}_{t}"] = s2
    return R


def _decide_random(D, pS, pB, rng):
    u = rng.random(D.N)
    a = np.zeros(D.N, np.int8)
    a[(u >= pS) & (u < pS + pB)] = 1
    a[u < pS] = 2
    return a


def _decide_periodic(D, pS, pB, rng):
    a = np.zeros(D.N, np.int8)
    for ag in np.unique(D.agent):
        r = np.flatnonzero(D.agent == ag)
        S = len(r)
        for code, p in ((1, pB), (2, pS)):  # SPEAK written last so it wins ties
            if p <= 0:
                continue
            per = 1.0 / p
            pos = np.floor(rng.random() * per + np.arange(0, S, per)).astype(int)
            pos = pos[pos < S]
            a[r[pos]] = code
    return a


def control_rates(D, ruler, method, target_speak_h, target_bc_h, iters=8):
    fn = _decide_random if method == "random" else _decide_periodic
    valid = D.lab[(ruler, 50)] != -1
    hours = D.N * 0.1 / 3600
    nv = valid.sum()
    pS, pB = target_speak_h * hours / nv, target_bc_h * hours / nv
    for it in range(iters):
        a = fn(D, pS, pB, np.random.default_rng([SEED, 999, it, 0 if method == "random" else 1, RULERS.index(ruler)]))
        f = refractory(a, valid, D.agent)
        fa = a[f]
        gS, gB = (fa == 2).sum() / hours, (fa == 1).sum() / hours
        pS *= target_speak_h / max(gS, 1e-9)
        pB *= target_bc_h / max(gB, 1e-9)
    return pS, pB


def control_draw(D, ruler, method, pS, pB, draw):
    fn = _decide_random if method == "random" else _decide_periodic
    return fn(D, pS, pB, np.random.default_rng([SEED, draw, 0 if method == "random" else 1, RULERS.index(ruler)]))
