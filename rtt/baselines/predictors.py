from pathlib import Path

import numpy as np

from rtt.eval.predictor import CHUNK, Predictor, SR
from .frontend import CachedSilero, OracleVA, StreamingSilero
from .tables import BIN, Counts, NB, roles_bins
from rtt.paths import PROC

ROOT = Path(__file__).resolve().parents[2]


def _bins(sec):
    return int(round(sec / BIN))


def group_fn(mode, param):
    if mode == "silence_threshold":
        t = _bins(param)
        return lambda r, o, g: np.minimum(r, 2) * 2 + (g >= t)
    if mode == "release_plus_k":
        t = _bins(param)
        return lambda r, o, g: np.minimum(r, 2) * 2 + (o >= t)
    if mode == "speaker_change":
        edges = [_bins(x) for x in (0.2, 0.6, 1.2)]
        return lambda r, o, g: r * 5 + np.where(g == 0, 0, 1 + np.searchsorted(edges, g, side="right"))
    raise KeyError(mode)


def load_counts(kind):
    z = np.load(PROC / "baselines" / f"counts_{kind}.npz")
    c = Counts()
    c.n, c.pos = z["n"], z["pos"]
    return c


class TableBaseline(Predictor):
    def __init__(self, mode, param=None, fe="stream", gate=None):
        self.mode, self.param, self.fe_kind, self.gate = mode, param, fe, gate
        self.name = (
            f"{mode}"
            + (f"(k={param})" if mode == "release_plus_k" else f"(tau={param})" if mode == "silence_threshold" else "")
            + ("" if fe == "stream" else f"[{fe}]")
            + ("" if gate is None else f"+gate{gate:g}dB")
        )
        self.needs_oracle_va = fe == "oracle"
        self.fe = {
            "stream": lambda: StreamingSilero(gate),
            "cache": lambda: CachedSilero(ROOT, gate),
            "oracle": OracleVA,
        }[fe]()
        self.P = load_counts("oracle" if fe == "oracle" else "silero" if gate is None else f"silero_g{gate:g}").dense(
            group_fn(mode, param)
        )

    def reset(self, meta):
        self.fe.reset(meta)
        self.k = 0

    def step(self, audio_chunk, t):
        active, since = self.fe.update(audio_chunk, self.k)
        self.k += 1
        role, own, glob = roles_bins(active[None], since[None])
        p = self.P[role[0], own[0], glob[0]].astype(np.float32)
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return p, (-(q * np.log2(q) + (1 - q) * np.log2(1 - q))).mean(1).astype(np.float32)


def build(spec):
    """'silence_threshold', 'release_plus_k:k=0.2,fe=cache', 'speaker_change:fe=oracle' -> Predictor"""
    base, _, args = spec.partition(":")
    kw = dict(x.split("=") for x in args.split(",") if x)
    if base == "learned":
        from rtt.models.predictor import LearnedTCN

        return LearnedTCN(kw.get("name", "fa_reference"), kw.get("ckpt", "best.pt"))
    fe = kw.get("fe", "stream")
    gate = float(kw["gate"]) if "gate" in kw else None
    if base == "silence_threshold":
        return TableBaseline(base, float(kw.get("tau", 0.7)), fe, gate)
    if base == "release_plus_k":
        return TableBaseline(base, float(kw["k"]), fe, gate)
    if base == "speaker_change":
        return TableBaseline(base, None, fe, gate)
    raise KeyError(spec)
