"""Activity front-ends for the baselines"""

import numpy as np
from rtt.paths import PROC, audio_path

SR, CHUNK, WIN = 16000, 1600, 512
HANG = 0.1  # causal hangover: the analogue of the 100 ms gap merge used in the labels
THR = 0.5
NEVER = 60.0


def _from_last(last_idx_end_s, now_s):
    since_voice = np.where(np.isnan(last_idx_end_s), NEVER, now_s - last_idx_end_s)
    since_voice = np.minimum(since_voice, NEVER)
    active = since_voice < HANG - 1e-9
    return active, np.where(active, 0.0, np.maximum(since_voice - HANG, 0.0))


def win_db(w):
    return 10 * np.log10((w.astype(np.float64) ** 2).mean(-1) + 1e-10)


def gate_mask(db, gate):
    """db [K] or [K, T] -> bool: own energy within `gate` dB of (or above) the loudest other channel"""
    K = db.shape[0]
    oth = np.stack([np.delete(db, i, 0).max(0) for i in range(K)])
    return db >= oth - gate


class StreamingSilero:
    """True streaming: audio chunk in, stateful Silero (batched over speakers), window by window, no look-ahead"""

    def __init__(self, gate=None):
        import torch
        from silero_vad import load_silero_vad

        self.gate = gate  # dB: a voiced window counts only if its own energy >= max(other channels) - gate (causal, same window)
        torch.set_num_threads(1)
        self.torch = torch
        self.model = load_silero_vad()

    def reset(self, meta):
        self.K = meta["n_speakers"]
        self.model.reset_states()
        self.buf = np.zeros((self.K, 0), np.float32)
        self.n_win = 0
        self.last_end = np.full(self.K, np.nan)

    def update(self, chunk, k):
        self.buf = np.concatenate([self.buf, chunk], axis=1)
        with self.torch.no_grad():
            while self.buf.shape[1] >= WIN:
                w = self.buf[:, :WIN].copy()
                p = self.model(self.torch.from_numpy(w), SR).numpy().reshape(-1)
                self.buf = self.buf[:, WIN:]
                self.n_win += 1
                self.last_p, self.last_db = p, win_db(w)  # exposed for learned predictors
                voiced = p > THR
                if self.gate is not None:
                    voiced &= gate_mask(win_db(w), self.gate)
                self.last_end[voiced] = self.n_win * WIN / SR
        return _from_last(self.last_end, (k + 1) * CHUNK / SR)


class CachedSilero:

    def __init__(self, root, gate=None):
        self.root = root
        self.gate = gate

    def reset(self, meta):
        from pathlib import Path

        corpus, mid = meta["corpus"], meta["meeting"]
        ends = []
        P = [np.load(PROC / "vad_probs" / corpus / f"{mid}__{Path(w).stem}.npy") for w in meta["wav_paths"]]
        if self.gate is not None:
            import soundfile as sf

            nw = min(len(p) for p in P)
            rd = lambda w: (lambda x: x if x.ndim == 1 else x.mean(axis=1))(
                sf.read(str(audio_path(w)), dtype="float32")[0]
            )
            X = np.stack([rd(w)[: nw * WIN].reshape(nw, WIN) for w in meta["wav_paths"]])
            M = gate_mask(win_db(X), self.gate)
            P = [np.where(M[i], p[:nw], 0.0) for i, p in enumerate(P)]
        for p in P:
            idx = np.where(p > THR, np.arange(len(p)) + 1, 0)  # end window count of each voiced window (0 = none)
            ends.append(np.maximum.accumulate(idx) * WIN / SR)  # seconds; cumulative over past only
        m = min(len(e) for e in ends)
        self.ends = np.stack([e[:m] for e in ends])  # [K, n_windows]
        self.K = len(ends)

    def update(self, chunk, k):
        nw = (CHUNK * (k + 1)) // WIN
        e = self.ends[:, min(nw, self.ends.shape[1]) - 1] if nw > 0 else np.zeros(self.K)
        return _from_last(np.where(e == 0, np.nan, e), (k + 1) * CHUNK / SR)


class OracleVA:
    """Ground-truth labels, read only up to the current step. Labelled upper bound, not a deployable front-end"""

    def reset(self, meta):
        va = meta["oracle_va"]
        n = va.shape[1]
        idx = np.where(va, np.arange(n)[None], -1)
        self.last = np.maximum.accumulate(idx, axis=1)  # last active frame <= f
        self.K = va.shape[0]

    def update(self, chunk, k):
        f = 5 * (k + 1) - 1
        last = self.last[:, f]
        since = np.where(last < 0, NEVER, (f - last) * 0.02)
        active = since == 0
        return active, np.where(active, 0.0, since)
