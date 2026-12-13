"""Streaming wrapper for the TCN"""

from pathlib import Path
from io import BytesIO
import numpy as np
import torch

from rtt.baselines.frontend import StreamingSilero
from rtt.eval.predictor import Predictor
from .features import CTX, GATE_DB, NMEL, F_DIM, db, logmel_frames, step_feats
from .tcn import RF, TCN
from rtt.paths import PROC, MODELS

ROOT = Path(__file__).resolve().parents[2]


class LearnedTCN(Predictor):
    def __init__(self, name="fa_reference", ckpt="best.pt", checkpoint=None, stats=None):
        self.name = f"learned:{name}"
        d = MODELS / "fa" / name
        self.model = TCN()
        checkpoint_source = checkpoint or d / ckpt
        if isinstance(checkpoint_source, (bytes, bytearray, memoryview)):
            checkpoint_source = BytesIO(bytes(checkpoint_source))
        self.model.load_state_dict(torch.load(checkpoint_source, map_location="cpu", weights_only=True))
        self.model.eval()
        torch.set_num_threads(1)
        stats_source = stats or PROC / "feats/stats.npz"
        if isinstance(stats_source, (bytes, bytearray, memoryview)):
            stats_source = BytesIO(bytes(stats_source))
        st = np.load(stats_source)
        self.mu, self.sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
        self.sil = StreamingSilero(gate=None)

    def reset(self, meta):
        self.K = meta["n_speakers"]
        self.sil.reset(meta)
        self.ctx = np.zeros((self.K, CTX), np.float32)
        self.buf = np.zeros((self.K, 0, F_DIM), np.float32)

    @torch.no_grad()
    def step(self, audio_chunk, t):
        xa = np.concatenate([self.ctx, audio_chunk], 1)
        self.ctx = xa[:, -CTX:].copy()
        mel = logmel_frames(xa).reshape(self.K, 10, NMEL)
        self.sil.update(audio_chunk, 0)  # advances the stateful Silero by the chunk's windows
        p, dw = self.sil.last_p, self.sil.last_db
        oth = np.stack([np.delete(dw, i).max() for i in range(self.K)])
        f = step_feats(mel, db(audio_chunk), p, (p > 0.5) & (dw >= oth - GATE_DB))
        self.buf = np.concatenate([self.buf, ((f - self.mu) / self.sd)[:, None]], 1)[:, -RF:]
        lg = self.model(torch.from_numpy(self.buf[None]))[0, :, -1]  # [K, 4]
        p_f = torch.sigmoid(lg).numpy().astype(np.float32)
        q = np.clip(p_f, 1e-6, 1 - 1e-6)
        return p_f, (-(q * np.log2(q) + (1 - q) * np.log2(1 - q))).mean(1).astype(np.float32)
