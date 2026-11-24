"""Causal per-speaker features at 100 ms steps (84 dims), identical offline (training) and streaming (inference)"""

import numpy as np
import torch
import torchaudio

SR, STEP, WIN_V, HOP, NFFT, NMEL = 16000, 1600, 512, 160, 512, 40
CTX = NFFT - HOP  # 352 samples of left context needed for the first frame of a step
F_DIM = 2 * NMEL + 4
GATE_DB = 3.0
_FB = torchaudio.functional.melscale_fbanks(NFFT // 2 + 1, 50.0, 7600.0, NMEL, SR, norm="slaney", mel_scale="slaney")
_WIN = torch.hann_window(NFFT)


def logmel_frames(xa):
    """xa [K, L] float32 whose first CTX samples are context -> [K, (L-CTX)//HOP, NMEL]"""
    x = torch.from_numpy(np.ascontiguousarray(xa))
    fr = x.unfold(-1, NFFT, HOP)  # frame j = samples [HOP*j, HOP*j+NFFT)
    spec = torch.fft.rfft(fr * _WIN, dim=-1).abs() ** 2
    return torch.log(spec @ _FB + 1e-6).numpy()


def step_feats(mel_frames, e_db, p_last, voiced_gated):
    """mel_frames [K,10,40], e_db [K], p_last [K], voiced_gated [K] -> [K, 84]"""
    mean = mel_frames.mean(1)
    delta = mel_frames[:, 5:].mean(1) - mel_frames[:, :5].mean(1)
    K = len(e_db)
    oth = np.stack([np.delete(e_db, i).max() for i in range(K)])
    rel = np.clip(e_db - oth, -40, 40)
    return np.concatenate(
        [mean, delta, e_db[:, None], rel[:, None], p_last[:, None], voiced_gated[:, None].astype(np.float32)], 1
    ).astype(np.float32)


def db(x):
    return 10 * np.log10((x.astype(np.float64) ** 2).mean(-1) + 1e-10)


def meeting_features(x, probs, chunk_steps=1000):
    """Offline. x [K, N] float32 mono, probs [K, nwin] cached Silero probabilities -> [K, S, 84] (S = N // 1600)"""
    K, N = x.shape
    S = N // STEP
    nwin = min(probs.shape[1], N // WIN_V)
    out = np.zeros((K, S, F_DIM), np.float32)
    for c0 in range(0, S, chunk_steps):
        c1 = min(c0 + chunk_steps, S)
        a, b = c0 * STEP, c1 * STEP
        ctx = x[:, max(0, a - CTX) : a]
        ctx = np.concatenate([np.zeros((K, CTX - ctx.shape[1]), np.float32), ctx], 1)
        xc = x[:, a:b]
        mel = logmel_frames(np.concatenate([ctx, xc], 1)).reshape(K, c1 - c0, 10, NMEL)
        e = db(xc.reshape(K, c1 - c0, STEP))
        for s in range(c0, c1):
            nw = min(((s + 1) * STEP) // WIN_V, nwin)
            w = x[:, (nw - 1) * WIN_V : nw * WIN_V]
            dw = db(w)
            p = probs[:, nw - 1]
            oth = np.stack([np.delete(dw, i).max() for i in range(K)])
            out[:, s] = step_feats(mel[:, s - c0], e[:, s - c0], p, (p > 0.5) & (dw >= oth - GATE_DB))
    return out
