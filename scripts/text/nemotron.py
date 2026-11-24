import time
from pathlib import Path
import numpy as np, torch
from rtt.paths import NEMOTRON_MODEL

ROOT = Path(__file__).resolve().parents[2]
MD = NEMOTRON_MODEL
LOOKAHEAD, LANG, TICK = 0, "auto", 1600
PAD = 256
TAIL_S = 0.6


def load(dtype=torch.float16, device="cuda"):
    from transformers import AutoModelForRNNT, AutoProcessor

    proc = AutoProcessor.from_pretrained(str(MD))
    proc.set_num_lookahead_tokens(LOOKAHEAD)
    model = AutoModelForRNNT.from_pretrained(str(MD), dtype=dtype).to(device).eval()
    return proc, model


class _Rec:
    """streamer that logs every decoder step (blank included): (token, chunks_fed_so_far, perf_counter)"""

    def __init__(self, fed):
        self.steps = []
        self.fed = fed

    def put(self, v):
        self.steps.append((v.flatten().tolist(), self.fed[0], time.perf_counter()))

    def end(self):
        pass


@torch.no_grad()
def run_stream(proc, model, x, realtime_clock=None, language=LANG):
    """x: float32 16 kHz mono (already gated)"""
    sr = proc.feature_extractor.sampling_rate
    hop = proc.feature_extractor.hop_length
    nfft = proc.feature_extractor.n_fft
    x = np.concatenate(
        [x.astype(np.float32), np.zeros(int(TAIL_S * sr) + proc.num_samples_per_audio_chunk, np.float32)]
    )
    fed = [0]
    chunk_end, chunk_wall = [], []
    x0 = x
    x = np.pad(x, (PAD, 0), mode="reflect")
    n1 = proc.num_samples_first_audio_chunk
    first = proc(
        x0[:n1], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=True, language=language, return_tensors="pt"
    ).to(model.device, dtype=model.dtype)
    chunk_end.append(n1)
    chunk_wall.append(time.perf_counter())
    fed[0] = 1
    mel = proc.num_mel_frames_first_audio_chunk
    npc = proc.num_samples_per_audio_chunk

    def gen():
        yield first.input_features[:, : proc.num_mel_frames_first_audio_chunk, :]
        idx = mel
        start = idx * hop - nfft // 2 + PAD
        while start + npc <= len(x):
            end = start + npc - PAD
            if realtime_clock is not None:
                time.sleep(
                    max(0.0, realtime_clock + end / sr - time.perf_counter())
                )  # real-time pacing: the chunk's audio exists only at t0 + end/16000
            chunk_wall.append(time.perf_counter())
            chunk_end.append(end)  # wall time at which the chunk's audio became available
            inp = proc(
                x[start : start + npc],
                sampling_rate=sr,
                is_streaming=True,
                is_first_audio_chunk=False,
                language=language,
                return_tensors="pt",
            ).to(model.device, dtype=model.dtype)
            fed[0] += 1
            yield inp.input_features
            idx += proc.num_mel_frames_per_audio_chunk
            start = idx * hop - nfft // 2 + PAD

    rec = _Rec(fed)
    kw = {k: v for k, v in first.items() if k not in ("input_features", "num_lookahead_tokens")}
    assert int(first.get("num_lookahead_tokens", LOOKAHEAD)) == LOOKAHEAD
    out = model.generate(
        **kw, input_features=gen(), streamer=rec, num_lookahead_tokens=LOOKAHEAD, return_dict_in_generate=True
    )
    blank = model.config.blank_token_id
    toks = []
    for ids, c, t in rec.steps:
        for i in ids:
            if i != blank:
                toks.append((int(i), int(c) - 1, t))
    return dict(
        steps=rec.steps, tokens=toks, chunk_end=chunk_end, chunk_wall=chunk_wall, sequences=out.sequences[0].tolist()
    )
