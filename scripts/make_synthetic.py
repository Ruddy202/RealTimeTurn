"""Deterministic SYNTHETIC 4-speaker fixture (no human voice, no corpus audio)"""

import sys, numpy as np, soundfile as sf
from pathlib import Path
from scipy.signal import lfilter

SR = 16000


def formant(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def voice(n, f0, rng, forms):
    out = np.zeros(n)
    pos = 0
    while pos < n:
        m = min(n - pos, int(rng.uniform(0.12, 0.26) * SR))
        t = np.arange(m) / SR
        base = f0 * rng.uniform(0.85, 1.2)
        ph = np.cumsum((base * (1 + 0.12 * np.sin(2 * np.pi * 2.2 * t + rng.uniform(0, 6)))) / SR)
        pulse = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)
        sh = rng.uniform(0.75, 1.3)
        y = sum(formant(pulse, f * sh, b) for f, b in forms) + 0.15 * formant(rng.standard_normal(m), 2500, 900)
        env = np.hanning(m) ** 0.6
        out[pos : pos + m] = y * env / (np.abs(y).max() + 1e-9)
        pos += m + int(rng.uniform(0.0, 0.06) * SR)
    return out


def make(out, secs=60):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n = secs * SR
    spk = [
        (110, [(700, 90), (1200, 110), (2600, 160)]),
        (190, [(500, 80), (1700, 110), (2500, 150)]),
        (140, [(350, 70), (2200, 120), (3000, 170)]),
        (230, [(800, 90), (1300, 110), (2700, 160)]),
    ]
    sig = np.zeros((4, n))
    t = 0.0
    k = 0
    while t < secs - 1:  # turns of 2-6 s, 0-1.2 s gaps, occasional overlap by the next talker
        d = rng.uniform(2, 6)
        k = (k + int(rng.integers(1, 4))) % 4
        a, b = int(t * SR), min(n, int((t + d) * SR))
        f0, fm = spk[k]
        v = voice(b - a, f0, rng, fm)
        sig[k, a:b] += v / (np.abs(v).max() + 1e-9) * 0.3
        t += d + rng.uniform(-0.4, 1.2)
    paths = []
    for i in range(4):
        p = out / f"SYN001.spk{i}.wav"
        sf.write(str(p), sig[i].astype("float32"), SR, subtype="PCM_16")
        paths.append(p)
    return paths


def main():
    make(sys.argv[1])


if __name__ == "__main__":
    main()
