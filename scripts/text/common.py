import json
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, RESULTS, audio_path, data_path

ROOT = Path(__file__).resolve().parents[2]
C5 = PROC / "policy"
P3C = PROC / "text"
REP = RESULTS / "policy"
for d in ("gate", "asr", "ctx", "tab"):
    (P3C / d).mkdir(parents=True, exist_ok=True)
STEP = 1600
WIN = 80
_MF = None


def manifest():
    global _MF
    if _MF is None:
        _MF = pd.read_csv(PROC / "manifest.csv").set_index("meeting")
    return _MF


def train_meetings():
    return json.load(open(C5 / "train_index.json"))["meetings"]


def channels(m):
    r = manifest().loc[m]
    z = np.load(data_path(r.va_path), allow_pickle=True)
    return r.language, [(str(k), str(w)) for k, w in zip(z["speaker_keys"], z["wav_paths"])]


def n_ticks(m):
    return int(float(manifest().loc[m].duration_s) * 10) - 5


def load_wav(w):
    import soundfile as sf

    x, sr = sf.read(str(audio_path(w)), dtype="float32")
    assert sr == 16000, sr
    return x if x.ndim == 1 else x.mean(1)
