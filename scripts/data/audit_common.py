import json
import struct
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_dilation, binary_erosion

RES = 0.01  # 10 ms
MERGE_GAP = 0.05  # merge gaps under 50 ms within a speaker
EXPECTED_SR, EXPECTED_CH, EXPECTED_SUBTYPE = 16000, 1, "PCM_16"


def merge(iv, gap=MERGE_GAP):
    """Merge (start, end) intervals of one speaker whose gap is below `gap` seconds"""
    out = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def to_mask(iv, n):
    m = np.zeros(n, dtype=bool)
    for s, e in iv:
        a, b = int(round(s / RES)), int(round(e / RES))
        if a >= n:
            continue
        m[max(a, 0) : min(b, n)] = True
    return m


def audio_info(path):
    try:
        i = sf.info(str(path))
        return dict(
            ok=True,
            sr=i.samplerate,
            ch=i.channels,
            subtype=i.subtype,
            dur=i.frames / i.samplerate,
            size=Path(path).stat().st_size,
            truncated=riff_truncated(path),
        )
    except Exception as ex:  # corrupt / unreadable
        return dict(
            ok=False, err=f"{type(ex).__name__}: {ex}", size=Path(path).stat().st_size if Path(path).exists() else -1
        )


def riff_truncated(path):
    """True if the RIFF 'data' chunk claims more bytes than the file contains (partial download)"""
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as f:
            head = f.read(65536)
        k = head.find(b"data")
        if k < 0:
            return None
        n = struct.unpack("<I", head[k + 4 : k + 8])[0]
        if n == 0xFFFFFFFF:
            return None
        return bool(k + 8 + n > size + 1)
    except Exception:
        return None


def format_issues(info, label):
    """Header-level issues (list of strings) for one audio file"""
    if not info["ok"]:
        return [f"{label}: cannot open ({info['err']})"]
    out = []
    if info["size"] == 0:
        out.append(f"{label}: zero-byte")
    if (info["sr"], info["ch"]) != (EXPECTED_SR, EXPECTED_CH):
        out.append(f"{label}: {info['sr']} Hz / {info['ch']} ch (expected 16 kHz mono)")
    if info["subtype"] != EXPECTED_SUBTYPE:
        out.append(f"{label}: bit depth {info['subtype']} (expected PCM_16)")
    if info.get("truncated"):
        out.append(f"{label}: data chunk longer than file (truncated download?)")
    return out


def meeting_stats(spk_iv, dur):
    """Sanity statistics from per-speaker transcript intervals"""
    n = int(np.ceil(dur / RES))
    merged = {s: merge(iv) for s, iv in spk_iv.items()}
    cnt = np.zeros(n, dtype=np.int16)
    for iv in merged.values():
        cnt += to_mask(iv, n)
    any_ = cnt >= 1
    speech = any_.sum()
    segs = sorted((s, e, spk) for spk, iv in merged.items() for s, e in iv)
    gaps, changes = [], 0
    for prev, cur in zip(segs, segs[1:]):
        if prev[2] != cur[2]:
            changes += 1
            gaps.append(cur[0] - prev[1])
    pos = np.array([g for g in gaps if g >= 0.0])
    q = (lambda p: float(np.percentile(pos, p))) if len(pos) else (lambda p: float("nan"))
    return (
        dict(
            speech_h=speech * RES / 3600,
            overlap_ratio=float((cnt >= 2).sum() / speech) if speech else float("nan"),
            silence_frac=float((cnt == 0).sum() / n) if n else float("nan"),
            n_changes=changes,
            gap_median=q(50),
            gap_p10=q(10),
            gap_p90=q(90),
            frac_overlap_starts=float(np.mean([g < 0 for g in gaps])) if gaps else float("nan"),
        ),
        gaps,
    )


def crosstalk(wavs, spk_iv, edge=0.1):
    """Per-channel separation (dB) between own-speaker-alone frames and other-speakers-only frames"""
    sig = {}
    for spk, p in wavs.items():
        x, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        k = int(sr * RES)
        nfr = len(x) // k
        fr = x[: nfr * k].reshape(nfr, k)
        sig[spk] = 20 * np.log10(np.sqrt((fr.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)
    n = min(len(v) for v in sig.values())
    merged = {s: merge(iv) for s, iv in spk_iv.items()}
    masks = {s: to_mask(merged.get(s, []), n) for s in sig}
    k = int(round(edge / RES))
    res = {}
    for s in sig:
        others = np.zeros(n, dtype=bool)
        for t in sig:
            if t != s:
                others |= masks[t]
        own = binary_erosion(masks[s], iterations=k) & ~binary_dilation(others, iterations=k)
        oth = binary_erosion(others, iterations=k) & ~binary_dilation(masks[s], iterations=k)
        if own.sum() < 100 or oth.sum() < 100:
            res[s] = dict(own_db=None, other_db=None, separation_db=None, n_own=int(own.sum()), n_other=int(oth.sum()))
            continue
        a, b = float(np.median(sig[s][:n][own])), float(np.median(sig[s][:n][oth]))
        res[s] = dict(own_db=a, other_db=b, separation_db=a - b, n_own=int(own.sum()), n_other=int(oth.sum()))
    return res


def verify_mapping(heads, iv_by_ch, edge=0.1):
    """Check that each participant's own-alone speech is loudest on the headset the metadata assigns to them"""
    db = {}
    for ch, p in heads.items():
        x, sr = sf.read(str(p), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        k = int(sr * RES)
        fr = x[: len(x) // k * k].reshape(-1, k).astype(np.float64)
        db[ch] = 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-9)
    n = min(len(v) for v in db.values())
    masks = {ch: to_mask(merge(iv), n) for ch, iv in iv_by_ch.items()}
    k = int(round(edge / RES))
    out = {}
    for ch, mk in masks.items():
        others = np.zeros(n, dtype=bool)
        for o, mo in masks.items():
            if o != ch:
                others |= mo
        own = binary_erosion(mk, iterations=k) & ~binary_dilation(others, iterations=k)
        if own.sum() < 100:
            out[ch] = dict(best_channel=None, ok=None, median_db_by_channel={})
            continue
        med = {h: float(np.median(db[h][:n][own])) for h in db}
        best = max(med, key=med.get)
        out[ch] = dict(best_channel=best, ok=best == ch, median_db_by_channel=med)
    spare = {h: float(np.median(db[h][:n])) for h in db if h not in iv_by_ch}
    return out, spare


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: None if o != o else str(o))


def update_exclusions(path, corpus, mapping):
    """Merge one corpus's exclusions into the shared exclusions.json ({corpus: {meeting: reason}})"""
    path = Path(path)
    cur = json.load(open(path)) if path.exists() else {}
    cur[corpus] = mapping
    dump_json(cur, path)
