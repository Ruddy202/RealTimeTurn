#!/usr/bin/env python
"""Build the 50 Hz voice-activity labels"""

import argparse
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rtt.paths import PROC, audio_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

THR = 0.5
_model = None


def vad_job(args):
    corpus, meeting, wav = args
    out = vad_cache_path(corpus, meeting, wav)
    if out.exists():
        return str(out), 0.0
    global _model
    import torch

    if _model is None:
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        _model = load_silero_vad()
    _model.reset_states()
    t0 = time.time()
    x = torch.from_numpy(read_mono(audio_path(wav)))
    n = len(x) // VWIN
    p = np.empty(n, np.float32)
    with torch.no_grad():
        for j in range(n):
            p[j] = _model(x[j * VWIN : (j + 1) * VWIN], SR).item()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + ".tmp.npy", p)
    Path(str(out) + ".tmp.npy").rename(out)
    return str(out), time.time() - t0


_zf = None


def label_job(row):
    global _zf
    if _zf is None:
        _zf = zipfile.ZipFile(AMI_ZIP)
    corpus, mid, keys, wavs, n = row["corpus"], row["id"], row["keys"], row["wavs"], row["n_frames"]
    if corpus == "ami":
        iv = ami_intervals(_zf, mid, [f"{k}=x" for k in keys], n * FR)
    else:

        class R:  # minimal stand-in for the manifest row ali_intervals expects
            pass

        m = pd.read_csv(AUDIT / "alimeeting_meetings.csv").set_index("id").loc[mid]
        r = R()
        r.spk_list, r.wav_list = m.speaker_ids.split(";"), m.wav_paths.split(";")
        iv = ali_intervals(r)
    va = np.zeros((len(keys), n), np.uint8)
    raw_s = np.zeros(len(keys))
    kept_s = np.zeros(len(keys))
    for i, (k, w) in enumerate(zip(keys, wavs)):
        raw = intervals_to_frames(iv[k], n)
        p = np.load(vad_cache_path(corpus, mid, w))
        vad = p[np.minimum(window_for_frame(n), len(p) - 1)] > THR
        m = merge_gaps(raw & vad)
        va[i] = m
        raw_s[i], kept_s[i] = raw.sum() * FR, m.sum() * FR
    out = PROC / "va" / corpus / f"{mid}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        va=va,
        speakers=np.array(row["speakers"]),
        speaker_keys=np.array(keys),
        wav_paths=np.array(wavs),
        sr=np.int32(SR),
        fps=np.int32(FPS),
    )
    cnt = va.sum(0)
    speech = (cnt >= 1).sum() * FR
    return dict(
        corpus=corpus,
        meeting=mid,
        language=row["language"],
        split=row["split"],
        split_std=row["split_std"],
        n_speakers=len(keys),
        speakers=";".join(row["speakers"]),
        n_frames=n,
        duration_s=n * FR,
        speech_s=speech,
        overlap_ratio=(cnt >= 2).sum() * FR / speech if speech else np.nan,
        transcript_speaker_s=raw_s.sum(),
        label_speaker_s=kept_s.sum(),
        removed_by_vad_share=1 - kept_s.sum() / raw_s.sum() if raw_s.sum() else np.nan,
        audit_status=row["audit_status"],
        note=row["note"],
        va_path="data/processed/" + out.relative_to(PROC).as_posix(),
        wav_paths=";".join(wavs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    M = load_meetings()
    if a.stage in ("1", "all"):
        tasks = [(r.corpus, r.id, w) for r in M.itertuples() for w in r.wavs]
        tasks.sort(key=lambda t: -audio_path(t[2]).stat().st_size)  # big files first
        todo = [t for t in tasks if not vad_cache_path(*t).exists()]
        print(f"stage 1: {len(tasks)} channels, {len(todo)} to run ({a.workers} workers)", flush=True)
        t0 = time.time()
        with Pool(a.workers) as p:
            for i, _ in enumerate(p.imap_unordered(vad_job, todo, chunksize=1)):
                if i % 50 == 0:
                    print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    if a.stage in ("2", "all"):
        print("stage 2: labels", flush=True)
        with Pool(a.workers) as p:
            rows = p.map(
                label_job, [r._asdict() if hasattr(r, "_asdict") else r for r in M.to_dict("records")], chunksize=4
            )
        mf = pd.DataFrame(rows).sort_values(["corpus", "meeting"])
        mf.to_csv(PROC / "manifest.csv", index=False)
        print(
            mf.groupby(["corpus", "split_std"])
            .agg(
                meetings=("meeting", "count"),
                hours=("duration_s", lambda x: x.sum() / 3600),
                speech_h=("speech_s", lambda x: x.sum() / 3600),
                removed=("removed_by_vad_share", "mean"),
            )
            .round(3)
        )


if __name__ == "__main__":
    main()
