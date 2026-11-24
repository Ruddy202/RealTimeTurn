"""Transcript loaders and floor-transfer definition shared by the Part A verification scripts (read-only)"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rtt.paths import RESULTS, AMI_ROOT, audio_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_common as C  # noqa: E402
from audit_ami import parse_words, parse_segments  # noqa: E402
from audit_alimeeting import parse_textgrid  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
AMI_ZIP = AMI_ROOT / "ami_public_manual_1.6.2.zip"
OUT = RESULTS / "data_audit"


def load_manifest(corpus):
    df = pd.read_csv(OUT / f"{corpus}_meetings.csv")
    df["spk_list"] = df.speaker_ids.str.split(";")
    df["wav_list"] = df.wav_paths.str.split(";")
    return df


def ami_intervals(zf, meeting, spk_ids, dur, level="words"):
    """{speaker letter: [(start, end)]} for one AMI meeting. level = 'words' or 'segments'"""
    out = {}
    for sid in spk_ids:
        letter = sid.split("=")[0]
        st, iv = (parse_words if level == "words" else parse_segments)(zf, meeting, letter, dur)
        out[letter] = iv
    return out


def ali_intervals(row):
    """{speaker id: [(start, end)]} for one AliMeeting meeting (non-empty TextGrid intervals)"""
    out = {}
    for sid, rel in zip(row.spk_list, row.wav_list):
        tg = audio_path(rel)
        tg = tg.parent.parent / "textgrid_dir" / (tg.stem + ".TextGrid")
        _, iv, _ = parse_textgrid(tg)
        out[sid.split("(")[0]] = [(a, b) for a, b, t in iv if t.strip()]
    return out


def floor_transfers(spk_iv, merge_gap=C.MERGE_GAP, max_prev_gap=5.0):
    """Floor transfers in one meeting"""
    segs = sorted((s, e, spk) for spk, iv in spk_iv.items() for s, e in C.merge(iv, merge_gap))
    out, best = [], None  # best = (end, speaker) of the latest-ending segment seen so far
    for s, e, spk in segs:
        if best is not None and best[1] != spk:
            off = s - best[0]
            if off <= max_prev_gap:
                out.append(dict(prev_spk=best[1], next_spk=spk, prev_end=best[0], next_start=s, offset=off))
        if best is None or e > best[0]:
            best = (e, spk)
    return out


def old_gaps(spk_iv, merge_gap=C.MERGE_GAP):
    segs = sorted((s, e, spk) for spk, iv in spk_iv.items() for s, e in C.merge(iv, merge_gap))
    g_all = [c[0] - p[1] for p, c in zip(segs, segs[1:]) if p[2] != c[2]]
    return np.array(g_all)
