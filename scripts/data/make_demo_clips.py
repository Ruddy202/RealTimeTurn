"""Cut the two demonstration excerpts in data/demo_clips/ from the original corpora.

The excerpts shipped with the repository were produced with this script. It reads the per-speaker close-talk
channels of AMI ES2003a and AliMeeting R8001_M8004, cuts the same sample range from every channel, and writes
16-bit PCM WAV files at 16 kHz. Nothing else is changed: no resampling, filtering, gain or mixing.

  python scripts/data/make_demo_clips.py --ami-root PATH/AMI --alimeeting-root PATH/AliMeeting --out data/demo_clips

The roots are the directories that contain amicorpus/ and Eval_Ali/. The script also writes manifest.csv and SHA256SUMS; the attribution
and licence files next to the audio are written by hand.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from rtt.paths import ALIMEETING_ROOT, AMI_ROOT

SR = 16000
CHUNK = 1600


def clips():
    return [
        dict(
            corpus="ami-excerpt",
            meeting="ES2003a_980-1050",
            source="AMI ES2003a",
            language="en",
            start_s=980,
            dur_s=70,
            label="Excerpt (English): AMI ES2003a, 4 speakers, 70 s",
            speakers=["MEE011", "MEE009", "MEE012", "MEE010"],
            channels=[f"Headset-{i}" for i in range(4)],
            files=lambda: [AMI_ROOT / "amicorpus/ES2003a/audio" / f"ES2003a.Headset-{i}.wav" for i in range(4)],
            folder="ami_ES2003a_980-1050",
        ),
        dict(
            corpus="alimeeting-excerpt",
            meeting="R8001_M8004_760-830",
            source="AliMeeting R8001_M8004 (Eval, near-field)",
            language="zh",
            start_s=760,
            dur_s=70,
            label="Excerpt (Mandarin): AliMeeting R8001_M8004, 4 speakers, 70 s",
            speakers=["SPK8013", "SPK8014", "SPK8015", "SPK8016"],
            channels=["N"] * 4,
            files=lambda: [
                ALIMEETING_ROOT / "Eval_Ali/Eval_Ali_near/audio_dir" / f"R8001_M8004_N_SPK{n}.wav"
                for n in (8013, 8014, 8015, 8016)
            ],
            folder="alimeeting_R8001_M8004_760-830",
        ),
    ]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cut(src, start_s, dur_s):
    info = sf.info(str(src))
    assert info.samplerate == SR and info.channels == 1, f"{src}: need 16 kHz mono"
    x, _ = sf.read(str(src), dtype="int16", start=int(start_s * SR), frames=int(dur_s * SR))
    assert len(x) == int(dur_s * SR) and len(x) % CHUNK == 0, f"{src}: excerpt runs past the end of the recording"
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/demo_clips", help="output directory")
    a = ap.parse_args()
    out = Path(a.out)
    rows, sums = [], []
    for c in clips():
        d = out / c["folder"]
        d.mkdir(parents=True, exist_ok=True)
        rel = []
        for ch, spk, src in zip(c["channels"], c["speakers"], c["files"]()):
            x = cut(src, c["start_s"], c["dur_s"])
            q = d / f"{ch}_{spk}.wav"
            sf.write(str(q), x, SR, subtype="PCM_16")
            # the written file must hold exactly the source samples
            y, _ = sf.read(str(q), dtype="int16")
            assert np.array_equal(x, y)
            rel.append(f"{c['folder']}/{q.name}")
            sums.append((sha256(q), f"{c['folder']}/{q.name}"))
        rows.append(
            dict(
                corpus=c["corpus"],
                meeting=c["meeting"],
                language=c["language"],
                split_std="excerpt",
                n_speakers=len(c["speakers"]),
                speakers=";".join(c["speakers"]),
                duration_s=c["dur_s"],
                source=c["source"],
                source_start_s=c["start_s"],
                label=c["label"],
                wav_paths=";".join(rel),
            )
        )
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for h, n in sums))
    print(f"wrote {len(sums)} audio files and manifest.csv to {out}")


if __name__ == "__main__":
    main()
