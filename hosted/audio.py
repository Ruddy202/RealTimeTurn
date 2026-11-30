import csv
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import struct

import numpy as np
import soundfile as sf

from rtt.live.sources import load_wavs
from .bootstrap import sha256

ROOT = Path(__file__).resolve().parents[1]
RATE, TICK, PACKET = 16000, 1600, 320
HEADER = struct.Struct("<II")
PACKET_BYTES = HEADER.size + PACKET * 2
MAX_MICS = 4


def packet_pcm(message, expected, mics=1):
    """One 20 ms packet: header, then PACKET samples per microphone (microphone-major)."""
    if not 1 <= mics <= MAX_MICS or len(message) != HEADER.size + PACKET * 2 * mics:
        raise ValueError("Invalid audio packet length")
    sequence, first_sample = HEADER.unpack_from(message)
    if sequence != expected or first_sample != sequence * PACKET:
        raise ValueError("Audio packet missing or out of order")
    pcm = np.frombuffer(message, dtype="<i2", offset=HEADER.size).reshape(mics, PACKET)
    return pcm.astype(np.float32) / 32768


@dataclass(frozen=True)
class Clip:
    id: str
    label: str
    names: tuple
    pcm: np.ndarray
    files: tuple
    preparation: dict | None = None

    def playback_mix(self):
        mono = self.pcm.sum(axis=0)
        mono *= min(1, 0.9 / max(float(np.abs(mono).max()), 1e-6))
        buffer = BytesIO()
        sf.write(buffer, mono, RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def load_clips():
    directory = ROOT / "data/demo_clips"
    checksums = {
        name: checksum
        for checksum, name in (line.split("  ", 1) for line in (directory / "SHA256SUMS").read_text().splitlines())
    }
    clips = {}
    used = set()
    with (directory / "manifest.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            names = tuple(row["speakers"].split(";"))
            relative_paths = row["wav_paths"].split(";")
            paths = tuple(directory / name for name in relative_paths)
            if len(names) != 4 or len(paths) != 4:
                raise ValueError("Wrong excerpt lane count")
            for name, path in zip(relative_paths, paths, strict=True):
                if not path.resolve().is_relative_to(directory) or name in used or sha256(path) != checksums.get(name):
                    raise ValueError("Invalid excerpt path or checksum")
                info = sf.info(path)
                if (info.samplerate, info.channels, info.frames, info.subtype) != (RATE, 1, RATE * 70, "PCM_16"):
                    raise ValueError("Invalid excerpt WAV format")
                used.add(name)
            pcm = load_wavs(paths)
            pcm.setflags(write=False)
            key = "english" if row["language"] == "en" else "mandarin"
            clips[key] = Clip(key, row["label"], names, pcm, paths)
    if len(used) != 8 or set(clips) != {"english", "mandarin"}:
        raise ValueError("Expected two verified excerpts")
    return clips


def replay_chunk(clip, index):
    return clip.pcm[:, index * TICK : (index + 1) * TICK]


def live_chunk(mics, index, clip=None, speaker=0):
    """Microphone lanes, then the replayed participant (Live + Replay) or, for one microphone, a silent lane."""
    lanes = list(mics)
    if clip is not None:
        lanes.append(replay_chunk(clip, index)[speaker])
    elif len(lanes) == 1:
        lanes.append(np.zeros(TICK, dtype=np.float32))
    return np.stack(lanes)
