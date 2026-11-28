"""Pinned reviewer audio with verification and a one-recording disk cache."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Lock
from time import perf_counter

import numpy as np
import soundfile as sf

from .audio import Clip, RATE, TICK
from .bootstrap import sha256

AUDIO_REPO = "Ruddy/RealTimeTurn-Audio"
WINDOW_TICKS = 3000
CACHE_BYTES = 1024**3
BLOCK = 160000
HEX = re.compile(r"[0-9a-f]{64}")
PUBLIC_MANIFEST_SHA256 = "57fdca01a408f85244a3d6bab49817073a59fbf1aef2d45fbd24ba6f3a386efe"
PUBLIC_WITHHELD = frozenset({"ami:ES2003a:start"})


@dataclass(frozen=True)
class Recording:
    id: str
    meeting_id: str
    label: str
    group: str
    window: str
    source_start_tick: int
    ticks: int
    names: tuple
    lanes: tuple
    decoded_sha256: str

    def catalog(self):
        return {
            field: getattr(self, field)
            for field in ("id", "meeting_id", "label", "group", "window", "source_start_tick", "ticks", "names")
        }


def read_manifest(path):
    manifest = json.loads(path.read_text())
    if (manifest.get("schema"), manifest.get("rate"), manifest.get("tick_samples")) != (1, RATE, TICK):
        raise ValueError("Unsupported recording manifest")
    records = {}
    partitions = {"train": "TRAIN", "dev": "DEV", "test": "Held-out"}
    for entry in manifest["entries"]:
        corpus, meeting = entry["meeting_id"].split(":")
        window, split, ticks = entry["window"], entry["split"], entry["ticks"]
        start = entry["source_start_tick"]
        source_ticks = entry["original_ticks"]
        if (
            corpus not in ("ami", "alimeeting")
            or corpus != entry["corpus"]
            or not re.fullmatch(r"[A-Za-z0-9_]+", meeting)
            or split not in partitions
            or window not in (("complete",) if split == "test" else ("start", "middle", "end"))
            or any(type(value) is not int for value in (ticks, start, source_ticks))
            or ticks < 1
            or start < 0
            or start + ticks > source_ticks
            or not HEX.fullmatch(entry["decoded_sha256"])
        ):
            raise ValueError("Invalid recording entry")
        ident = f"{corpus}:{meeting}:{window}"
        lanes = tuple(entry["lanes"])
        names = tuple(lane["speaker"] for lane in lanes)
        if (
            ident != entry["id"]
            or ident in records
            or not 2 <= len(lanes) <= 5
            or len(set(names)) != len(names)
            or not all(re.fullmatch(r"[A-Za-z0-9_.:-]+", name) for name in names)
        ):
            raise ValueError("Invalid recording lanes")
        for index, lane in enumerate(lanes):
            if (
                lane["path"] != f"audio/{corpus}/{meeting}/{window}/{index:02d}.flac"
                or lane["channels"] not in (1, 2)
                or type(lane["frames"]) is not int
                or lane["frames"] < ticks * TICK
                or type(lane["size"]) is not int
                or lane["size"] <= 0
                or not all(HEX.fullmatch(lane[field]) for field in ("file_sha256", "decoded_sha256"))
            ):
                raise ValueError("Invalid recording lane metadata")
        if sum(lane["size"] for lane in lanes) > CACHE_BYTES:
            raise ValueError("Recording exceeds cache budget")
        title = "AMI" if corpus == "ami" else "AliMeeting"
        records[ident] = Recording(
            ident,
            entry["meeting_id"],
            f"{title} {meeting}",
            f"{title} · {partitions[split]}",
            window,
            start,
            ticks,
            names,
            lanes,
            entry["decoded_sha256"],
        )
    return records


def verify_flac(path, lane, combined):
    if path.stat().st_size != lane["size"] or sha256(path) != lane["file_sha256"]:
        raise ValueError("Compressed audio integrity failure")
    digest = hashlib.sha256()
    with sf.SoundFile(path) as sound:
        if (sound.format, sound.subtype, sound.samplerate, sound.channels, sound.frames) != (
            "FLAC",
            "PCM_16",
            RATE,
            lane["channels"],
            lane["frames"],
        ):
            raise ValueError("Recording has an unexpected decoded format")
        for chunk in sound.blocks(blocksize=BLOCK, dtype="float32"):
            mono = chunk if chunk.ndim == 1 else chunk.mean(axis=1)
            data = mono.astype("<f4", copy=False).tobytes()
            digest.update(data)
            combined.update(data)
    if digest.hexdigest() != lane["decoded_sha256"]:
        raise ValueError("Decoded audio integrity failure")


class AudioLibrary:
    def __init__(self, records, fetch, *, manifest_sha256=None):
        self.records = records
        self.fetch = fetch
        self.manifest_sha256 = manifest_sha256
        self.lock = Lock()
        self.active = None
        self.cache = None
        self.files = ()

    @classmethod
    def from_environment(cls):
        local = os.environ.get("RTT_AUDIO_DIR")
        if local:
            # Local copy of the audio library (manifest.json plus audio/); same verification as the Hub copy.
            folder = Path(local).resolve()
            manifest = folder / "manifest.json"
            return cls(
                read_manifest(manifest), lambda name, _directory: folder / name, manifest_sha256=sha256(manifest)
            )
        revision = os.environ.get("RTT_AUDIO_REVISION")
        expected = os.environ.get("RTT_AUDIO_MANIFEST_SHA256")
        if revision is None and expected is None:
            return None
        token = os.environ.get("RTT_HF_AUDIO_TOKEN")
        if not token or not re.fullmatch(r"[0-9a-f]{40}", revision or "") or not HEX.fullmatch(expected or ""):
            raise ValueError("Invalid audio repository runtime configuration")
        from huggingface_hub import hf_hub_download

        def fetch(name, directory):
            return Path(
                hf_hub_download(
                    AUDIO_REPO,
                    name,
                    repo_type="dataset",
                    revision=revision,
                    cache_dir=directory,
                    token=token,
                    endpoint="https://huggingface.co",
                )
            )

        with tempfile.TemporaryDirectory(prefix="rtt-audio-index-") as directory:
            manifest = fetch("manifest.json", directory)
            if sha256(manifest) != expected:
                raise ValueError("Recording manifest checksum mismatch")
            return cls(read_manifest(manifest), fetch, manifest_sha256=expected)

    def public_catalogue(self):
        if self.manifest_sha256 != PUBLIC_MANIFEST_SHA256 or not PUBLIC_WITHHELD <= self.records.keys():
            raise ValueError("Recording manifest has no matching public playback review")
        return {ident: record for ident, record in self.records.items() if ident not in PUBLIC_WITHHELD}

    def close(self):
        with self.lock:
            self._drop()

    def _drop(self):
        self.active = None
        self.files = ()
        if self.cache is not None:
            self.cache.cleanup()
            self.cache = None

    def window(self, ident, start, ticks):
        record = self.records[ident]
        began = perf_counter()
        download = verification = 0.0
        with self.lock:
            acquired = perf_counter()
            hit = self.active == ident
            if not hit:
                self._drop()
                self.cache = tempfile.TemporaryDirectory(prefix="rtt-audio-cache-")
                try:
                    combined = hashlib.sha256()
                    files = []
                    for lane in record.lanes:
                        start_fetch = perf_counter()
                        path = self.fetch(lane["path"], self.cache.name)
                        end_fetch = perf_counter()
                        verify_flac(path, lane, combined)
                        download += end_fetch - start_fetch
                        verification += perf_counter() - end_fetch
                        files.append(path)
                    if combined.hexdigest() != record.decoded_sha256:
                        raise ValueError("Combined decoded recording checksum mismatch")
                    self.files = tuple(files)
                    self.active = ident
                except Exception:
                    self._drop()
                    raise
            decode_started = perf_counter()
            parts = []
            for source in self.files:
                chunk, rate = sf.read(source, start=start * TICK, frames=ticks * TICK, dtype="float32")
                if len(chunk) != ticks * TICK or rate != RATE:
                    raise ValueError("Recording window is incomplete")
                parts.append(chunk if chunk.ndim == 1 else chunk.mean(axis=1))
        pcm = np.stack(parts)
        pcm.setflags(write=False)
        finished = perf_counter()
        preparation = {
            "cache": "hit" if hit else "miss",
            "encoded_bytes": sum(lane["size"] for lane in record.lanes),
            "lock_ms": round((acquired - began) * 1000, 2),
            "download_ms": round(download * 1000, 2),
            "verify_ms": round(verification * 1000, 2),
            "window_ms": round((finished - decode_started) * 1000, 2),
            "total_ms": round((finished - began) * 1000, 2),
        }
        return Clip(ident, record.label, record.names, pcm, (), preparation)
