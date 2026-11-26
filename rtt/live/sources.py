import time
from pathlib import Path
import numpy as np, soundfile as sf
from rtt.paths import PROC, DEMO_CLIPS, audio_path

ROOT = Path(__file__).resolve().parents[2]
SR, CHUNK = 16000, 1600


def load_wavs(paths, start_s=0.0, dur_s=None):
    xs = []
    for p in paths:
        x, sr = sf.read(
            str(p), dtype="float32", start=int(start_s * SR), frames=-1 if dur_s is None else int(dur_s * SR)
        )
        assert sr == SR, f"{p}: {sr} Hz (need 16 kHz)"
        xs.append(x if x.ndim == 1 else x.mean(1))
    n = min(len(x) for x in xs) // CHUNK * CHUNK
    return np.stack([x[:n] for x in xs])


def clip_manifest():
    import pandas as pd

    parts = []
    for base, f in ((None, PROC / "manifest.csv"), (DEMO_CLIPS, DEMO_CLIPS / "manifest.csv")):
        if f.is_file():
            m = pd.read_csv(f)
            m["clip_dir"] = "" if base is None else str(base)
            parts.append(m)
    if not parts:
        raise FileNotFoundError(f"no meeting table: expected {PROC / 'manifest.csv'} or {DEMO_CLIPS / 'manifest.csv'}")
    return pd.concat(parts, ignore_index=True)


def manifest_wavs(spec):
    corpus, meeting = spec.split(":")
    m = clip_manifest()
    r = m[(m.corpus == corpus) & (m.meeting == meeting)].iloc[0]
    return [Path(r.clip_dir) / w if r.clip_dir else audio_path(w) for w in r.wav_paths.split(";")], r.speakers.split(
        ";"
    )


class ReplaySource:
    def __init__(self, x, pace=True):
        self.x, self.pace = x, pace
        self.K, self.n = x.shape[0], x.shape[1] // CHUNK

    def __iter__(self):
        t0 = time.perf_counter()
        for k in range(self.n):
            avail = t0 + (k + 1) * CHUNK / SR  # the instant the chunk's last sample would exist in real life
            if self.pace:
                while True:
                    d = avail - time.perf_counter()
                    if d <= 0:
                        break
                    time.sleep(max(d - 0.002, 0.0002) if d > 0.003 else 0)
            yield k, self.x[:, k * CHUNK : (k + 1) * CHUNK], avail, {}


def list_devices():
    import sounddevice as sd

    rows = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            ok = []
            for sr in (16000, 44100, 48000):
                try:
                    sd.check_input_settings(device=i, channels=1, samplerate=sr)
                    ok.append(sr)
                except Exception:
                    pass
            rows.append(
                dict(
                    index=i,
                    name=d["name"],
                    in_ch=d["max_input_channels"],
                    default_sr=d["default_samplerate"],
                    ok_sr=ok,
                    low_latency_s=round(d["default_low_input_latency"], 4),
                )
            )
    return rows


class _Dev:
    """One microphone at 16 kHz"""

    BLOCK = 160

    def __init__(self, spec, channel=0, source=None):
        import os, sounddevice as sd

        self.sd, self.channel, self.label = sd, channel, str(spec)
        idx = int(spec) if str(spec).isdigit() else spec
        self.idx = idx
        from collections import deque

        self.blocks, self.n_total, self.status = (
            deque(),
            0,
            [],
        )  # blocks: (end_sample_count, capture_end_mono, input_delay_s, data)
        self.src = source
        try:
            sd.check_input_settings(device=idx, channels=1, samplerate=16000)
        except Exception as e:
            raise SystemExit(
                f"device {spec!r} cannot capture at 16 kHz ({e}). No resampling is done by this program; choose a device that supports 16 kHz natively."
            )
        if source:
            os.environ["PULSE_SOURCE"] = source  # test rigs only: pick the pulse source for this stream
        self.stream = sd.InputStream(
            device=idx,
            channels=max(channel + 1, 1),
            samplerate=16000,
            blocksize=self.BLOCK,
            dtype="float32",
            callback=self._cb,
            latency="low",
        )
        if source:
            os.environ.pop("PULSE_SOURCE", None)

    def _cb(self, indata, frames, ti, status):
        now = time.perf_counter()
        delay = max(ti.currentTime - (ti.inputBufferAdcTime + frames / 16000.0), 0.0)
        if status:
            self.status.append((now, str(status)))
        self.n_total += frames
        self.blocks.append((self.n_total, now - delay, delay, indata[:, self.channel].copy()))


class MicSource:
    """K microphones, one per participant, captured at 16 kHz with no resampling or drift correction"""

    def __init__(
        self,
        specs,
        names=None,
        channel=0,
        sources=None,
        drift_stop_ms=20.0,
        warm_s=1.0,
        seconds=None,
        drift_min_s=120.0,
    ):
        self.devs = [_Dev(s, channel, (sources or [None] * len(specs))[i]) for i, s in enumerate(specs)]
        self.K, self.seconds, self.drift_stop_ms, self.warm_s, self.drift_min_s = (
            len(specs),
            seconds,
            drift_stop_ms,
            warm_s,
            drift_min_s,
        )
        self.names = names or [f"M{i}" for i in range(self.K)]
        self.drift = {}

    def drift_report(self, acc, n_rel):
        nom = 1.0 / 16000
        fits = []
        for a in acc:  # a = [N, Sn, St, Snn, Snt]; n = samples since alignment, t = capture time since alignment
            N, Sn, St, Snn, Snt = a
            b = (N * Snt - Sn * St) / (N * Snn - Sn * Sn)
            fits.append((St / N - b * Sn / N, b))
        ppm = [(1.0 - f[1] / nom) * 1e6 for f in fits]  # >0: device delivers more samples per wall second than nominal
        n_now = min(n_rel)
        pairs = {}
        for i in range(self.K):
            for j in range(i + 1, self.K):
                pairs[f"{self.names[i]}-{self.names[j]}"] = dict(
                    ppm=ppm[i] - ppm[j],
                    start_offset_ms=(fits[i][0] - fits[j][0]) * 1e3,
                    offset_ms=(fits[i][1] - fits[j][1]) * n_now * 1e3,
                )  # offset_ms = accumulated DRIFT only
        return dict(ppm_vs_wall={self.names[i]: ppm[i] for i in range(self.K)}, pairs=pairs)

    def __iter__(self):
        for d in self.devs:
            d.stream.start()
        K = self.K
        buf = [np.zeros(0, np.float32) for _ in range(K)]
        buf_lo = [None] * K
        stamps = [[] for _ in range(K)]

        def pull(i):
            d = self.devs[i]
            while d.blocks:
                bl = d.blocks.popleft()
                if buf_lo[i] is None:
                    buf_lo[i] = bl[0] - d.BLOCK  # global index of buf[i][0] (blocks were cleared after the flush)
                buf[i] = np.concatenate([buf[i], bl[3]])
                stamps[i].append((bl[0], bl[1], bl[2]))

        try:
            t0w = time.perf_counter()  # flush the driver's start-up backlog (blocks arrive late until it drains)
            while time.perf_counter() - t0w < 15.0:
                time.sleep(0.05)
                if all(d.blocks for d in self.devs) and all(d.blocks[-1][2] < 0.02 for d in self.devs):
                    break
            for d in self.devs:
                d.blocks.clear()
            while any(not d.blocks for d in self.devs):
                time.sleep(0.005)
            t_start = max(d.blocks[0][1] - d.BLOCK / 16000 for d in self.devs) + self.warm_s  # common capture start
            while any(d.blocks[-1][1] < t_start + 0.05 for d in self.devs):
                time.sleep(0.005)
            starts = []  # per device: global sample index at the alignment instant
            for i in range(K):
                pull(i)
                st = next(x for x in stamps[i] if x[1] >= t_start)
                starts.append(st[0] - self.devs[i].BLOCK)
            acc = [[0, 0.0, 0.0, 0.0, 0.0] for _ in range(K)]
            n_rel = [0] * K
            k = 0
            t_begin = time.perf_counter()
            last_chk = 0.0
            while self.seconds is None or k < int(self.seconds * 10):
                hi_ = [s + (k + 1) * CHUNK for s in starts]
                while True:
                    for i in range(K):
                        pull(i)
                    if all(buf_lo[i] is not None and buf_lo[i] + len(buf[i]) >= hi_[i] for i in range(K)):
                        break
                    time.sleep(0.0005)
                chunk = np.zeros((K, CHUNK), np.float32)
                avails, delays = [], []
                for i in range(K):
                    lo, hi = starts[i] + k * CHUNK, hi_[i]
                    chunk[i] = buf[i][lo - buf_lo[i] : hi - buf_lo[i]]
                    for e, t, dl in stamps[i]:
                        if lo < e <= hi:
                            nr, tr, a = e - starts[i], t - t_start, acc[i]
                            a[0] += 1
                            a[1] += nr
                            a[2] += tr
                            a[3] += nr * nr
                            a[4] += nr * tr
                    e, t, dl = next(x for x in stamps[i] if x[0] >= hi)  # block holding the chunk's last sample
                    avails.append(t - (e - hi) / 16000.0)
                    delays.append(dl)
                    n_rel[i] = hi - starts[i]
                    buf[i] = buf[i][hi - buf_lo[i] :]
                    buf_lo[i] = hi
                    stamps[i] = [x for x in stamps[i] if x[0] >= hi]
                info = dict(
                    input_delay_ms=[v * 1e3 for v in delays],
                    arrival_spread_ms=(max(avails) - min(avails)) * 1e3,
                    overflows=sum(len(d.status) for d in self.devs),
                )
                el = time.perf_counter() - t_begin
                if el > self.drift_min_s and el - last_chk >= 10.0:
                    last_chk = el
                    self.drift = self.drift_report(acc, n_rel)
                    info["drift"] = self.drift
                    worst = max(
                        (abs(v["offset_ms"]) for v in self.drift["pairs"].values()), default=0.0
                    )  # one mic: no pairs, nothing to compare
                    if worst >= self.drift_stop_ms:
                        raise SystemExit(
                            f"STOP: inter-device clock drift reached {worst:.1f} ms (limit {self.drift_stop_ms} ms): {self.drift}. Reporting instead of correcting."
                        )
                yield k, chunk, max(avails), info
                k += 1
        finally:
            for d in self.devs:
                try:
                    d.stream.stop()
                    d.stream.close()
                except Exception:
                    pass


class HybridSource:
    """Live microphone(s) plus extra lanes that are not live"""

    def __init__(self, mic, extra=None, pad=0, seconds=None):
        self.mic, self.extra, self.pad = mic, extra, pad
        self.R = (0 if extra is None else extra.shape[0]) + pad
        self.K = mic.K + self.R
        self.n_extra = None if extra is None else extra.shape[1] // CHUNK
        self.seconds = seconds
        self.drift = {}

    def __iter__(self):
        n_max = self.n_extra if self.n_extra is not None else None
        for k, chunk, avail, info in self.mic:
            if n_max is not None and k >= n_max:
                break
            if self.seconds is not None and k >= int(self.seconds * 10):
                break
            parts = [chunk]
            if self.extra is not None:
                parts.append(self.extra[:, k * CHUNK : (k + 1) * CHUNK])
            if self.pad:
                parts.append(np.zeros((self.pad, CHUNK), np.float32))
            yield k, np.concatenate(parts, 0), avail, info
