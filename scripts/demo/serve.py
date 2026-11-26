#!/usr/bin/env python
"""RealTimeTurn demo server (local only)"""

import argparse, json, queue, subprocess, sys, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from rtt.paths import RESULTS, WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from rtt.live.engine import LiveEngine, NAMES
from rtt.live.sources import ReplaySource, clip_manifest, load_wavs, manifest_wavs

UI = ROOT / "demo/index.html"
HORIZONS = ["0-200 ms", "200-600 ms", "600-1200 ms", "1200-2000 ms"]


def detect_mics():
    import re as _re

    try:
        out = subprocess.run(["pactl", "list", "sources"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return [], [], []
    devs, names, srcs, seen = [], [], [], {}
    for blk in out.split("Source #")[1:]:
        nm = _re.search(r"^\s*Name: (\S+)", blk, _re.M)
        ds = _re.search(r"^\s*Description: (.+)$", blk, _re.M)
        if not nm or nm.group(1).endswith(".monitor") or "usb" not in nm.group(1).lower():
            continue
        base = _re.sub(
            r"\s*(Analog(?:ue)?(?: Stereo)?|Mono|Stereo|Digital Stereo.*)$", "", (ds.group(1) if ds else nm.group(1))
        ).strip()
        seen[base] = seen.get(base, 0) + 1
        devs.append("pulse")
        srcs.append(nm.group(1))
        names.append(base if seen[base] == 1 else f"{base} {seen[base]}")
    return devs, names, srcs


class Session:
    def __init__(self, eng, mics=None, mic_names=None, mic_sources=None):
        self.eng, self.mics, self.mic_names, self.mic_sources = eng, mics, mic_names, mic_sources
        self.auto = mics == ["auto"]
        if self.auto:
            self.mics, self.mic_names, self.mic_sources = [], None, None
        self.clients, self.lock = [], threading.Lock()
        self.hist, self.meta, self.state, self.stop_ev, self.thread = (
            deque(maxlen=1200),
            None,
            "idle",
            threading.Event(),
            None,
        )
        self.summary, self.error = None, None

    def broadcast(self, msg):
        s = json.dumps(msg, separators=(",", ":"))
        with self.lock:
            for q in list(self.clients):
                try:
                    q.put_nowait(s)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(s)
                    except Exception:
                        pass

    def subscribe(self):
        q = queue.Queue(maxsize=5000)
        with self.lock:
            q.put(
                json.dumps(dict(type="state", state=self.state, meta=self.meta, summary=self.summary, error=self.error))
            )
            for h in self.hist:
                q.put(h)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def start(self, spec):
        self.stop()
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(spec, self.stop_ev), daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread and self.thread.is_alive():
            self.stop_ev.set()
            self.thread.join(timeout=5)

    def run(self, spec, stop_ev):
        try:
            if spec.get("kind") in ("mic", "mixed"):
                if self.auto:
                    self.mics, self.mic_names, self.mic_sources = detect_mics()
                if not self.mics:
                    raise RuntimeError(
                        "no USB microphone found (plug one in and try again, or start the server with --mics DEVICE ...)"
                    )
                from rtt.live.sources import MicSource, HybridSource

                mnames = self.mic_names or [f"M{i}" for i in range(len(self.mics))]
                dur = float(spec.get("dur", 300))
                mic = MicSource(self.mics, mnames, sources=self.mic_sources, seconds=dur)
                if spec["kind"] == "mixed":  # live mic lane(s) + one replayed speaker (the mic clock paces it)
                    paths, spk = manifest_wavs(spec["meeting"])
                    j = int(spec.get("speaker", 0)) % len(paths)
                    x = load_wavs([paths[j]], float(spec.get("start", 0)), dur)
                    names = mnames + [spk[j][-7:] + " (replay)"]
                    src = HybridSource(mic, extra=x, seconds=dur)
                    label = f"Microphone + replayed speaker {spec['meeting']}"
                else:  # live mic lane(s) + silent lanes so that at least 2 lanes exist
                    pad = max(0, 2 - len(mnames))
                    names = mnames + ["(silent)"] * pad
                    src = HybridSource(mic, pad=pad, seconds=dur)
                    label = "Microphone" + (" + silent lane" if pad else "")
                K = len(names)
                pace = False
                live = [True] * len(mnames) + [False] * (K - len(mnames))
            else:
                paths, spk = manifest_wavs(spec["meeting"])
                names = [s[-7:] for s in spk]
                K = len(names)
                x = load_wavs(paths, float(spec.get("start", 0)), float(spec.get("dur", 300)))
                src = ReplaySource(x, pace=True)
                label = f"Replay {spec['meeting']} (real-time pacing)"
                live = [False] * K
            self.eng.reset(K)
            self.hist.clear()
            self.summary = None
            self.error = None
            self.state = "running"
            self.meta = dict(
                names=names,
                K=K,
                source=label,
                horizons=HORIZONS,
                speak=self.eng.ts,
                bc=self.eng.tb,
                refractory=self.eng.refract,
                deadline_ms=100,
                controller="gb",
                warn_k=K > 5,
                live=live,
                kind=spec.get("kind", "replay"),
            )
            self.broadcast(dict(type="meta", meta=self.meta))
            self.broadcast(dict(type="state", state="running", meta=self.meta, summary=None))
            tag = time.strftime("ui_%Y%m%d_%H%M%S")
            SCR.mkdir(parents=True, exist_ok=True)
            log = open(SCR / f"{tag}_steps.jsonl", "w")  # every run starts in scratch/
            lat, comp, miss, fires = [], [], 0, 0
            rec, live_idx = None, [
                i for i, v in enumerate(live) if v
            ]  # optional audio recording of the LIVE lanes only (explicit consent in the UI)
            if spec.get("record") and live_idx:
                import soundfile as sf

                rec = sf.SoundFile(
                    str(SCR / f"{tag}_audio.wav"), "w", samplerate=16000, channels=len(live_idx), subtype="PCM_16"
                )
            it = iter(src)
            for k, chunk, avail, info in it:
                if stop_ev.is_set():
                    break
                r = self.eng.step(chunk)
                done = time.perf_counter()
                L = (done - avail) * 1e3
                late = L > 100.0
                miss += late
                lat.append(L)
                comp.append(r["ms_predictor"] + r["ms_policy"])
                fires += int(r["fired"].sum())
                r3 = lambda a: np.round(a.astype(float), 3).tolist()
                msg = dict(
                    type="step",
                    k=k,
                    t=round((k + 1) * 0.1, 1),
                    voiced=r["voiced"].astype(int).tolist(),
                    p=r3(r["p"]),
                    unc=r3(r["unc"]),
                    probs=r3(r["probs"]),
                    raw=r["raw_action"].astype(int).tolist(),
                    fired=r["fired"].astype(int).tolist(),
                    action=r["action"].astype(int).tolist(),
                    lat=round(L, 1),
                    s1=round(r["ms_predictor"], 1),
                    ctrl=round(r["ms_policy"], 1),
                    miss=bool(late),
                    misses=int(miss),
                    lvl=np.round(20 * np.log10(np.sqrt((chunk.astype(np.float64) ** 2).mean(1)) + 1e-9), 1).tolist(),
                )
                if info.get("input_delay_ms"):
                    msg["ind"] = round(float(max(info["input_delay_ms"])), 1)
                if info.get("drift"):
                    msg["drift"] = info["drift"]
                if rec is not None:
                    rec.write(chunk[live_idx].T)
                s = json.dumps(msg, separators=(",", ":"))
                self.hist.append(s)
                self.broadcast(msg)
                log.write(s + "\n")
            log.close()
            if rec is not None:
                rec.close()
            if lat:
                l = np.array(lat)
                self.summary = dict(
                    controller="gb",
                    steps=len(l),
                    seconds=len(l) / 10,
                    fires=fires,
                    misses=int(miss),
                    median=float(np.median(l)),
                    p95=float(np.percentile(l, 95)),
                    p99=float(np.percentile(l, 99)),
                    max=float(l.max()),
                    compute_median=float(np.median(comp)),
                    log=None,
                )
                label = (spec.get("label") or "").strip()
                self.summary["log"] = finalize_run(tag, self.summary, self.meta, label, audio=rec is not None)
            self.state = "stopped" if stop_ev.is_set() else "finished"
            self.broadcast(dict(type="state", state=self.state, meta=self.meta, summary=self.summary))
        except Exception as e:
            self.state = "error"
            self.error = f"{type(e).__name__}: {e}"
            self.broadcast(dict(type="state", state="error", error=self.error, meta=self.meta, summary=None))


SCR, RUNS = RESULTS / "live/scratch", RESULTS / "live/runs"
KEEP_MIN_S = 30.0


def finalize_run(tag, summ, meta, label, audio=False):
    """Run logs are written to results/live/scratch/"""
    import re, shutil

    keep = bool(label) or summ["seconds"] >= KEEP_MIN_S
    if not keep:
        if audio:
            summ["audio"] = f"results/live/scratch/{tag}_audio.wav"
        json.dump(summ, open(SCR / f"{tag}_summary.json", "w"), indent=1)
        return f"results/live/scratch/{tag}_steps.jsonl"
    RUNS.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") if label else tag
    base, i = name, 2
    while (RUNS / f"{name}_steps.jsonl").exists():
        name = f"{base}_{i}"
        i += 1
    shutil.move(str(SCR / f"{tag}_steps.jsonl"), str(RUNS / f"{name}_steps.jsonl"))
    if audio:
        shutil.move(str(SCR / f"{tag}_audio.wav"), str(RUNS / f"{name}_audio.wav"))
        summ["audio"] = f"results/live/runs/{name}_audio.wav"
    summ["log"] = f"results/live/runs/{name}_steps.jsonl"
    summ["name"] = name
    summ["recorded_as"] = tag
    json.dump(summ, open(RUNS / f"{name}_summary.json", "w"), indent=1)
    idx = RESULTS / "live/INDEX.md"
    if not idx.exists():
        idx.write_text(
            "# Kept runs\n\n| run | date | source | lanes | s | decisions | latency median / p95 / max (ms) | misses | note |\n|---|---|---|---|---|---|---|---|---|\n"
        )
    with open(idx, "a") as f:
        f.write(
            f"| `{name}` | {time.strftime('%Y-%m-%d %H:%M')} | {meta.get('source')} | {', '.join(meta.get('names', []))} | {summ['seconds']:.0f} | {summ['fires']} | "
            f"{summ['median']:.1f} / {summ['p95']:.1f} / {summ['max']:.1f} | {summ['misses']} | {'AUDIO RECORDED with consent: ' + name + '_audio.wav (live lanes only)' if audio else ''} |\n"
        )
    return summ["log"]


def replay_audio(q):
    """Mono mix (sum of replayed speakers, peak-limited) of what the replay lanes play, as WAV bytes"""
    import io, soundfile as sf

    paths, spk = manifest_wavs(q["meeting"][0])
    if q.get("kind", ["replay"])[0] == "mixed":
        paths = [paths[int(q.get("speaker", ["0"])[0]) % len(paths)]]
    x = load_wavs(paths, float(q.get("start", ["0"])[0]), float(q.get("dur", ["300"])[0])).sum(0)
    x = x * min(1.0, 0.9 / max(float(np.abs(x).max()), 1e-6))
    b = io.BytesIO()
    sf.write(b, x.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    return b.getvalue()


def meetings():
    m = clip_manifest()
    m = m.sort_values(["corpus", "split_std", "meeting"])
    return [
        dict(
            id=f"{r.corpus}:{r.meeting}",
            label=(
                r.label
                if isinstance(getattr(r, "label", None), str)
                else f"{r.corpus} {r.meeting} [{r.split_std}] {int(r.n_speakers)} spk {r.duration_s / 60:.0f} min"
            ),
            corpus=r.corpus,
            lang=r.language,
            k=int(r.n_speakers),
        )
        for r in m.itertuples()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1", help="bind address")
    ap.add_argument("--mics", nargs="+", default=["auto"], help="microphone devices, or auto to detect USB microphones")
    ap.add_argument("--no-mics", action="store_true", help="replay only")
    ap.add_argument("--mic-names", nargs="+")
    ap.add_argument("--mic-sources", nargs="+")
    a = ap.parse_args()
    if not all((WEIGHTS / w).is_file() for w in ("fa_predictor.pt", "gb_policy.joblib", "feature_stats.npz")):
        sys.exit("Weights not installed. Run scripts/fetch_weights.py first.")
    if a.no_mics:
        a.mics = None
    (RESULTS / "live").mkdir(parents=True, exist_ok=True)
    LAST = dict(idx=[], names=[])
    eng = LiveEngine()
    S = Session(eng, a.mics, a.mic_names, a.mic_sources)
    MEET = meetings()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def local(self):
            """Microphones are only offered to a browser on this PC"""
            h = {k.lower() for k in self.headers.keys()}
            return (
                self.client_address[0] in ("127.0.0.1", "::1")
                and self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost", "[::1]")
                and not (
                    h
                    & {"x-forwarded-for", "forwarded", "x-real-ip", "tailscale-user-login", "tailscale-funnel-request"}
                )
                and not any(k.startswith("tailscale-") for k in h)
            )

        def mic_state(self):
            if not a.mics or not self.local():
                return False, []
            if S.auto:
                if S.state != "running":
                    d_, LAST["names"], _ = detect_mics()
                    LAST["idx"] = d_
                return bool(LAST["idx"]), LAST["names"]
            return True, (S.mic_names or [f"M{i}" for i in range(len(S.mics))])

        def send(self, body, ctype, code=200):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.split("?")[0] == "/":
                self.send(UI.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/meetings":
                ms, mn = self.mic_state()
                self.send(
                    json.dumps(
                        dict(
                            meetings=MEET,
                            mic=ms,
                            mic_names=mn,
                            default=next(
                                (m["id"] for m in MEET if m["id"] in ("ami:ES2003a", "ami-excerpt:ES2003a_980-1050")),
                                MEET[0]["id"],
                            ),
                        )
                    ),
                    "application/json",
                )
            elif self.path.startswith("/api/audio"):
                from urllib.parse import urlparse, parse_qs

                try:
                    data = replay_audio(parse_qs(urlparse(self.path).query))
                except Exception as e:
                    self.send(str(e), "text/plain", 400)
                    return
                rg = self.headers.get("Range")
                a0, a1 = 0, len(data) - 1
                if rg and rg.startswith("bytes="):
                    u, v = rg[6:].split("-")
                    a0 = int(u or 0)
                    a1 = int(v) if v else len(data) - 1
                body = data[a0 : a1 + 1]
                self.send_response(206 if rg else 200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                if rg:
                    self.send_header("Content-Range", f"bytes {a0}-{a1}/{len(data)}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                q = S.subscribe()
                try:
                    while True:
                        try:
                            s = q.get(timeout=15)
                            self.wfile.write(f"data: {s}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except Exception:
                    pass
                finally:
                    S.unsubscribe(q)
            else:
                self.send("not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            d = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/start" and d.get("kind") in ("mic", "mixed") and not self.local():
                self.send("microphones are only available on the PC that runs the demo", "text/plain", 403)
            elif self.path == "/api/start":
                S.start(d)
                self.send("{}", "application/json")
            elif self.path == "/api/stop":
                S.stop()
                self.send("{}", "application/json")
            else:
                self.send("not found", "text/plain", 404)

    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.daemon_threads = True
    print(f"RealTimeTurn demo: http://{a.host}:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        S.stop()


if __name__ == "__main__":
    main()
