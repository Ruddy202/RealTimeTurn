import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from rtt.paths import DEMO_CLIPS, ROOT, WEIGHTS

sys.path.insert(0, str(ROOT / "scripts"))
REFERENCE = ROOT / "tests/reference_decisions.json"
REQUIRED = ["fa_predictor.pt", "gb_policy.joblib", "feature_stats.npz"]
PORT = 8799
passed = True


def report(name, ok, detail=""):
    global passed
    passed &= bool(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"  {detail}" if detail else ""))


def check_engine(wav_paths):
    from rtt.live.engine import LiveEngine
    from rtt.live.sources import load_wavs

    reference = json.load(open(REFERENCE))
    x = load_wavs(wav_paths, 0.0, reference["steps"] / 10 + 0.2)
    engine = LiveEngine()
    engine.reset(x.shape[0])
    actions, probs, times = [], [], []
    for k in range(reference["steps"]):
        start = time.perf_counter()
        out = engine.step(x[:, k * 1600 : (k + 1) * 1600])
        times.append((time.perf_counter() - start) * 1e3)
        actions.append(out["action"].copy())
        probs.append(np.array(out["probs"], float).ravel())
    diff = float(np.max(np.abs(np.stack(probs) - np.array(reference["probs"]))))
    same = (np.stack(actions) == np.array(reference["actions"])).all()
    report("engine output matches the reference", same and diff < 1e-3, f"max probability difference {diff:.1e}")
    report(
        "engine step time under the 100 ms deadline",
        np.percentile(times, 95) < 100,
        f"median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms",
    )


def check_server(data_dir):
    env = dict(os.environ, RTT_DATA_DIR=str(data_dir), PYTHONPATH=str(ROOT))
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/demo/serve.py"), "--port", str(PORT), "--no-mics"],
        cwd=data_dir,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{PORT}"
        meetings = None
        for _ in range(60):
            try:
                meetings = json.load(urllib.request.urlopen(f"{url}/api/meetings"))["meetings"]
                break
            except Exception:
                time.sleep(1)
        report("server lists the synthetic meeting", meetings and any(m["id"] == "synthetic:SYN001" for m in meetings))
        report("demo page is served", "RealTimeTurn" in urllib.request.urlopen(url + "/").read().decode())

        def replay(meeting, seconds):
            state = dict(steps=0, summary=None)
            finished = threading.Event()

            def listen():
                for line in urllib.request.urlopen(f"{url}/events"):
                    line = line.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    msg = json.loads(line[5:])
                    if msg["type"] == "meta":
                        state["steps"] = 0
                    elif msg["type"] == "step":
                        state["steps"] += 1
                    elif msg["type"] == "state" and msg["state"] in ("finished", "error") and state["steps"]:
                        state["summary"] = msg.get("summary")
                        finished.set()
                        return

            threading.Thread(target=listen, daemon=True).start()
            time.sleep(1)
            body = json.dumps(
                dict(kind="replay", meeting=meeting, start=0, dur=seconds, label="", record=False)
            ).encode()
            urllib.request.urlopen(urllib.request.Request(f"{url}/api/start", data=body, method="POST"))
            finished.wait(seconds + 30)
            return state["steps"], (state["summary"] or {}).get("misses")

        steps, misses = replay("synthetic:SYN001", 10)
        report(
            "replay completes without missed deadlines",
            steps >= 99 and misses == 0,
            f"{steps} steps, {misses} misses",
        )
        if (DEMO_CLIPS / "manifest.csv").is_file():
            ids = [m["id"] for m in meetings or [] if m["id"].split(":")[0].endswith("-excerpt")]
            report("server lists the demonstration excerpts", len(ids) == 2, ", ".join(ids))
            for meeting in ids:
                steps, misses = replay(meeting, 10)
                report(
                    f"real-speech excerpt replays: {meeting}",
                    steps >= 99 and misses == 0,
                    f"{steps} steps, {misses} misses",
                )
    finally:
        server.terminate()


def check_excerpts():
    sums = DEMO_CLIPS / "SHA256SUMS"
    if not sums.is_file():
        print("SKIP  demonstration excerpts are not present")
        return
    bad = []
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = DEMO_CLIPS / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    report(
        "demonstration excerpts match their checksums",
        not bad,
        ", ".join(bad) or f"{len(sums.read_text().splitlines())} files",
    )


def main():
    missing = [w for w in REQUIRED if not (WEIGHTS / w).is_file()]
    if missing:
        sys.exit(f"Weights not installed ({', '.join(missing)}). Run scripts/fetch_weights.py first.")
    from make_synthetic import make

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wavs = make(tmp / "synthetic")
        (tmp / "processed").mkdir()
        with open(tmp / "processed/manifest.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "corpus",
                    "meeting",
                    "language",
                    "split",
                    "split_std",
                    "n_speakers",
                    "speakers",
                    "duration_s",
                    "wav_paths",
                ]
            )
            w.writerow(
                ["synthetic", "SYN001", "en", "demo", "demo", 4, "S0;S1;S2;S3", 60.0, ";".join(str(p) for p in wavs)]
            )
        check_excerpts()
        check_engine(wavs)
        check_server(tmp)
    print("\nRESULT: " + ("PASS" if passed else "FAIL"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
