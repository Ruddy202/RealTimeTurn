"""Verify frozen inference and real-speech replay through both local interfaces."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import numpy as np

from rtt.paths import DEMO_CLIPS, WEIGHTS
from rtt.live.sources import clip_manifest, load_wavs, manifest_wavs

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests/reference_decisions.json"
PORT_ADVANCED = 8799
PORT_BROWSER = 8800
EXPECTED_CLIPS = (
    "ami-excerpt:ES2003a_980-1050",
    "alimeeting-excerpt:R8001_M8004_760-830",
)
BROWSER_CLIPS = ("english", "mandarin")
STEPS = 700
CHUNK_SAMPLES = 1600
passed = True


def report(name, ok, detail=""):
    global passed
    passed &= bool(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"  {detail}" if detail else ""), flush=True)


def metrics(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {}
    misses = int(np.count_nonzero(values > 100.0))
    return {
        "median": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "misses": misses,
        "miss_pct": 100.0 * misses / len(values),
    }


def latency_detail(values):
    m = metrics(values)
    return (
        f"steps={len(values)}, median/p95/p99/max="
        f"{m['median']:.1f}/{m['p95']:.1f}/{m['p99']:.1f}/{m['max']:.1f} ms, "
        f">100 ms={m['misses']} ({m['miss_pct']:.2f}%)"
    )


def load_reference():
    data = json.loads(REFERENCE.read_text())
    if data.get("schema_version") != 2 or set(data.get("clips", {})) != set(EXPECTED_CLIPS):
        raise ValueError("Expected schema 2 references for the English and Mandarin excerpts")
    for ident, ref in data["clips"].items():
        if (
            ref.get("steps") != STEPS
            or len(ref.get("actions", [])) != STEPS
            or len(ref.get("probs", [])) != STEPS
        ):
            raise ValueError(f"Invalid reference length for {ident}")
    return data["clips"]


def check_audio():
    sums = DEMO_CLIPS / "SHA256SUMS"
    failures = []
    expected_paths = set()
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = DEMO_CLIPS / name
        expected_paths.add(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failures.append(name)
    report("eight demonstration WAV checksums", not failures, ", ".join(failures) or "all match")

    table = clip_manifest()
    excerpts = table[table["corpus"].isin(("ami-excerpt", "alimeeting-excerpt"))]
    ids = {f"{r.corpus}:{r.meeting}" for r in excerpts.itertuples()}
    ok = ids == set(EXPECTED_CLIPS) and len(excerpts) == 2
    seen = set()
    import soundfile as sf

    for row in excerpts.itertuples():
        paths = [DEMO_CLIPS / p for p in row.wav_paths.split(";")]
        names = [p.relative_to(DEMO_CLIPS).as_posix() for p in paths]
        seen.update(names)
        formats = []
        for path in paths:
            info = sf.info(str(path))
            formats.append((info.samplerate, info.channels, info.frames, info.subtype))
        ok &= (
            len(paths) == 4
            and int(row.n_speakers) == 4
            and float(row.duration_s) == 70.0
            and all(x == (16000, 1, 1120000, "PCM_16") for x in formats)
        )
    report("English and Mandarin manifest and audio formats", ok and seen == expected_paths)
    return ok and not failures


def check_artifacts():
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_weights import EXPECTED, LOCATIONS

    missing_core = [
        n for n in ("fa_predictor.pt", "gb_policy.joblib", "feature_stats.npz")
        if not (WEIGHTS / n).is_file()
    ]
    if missing_core:
        report("required inference artifacts available", False, ", ".join(missing_core))
        return False
    ok = True
    checked = set()
    for name, digest in EXPECTED.items():
        targets = [p for p in LOCATIONS[name] if p.is_file()]
        for path in targets:
            good = hashlib.sha256(path.read_bytes()).hexdigest() == digest
            report(f"frozen artifact checksum: {name} ({path.parent})", good)
            ok &= good
            checked.add(name)
    report("optional frozen artifacts checked when installed", True, f"{len(checked)} distinct files checked")
    return ok


def check_modified_artifacts_rejected_before_deserialization():
    import shutil
    from unittest.mock import patch

    from rtt.integrity import ArtifactIntegrityError, FROZEN_DEMO_ARTIFACTS
    from rtt.live import engine as live_engine

    calls = []

    def forbidden_deserializer(*args, **kwargs):
        calls.append(True)
        raise AssertionError("a deserializer ran before every artifact was verified")

    ok = True
    with tempfile.TemporaryDirectory(prefix="rtt-altered-weights-") as temp:
        for altered in (*FROZEN_DEMO_ARTIFACTS, "missing-artifact"):
            candidate = Path(temp) / altered.replace(".", "-")
            candidate.mkdir()
            for name in FROZEN_DEMO_ARTIFACTS:
                shutil.copyfile(WEIGHTS / name, candidate / name)
            if altered == "missing-artifact":
                (candidate / "feature_stats.npz").unlink()
            else:
                path = candidate / altered
                payload = bytearray(path.read_bytes())
                payload[len(payload) // 2] ^= 1
                path.write_bytes(payload)

            calls.clear()
            rejected = False
            try:
                with (
                    patch.object(live_engine, "WEIGHTS", candidate),
                    patch("joblib.load", side_effect=forbidden_deserializer),
                    patch("torch.load", side_effect=forbidden_deserializer),
                    patch("numpy.load", side_effect=forbidden_deserializer),
                ):
                    live_engine.LiveEngine()
            except ArtifactIntegrityError:
                rejected = True
            ok &= rejected and not calls

    report("modified/missing demo files rejected before deserialization", ok)
    return ok


def run_engine(engine, audio):
    engine.reset(audio.shape[0])
    actions, probabilities, latencies = [], [], []
    for k in range(STEPS):
        start = time.perf_counter()
        out = engine.step(audio[:, k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES])
        latencies.append((time.perf_counter() - start) * 1000)
        actions.append(out["action"].copy())
        probabilities.append(np.asarray(out["probs"], dtype=float).reshape(-1))
    return np.stack(actions), np.stack(probabilities), np.asarray(latencies)


def check_engine(references):
    from rtt.live.engine import LiveEngine

    started = time.perf_counter()
    engine = LiveEngine()
    startup_ms = (time.perf_counter() - started) * 1000
    print(f"INFO  engine model load and warm-up: {startup_ms:.1f} ms", flush=True)
    report("cold model initialization completed", startup_ms > 0, f"{startup_ms:.1f} ms")

    ok = True
    for ident in EXPECTED_CLIPS:
        paths, _ = manifest_wavs(ident)
        audio = load_wavs(paths)
        expected = references[ident]
        first_actions, first_probs, first_times = run_engine(engine, audio)
        expected_actions = np.asarray(expected["actions"], dtype=np.int8)
        expected_probs = np.asarray(expected["probs"], dtype=float)
        first_diff = float(np.max(np.abs(first_probs - expected_probs)))
        first_actions_ok = bool(np.array_equal(first_actions, expected_actions))
        first_probs_ok = first_diff < 1e-3
        report(
            f"reference output: {ident}",
            first_actions_ok and first_probs_ok,
            f"actions exact={first_actions_ok}, max probability difference={first_diff:.2e} (<1e-3)",
        )
        print(f"INFO  first engine pass: {ident}: {latency_detail(first_times)}", flush=True)
        report(
            f"engine p95 below 100 ms: {ident}",
            metrics(first_times)["p95"] < 100.0,
            latency_detail(first_times),
        )

        second_actions, second_probs, second_times = run_engine(engine, audio)
        repeat_actions_ok = bool(np.array_equal(first_actions, second_actions))
        repeat_diff = float(np.max(np.abs(first_probs - second_probs)))
        repeat_probs_ok = repeat_diff < 1e-3
        report(
            f"repeated engine output: {ident}",
            repeat_actions_ok and repeat_probs_ok,
            f"actions exact={repeat_actions_ok}, max probability difference={repeat_diff:.2e}",
        )
        print(f"INFO  repeated engine pass: {ident}: {latency_detail(second_times)}", flush=True)
        report(
            f"repeated engine p95 below 100 ms: {ident}",
            metrics(second_times)["p95"] < 100.0,
            latency_detail(second_times),
        )
        ok &= first_actions_ok and first_probs_ok and repeat_actions_ok and repeat_probs_ok
    return ok


def wait_json(url, seconds=60):
    deadline = time.monotonic() + seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.load(response)
        except Exception as error:
            last_error = error
            time.sleep(0.25)
    raise RuntimeError(f"server did not become ready: {type(last_error).__name__}")


def advanced_replay(url, ident, expected):
    state = {
        "active": False,
        "steps": 0,
        "actions": [],
        "latencies": [],
        "summary": None,
        "error": None,
    }
    finished = threading.Event()

    def listen():
        try:
            with urllib.request.urlopen(f"{url}/events", timeout=780) as stream:
                for raw in stream:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    message = json.loads(line[5:])
                    # The endpoint queues the previous session's state/history
                    # before streaming the newly requested replay.
                    if message.get("type") == "state" and message.get("state") == "running":
                        state.update(
                            active=True,
                            steps=0,
                            actions=[],
                            latencies=[],
                            summary=None,
                            error=None,
                        )
                        continue
                    if not state["active"]:
                        continue
                    if message.get("type") == "step":
                        state["steps"] += 1
                        state["actions"].append(message["action"])
                        state["latencies"].append(float(message["lat"]))
                    elif message.get("type") == "state" and message.get("state") in ("finished", "error"):
                        state["summary"] = message.get("summary")
                        state["error"] = message.get("error")
                        finished.set()
                        return
        except Exception as error:
            state["error"] = type(error).__name__
            finished.set()

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    time.sleep(0.3)
    body = json.dumps(
        {"kind": "replay", "meeting": ident, "start": 0, "dur": 70, "label": "", "record": False}
    ).encode()
    request = urllib.request.Request(f"{url}/api/start", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        response.read()
    if not finished.wait(780):
        state["error"] = "replay timeout"
    listener.join(timeout=2)

    actions_ok = state["actions"] == expected["actions"]
    summary = state["summary"] or {}
    complete = state["steps"] == STEPS and summary.get("steps") == STEPS
    no_misses = summary.get("misses") == 0
    report(
        f"advanced local replay: {ident}",
        complete and actions_ok and no_misses and state["error"] is None,
        f"steps={state['steps']}, actions exact={actions_ok}, misses={summary.get('misses')}, "
        f"error={state['error'] or 'none'}",
    )
    if state["latencies"]:
        print(f"INFO  advanced local latency: {ident}: {latency_detail(state['latencies'])}", flush=True)
    return complete and actions_ok and no_misses and state["error"] is None


def check_advanced_server(references, temp):
    env = dict(os.environ)
    env["RTT_DATA_DIR"] = str(temp / "advanced-data")
    env["RTT_RESULTS_DIR"] = str(temp / "advanced-results")
    inherited_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (str(ROOT), inherited_pythonpath) if item
    )
    Path(env["RTT_DATA_DIR"]).mkdir(parents=True)
    started = time.perf_counter()
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/demo/serve.py"), "--port", str(PORT_ADVANCED), "--no-mics"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ok = True
    try:
        url = f"http://127.0.0.1:{PORT_ADVANCED}"
        meetings = wait_json(f"{url}/api/meetings")
        startup_ms = (time.perf_counter() - started) * 1000
        ids = {m["id"] for m in meetings.get("meetings", [])}
        listed = set(EXPECTED_CLIPS) <= ids
        report("advanced server cold start and real excerpt catalogue", listed, f"{startup_ms:.1f} ms")
        with urllib.request.urlopen(url, timeout=5) as response:
            page_ok = "RealTimeTurn" in response.read().decode()
        report("advanced demo page served", page_ok)
        ok &= listed and page_ok
        for ident in EXPECTED_CLIPS:
            ok &= advanced_replay(url, ident, references[ident])
    except Exception as error:
        report("advanced local server integration", False, type(error).__name__)
        ok = False
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    return ok


async def browser_replay(session, origin, ident, expected):
    payload = {"type": "start", "mode": "replay", "clip": ident, "speaker": 0, "start": 0, "ticks": STEPS}
    headers = {"Origin": origin}
    async with session.post(f"{origin}/api/session", json=payload, headers=headers) as response:
        if response.status != 200:
            detail = await response.text()
            raise RuntimeError(f"browser session ticket HTTP {response.status}: {detail[:300]}")
        ticket = (await response.json())["ticket"]

    actions, probabilities, latencies = [], [], []
    summary = None
    async with session.ws_connect(
        f"{origin}/ws",
        protocols=[ticket],
        headers=headers,
        heartbeat=None,
    ) as websocket:
        async def keepalive():
            ping_id = 0
            while not websocket.closed:
                await asyncio.sleep(3)
                ping_id += 1
                await websocket.send_json({"type": "ping", "key": session_key, "id": ping_id})

        ticket_key = (await websocket.receive_json())
        if ticket_key.get("type") != "hello" or not isinstance(ticket_key.get("key"), str):
            raise RuntimeError("browser WebSocket handshake did not return a session key")
        session_key = ticket_key["key"]
        keepalive_task = asyncio.create_task(keepalive())
        try:
            async for message in websocket:
                if message.type != 1:
                    if message.type in (8, 257):
                        break
                    continue
                event = json.loads(message.data)
                if event.get("type") == "step":
                    actions.append(event["action"])
                    probabilities.append(np.asarray(event["probs"], dtype=float).reshape(-1))
                    latencies.append(float(event["lat"]))
                elif event.get("type") == "state" and event.get("state") == "error":
                    raise RuntimeError(event.get("error") or "browser replay error")
                elif event.get("type") == "state" and event.get("state") == "finished":
                    summary = event.get("summary")
                    break
        finally:
            keepalive_task.cancel()
            await asyncio.gather(keepalive_task, return_exceptions=True)

    actions_ok = actions == expected["actions"]
    probs = np.asarray(probabilities, dtype=float)
    diff = float(np.max(np.abs(probs - np.asarray(expected["probs"], dtype=float)))) if len(probs) else float("inf")
    numerical_ok = diff < 1e-3
    complete = len(actions) == STEPS and summary and summary.get("steps") == STEPS
    no_misses = bool(summary) and summary.get("misses") == 0
    report(
        f"browser app replay: {ident}",
        complete and actions_ok and numerical_ok and no_misses,
        f"steps={len(actions)}, actions exact={actions_ok}, max probability difference={diff:.2e}, "
        f"misses={summary.get('misses') if summary else None}",
    )
    if latencies:
        print(f"INFO  browser app latency: {ident}: {latency_detail(latencies)}", flush=True)
    return bool(complete and actions_ok and numerical_ok and no_misses)


def check_browser_app(references, temp):
    archive = os.environ.get("RTT_WEIGHTS_ARCHIVE")
    bundled_archive = WEIGHTS / "realtimeturn_weights_20261124.tar.gz"
    if not archive and bundled_archive.is_file():
        archive = str(bundled_archive)
    if not archive:
        print("SKIP  browser app integration: set RTT_WEIGHTS_ARCHIVE to the locally authorised frozen archive", flush=True)
        return None
    env = dict(os.environ)
    env["RTT_ORIGIN"] = f"http://127.0.0.1:{PORT_BROWSER}"
    env.pop("SPACE_ID", None)
    env.pop("RTT_ACCESS_CODE", None)
    env["RTT_REVIEW_ACCESS_MODE"] = "open"
    env["RTT_WEIGHTS_ARCHIVE"] = archive
    env.pop("RTT_WEIGHTS_URL", None)
    env.pop("RTT_WEIGHTS_TOKEN", None)
    env.pop("RTT_AUDIO_REVISION", None)
    env.pop("RTT_AUDIO_MANIFEST_SHA256", None)
    env.pop("RTT_AUDIO_DIR", None)
    inherited_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (str(ROOT), inherited_pythonpath) if item
    )
    started = time.perf_counter()
    server_log_path = temp / "hosted-server.log"
    server_log = server_log_path.open("w")
    server = subprocess.Popen(
        [sys.executable, "-m", "hosted.app", "--host", "127.0.0.1", "--port", str(PORT_BROWSER)],
        cwd=ROOT,
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
    )
    ok = True
    try:
        origin = env["RTT_ORIGIN"]
        wait_json(f"{origin}/health")
        cold_ms = (time.perf_counter() - started) * 1000
        with urllib.request.urlopen(origin, timeout=5) as response:
            page_ok = "RealTimeTurn" in response.read().decode()
        with urllib.request.urlopen(f"{origin}/capture.js", timeout=5) as response:
            capture_ok = "getUserMedia" in response.read().decode()
        with urllib.request.urlopen(f"{origin}/api/catalog", timeout=5) as response:
            catalog = json.load(response)
        catalog_ids = {x["id"] for x in catalog.get("clips", [])}
        catalog_ok = set(BROWSER_CLIPS) <= catalog_ids
        report(
            "browser app cold start, page, microphone script and real-speech catalogue",
            page_ok and capture_ok and catalog_ok,
            f"{cold_ms:.1f} ms, page={page_ok}, microphone script={capture_ok}, "
            f"catalogue={catalog_ok} ({len(catalog_ids)} entries)",
        )
        ok &= page_ok and capture_ok and catalog_ok

        import aiohttp

        async def sessions():
            timeout = aiohttp.ClientTimeout(total=900, sock_read=900)
            async with aiohttp.ClientSession(timeout=timeout) as client:
                result = True
                for ident, browser_id in zip(EXPECTED_CLIPS, BROWSER_CLIPS, strict=True):
                    result &= await browser_replay(client, origin, browser_id, references[ident])
                return result

        ok &= asyncio.run(sessions())
    except Exception as error:
        try:
            server_output = server_log_path.read_text(errors="replace")[-1200:].strip()
        except OSError:
            server_output = ""
        detail = f"{type(error).__name__}: {error}"
        if server_output:
            detail += f"; server: {server_output}"
        report("browser app integration", False, detail)
        ok = False
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        server_log.close()
    return bool(ok)


def main():
    passed = True
    missing = [
        name for name in ("fa_predictor.pt", "gb_policy.joblib", "feature_stats.npz")
        if not (WEIGHTS / name).is_file()
    ]
    if missing:
        sys.exit(f"Weights not installed ({', '.join(missing)}). Run scripts/fetch_weights.py first.")

    references = load_reference()
    with tempfile.TemporaryDirectory(prefix="realtimeturn-verify-") as tmp:
        temp = Path(tmp)
        report("real-speech recording integrity", check_audio())
        report("frozen model artifact checksums", check_artifacts())
        report("altered-artifact pre-deserialization protection", check_modified_artifacts_rejected_before_deserialization())
        check_engine(references)
        check_advanced_server(references, temp)
        browser_ok = check_browser_app(references, temp)
        if browser_ok is False:
            passed = False
    print("\nRESULT: " + ("PASS" if passed else "FAIL"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
