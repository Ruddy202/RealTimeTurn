"""Hosted adapter. Run as python -m hosted.app."""

import argparse
import asyncio
import base64
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
from time import perf_counter

from aiohttp import web, WSMsgType

from .access import Admission, ReviewAccess, access_mode, prompt
from .bootstrap import HubWeightsError, install

ROOT = Path(__file__).resolve().parents[1]
# Hosted Space layout: demo/; research repository layout: demo/browser/ (demo/ holds the USB interface there).
DEMO = ROOT / "demo/browser" if (ROOT / "demo/browser/index.html").exists() else ROOT / "demo"
MAX_SOCKETS = 8
MAX_START_READERS = 4
MAX_LIBRARY_TRANSFERS = 2
LIBRARY_PREPARE_SECONDS = 25
LIBRARY_WRITE_SECONDS = 15
BUSY = "One demo is already running. Try Start again shortly."
MEDIA_BUSY = "Recording playback is busy. Try again shortly."


def bounded_window(start, ticks, total):
    if type(start) is not int or not 0 <= start < total:
        raise ValueError("Start must be inside the selected recording")
    available = min(total - start, 3000)
    if ticks is None:
        ticks = available
    if type(ticks) is not int or not 1 <= ticks <= available:
        raise ValueError("Duration must fit inside the selected recording (maximum 300 s)")
    return start, ticks


def parse_start(data, key, catalog):
    if not isinstance(data, dict) or data.get("type") != "start" or data.get("key") != key:
        raise ValueError("Invalid session start")
    mode = data.get("mode")
    if mode not in ("replay", "mic", "mixed"):
        raise ValueError("Unknown input mode")
    if mode != "replay" and data.get("consent") is not True:
        raise ValueError("Microphone consent required")
    mics = data.get("mics", 1)
    if type(mics) is not int or not 1 <= mics <= 4 or (mode == "replay" and mics != 1):
        raise ValueError("Choose one to four microphones")
    if mode == "mic":
        return mode, None, 0, 0, 1200, mics
    clip_id = data.get("clip")
    if not isinstance(clip_id, str) or clip_id not in catalog:
        raise ValueError("Unknown replay recording")
    entry = catalog[clip_id]
    speaker = data.get("speaker", 0)
    if type(speaker) is not int or not 0 <= speaker < len(entry["names"]):
        raise ValueError("Invalid replay speaker")
    start, ticks = bounded_window(data.get("start", 0), data.get("ticks"), entry["ticks"])
    return mode, clip_id, speaker, start, ticks, mics


def make_app(origins, library=None, *, review_mode=None):
    from io import BytesIO

    import soundfile as sf

    from .audio import Clip, RATE, TICK, load_clips
    from .session import Session

    review_mode = review_mode or access_mode()
    open_mode = review_mode == "open"
    admission = Admission() if open_mode else None
    clips = load_clips()
    mixes = {key: clip.playback_mix() for key, clip in clips.items()}
    entries = {
        key: dict(
            id=key,
            meeting_id=key,
            label=clip.label,
            group="Quick-start examples",
            window="excerpt",
            source_start_tick=0,
            ticks=clip.pcm.shape[1] // TICK,
            names=clip.names,
        )
        for key, clip in clips.items()
    }
    records = {} if library is None else library.public_catalogue() if open_mode else library.records
    entries.update({key: record.catalog() for key, record in records.items()})
    catalog_response = json.dumps(
        {"clips": list(entries.values()), "preflight": open_mode}, separators=(",", ":")
    ).encode()
    catalog_gzip = gzip.compress(catalog_response, mtime=0)
    access = ReviewAccess("" if open_mode else os.environ["RTT_ACCESS_CODE"], origins, bool(os.environ.get("SPACE_ID")))
    attribution = (ROOT / "data/demo_clips/ATTRIBUTION.md").read_text() + (
        "\n## Recording library and in-browser playback\n\n"
        "AMI Meeting Corpus — AMI Consortium and contributing institutions. "
        "Source: https://groups.inf.ed.ac.uk/ami/corpus/ . Licence: https://creativecommons.org/licenses/by/4.0/ .\n"
        "AliMeeting / M2MeT — Alibaba Group and the AliMeeting authors. "
        "Source: https://www.openslr.org/119/ . Licence: https://creativecommons.org/licenses/by-sa/4.0/ .\n"
        "The library stores selected original headset channels as lossless FLAC. TRAIN and DEV are "
        "cropped to published windows. Playback creates a WAV for the selected time span, averages stereo "
        "inputs and mixes and level-limits channels in the combined WAV. AMI playback is shared under "
        "CC BY 4.0 and AliMeeting playback, including any mix, under CC BY-SA 4.0. "
        "No endorsement by the corpus creators is implied.\n"
    )
    if records:
        attribution = attribution.replace(
            "The complete corpora are not redistributed here.",
            "Playback is available for curated selections from both corpora.",
        )
    page = (DEMO / "index.html").read_text()
    page_gzip = gzip.compress(page.encode(), mtime=0)
    inline = re.search(r'<script type="module">([\s\S]*?)</script>', page)[1]
    script_hash = base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
    connection_origins = " ".join(
        origin.replace("https://", "wss://").replace("http://", "ws://") for origin in sorted(origins)
    )
    socket_count = 0
    occupied = False
    start_readers = 0
    media_job = None
    media_transfers = 0

    async def headers(_request, response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        form_action = "'self'" if response.headers["Referrer-Policy"] == "same-origin" else "'none'"
        response.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'self' 'sha256-{script_hash}'; "
            f"connect-src 'self' {connection_origins}; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; media-src 'self'; worker-src 'self'; "
            f"base-uri 'none'; form-action {form_action}; frame-ancestors 'self' https://huggingface.co"
        )

    def compressed(request, plain, packed, content_type):
        # Precompressed once at startup; identical bytes after decoding.
        headers = {"Vary": "Accept-Encoding"}
        if "gzip" in request.headers.get("Accept-Encoding", ""):
            headers["Content-Encoding"] = "gzip"
            return web.Response(body=packed, content_type=content_type, headers=headers)
        return web.Response(body=plain, content_type=content_type, headers=headers)

    async def index(_request):
        if not access.permits(_request):
            return prompt()
        return compressed(_request, page.encode(), page_gzip, "text/html")

    async def catalog(_request):
        if not access.permits(_request):
            raise web.HTTPUnauthorized()
        return compressed(_request, catalog_response, catalog_gzip, "application/json")

    async def availability(request):
        # Read-only hint so a visitor sees "busy" before downloading audio. Ticket admission stays authoritative.
        if not access.permits(request):
            raise web.HTTPUnauthorized()
        return web.json_response({"busy": bool(occupied or preparing_media())})

    async def audio_attribution(_request):
        return web.Response(text=attribution, content_type="text/plain")

    async def issue_ticket(request):
        nonlocal start_readers
        if not open_mode:
            raise web.HTTPNotFound()
        if request.headers.get("Origin") not in origins:
            raise web.HTTPForbidden()
        source = access.source(request)
        admission.requests.take(source)
        if occupied or start_readers >= MAX_START_READERS:
            return web.json_response({"error": BUSY}, status=409, headers={"Retry-After": "2"})
        if request.content_type != "application/json" or request.headers.get("Content-Encoding") not in (
            None,
            "identity",
        ):
            raise web.HTTPUnsupportedMediaType()
        if request.content_length is not None and request.content_length > request.client_max_size:
            raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size, actual_size=request.content_length)
        start_readers += 1
        try:
            async with asyncio.timeout(3):
                data = await request.json()
        except (ValueError, LookupError, RecursionError):
            raise web.HTTPBadRequest(text="Invalid session start") from None
        except asyncio.TimeoutError:
            response = web.HTTPRequestTimeout()
            response.force_close()
            return response
        finally:
            start_readers -= 1
        try:
            selection = parse_start(data, None, entries)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error)) from None
        if occupied or (selection[1] in records and preparing_media()):
            return web.json_response({"error": BUSY}, status=409, headers={"Retry-After": "2"})
        return web.json_response({"ticket": admission.issue(source, selection)})

    def preparing_media():
        return media_job is not None and not media_job.done()

    def playback(clip, lane):
        if lane == "mix":
            return clip.playback_mix()
        output = BytesIO()
        sf.write(output, clip.pcm[int(lane)], RATE, format="WAV", subtype="PCM_16")
        return output.getvalue()

    async def prepare_library(ident, start, ticks, source, lane=None):
        nonlocal media_job
        if preparing_media():
            raise web.HTTPConflict(text=MEDIA_BUSY, headers={"Retry-After": "2"})
        if library.active != ident:
            admission.cold_bytes.take(source, sum(track["size"] for track in records[ident].lanes))

        def prepare():
            clip = library.window(ident, start, ticks)
            return clip if lane is None else (playback(clip, lane), clip.preparation)

        media_job = asyncio.create_task(asyncio.to_thread(prepare))
        job = media_job
        job.add_done_callback(discard_media_job)
        try:
            return await asyncio.wait_for(asyncio.shield(job), LIBRARY_PREPARE_SECONDS)
        except asyncio.TimeoutError:
            raise web.HTTPServiceUnavailable(
                text="Recording preparation timed out", headers={"Retry-After": "2"}
            ) from None

    def discard_media_job(job):
        nonlocal media_job
        if media_job is job:
            media_job = None
        if not job.cancelled():
            job.exception()

    async def window(ident, start, ticks):
        if ident in clips:
            clip = clips[ident]
            return Clip(ident, clip.label, clip.names, clip.pcm[:, start * TICK : (start + ticks) * TICK], clip.files)
        return await asyncio.to_thread(library.window, ident, start, ticks)

    async def audio(request):
        nonlocal media_transfers
        if not access.permits(request):
            raise web.HTTPUnauthorized()
        if admission is not None:
            source = access.source(request)
            admission.audio.take(source)
        ident = request.match_info["clip"]
        entry = entries.get(ident)
        lane = request.match_info["lane"]
        if entry is None or (lane != "mix" and lane not in {str(j) for j in range(len(entry["names"]))}):
            raise web.HTTPNotFound()
        headers = {"Link": '</audio-attribution>; rel="describedby"'}
        if ident in clips and not request.query:
            if lane == "mix":
                return web.Response(body=mixes[ident], content_type="audio/wav", headers=headers)
            headers["Content-Type"] = "audio/wav"
            return web.FileResponse(clips[ident].files[int(lane)], headers=headers)
        try:
            start, ticks = bounded_window(
                int(request.query.get("start", "0")),
                int(request.query["ticks"]) if "ticks" in request.query else None,
                entry["ticks"],
            )
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error)) from None
        if request.method == "HEAD":
            headers["Content-Length"] = str(44 + 2 * ticks * TICK)
            return web.Response(content_type="audio/wav", headers=headers)
        if admission is None or ident not in records:
            try:
                clip = await window(ident, start, ticks)
                payload = playback(clip, lane)
            except Exception:
                raise web.HTTPServiceUnavailable(text="Recording could not be prepared") from None
            return web.Response(
                body=payload, content_type="audio/wav", headers=audio_headers(headers, clip.preparation)
            )
        if occupied or preparing_media() or media_transfers >= MAX_LIBRARY_TRANSFERS:
            raise web.HTTPConflict(text=MEDIA_BUSY, headers={"Retry-After": "2"})
        admission.wav_bytes.take(source, 44 + 2 * ticks * TICK)
        media_transfers += 1
        try:
            try:
                payload, profile = await prepare_library(ident, start, ticks, source, lane=lane)
            except web.HTTPException:
                raise
            except Exception:
                raise web.HTTPServiceUnavailable(text="Recording could not be prepared") from None
            response = web.Response(body=payload, content_type="audio/wav", headers=audio_headers(headers, profile))
            try:
                async with asyncio.timeout(LIBRARY_WRITE_SECONDS):
                    await response.prepare(request)
                    await response.write_eof()
            except (asyncio.TimeoutError, ConnectionError):
                if request.transport is not None:
                    request.transport.close()
            return response
        finally:
            media_transfers -= 1

    def audio_headers(headers, profile):
        if profile:
            headers["X-RTT-Audio-Cache"] = profile["cache"]
            headers["X-RTT-Audio-Bytes"] = str(profile["encoded_bytes"])
            headers["Server-Timing"] = ", ".join(
                f"audio_{metric[:-3]};dur={profile[metric]:.2f}"
                for metric in ("lock_ms", "download_ms", "verify_ms", "window_ms", "total_ms")
            )
        return headers

    async def ready(_request):
        return web.json_response({"status": "ready"})

    async def ws(request):
        nonlocal socket_count, occupied
        if request.headers.get("Origin") not in origins:
            raise web.HTTPForbidden(text="Unapproved browser origin")
        if not access.permits(request):
            raise web.HTTPUnauthorized()
        selection = None
        protocols = ()
        if admission is not None:
            source = access.source(request)
            admission.upgrades.take(source)
            ticket = request.headers.get("Sec-WebSocket-Protocol", "")
            protocols = (ticket,)
        ws = web.WebSocketResponse(protocols=protocols, timeout=1, heartbeat=10, max_msg_size=2048, compress=False)
        if admission is not None:
            if not ws.can_prepare(request).ok:
                raise web.HTTPBadRequest(text="Valid WebSocket upgrade required")
            selection = admission.consume(source, ticket)
            if occupied or (selection[1] in records and preparing_media()):
                raise web.HTTPConflict(text=BUSY, headers={"Retry-After": "2"})
        if socket_count >= MAX_SOCKETS:
            raise web.HTTPServiceUnavailable(text="Connection capacity reached")
        socket_count += 1
        owns_slot = open_mode
        if owns_slot:
            occupied = True
        key = secrets.token_urlsafe(24)
        session = None
        try:
            await ws.prepare(request)
            await ws.send_json({"type": "hello", "key": key})
            if selection is None:
                message = await ws.receive(timeout=5)
                if message.type != WSMsgType.TEXT:
                    return ws
                selection = parse_start(json.loads(message.data), key, entries)
                if occupied:
                    await ws.send_json(dict(type="state", state="busy", error=BUSY))
                    return ws
                occupied = owns_slot = True
            mode, ident, speaker, start, ticks, mics = selection
            try:
                if open_mode and ident in records:
                    clip = await prepare_library(ident, start, ticks, source)
                else:
                    clip = await window(ident, start, ticks) if ident is not None else None
            except (web.HTTPConflict, web.HTTPTooManyRequests) as error:
                message = MEDIA_BUSY if error.status == 409 else "Recording limit reached. Try again shortly."
                await ws.send_json(dict(type="state", state="busy", error=message))
                return ws
            except web.HTTPException as error:
                await ws.send_json(dict(type="state", state="error", error=error.text))
                return ws
            except Exception:
                await ws.send_json(dict(type="state", state="error", error="Recording could not be prepared"))
                return ws
            session = Session(
                ws,
                key,
                mode,
                clip,
                speaker,
                ticks,
                control_idle=8 if open_mode and mode == "replay" else None,
                mics=mics,
            )
            if open_mode:
                async with asyncio.timeout(ticks / 10 + 10):
                    await session.run()
            else:
                await session.run()
            if not ws.closed:
                with contextlib.suppress(ConnectionError):
                    await session.send(
                        dict(type="state", state=session.status, error=session.reason, summary=session.summary())
                    )
        except (ValueError, asyncio.TimeoutError) as error:
            if ws.prepared and not ws.closed:
                # Only explicit protocol errors from the start parser are shown.
                info = str(error) if session is None and type(error) is ValueError else "Connection timed out"
                with contextlib.suppress(ConnectionError, asyncio.TimeoutError):
                    await asyncio.wait_for(ws.send_json(dict(type="state", state="error", error=info)), timeout=1)
        except Exception:
            if ws.prepared and not ws.closed:
                with contextlib.suppress(ConnectionError, asyncio.TimeoutError):
                    await asyncio.wait_for(
                        ws.send_json(dict(type="state", state="error", error="Hosted session interrupted")), timeout=1
                    )
        finally:
            try:
                if ws.prepared:
                    await ws.close(drain=False)
            finally:
                if owns_slot:
                    occupied = False
                socket_count -= 1
        return ws

    app = web.Application(client_max_size=2048, handler_args={"auto_decompress": False, "lingering_time": 1})
    app.on_response_prepare.append(headers)
    app.add_routes(
        [
            web.get("/", index),
            web.post("/api/access", access.unlock),
            web.post("/api/session", issue_ticket),
            web.get("/api/catalog", catalog),
            web.get("/api/availability", availability),
            web.get("/health", ready),
            web.get("/audio-attribution", audio_attribution),
            web.get("/audio/{clip}/{lane}.wav", audio),
            web.get("/ws", ws),
        ]
    )
    for filename in ("capture.js", "worklet.js", "resampler.js"):

        async def static(_request, name=filename):
            return web.FileResponse(DEMO / name, headers={"Content-Type": "text/javascript"})

        app.router.add_get(f"/{filename}", static)
    if library is not None:

        async def cleanup(_app):
            if media_job is not None:
                await asyncio.gather(media_job, return_exceptions=True)
            await asyncio.to_thread(library.close)

        app.on_cleanup.append(cleanup)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    configured = os.environ.get("RTT_ORIGIN")
    try:
        review_mode = access_mode()
    except ValueError as error:
        parser.error(str(error))
    if not configured and args.host not in ("127.0.0.1", "localhost"):
        parser.error("RTT_ORIGIN is required when binding outside loopback")
    origins = (
        {configured.rstrip("/")} if configured else {f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"}
    )
    if configured and not re.fullmatch(r"https?://[A-Za-z0-9.:-]+/?", configured):
        parser.error("RTT_ORIGIN must be an exact origin")
    started = perf_counter()
    if os.environ.get("SPACE_ID"):
        from .hub_access import verify_read_token

        for name, repo, kind in (
            ("RTT_HF_WEIGHTS_TOKEN", "Ruddy/RealTimeTurn-Weights", "model"),
            ("RTT_HF_AUDIO_TOKEN", "Ruddy/RealTimeTurn-Audio", "dataset"),
        ):
            if token := os.environ.get(name):
                try:
                    verify_read_token(token, repo, kind)
                except Exception:
                    raise SystemExit(f"{name} failed repository-specific read-only verification.") from None
                print(f"{name} verified as read-only for {repo}.", flush=True)
    with tempfile.TemporaryDirectory(prefix="rtt-demo-") as temp:
        directory = Path(temp)
        try:
            install(directory)
        except HubWeightsError as error:
            raise SystemExit(str(error)) from None
        except Exception:
            raise SystemExit("Frozen weights unavailable or invalid. Check runtime configuration.") from None
        os.environ["RTT_WEIGHTS_DIR"] = str(directory)
        from .session import MeasuredEngine
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        # Check deserialization and execute the original warm-up before readiness.
        MeasuredEngine(2)
        from .library import AudioLibrary

        try:
            library = AudioLibrary.from_environment()
            app = make_app(origins, library, review_mode=review_mode)
        except Exception:
            raise SystemExit("Verified reviewer audio catalogue unavailable.") from None
        if library is not None:
            print(f"Private audio catalogue verified ({len(library.records)} windows).", flush=True)
        print(f"Reviewer access mode: {review_mode}.", flush=True)
        print(f"Ready in {perf_counter() - started:.2f} s", flush=True)
        web.run_app(
            app, host=args.host, port=args.port, access_log=None, handler_cancellation=False, keepalive_timeout=15
        )


if __name__ == "__main__":
    main()
