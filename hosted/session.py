"""Connection-owned causal inference and bounded audio input."""

import asyncio
from time import perf_counter

from aiohttp import WSMsgType
import numpy as np

from rtt.live.engine import LiveEngine
from .audio import PACKET, RATE, TICK, live_chunk, packet_pcm, replay_chunk

HORIZONS = ["0-200 ms", "200-600 ms", "600-1200 ms", "1200-2000 ms"]
QUEUE_PACKETS = 50  # 1 s of 20 ms packets: absorbs a network stall followed by a catch-up burst
AUDIO_TIMEOUT = 2
SCHEDULING_SLACK = 0.25
PROCESSING_SLACK = 0.5  # a queued step may wait this long while a burst is processed; its wait counts in `lat`


class MeasuredEngine:
    def __init__(self, lanes):
        self.engine = LiveEngine()
        self.engine.reset(lanes)
        model = self.engine.predictor.model
        model.register_forward_pre_hook(self.before_forward)
        model.register_forward_hook(self.after_forward)

    def before_forward(self, model, args):
        self.forward_start = perf_counter()

    def after_forward(self, model, args, output):
        self.neural_ms = (perf_counter() - self.forward_start) * 1000

    def step(self, pcm):
        result = self.engine.step(pcm)
        result["neural_ms"] = self.neural_ms
        return result


def statistics(values):
    if not values:
        return {}
    return dict(zip(("median", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist(), strict=True))


class Session:
    def __init__(self, socket, key, mode, clip, speaker, ticks, *, control_idle=None, mics=1):
        self.socket = socket
        self.mics = mics
        self.key = key
        self.mode = mode
        self.clip = clip
        self.speaker = speaker
        self.limit = ticks
        self.control_idle = control_idle
        self.queue = asyncio.Queue(maxsize=QUEUE_PACKETS)
        self.done = asyncio.Event()
        self.reason = ""
        self.status = "finished"
        self.expected = 0
        self.first_packet = None
        self.queue_high_water = 0
        self.delayed_packets = 0
        self.rejected_packets = 0
        self.misses = 0
        self.fires = 0
        self.times = {name: [] for name in ("decision", "queue", "frontend", "neural", "policy")}
        if mode == "replay":
            self.names = list(clip.names)
            self.live = [False] * len(self.names)
        else:
            microphones = ["Browser microphone"] if mics == 1 else [f"Microphone {i + 1}" for i in range(mics)]
            others = [f"{clip.names[speaker]} (replay)"] if clip else ["Silent lane"] if mics == 1 else []
            self.names = microphones + others
            self.live = [True] * mics + [False] * len(others)

    def finish(self, status, reason=""):
        if not self.done.is_set():
            self.status, self.reason = status, reason
            self.done.set()

    async def send(self, data):
        await asyncio.wait_for(self.socket.send_json(data), timeout=2)

    async def receive(self):
        try:
            messages = self.socket.__aiter__()
            while not self.done.is_set():
                # Bound the wait for application traffic even when WS control frames arrive.
                async with asyncio.timeout(self.control_idle):
                    message = await anext(messages, None)
                if message is None or self.done.is_set():
                    return
                if message.type == WSMsgType.BINARY and self.mode != "replay":
                    received = perf_counter()
                    try:
                        if self.expected >= self.limit * 5:
                            raise ValueError("Audio exceeds the configured session length")
                        pcm = packet_pcm(message.data, self.expected, self.mics)
                        if self.first_packet is None:
                            self.first_packet = received
                        offset = received - self.first_packet - self.expected * PACKET / RATE
                        if offset < -SCHEDULING_SLACK:
                            raise ValueError("Audio arrived faster than the session permits")
                        if offset > SCHEDULING_SLACK:
                            self.delayed_packets += 1
                            if offset > 1:
                                raise ValueError("Audio is more than one second behind")
                        self.queue.put_nowait((pcm, received))
                        self.queue_high_water = max(self.queue_high_water, self.queue.qsize())
                        self.expected += 1
                    except (ValueError, asyncio.QueueFull) as error:
                        self.rejected_packets += 1
                        self.finish("error", str(error) or "Audio buffer full. Start a new session.")
                        return
                elif message.type == WSMsgType.TEXT:
                    try:
                        control = message.json()
                    except ValueError:
                        control = None
                    if not isinstance(control, dict) or control.get("key") != self.key:
                        self.finish("error", "Invalid session control")
                        return
                    if control.get("type") == "stop":
                        self.finish("stopped")
                        return
                    if control.get("type") == "ping" and type(control.get("id")) is int:
                        await self.send({"type": "pong", "id": control["id"]})
                    else:
                        self.finish("error", "Invalid session control")
                        return
                else:
                    self.finish("error", "Connection or audio protocol interrupted")
                    return
        except asyncio.TimeoutError:
            self.finish("error", "Connection inactive")
        finally:
            self.finish("stopped")

    async def or_stop(self, operation, timeout=None):
        pending = asyncio.ensure_future(operation)
        stop = asyncio.create_task(self.done.wait())
        try:
            completed, _ = await asyncio.wait((pending, stop), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if stop in completed:
                return None
            if pending in completed:
                return pending.result()
            self.finish("error", "Microphone audio timed out")
            return None
        finally:
            for task in (pending, stop):
                if not task.done():
                    task.cancel()
            await asyncio.gather(pending, stop, return_exceptions=True)

    async def next_audio(self, k, started):
        if self.mode == "replay":
            ready = started + (k + 1) * TICK / RATE
            await self.or_stop(asyncio.sleep(max(0, ready - perf_counter())))
            return replay_chunk(self.clip, k), ready
        chunks = []
        for _ in range(5):
            item = await self.or_stop(self.queue.get(), AUDIO_TIMEOUT)
            if item is None:
                return None, None
            pcm, ready = item
            chunks.append(pcm)
        if perf_counter() - ready > PROCESSING_SLACK:
            self.finish("error", "Audio processing fell behind. Start a new session.")
            return None, None
        return live_chunk(np.concatenate(chunks, axis=1), k, self.clip, self.speaker), ready

    async def run(self):
        receiver = asyncio.create_task(self.receive())
        try:
            measured = await asyncio.to_thread(MeasuredEngine, len(self.names))
            engine = measured.engine
            if self.done.is_set():
                return
            meta = dict(
                kind=self.mode,
                names=self.names,
                K=len(self.names),
                live=self.live,
                source=(
                    self.clip.label
                    if self.clip
                    else "Browser microphone" if self.mics == 1 else f"{self.mics} microphones"
                ),
                horizons=HORIZONS,
                controller="gb",
                speak=engine.ts,
                bc=engine.tb,
                refractory=engine.refract,
                deadline_ms=100,
                ticks=self.limit,
            )
            if self.clip and self.clip.preparation:
                meta["audio_preparation"] = self.clip.preparation
            await self.send(dict(type="state", state="running", meta=meta))
            started = perf_counter()
            for k in range(self.limit):
                if self.done.is_set():
                    break
                pcm, ready = await self.next_audio(k, started)
                if self.done.is_set():
                    break
                before = perf_counter()
                result = await asyncio.to_thread(measured.step, pcm)
                elapsed = (perf_counter() - ready) * 1000
                if self.done.is_set():
                    break
                queue_ms = (before - ready) * 1000
                neural = result["neural_ms"]
                frontend = max(0, result["ms_predictor"] - neural)
                policy = result["ms_policy"]
                for name, value in zip(self.times, (elapsed, queue_ms, frontend, neural, policy), strict=True):
                    self.times[name].append(value)
                self.misses += elapsed > 100
                self.fires += int(result["fired"].sum())
                await self.send(
                    dict(
                        type="step",
                        k=k,
                        t=(k + 1) / 10,
                        sample_end=(k + 1) * TICK,
                        p=result["p"].tolist(),
                        unc=result["unc"].tolist(),
                        probs=result["probs"].tolist(),
                        raw=result["raw_action"].tolist(),
                        fired=result["fired"].tolist(),
                        action=result["action"].tolist(),
                        voiced=result["voiced"].tolist(),
                        lat=elapsed,
                        s1=result["ms_predictor"],
                        ctrl=policy,
                        frontend=frontend,
                        neural=neural,
                        queue=queue_ms,
                        miss=elapsed > 100,
                        misses=self.misses,
                        lvl=(10 * np.log10((pcm.astype(np.float64) ** 2).mean(1) + 1e-9)).tolist(),
                    )
                )
        finally:
            self.done.set()
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            while not self.queue.empty():
                self.queue.get_nowait()

    def summary(self):
        return dict(
            steps=len(self.times["decision"]),
            fires=self.fires,
            misses=self.misses,
            rejected_packets=self.rejected_packets,
            delayed_packets=self.delayed_packets,
            queue_high_water=self.queue_high_water,
            **{key: statistics(values) for key, values in self.times.items()},
        )
