import { Resampler } from "./resampler.js";

export class AudioSession {
    constructor() {
        this.context = new AudioContext();
        this.resume = this.context.resume();
        this.closed = false;
        this.endpoints = new Map();
        this.fetchController = new AbortController();
    }

    async prepare({mic, deviceId, audioUrl, onFailure, onProgress}) {
        if (mic) {
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: false,
                audio: {
                    channelCount: {ideal: 1}, echoCancellation: {ideal: true},
                    ...(deviceId ? {deviceId: {exact: deviceId}} : {}),
                },
            });
            if (this.closed) {
                this.stream.getTracks().forEach(track => track.stop());
                throw new Error("Microphone start cancelled");
            }
            this.stream.getTracks().forEach(track =>
                track.addEventListener("ended", () => onFailure("Microphone disconnected")));
            try {
                this.permission = await navigator.permissions.query({name: "microphone"});
                this.onPermissionChange = () => {
                    if (this.permission.state === "denied") onFailure("Microphone permission withdrawn");
                };
                if (!this.closed) this.permission.addEventListener("change", this.onPermissionChange);
                this.onPermissionChange();
            } catch {
                // Some browser versions expose capture without a microphone permission descriptor.
            }
            if (this.closed) throw new Error("Microphone start cancelled");
            await this.context.audioWorklet.addModule("/worklet.js");
            if (this.closed) throw new Error("Microphone start cancelled");
            this.input = this.context.createMediaStreamSource(this.stream);
            this.node = new AudioWorkletNode(this.context, "rtt-capture", {
                channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
            });
            this.node.onprocessorerror = () => onFailure("Microphone processor stopped");
            this.input.connect(this.node).connect(this.context.destination);
        }
        if (audioUrl) {
            const response = await fetch(audioUrl, {signal: this.fetchController.signal});
            if (!response.ok) {
                const error = new Error("Replay playback unavailable");
                error.status = response.status;
                error.retryAfter = response.headers.get("Retry-After");
                throw error;
            }
            const total = Number(response.headers.get("Content-Length")) || 0;
            let bytes;
            if (onProgress && response.body) {
                const reader = response.body.getReader(), parts = [];
                let received = 0;
                for (;;) {
                    const {done, value} = await reader.read();
                    if (done) break;
                    parts.push(value);
                    received += value.length;
                    onProgress(received, total);
                }
                bytes = new Uint8Array(received);
                let at = 0;
                for (const part of parts) { bytes.set(part, at); at += part.length; }
                bytes = bytes.buffer;
            } else {
                bytes = await response.arrayBuffer();
            }
            this.buffer = await this.context.decodeAudioData(bytes);
        }
        await this.resume;
    }

    startPlayback() {
        this.playFrame = Math.ceil((this.context.currentTime + .12) * this.context.sampleRate / 128) * 128;
        if (this.buffer) {
            this.player = this.context.createBufferSource();
            this.player.buffer = this.buffer;
            this.player.connect(this.context.destination);
            this.player.start(this.playFrame / this.context.sampleRate);
        }
    }

    startCapture(socket, ticks, onFailure) {
        const rate = this.context.sampleRate;
        const delay = this.buffer ? new Resampler(rate).delay : 0;
        this.startPlayback();
        this.node.port.onmessage = ({data}) => {
            if (this.closed) return;
            if (data.error || socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 50 * 648) {
                onFailure(data.error || "Audio connection fell behind");
                return;
            }
            if (data.sequence % 5 === 0) {
                const sent = performance.now();
                const captureAge = Math.max(0, (this.context.currentTime - data.frameEnd / rate) * 1000);
                this.endpoints.set(data.sequence * 320, {sent, captureAge});
                if (this.endpoints.size > 16) this.endpoints.delete(this.endpoints.keys().next().value);
            }
            socket.send(data.packet);
            this.node.port.postMessage({credit: 1});
        };
        this.node.port.postMessage({
            startFrame: this.playFrame + delay,
            packetLimit: ticks * 5,
        });
    }

    playbackTime() {
        const stamp = this.context.getOutputTimestamp?.().contextTime;
        return (stamp || this.context.currentTime) - this.playFrame / this.context.sampleRate;
    }

    async close() {
        if (this.closed) return;
        this.closed = true;
        this.fetchController.abort();
        if (this.onPermissionChange) this.permission.removeEventListener("change", this.onPermissionChange);
        this.stream?.getTracks().forEach(track => track.stop());
        this.input?.disconnect();
        if (this.node) {
            this.node.disconnect();
            this.node.port.close();
        }
        this.player?.disconnect();
        this.endpoints.clear();
        await this.context.close();
    }
}
