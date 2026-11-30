import { Resampler, PACKET_SAMPLES, makePacket } from "./resampler.js";

class Capture extends AudioWorkletProcessor {
    constructor(options) {
        super();
        this.mics = options?.processorOptions?.mics || 1;
        this.converters = Array.from({length: this.mics}, () => new Resampler(sampleRate));
        this.channels = Array.from({length: this.mics}, () => new Float32Array(PACKET_SAMPLES));
        this.length = 0;
        this.sequence = 0;
        this.credits = 12;
        this.startFrame = Infinity;
        this.packetLimit = 0;
        this.stopped = false;
        this.port.onmessage = ({data}) => {
            if (data.startFrame !== undefined) {
                this.startFrame = data.startFrame;
                this.packetLimit = data.packetLimit;
            } else if (data.credit) {
                this.credits++;
            }
        };
    }

    process(inputs) {
        if (this.stopped) return false;
        const input = inputs[0];
        if (!input || !input[0]) return true;
        for (let i = 0; i < input[0].length; i++) {
            const frame = currentFrame + i;
            if (frame < this.startFrame) {
                for (let c = 0; c < this.mics; c++) this.converters[c].prime(input[c] ? input[c][i] : 0);
                continue;
            }
            // All converters share the same input clock, so they emit on the same frames.
            let emitted = false;
            for (let c = 0; c < this.mics; c++) {
                const sample = this.converters[c].push(input[c] ? input[c][i] : 0);
                if (sample !== undefined) {
                    this.channels[c][this.length] = sample;
                    emitted = true;
                }
            }
            if (!emitted) continue;
            this.length++;
            if (this.length === PACKET_SAMPLES) {
                if (!this.credits) {
                    this.port.postMessage({error: "Browser audio buffer full"});
                    this.stopped = true;
                    return false;
                }
                const packet = makePacket(this.sequence++, this.channels);
                this.port.postMessage({packet, frameEnd: frame + 1, sequence: this.sequence}, [packet]);
                this.length = 0;
                this.credits--;
                if (this.sequence >= this.packetLimit) {
                    this.stopped = true;
                    return false;
                }
            }
        }
        // Outputs are zero-initialized. Never monitor microphone audio.
        return true;
    }
}

registerProcessor("rtt-capture", Capture);
