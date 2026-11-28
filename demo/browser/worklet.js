import { Resampler, PACKET_SAMPLES, makePacket } from "./resampler.js";

class Capture extends AudioWorkletProcessor {
    constructor() {
        super();
        this.converter = new Resampler(sampleRate);
        this.samples = new Float32Array(PACKET_SAMPLES);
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
        const input = inputs[0][0];
        if (!input) return true;
        for (let i = 0; i < input.length; i++) {
            const frame = currentFrame + i;
            if (frame < this.startFrame) {
                this.converter.prime(input[i]);
                continue;
            }
            const sample = this.converter.push(input[i]);
            if (sample === undefined) continue;
            this.samples[this.length++] = sample;
            if (this.length === PACKET_SAMPLES) {
                if (!this.credits) {
                    this.port.postMessage({error: "Browser audio buffer full"});
                    this.stopped = true;
                    return false;
                }
                const packet = makePacket(this.sequence++, this.samples);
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
