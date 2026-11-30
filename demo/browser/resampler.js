export const OUTPUT_RATE = 16000;
export const PACKET_SAMPLES = 320;

// Fractional, causal low-pass FIR. At each output only current/past input
// samples are used. Phase is derived from integer sample counters.
export class Resampler {
    constructor(rate) {
        if (!Number.isInteger(rate) || rate < OUTPUT_RATE || rate > 96000) {
            throw new Error("Unsupported Web Audio sample rate");
        }
        this.rate = rate;
        this.delay = rate === OUTPUT_RATE ? 0 : 63;
        this.samples = new Float32Array(this.delay * 2 + 1);
        this.inputIndex = -1;
        this.outputIndex = 0;
        this.phases = new Map();
    }

    prime(sample) {
        this.samples.copyWithin(1, 0);
        this.samples[0] = sample;
    }

    weights(phase) {
        if (this.phases.has(phase)) return this.phases.get(phase);
        const fraction = phase / OUTPUT_RATE;
        const cutoff = 0.43 * OUTPUT_RATE / this.rate;
        const weights = new Float64Array(this.samples.length);
        let sum = 0;
        for (let i = 0; i < weights.length; i++) {
            const x = i + fraction - this.delay;
            const angle = 2 * Math.PI * cutoff * x;
            const sinc = x === 0 ? 2 * cutoff : Math.sin(angle) / (Math.PI * x);
            const window = 0.42 - 0.5 * Math.cos(2 * Math.PI * i / (weights.length - 1))
                + 0.08 * Math.cos(4 * Math.PI * i / (weights.length - 1));
            weights[i] = sinc * window;
            sum += weights[i];
        }
        for (let i = 0; i < weights.length; i++) weights[i] /= sum;
        this.phases.set(phase, weights);
        return weights;
    }

    push(sample) {
        this.prime(sample);
        this.inputIndex++;
        const numerator = this.outputIndex * this.rate;
        if (Math.floor(numerator / OUTPUT_RATE) !== this.inputIndex) return undefined;
        this.outputIndex++;
        if (!this.delay) return sample;
        const weights = this.weights(numerator % OUTPUT_RATE);
        let result = 0;
        for (let i = 0; i < weights.length; i++) result += this.samples[i] * weights[i];
        return result;
    }
}

// Header, then PACKET_SAMPLES samples for each microphone in turn.
export function makePacket(sequence, channels) {
    const packet = new ArrayBuffer(8 + PACKET_SAMPLES * 2 * channels.length);
    const view = new DataView(packet);
    view.setUint32(0, sequence, true);
    view.setUint32(4, sequence * PACKET_SAMPLES, true);
    channels.forEach((samples, c) => {
        const base = 8 + c * PACKET_SAMPLES * 2;
        for (let i = 0; i < samples.length; i++) {
            view.setInt16(base + 2 * i, Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768))), true);
        }
    });
    return packet;
}
