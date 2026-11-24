#!/usr/bin/env python
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import Wav2Vec2Model
from rtt.paths import PROC, CONFIGS, audio_path, data_path, XLSR_MODEL

OUT = PROC / "policy/ac"
SNAP = XLSR_MODEL
STEP, WIN, NL, NPC, SEED, BATCH = 1600, 24000, 12, 128, 20261117, 96


def load_model():
    m = Wav2Vec2Model.from_pretrained(str(SNAP), use_safetensors=False, layerdrop=0.0, apply_spec_augment=False)
    m.encoder.layers = m.encoder.layers[:NL]
    return m.to(dev).half().eval()


def room_mix(r, nsamp):
    chans = [
        (lambda c: c if c.ndim == 1 else c.mean(1))(sf.read(str(audio_path(w)), dtype="float32")[0])
        for w in r.wav_paths.split(";")
    ]  # a few AMI headset files are 2-channel (e.g. ES2010d): channel mean, as in the study clip recipe
    mix = np.zeros(nsamp, np.float32)
    for c in chans:
        n = min(len(c), nsamp)
        mix[:n] += c[:n]
    return mix


@torch.no_grad()
def encode_ticks(model, mix_t, ticks):
    """mix_t: 1-D float32 cuda tensor of the room mix (only samples [0, t_end) of each requested tick are read)"""
    pad = torch.cat([torch.zeros(WIN, device=dev), mix_t])
    F, Cx = [], []
    for i in range(0, len(ticks), BATCH):
        k = ticks[i : i + BATCH]
        start = (k + 1) * STEP  # padded coords: window = pad[(k+1)*1600 : (k+1)*1600+24000] = real samples [t-24000, t)
        x = pad[start[:, None] + torch.arange(WIN, device=dev)[None, :]]
        x = ((x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-7)).half()
        h = model(x).last_hidden_state.float()
        F.append(h[:, -5:].mean(1))
        Cx.append(h.mean(1))
    return torch.cat(F), torch.cat(Cx)


def meeting_S(r):
    return int(np.load(data_path(r.va_path), allow_pickle=True)["va"].shape[1] // 5 - 5)


def manifest():
    mf = pd.read_csv(PROC / "manifest.csv")
    return mf[mf.split_std.isin(("train", "dev"))]


def main():
    global P, a, b, c, dev
    ROOT = Path(__file__).resolve().parents[2]
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    mode = sys.argv[1]
    model = load_model()
    mf = manifest()
    t0 = time.time()
    if mode == "pca":
        sp = json.load(open(CONFIGS / "policy_split.json"))
        ctr = set(sp["controller_train"])
        rng = np.random.default_rng(SEED)
        FR, CX = [], []
        for r in mf[mf.meeting.isin(ctr)].itertuples():
            S = meeting_S(r)
            k = np.sort(rng.choice(S, 600, replace=False))
            mix = torch.from_numpy(room_mix(r, (S + 5) * STEP)).to(dev)
            f, c = encode_ticks(model, mix, torch.from_numpy(k).to(dev))
            FR.append(f.cpu().numpy())
            CX.append(c.cpu().numpy())
            print(r.meeting, f"{time.time() - t0:.0f}s", flush=True)
        FR, CX = np.concatenate(FR).astype(np.float64), np.concatenate(CX).astype(np.float64)
        P = {}
        for nm, A in (("f", FR), ("c", CX)):
            mu = A.mean(0)
            u, s, vt = np.linalg.svd(A - mu, full_matrices=False)
            P[f"mean_{nm}"] = mu.astype(np.float32)
            P[f"comp_{nm}"] = vt[:NPC].astype(np.float32)
            P[f"evr_{nm}"] = (s[:NPC] ** 2 / (s**2).sum()).astype(np.float32)
        np.savez(OUT / "pca.npz", **P)
        print(
            "PCA fitted on",
            len(FR),
            "ticks from",
            len(ctr),
            "Controller-TRAIN meetings; explained var",
            float(P["evr_f"].sum()),
            float(P["evr_c"].sum()),
        )
    elif mode == "all":
        P = np.load(OUT / "pca.npz")
        Pt = {k: torch.from_numpy(P[k]).to(dev) for k in P.files}
        for r in mf.itertuples():
            fo = OUT / f"{r.meeting}.npy"
            if fo.exists():
                continue
            S = meeting_S(r)
            mix = torch.from_numpy(room_mix(r, (S + 5) * STEP)).to(dev)
            f, c = encode_ticks(model, mix, torch.arange(S, device=dev))
            z = (
                torch.cat([(f - Pt["mean_f"]) @ Pt["comp_f"].T, (c - Pt["mean_c"]) @ Pt["comp_c"].T], 1)
                .half()
                .cpu()
                .numpy()
            )
            assert z.shape == (S, 2 * NPC) and np.isfinite(z.astype(np.float32)).all()
            np.save(str(fo) + ".tmp.npy", z)
            Path(str(fo) + ".tmp.npy").rename(fo)
            print(r.split_std, r.meeting, S, f"{time.time() - t0:.0f}s", flush=True)
    elif mode == "test":
        r = next(mf[(mf.split_std == "dev") & (mf.corpus == "ami")].itertuples())
        S = meeting_S(r)
        mix = room_mix(r, (S + 5) * STEP)
        T = 3000
        ks = torch.arange(T - 20, T + 1, device=dev)
        a = encode_ticks(model, torch.from_numpy(mix).to(dev), ks)
        m2 = mix.copy()
        m2[(T + 1) * STEP :] = (
            np.random.default_rng(0).normal(0, 0.3, len(m2) - (T + 1) * STEP).astype(np.float32)
        )  # audio after tick T replaced by noise
        b = encode_ticks(model, torch.from_numpy(m2).to(dev), ks)
        m3 = mix.copy()
        m3[(T - 10 + 1) * STEP :] = 0
        c = encode_ticks(model, torch.from_numpy(m3).to(dev), ks[:11])
        d = max(float((a[i][:11] - c[i]).abs().max()) for i in range(2))
        e = max(float((a[i] - b[i]).abs().max()) for i in range(2))
        sc = float(a[0].abs().mean())
        print(
            f"max|diff| future replaced by noise (ticks<=T): {e:.3e}; future removed (ticks<=T-10): {d:.3e}; mean|feature| {sc:.3f}"
        )
        assert e == 0 or e < 1e-3 * sc and d < 1e-3 * sc
        print("CAUSALITY TEST PASSED")


if __name__ == "__main__":
    main()
