import json, sys, time
from pathlib import Path
import numpy as np
from rtt.paths import PROC, audio_path

sys.path.insert(0, str(Path(__file__).parent))
import common as K, asr_batched as P, nemotron as N, gate as G

B = 48


def dev_meetings():
    z = np.load(K.PROC / "dev_tables/dev.npz", allow_pickle=True)
    return list(dict.fromkeys(z["agent_meeting"]))


def stream_list(which):
    if which == "dev":
        pass
    ms = K.train_meetings() if which == "trainval" else dev_meetings()
    out = []
    import soundfile as sf

    for m in ms:
        lang, ch = K.channels(m)
        for key, w in ch:
            out.append((sf.info(str(audio_path(w))).frames, m, key, w))
    out.sort(key=lambda r: (-r[0], r[1], r[2]))
    return out


def main():
    which, W, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    S = stream_list(which)
    groups = [S[i : i + B] for i in range(0, len(S), B)]
    proc, model = N.load()
    t0 = time.time()
    done_audio = 0.0
    gates = {}
    print(f"[{which}] streams {len(S)} groups {len(groups)} worker {w}/{W}", flush=True)
    for g, grp in enumerate(groups):
        if g % W != w:
            continue
        if all((K.P3C / "asr" / f"{m}__{k}.json").exists() for _, m, k, _ in grp):
            continue

        def loader(i):
            _, m, k, wav = grp[i]
            if m not in gates:
                gates[m] = np.load(K.P3C / "gate" / f"{m}.npz")
            z = gates[m]
            keys = [str(q) for q in z["keys"]]
            return G.apply(K.load_wav(wav), z["open"][keys.index(k)])

        ta = time.time()
        R = P.run_batch(proc, model, loader, [r[0] for r in grp])
        gates.clear()
        for (n, m, k, _), r in zip(grp, R):
            fo = K.P3C / "asr" / f"{m}__{k}.json"
            r.update(meeting=m, key=k)
            json.dump(r, open(str(fo) + ".tmp", "w"))
            Path(str(fo) + ".tmp").rename(fo)
        aud = sum(r[0] for r in grp) / 16000
        done_audio += aud
        print(
            f"group {g}/{len(groups)} {len(grp)} streams {aud / 3600:.2f} ch-h in {time.time() - ta:.0f}s ({aud / (time.time() - ta):.0f}x RT); worker total {done_audio / 3600:.1f} ch-h {time.time() - t0:.0f}s",
            flush=True,
        )
    print("worker done", flush=True)


if __name__ == "__main__":
    main()
