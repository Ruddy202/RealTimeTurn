import sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K, gate as G


def job(m):
    fo = K.P3C / "gate" / f"{m}.npz"
    if fo.exists():
        return m, "cached"
    lang, ch = K.channels(m)
    X = [K.load_wav(w) for _, w in ch]
    op, db = G.gate(X)
    np.savez_compressed(str(fo) + ".tmp.npz", open=op, db=db.astype(np.float16), keys=np.array([k for k, _ in ch]))
    Path(str(fo) + ".tmp.npz").rename(fo)
    return m, f"{op.shape} open_share={op.mean():.3f}"


def main():
    which = sys.argv[1]
    npc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    assert which in ("trainval", "dev")
    if which == "dev":
        import extract_asr as AE

        ms = AE.dev_meetings()
    else:
        ms = K.train_meetings()
    t0 = time.time()
    with mp.get_context("spawn").Pool(npc) as p:
        for i, (m, s) in enumerate(p.imap_unordered(job, ms)):
            print(i + 1, len(ms), m, s, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
