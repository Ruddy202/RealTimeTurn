import hashlib, json, sys, time
from pathlib import Path
import numpy as np
from rtt.paths import PROC, CONFIGS

sys.path.insert(0, str(Path(__file__).parent))
import common as K, build_context as X

TAB = K.P3C / "tab"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fit_pca():
    split = json.load(open(CONFIGS / "policy_split.json"))
    ctrain = split["controller_train"]
    assert len(ctrain) == 287
    rng = np.random.default_rng(0)
    S = []
    for m in ctrain:
        z = np.load(K.P3C / "qwen" / f"{m}.npz")
        H = [z[k] for k in z.files if k.startswith("h_") and len(z[k])]
        if not H:
            continue
        H = np.concatenate(H)
        sel = rng.choice(len(H), min(1500, len(H)), replace=False)
        S.append(H[np.sort(sel)].astype(np.float32))
    S = np.concatenate(S).astype(np.float64)
    mu = S.mean(0)
    C = np.cov(S - mu, rowvar=False)
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1][:64]
    comps = V[:, o].T.copy()
    for i in range(64):
        if comps[i, np.argmax(np.abs(comps[i]))] < 0:
            comps[i] *= -1
    np.savez(
        TAB / "pca64.npz",
        mean=mu.astype(np.float32),
        comps=comps.astype(np.float32),
        eigvals=w[o],
        fit_states=len(S),
        fit_meetings=len(ctrain),
    )
    print(
        "PCA fitted on",
        len(S),
        "states from",
        len(ctrain),
        "Controller-TRAIN meetings; explained",
        float(w[o].sum() / w.sum()),
        "sha",
        sha(TAB / "pca64.npz"),
    )


def assemble(which="trainval", noqw=""):
    noqw = noqw == "noqw"  # winner TX: the Qwen features are not used, st_qw is written as zeros (DEV only)
    pca = np.load(TAB / "pca64.npz")
    mu, comps = pca["mean"], pca["comps"]
    if which == "dev":
        z = np.load(K.PROC / "dev_tables/dev.npz", allow_pickle=True)
        meta = z["meta"]
        AG = [[str(mm), "", int(x)] for mm, x in zip(z["agent_meeting"], z["agent_x"])]
        px = "dev_"
    else:
        meta = np.load(K.C5 / "train_meta.npy", mmap_mode="r")
        AG = json.load(open(K.C5 / "train_index.json"))["agents"]
        px = ""
    N = len(meta)
    tim = np.lib.format.open_memmap(TAB / (px + "tx_tim.npy"), mode="w+", dtype=np.float16, shape=(N, 8))
    st = np.lib.format.open_memmap(TAB / (px + "tx_state.npy"), mode="w+", dtype=np.int32, shape=(N,))
    agcol = np.asarray(meta[:, 0])
    first = np.searchsorted(agcol, np.arange(len(AG)))
    assert (np.diff(agcol) >= 0).all()
    BK, QW = [], []
    off = 0
    done = 0
    t0 = time.time()
    cur = None
    for g, a in enumerate(AG):
        m, x = a[0], int(a[2])
        n = K.n_ticks(m)
        r0 = int(first[g])
        r1 = int(first[g + 1]) if g + 1 < len(AG) else N
        assert r1 - r0 == n and (np.asarray(meta[r0:r1, 1]) == np.arange(n)).all(), (m, x, r1 - r0, n)
        if cur is None or cur[0] != m:
            cur = (m, np.load(K.P3C / "ctx" / f"{m}.npz"), None if noqw else np.load(K.P3C / "qwen" / f"{m}.npz"))
        c, q = cur[1], cur[2]
        rs, qi, tm = c[f"rs_{x}"], c[f"q_{x}"], c[f"tim_{x}"]
        assert len(rs) == n
        if noqw:
            h = s = None
        else:
            h, s = q[f"h_{x}"], q[f"s_{x}"]
            assert len(h) == len(qi) == len(s)
        tim[r0:r1] = tm.astype(np.float16)
        st[r0:r1] = np.where(rs >= 0, rs + off, -1)
        if len(qi):
            BK.append(X.bucket_np(qi[:, -X.LAST_BAG :]))
            QW.append(
                np.zeros((len(qi), 68), np.float16)
                if noqw
                else np.concatenate([(h.astype(np.float32) - mu) @ comps.T, s], 1).astype(np.float16)
            )
        off += len(qi)
        done += 1
        if done % 100 == 0:
            print(done, len(AG), f"{time.time() - t0:.0f}s", flush=True)
    tim.flush()
    st.flush()
    np.save(TAB / (px + "st_bucket.npy"), np.concatenate(BK))
    np.save(TAB / (px + "st_qw.npy"), np.concatenate(QW))
    print("states", off, "rows", N)
    man = {p.name: sha(p) for p in sorted(TAB.glob(px + "*.npy")) + [TAB / "pca64.npz"]}
    json.dump(man, open(TAB / (px + "SHA256_MANIFEST.json"), "w"), indent=1)
    print(man)


def stats():
    import torch
    from rtt.policy.tables import TextTables

    meta = np.load(K.C5 / "train_meta.npy")
    split = json.load(open(CONFIGS / "policy_split.json"))
    idx = K.train_meetings()
    val_idx = np.array([i for i, m in enumerate(idx) if m in set(split["controller_val"])])
    pool = np.flatnonzero(~np.isin(meta[:, 2], val_idx))
    rows = np.sort(np.random.default_rng(0).choice(pool, 300000, replace=False))
    T = TextTables(TAB, meta[:, 1].astype(np.int64), 32768, True)
    tim = torch.from_numpy(T.tim[rows]).cuda().float()
    mut = tim.mean(0)[None, None, :]
    sdt = (tim.std(0) + 1e-3)[None, None, :]
    q = torch.from_numpy(T.qw[T.state[rows]]).cuda().float()
    muq = q.mean(0)[None, None, :]
    sdq = (q.std(0) + 1e-3)[None, None, :]
    np.savez(
        TAB / "text_std.npz",
        tmu=mut.cpu().numpy(),
        tsd=sdt.cpu().numpy(),
        qmu=muq.cpu().numpy(),
        qsd=sdq.cpu().numpy(),
        rows=len(rows),
    )
    print("text_std fitted on", len(rows), "Controller-TRAIN rows", sha(TAB / "text_std.npz"))


def main():
    {"pca": fit_pca, "assemble": assemble, "stats": stats}[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    main()
