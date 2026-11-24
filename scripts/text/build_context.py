import json, re, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
from rtt.paths import PROC, QWEN_MODEL, NEMOTRON_MODEL, model_file

sys.path.insert(0, str(Path(__file__).parent))
import common as K

SEED, NB, LAST_BAG, LAST_Q, CAP = 20261117, 32768, 32, 48, 30.0
M64 = (1 << 64) - 1


def splitmix64_ref(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def bucket_ref(tok_id):
    return splitmix64_ref(int(tok_id) ^ SEED) % NB


def bucket_np(ids):
    """vectorised bucket ids (uint16); ids < 0 (padding) -> NB (the padding index)"""
    ids = np.asarray(ids, np.int64)
    ok = ids >= 0
    x = (np.where(ok, ids, 0).astype(np.uint64) ^ np.uint64(SEED)) + np.uint64(0x9E3779B97F4A7C15)
    z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.where(ok, (z % np.uint64(NB)).astype(np.int64), NB).astype(np.uint16)


_PIECES = None
_QTOK = None


def pieces():
    global _PIECES
    if _PIECES is None:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(model_file(NEMOTRON_MODEL, "tokenizer.json")))
        n = tk.get_vocab_size()
        _PIECES = [tk.id_to_token(i) or "" for i in range(n)]
    return _PIECES


def drop_mask():
    pc = pieces()
    return np.array([bool(re.fullmatch(r"<[^<>]*>", p)) for p in pc])


def qtok():
    global _QTOK
    if _QTOK is None:
        from transformers import AutoTokenizer

        _QTOK = AutoTokenizer.from_pretrained(str(QWEN_MODEL))
    return _QTOK


def load_events(m, keys):
    """per channel (T, ids) arrays of kept tokens, in decode order"""
    dm = drop_mask()
    out = []
    for k in keys:
        d = json.load(open(K.P3C / "asr" / f"{m}__{k}.json"))
        a = np.array(d["tokens"], np.int64).reshape(-1, 3)
        a = a[~dm[a[:, 0]]] if len(a) else a
        out.append((a[:, 2].copy(), a[:, 0].copy()))
    return out


def clean(s):
    lines = [l.strip() for l in s.replace("▁", " ").split("\n")]
    return "\n".join(l for l in lines if l)


def since(arr, t, cap=CAP):
    if len(arr) == 0:
        return np.full(len(t), cap, np.float64)
    i = np.searchsorted(arr, t - 1, "right") - 1
    return np.where(i >= 0, np.minimum((t - 1 - arr[np.maximum(i, 0)]) / 10.0, cap), cap)


def cnt(T, lo_t, hi_t):
    return np.searchsorted(T, hi_t, "right") - np.searchsorted(T, lo_t, "left")


def agent_ctx(Tall, Sall, Iall, x, n):
    """Tall/Sall/Iall: all kept tokens of the meeting sorted by (T, channel, order)"""
    pc = pieces()
    mo = Sall != x
    Ta, Sa, Ia = Tall[mo], Sall[mo], Iall[mo]
    To = Tall[~mo]
    t = np.arange(n)
    tim = np.zeros((n, 8), np.float32)
    ix = np.searchsorted(Ta, t - 1, "right") - 1
    tim[:, 0] = since(Ta, t)
    hi = np.searchsorted(Ta, t - 1, "right")
    tim[:, 1] = hi - np.searchsorted(Ta, t - 10, "left")
    tim[:, 2] = hi - np.searchsorted(Ta, t - 30, "left")
    ds = np.zeros(n)
    for c in np.unique(Sa):
        Tc = Ta[Sa == c]
        ds += (np.searchsorted(Tc, t - 1, "right") - np.searchsorted(Tc, t - 30, "left")) > 0
    tim[:, 3] = ds
    if len(Ta):
        chg = np.r_[True, Sa[1:] != Sa[:-1]]
        tchg = np.maximum.accumulate(np.where(chg, Ta, -(10**9)))
        tim[:, 4] = since(tchg, t)
    else:
        tim[:, 4] = CAP
    tim[:, 5] = np.searchsorted(To, t - 1, "right") - np.searchsorted(To, t - 30, "left")
    tim[:, 6] = since(To, t)
    tim[:, 7] = ((hi - np.searchsorted(Ta, t - K.WIN, "left")) == 0).astype(np.float32)
    # states: ticks where the visible context can change
    k = np.unique(Ta)
    st = np.unique(np.concatenate([k + 1, k + K.WIN + 1])) if len(k) else np.zeros(0, np.int64)
    st = st[st < n]
    lo = np.searchsorted(Ta, st - K.WIN, "left")
    hh = np.searchsorted(Ta, st - 1, "right")
    pcs = [pc[i] for i in Ia]
    base = pcs
    pref = [("\n" if (j > 0 and Sa[j] != Sa[j - 1]) else "") + pcs[j] for j in range(len(pcs))]
    texts = []
    sid = np.full(len(st), -1, np.int64)
    nxt = 0
    for q in range(len(st)):
        if hh[q] <= lo[q]:
            continue
        s = clean(base[lo[q]] + "".join(pref[lo[q] + 1 : hh[q]]))
        if not s:
            continue
        sid[q] = nxt
        nxt += 1
        texts.append(s)
    row_state = np.full(n, -1, np.int32)
    pos = np.searchsorted(st, t, "right") - 1
    ok = pos >= 0
    row_state[ok] = sid[pos[ok]]
    qids = np.full((len(texts), LAST_Q), -1, np.int32)
    if texts:
        enc = qtok()(texts, add_special_tokens=False)["input_ids"]
        for i, e in enumerate(enc):
            e = e[-LAST_Q:]
            if e:
                qids[i, LAST_Q - len(e) :] = e
    return row_state, qids, tim


_AG = {}


def agent_channels(m):
    if not _AG:
        for a in json.load(open(K.C5 / "train_index.json"))["agents"]:
            _AG.setdefault(a[0], []).append(int(a[2]))
        if (K.PROC / "dev_tables/dev.npz").exists():
            z = np.load(K.PROC / "dev_tables/dev.npz", allow_pickle=True)
            for mm, x in zip(z["agent_meeting"], z["agent_x"]):
                _AG.setdefault(str(mm), []).append(int(x))
    return _AG[m]


def build(m):
    fo = K.P3C / "ctx" / f"{m}.npz"
    if fo.exists():
        return m, "cached"
    lang, ch = K.channels(m)
    keys = [k for k, _ in ch]
    if not all((K.P3C / "asr" / f"{m}__{k}.json").exists() for k in keys):
        return m, "asr-missing"
    ev = load_events(m, keys)
    T = np.concatenate([e[0] for e in ev])
    I = np.concatenate([e[1] for e in ev])
    S = np.concatenate([np.full(len(e[0]), c) for c, e in enumerate(ev)])
    O = np.concatenate([np.arange(len(e[0])) for e in ev])
    o = np.lexsort((O, S, T))
    T, I, S = T[o], I[o], S[o]
    n = K.n_ticks(m)
    ag = agent_channels(m)
    out = {}
    for x in ag:
        rs, q, tim = agent_ctx(T, S, I, x, n)
        out[f"rs_{x}"] = rs
        out[f"q_{x}"] = q
        out[f"tim_{x}"] = tim
    np.savez(str(fo) + ".tmp.npz", **out)
    Path(str(fo) + ".tmp.npz").rename(fo)
    return m, f"agents {len(ag)} states {sum(len(out[f'q_{x}']) for x in ag)}"


def main():
    if sys.argv[1] == "hashtest":
        ids = np.array([0, 1, 5, 12345, 151642, 151935, 99999])
        ref = [bucket_ref(i) for i in ids]
        got = bucket_np(ids).astype(int).tolist()
        print(ref, got)
        assert ref == got
        print("hash test ok")
        sys.exit()
    if sys.argv[2] == "dev":
        import extract_asr as AE

        ms = AE.dev_meetings()
    else:
        ms = K.train_meetings()
    npc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t0 = time.time()
    with mp.get_context("spawn").Pool(npc) as p:
        for i, (m, s) in enumerate(p.imap_unordered(build, ms)):
            print(i + 1, len(ms), m, s, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
