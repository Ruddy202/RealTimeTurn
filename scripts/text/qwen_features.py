import json, sys, time
from pathlib import Path
import numpy as np, torch
from rtt.paths import PROC, QWEN_MODEL

sys.path.insert(0, str(Path(__file__).parent))
import common as K

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
BS = 256


def load_model():
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(QWEN_MODEL), torch_dtype=torch.float32).to(DEV).eval()


@torch.no_grad()
def feats(model, rows, pad=0):
    """rows: int32 [n,48], -1 = left padding, every row has >=1 token"""
    ids = torch.from_numpy(np.where(rows >= 0, rows, pad).astype(np.int64)).to(DEV)
    mk = torch.from_numpy((rows >= 0).astype(np.int64)).to(DEV)
    pos = (mk.cumsum(1) - 1).clamp(min=0)
    h = model.model(input_ids=ids, attention_mask=mk, position_ids=pos).last_hidden_state[:, -1]
    lg = model.lm_head(h).float().log_softmax(-1)
    p = lg.exp()
    sc = torch.stack([-(p * lg).sum(-1), p[:, PUNCT].sum(-1), p[:, EOT].sum(-1), p.max(-1).values], 1)
    return h.float(), sc


def process(model, q):
    """q: int32 [S,48] states of one agent"""
    u, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    ln = (u >= 0).sum(1)
    o = np.lexsort(tuple(u[:, ::-1].T[::-1]) + (ln,)) if len(u) else np.zeros(0, np.int64)
    H = np.zeros((len(u), 896), np.float16)
    S = np.zeros((len(u), 4), np.float32)
    for i in range(0, len(u), BS):
        j = o[i : i + BS]
        h, s = feats(model, u[j])
        H[j] = h.cpu().numpy().astype(np.float16)
        S[j] = s.cpu().numpy()
    return H[inv], S[inv]


class Store:
    """persistent content-addressed feature store"""

    CAP = 9_000_000

    def __init__(self):
        import hashlib

        self.hl = hashlib
        d = K.P3C / "qstore"
        d.mkdir(exist_ok=True)
        self.d = d
        hp, sp, kp = d / "h.npy", d / "s.npy", d / "keys.bin"
        self.h = np.lib.format.open_memmap(
            hp, mode="r+" if hp.exists() else "w+", dtype=np.float16, shape=(self.CAP, 896)
        )
        self.s = np.lib.format.open_memmap(
            sp, mode="r+" if sp.exists() else "w+", dtype=np.float32, shape=(self.CAP, 4)
        )
        raw = kp.read_bytes() if kp.exists() else b""
        n = len(raw) // 16
        self.idx = {raw[16 * i : 16 * i + 16]: i for i in range(n)}
        self.n = n
        self.kp = kp

    def key(self, row):
        return self.hl.blake2b(row.tobytes(), digest_size=16).digest()

    def add(self, keys, H, S):
        assert self.n + len(keys) <= self.CAP
        a = self.n
        self.h[a : a + len(keys)] = H
        self.s[a : a + len(keys)] = S
        self.h.flush()
        self.s.flush()
        with open(self.kp, "ab") as f:
            f.write(b"".join(keys))
        for i, k in enumerate(keys):
            self.idx[k] = a + i
        self.n += len(keys)


def process_meeting(model, store, z):
    out = {}
    qs = {k[2:]: z[k] for k in z.files if k.startswith("q_")}
    keys = {x: [store.key(r) for r in q] for x, q in qs.items()}
    new = {}
    for x, q in qs.items():
        for i, k in enumerate(keys[x]):
            if k not in store.idx and k not in new:
                new[k] = q[i]
    if new:
        kl = list(new)
        U = np.stack([new[k] for k in kl])
        ln = (U >= 0).sum(1)
        o = np.lexsort(tuple(U[:, ::-1].T[::-1]) + (ln,))
        H = np.zeros((len(U), 896), np.float16)
        S = np.zeros((len(U), 4), np.float32)
        for i in range(0, len(U), BS):
            j = o[i : i + BS]
            h, s = feats(model, U[j])
            H[j] = h.cpu().numpy().astype(np.float16)
            S[j] = s.cpu().numpy()
        store.add(kl, H, S)
    for x, q in qs.items():
        ii = np.fromiter((store.idx[k] for k in keys[x]), np.int64, len(q))
        out[f"h_{x}"] = np.asarray(store.h[ii]) if len(ii) else np.zeros((0, 896), np.float16)
        out[f"s_{x}"] = np.asarray(store.s[ii]) if len(ii) else np.zeros((0, 4), np.float32)
    return out, len(new), sum(len(q) for q in qs.values())


def extract(part=0, nparts=1):
    model = load_model()
    store = Store()
    fs = sorted((K.P3C / "ctx").glob("*.npz"))
    t0 = time.time()
    for f in fs[part::nparts]:
        m = f.stem
        fo = K.P3C / "qwen" / f"{m}.npz"
        if fo.exists() or f.name.endswith(".tmp.npz"):
            continue
        out, nnew, ntot = process_meeting(model, store, np.load(f))
        np.savez(str(fo) + ".tmp.npz", **out)
        Path(str(fo) + ".tmp.npz").rename(fo)
        print(m, "states", ntot, "new (computed)", nnew, "store", store.n, f"{time.time() - t0:.0f}s", flush=True)


def invariance():
    model = load_model()
    rng = np.random.default_rng(0)
    n = 256
    rows = np.full((n, 48), -1, np.int32)
    for i in range(n):
        L = int(rng.integers(1, 49))
        rows[i, 48 - L :] = rng.integers(1000, 50000, L)
    h1 = []
    s1 = []
    for i in range(n):
        h, s = feats(model, rows[i : i + 1])
        h1.append(h)
        s1.append(s)
    h1 = torch.cat(h1)
    s1 = torch.cat(s1)
    hb, sb = feats(model, rows)
    shuf = rng.permutation(n)
    hc, sc = feats(model, rows[shuf])
    hc2 = torch.empty_like(hc)
    hc2[torch.as_tensor(shuf, device=DEV)] = hc
    r = dict(
        batch1_vs_256_max_abs_hidden=float((h1 - hb).abs().max()),
        batch1_vs_256_max_abs_scalar=float((s1 - sb).abs().max()),
        reorder_max_abs_hidden=float((hb - hc2).abs().max()),
        hidden_scale=float(hb.abs().mean()),
        hidden_max=float(hb.abs().max()),
    )
    print(json.dumps(r))
    json.dump(r, open(K.REP / "P3C_QWEN_INVARIANCE.json", "w"), indent=1)


def main():
    global DEV, EOT, PUNCT
    torch.set_float32_matmul_precision("highest")
    DEV = torch.device("cuda")
    A5 = json.load(open(K.PROC / "p3/preflight/A5_A6_qwen_context.json"))["qwen"]
    PUNCT, EOT = A5["punct_token_ids"], A5["eot_token_ids"]
    if sys.argv[1] == "invariance":
        invariance()
    else:
        extract(*(int(v) for v in sys.argv[2:4])) if len(sys.argv) > 3 else extract()


if __name__ == "__main__":
    main()
