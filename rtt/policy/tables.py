from pathlib import Path

import numpy as np
import torch


class TextTables:
    """Row-aligned text tables: timing scalars, hashed token buckets per state and optional Qwen features."""

    def __init__(self, tab, step, buckets, use_qwen, prefix="", bucket_len=32, qwen_dim=68, history=10):
        tab = Path(tab)
        self.buckets = buckets
        self.use_qwen = use_qwen
        self.tim = np.load(tab / (prefix + "tx_tim.npy"))
        state = np.load(tab / (prefix + "tx_state.npy"))
        bk = np.load(tab / (prefix + "st_bucket.npy"))
        qw = np.load(tab / (prefix + "st_qw.npy")) if use_qwen else None
        n_states = len(bk)
        self.state = np.where(state < 0, n_states, state).astype(np.int64)
        self.bk = np.concatenate([bk, np.full((1, bucket_len), buckets, np.uint16)])
        self.qw = np.concatenate([qw, np.zeros((1, qwen_dim), np.float16)]) if use_qwen else None
        self.ls = (np.arange(len(step)) - step).astype(np.int64)
        self.off = np.arange(-history + 1, 1)[None, :]

    def window(self, rows, dev, stats):
        rn = np.asarray(rows)
        idx = np.maximum(rn[:, None] + self.off, self.ls[rn][:, None])
        s = self.state[idx]
        bk = torch.from_numpy(self.bk[s].astype(np.int64)).to(dev)
        tim = (torch.from_numpy(self.tim[idx]).to(dev).float() - stats["tmu"]) / stats["tsd"]
        qw = None
        if self.use_qwen:
            qw = (torch.from_numpy(self.qw[s]).to(dev).float() - stats["qmu"]) / stats["qsd"]
        return bk, tim, qw


class PolicyInputs:
    """Gathers the input windows of a policy for a batch of global row ids."""

    def __init__(self, cfg, X, step, dev, acoustic=None, text=None):
        self.cfg = cfg
        self.dev = dev
        self.hist = cfg["history_ticks"]
        self.branch = cfg.get("branch")
        self.X = torch.from_numpy(np.ascontiguousarray(X)).to(dev)
        self.ls = torch.from_numpy((np.arange(len(step)) - step).astype(np.int64)).to(dev)
        self.off = torch.arange(-self.hist + 1, 1, device=dev)[None, :]
        self.acoustic = acoustic
        self.text = text
        if acoustic is not None:
            self.aoff = np.arange(-cfg["acoustic"]["history_ticks"] + 1, 1)[None, :]
        self.stats = {}

    def fit_state_stats(self, sample_rows):
        smp = self.X[sample_rows].float()
        self.stats["mu"] = smp.mean(0)[None, None, :]
        self.stats["sd"] = (smp.std(0) + 1e-3)[None, None, :]

    def fit_acoustic_stats(self, sample_rows):
        rows = sample_rows.cpu().numpy()
        smp = torch.from_numpy(self.acoustic["AC"][self.acoustic["row"][rows]]).to(self.dev).float()
        self.stats["mua"] = smp.mean(0)[None, None, :]
        self.stats["sda"] = (smp.std(0) + 1e-3)[None, None, :]

    def set_text_stats(self, path):
        z = np.load(path)
        for k in ("tmu", "tsd", "qmu", "qsd"):
            self.stats[k] = torch.from_numpy(z[k]).to(self.dev)

    def load_stats(self, ck):
        for k in ("mu", "sd", "mua", "sda", "tmu", "tsd", "qmu", "qsd"):
            if ck.get(k) is not None:
                self.stats[k] = ck[k].to(self.dev)

    def batch(self, rows):
        r = torch.as_tensor(rows, device=self.dev, dtype=torch.int64)
        x = (self.X[torch.maximum(r[:, None] + self.off, self.ls[r][:, None])].float() - self.stats["mu"]) / self.stats[
            "sd"
        ]
        if self.branch == "acoustic":
            rn = np.asarray(rows)
            ia = np.maximum(self.acoustic["row"][rn][:, None] + self.aoff, self.acoustic["ls"][rn][:, None])
            xa = (torch.from_numpy(self.acoustic["AC"][ia]).to(self.dev).float() - self.stats["mua"]) / self.stats[
                "sda"
            ]
            return x, xa
        if self.branch == "text":
            return x, self.text.window(rows, self.dev, self.stats)
        return x, None


@torch.no_grad()
def score_rows(net, inputs, rows, batch_size=1024):
    net.eval()
    speak, backchannel = [], []
    for i in range(0, len(rows), batch_size):
        x, extra = inputs.batch(rows[i : i + batch_size])
        e, l, _, _ = net(x, extra)
        speak.append(torch.sigmoid(e))
        backchannel.append(torch.sigmoid(l))
    return torch.cat(speak).cpu().numpy().astype(np.float32), torch.cat(backchannel).cpu().numpy().astype(np.float32)
