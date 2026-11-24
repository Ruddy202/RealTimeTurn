#!/usr/bin/env python
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from rtt.paths import PROC, MODELS, data_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rtt.eval.metrics import targets  # noqa
from rtt.models.tcn import TCN, RF  # noqa

KMAX, T = 5, 600
GROUPS = {"mel": list(range(0, 80)), "energy": [80, 81], "vad": [82, 83]}
DROP, SHUFFLE = [], False
FE = PROC / "feats"


def load(split, limit=None):
    st = np.load(FE / "stats.npz")
    mu, sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == split]
    if limit:
        mf = mf.iloc[:limit]
    out = []
    for r in mf.itertuples():
        x = np.load(FE / r.corpus / f"{r.meeting}.npy")  # fp16 [K,S,84]
        va = np.load(data_path(r.va_path))["va"].astype(bool)
        y = targets(va)  # [S', K, 4]
        S = min(x.shape[1], len(y))
        out.append(
            dict(
                meeting=r.meeting,
                corpus=r.corpus,
                x=((x[:, :S].astype(np.float32) - mu) / sd).astype(np.float16),
                y=y[:S].transpose(1, 0, 2).astype(np.uint8),
            )
        )
    return out


def batch(data, B, rng, dev):
    X = np.zeros((B, KMAX, T, 84), np.float32)
    Y = np.zeros((B, KMAX, T, 4), np.float32)
    M = np.zeros((B, KMAX), bool)
    for b in range(B):
        d = data[rng.integers(len(data))]
        K, S = d["x"].shape[:2]
        s0 = rng.integers(0, S - T + 1)
        s1 = (s0 + S // 2) % (S - T + 1) if SHUFFLE else s0
        X[b, :K] = d["x"][:, s0 : s0 + T]
        Y[b, :K] = d["y"][:, s1 : s1 + T]
        M[b, :K] = True
    for g in DROP:
        X[:, :, :, GROUPS[g]] = 0
    return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(M).to(dev)


@torch.no_grad()
def dev_loss(model, data, dev):
    model.eval()
    tot = n = 0
    for d in data:
        xx = d["x"].astype(np.float32)
        for g in DROP:
            xx[:, :, GROUPS[g]] = 0
        x = torch.from_numpy(xx)[None].to(dev)
        y = torch.from_numpy(d["y"].astype(np.float32))[None].to(dev)
        lg = model(x)[:, :, RF - 1 :]
        tot += F.binary_cross_entropy_with_logits(lg, y[:, :, RF - 1 :], reduction="sum").item()
        n += lg.numel()
    model.train()
    return tot / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fa_reference")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--drop", default="", help="comma list of feature groups to zero: mel,energy,vad")
    ap.add_argument("--shuffle_targets", action="store_true")
    a = ap.parse_args()
    DROP[:] = [g for g in a.drop.split(",") if g]
    SHUFFLE = a.shuffle_targets
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = MODELS / "fa" / a.name
    out.mkdir(parents=True, exist_ok=True)
    lim = 6 if a.smoke else None
    train, val = load("train", lim), load("dev", lim)
    print(f"train meetings {len(train)}, dev meetings {len(val)}, device {dev}", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = TCN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05)
    it, best, log = 0, 9e9, []
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        it, best, log = c["it"], c["best"], c["log"]
        rng = np.random.default_rng(it)
        print("resumed at", it, flush=True)
    t0 = time.time()
    while it < a.iters:
        X, Y, M = batch(train, a.batch, rng, dev)
        lg = model(X, M)[:, :, RF - 1 :]
        w = M[:, :, None, None].float()
        loss = (F.binary_cross_entropy_with_logits(lg, Y[:, :, RF - 1 :], reduction="none") * w).sum() / (
            w.sum() * lg.shape[2] * 4
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        it += 1
        if it % a.eval_every == 0 or it == a.iters:
            dl = dev_loss(model, val, dev)
            log.append(dict(it=it, train=loss.item(), dev=dl))
            print(f"it {it}  train {loss.item():.4f}  dev {dl:.4f}  {time.time() - t0:.0f}s", flush=True)
            if dl < best:
                best = dl
                torch.save(model.state_dict(), out / "best.pt")
            torch.save(
                dict(
                    model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, best=best, log=log
                ),
                out / "last.pt",
            )
            json.dump(dict(best_dev_bce=best, log=log, args=vars(a)), open(out / "train_log.json", "w"), indent=1)
