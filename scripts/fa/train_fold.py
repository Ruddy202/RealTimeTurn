#!/usr/bin/env python
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from rtt.paths import PROC, CONFIGS, data_path

from rtt.eval.metrics import targets
from rtt.models.tcn import TCN, RF

KMAX, T = 5, 600
FE = PROC / "feats"
ITERS_SCHED, ITERS_SAVE = 24000, 18000


def load(rows, lim=None):
    d = []
    for r in rows.itertuples():
        x = np.load(FE / r.corpus / f"{r.meeting}.npy")
        va = np.load(data_path(r.va_path))["va"].astype(bool)
        y = targets(va)
        S = min(x.shape[1], len(y))
        d.append(
            dict(
                meeting=r.meeting,
                x=((x[:, :S].astype(np.float32) - mu) / sd).astype(np.float16),
                y=y[:S].transpose(1, 0, 2).astype(np.uint8),
            )
        )
        if lim and len(d) >= lim:
            break
    return d


def batch(data, B, rng):
    X = np.zeros((B, KMAX, T, 84), np.float32)
    Y = np.zeros((B, KMAX, T, 4), np.float32)
    M = np.zeros((B, KMAX), bool)
    for b in range(B):
        d = data[rng.integers(len(data))]
        K, S = d["x"].shape[:2]
        s0 = rng.integers(0, S - T + 1)
        X[b, :K] = d["x"][:, s0 : s0 + T]
        Y[b, :K] = d["y"][:, s0 : s0 + T]
        M[b, :K] = True
    return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(M).to(dev)


it = 0
log = []
# OOF predictions for the held-out fold ONLY (same offline procedure as scripts/gb/cache_fa_outputs.py)
odir = PROC / "fa_outputs_oof"


def main():
    global dev, it, log, mu, sd
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(CONFIGS / "oof_folds.json"))
    held = set(plan["folds"][str(a.fold)])
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "train"]
    assert set(mf.meeting) >= held
    tr_rows = mf[~mf.meeting.isin(held)]
    ho_rows = mf[mf.meeting.isin(held)]
    assert not (set(tr_rows.meeting) & held) and set(tr_rows.split_std) == {"train"}
    out = PROC / f"fa_oof/fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "model_it18000.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = np.load(FE / "stats.npz")
    mu, sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
    lim = 6 if a.smoke else None
    train = load(tr_rows, lim)
    print(
        f"fold {a.fold}: train meetings {len(train)} (held-out {len(ho_rows)} excluded), device {dev}; DEV never loaded",
        flush=True,
    )
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = TCN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=ITERS_SCHED, pct_start=0.05)
    t0 = time.time()
    last = out / "last.pt"
    stop = 200 if a.smoke else ITERS_SAVE
    if last.exists() and not a.smoke:
        c = torch.load(last, map_location=dev)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        it, log = c["it"], c["log"]
        rng = np.random.default_rng(it)
        print("resumed at", it, flush=True)
    while it < stop:
        X, Y, M = batch(train, 24, rng)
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
        if it % 500 == 0 or it == stop:
            log.append(dict(it=it, train=loss.item()))
            print(
                f"it {it} train {loss.item():.4f} {time.time() - t0:.0f}s peak_gpu_MB {torch.cuda.max_memory_allocated() / 2**20 if dev == 'cuda' else 0:.0f}",
                flush=True,
            )
            if not a.smoke:
                torch.save(
                    dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, log=log), last
                )
    torch.save(model.state_dict(), ck if not a.smoke else out / "smoke.pt")
    json.dump(
        dict(
            fold=a.fold,
            iters=it,
            log=log,
            peak_gpu_MB=(torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None),
        ),
        open(out / "train_log.json", "w"),
        indent=1,
    )
    model.eval()
    for r in ho_rows.itertuples():
        if a.smoke:
            break
        o = odir / r.corpus / f"{r.meeting}.npy"
        o.parent.mkdir(parents=True, exist_ok=True)
        x = (np.load(FE / r.corpus / f"{r.meeting}.npy").astype(np.float32) - mu) / sd
        with torch.no_grad():
            p = torch.sigmoid(model(torch.from_numpy(x)[None].to(dev))[0]).cpu().numpy().astype(np.float16)
        np.save(o, p)
    print("fold done; OOF files written for", 0 if a.smoke else len(ho_rows), "held-out meetings")


if __name__ == "__main__":
    main()
