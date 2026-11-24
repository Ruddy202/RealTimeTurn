#!/usr/bin/env python
"""Leakage / ablation evaluation on DEV (offline full-sequence = streaming, verified by tests/test_learned.py)"""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from rtt.paths import PROC, MODELS, RESULTS, data_path

from rtt.eval.metrics import targets, frame_stats, event_stats, bootstrap, ap_from_hist, NH  # noqa
from rtt.models.tcn import TCN  # noqa

dev = "cuda" if torch.cuda.is_available() else "cpu"


def load_dev():
    st = np.load(PROC / "feats/stats.npz")
    mu, sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "dev"]
    evs = {c: pd.read_parquet(PROC / f"events/{c}.parquet") for c in ("ami", "alimeeting")}
    out = []
    for r in mf.itertuples():
        va = np.load(data_path(r.va_path))["va"].astype(bool)
        y = targets(va)
        S = len(y)
        x = (np.load(PROC / "feats" / r.corpus / f"{r.meeting}.npy")[:, :S].astype(np.float32) - mu) / sd
        e = evs[r.corpus]
        e = e[(e.meeting == r.meeting) & (e.event_type == "PAUSE") & e.outcome.isin(["SHIFT", "HOLD"])]
        now = va[:, 5 * (np.arange(S) + 1) - 1].T  # [S, K] speaker active at the last frame of the step
        out.append(dict(meeting=r.meeting, corpus=r.corpus, x=x, y=y, now=now, ev=e))
    return out


@torch.no_grad()
def predict(model, x, drop, shift):
    x = x.copy()
    for g in drop:
        x[:, :, GROUPS[g]] = 0
    if shift:  # >0: features from the future (leak canary); <0: delayed
        idx = np.clip(np.arange(x.shape[1]) + shift, 0, x.shape[1] - 1)
        x = x[:, idx]
    return torch.sigmoid(model(torch.from_numpy(x)[None].to(dev)))[0].permute(1, 0, 2).cpu().numpy()  # [S, K, 4]


def meeting_stats(m, P):
    st = dict(frame=frame_stats(P, m["y"]), events=event_stats(P, m["ev"], len(P)))
    sil = ~m["now"]  # [S, K]
    pos = np.zeros((3, NH))
    neg = np.zeros((3, NH))
    for b in range(3):
        p, y = P[:, :, b + 1][sil], m["y"][:, :, b + 1][sil]
        h = np.minimum((p * NH).astype(int), NH - 1)
        pos[b], neg[b] = np.bincount(h[y], minlength=NH), np.bincount(h[~y], minlength=NH)
    st["onset"] = (pos, neg)
    return st


def onset_ap(stats, idx=None):
    idx = range(len(stats)) if idx is None else idx
    pos = sum(stats[i]["onset"][0] for i in idx)
    neg = sum(stats[i]["onset"][1] for i in idx)
    return float(np.nanmean([ap_from_hist(pos[b], neg[b]) for b in range(3)]))


def summarize(stats, B=500):
    base, ci = bootstrap(stats, B=B)
    rng = np.random.default_rng(0)
    m = len(stats)
    oc = [onset_ap(stats, rng.integers(0, m, m)) for _ in range(B)]
    keys = [
        "auprc",
        "bce",
        "shift_hold_auroc_200ms",
        "shift_hold_auroc_500ms",
        "shift_hold_bacc_200ms",
        "shift_hold_bacc_500ms",
        "shift_hold_bacc_1000ms",
        "next_speaker_top1_500ms",
        "next_speaker_chance_500ms",
    ]
    out = {k: [base[k], *ci.get(k, [np.nan, np.nan])] for k in keys}
    out["onset_auprc"] = [onset_ap(stats), float(np.percentile(oc, 2.5)), float(np.percentile(oc, 97.5))]
    return out


def run(name, data, fn):
    res = {}
    for c in ("ami", "alimeeting"):
        ms = [d for d in data if d["corpus"] == c]
        res[c] = summarize([meeting_stats(d, fn(d)) for d in ms])
    print(
        f"{name:34s}"
        + "  ".join(
            f"{c}: auprc {res[c]['auprc'][0]:.3f} onset {res[c]['onset_auprc'][0]:.3f} auroc200 {res[c]['shift_hold_auroc_200ms'][0]:.3f} sh200 {res[c]['shift_hold_bacc_200ms'][0]:.3f} top1 {res[c]['next_speaker_top1_500ms'][0]:.3f}"
            for c in res
        ),
        flush=True,
    )
    return res


def load_model(name):
    f = MODELS / "fa" / name / "best.pt"
    if not f.exists():
        return None
    m = TCN().to(dev)
    m.load_state_dict(torch.load(f, map_location=dev))
    m.eval()
    return m


def main():
    global GROUPS, full
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    GROUPS = {"mel": list(range(0, 80)), "energy": [80, 81], "vad": [82, 83]}
    data = load_dev()
    R = {}
    full = load_model("fa_reference")
    R["full model (tcn_v1)"] = run("full model", data, lambda d: predict(full, d["x"], [], 0))
    for label, name, drop in [
        ("control: shuffled targets", "abl_shuffled_targets", []),
        ("no Silero features", "abl_no_vad", ["vad"]),
        ("no mel features", "abl_no_mel", ["mel"]),
        ("no energy / cross-channel", "abl_no_energy", ["energy"]),
        ("Silero features only", "abl_vad_only", ["mel", "energy"]),
    ]:
        mdl = load_model(name)
        if mdl is not None:
            R[label] = run(label, data, lambda d, mdl=mdl, drop=drop: predict(mdl, d["x"], drop, 0))
    for label, sh in [
        ("canary: features delayed 0.5 s", -5),
        ("canary: features advanced 0.5 s (future!)", 5),
        ("canary: features advanced 1 s (future!)", 10),
    ]:
        R[label] = run(label, data, lambda d, sh=sh: predict(full, d["x"], [], sh))
    R["reference: prevalence (constant)"] = run(
        "prevalence", data, lambda d: np.full(d["y"].shape, 0.5, np.float32)[:, :, :] * 0 + d["y"].mean()
    )
    R["reference: oracle persistence"] = run(
        "oracle persistence", data, lambda d: np.repeat(d["now"][:, :, None], 4, 2).astype(np.float32)
    )
    (RESULTS / "ablation").mkdir(parents=True, exist_ok=True)
    json.dump(R, open(RESULTS / "ablation/ablation_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()
