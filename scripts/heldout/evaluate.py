#!/usr/bin/env python
import json, sys
from pathlib import Path
import numpy as np
from rtt.paths import PROC, RESULTS, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtt.policy.scoring as S
from scorer import Split
from rtt.policy.decoding import refractory

OUTD = PROC / "heldout"
REP = RESULTS / "heldout"
R = {}


paired = {}
arrays = {}

import pandas as pd

streams = {}


def main():
    global A, B, k, nm, pa, pb
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    split = sys.argv[1]
    assert split in ("dev", "test")
    BOOT = json.load(open(ROOT / "configs/evaluation.json"))["bootstrap"]
    I = np.load(OUTD / f"{split}_inference.npz")
    D = Split(split)
    assert np.array_equal(I["meta"], D.meta)
    acts = {"sa": I["act_sa"], "gb": I["act_gb"]}
    for nm, a in acts.items():
        R[nm] = S.evaluate(D, a, nm, with_ci=True)
    rng = np.random.default_rng(BOOT["seed"])
    ms = D.um
    idx = rng.integers(0, len(ms), (BOOT["replicates"], len(ms)))
    arrays["boot_idx"] = idx.astype(np.int16)
    arrays["meetings"] = np.array(ms)
    for r in S.RULERS:
        for t in S.TAUS:
            pa = S.counts_anticipatory(D, acts["sa"], r, t)
            pb = S.counts_anticipatory(D, acts["gb"], r, t)
            A = np.stack([pa[m] for m in ms])
            B = np.stack([pb[m] for m in ms])
            dd = {}
            arrays[f"counts_sa_{r}_{t}"] = A
            arrays[f"counts_gb_{r}_{t}"] = B
            for k in ("macro_f1", "speak_f1", "bc_f1", "cutin_per_h", "falsestart_per_h", "missed_open"):
                v = np.array([S.summ_vec(A[i].sum(0))[k] - S.summ_vec(B[i].sum(0))[k] for i in idx])
                arrays[f"delta_{k}_{r}_{t}"] = v.astype(np.float32)
                dd[k] = dict(
                    point=S.summ_vec(A.sum(0))[k] - S.summ_vec(B.sum(0))[k],
                    ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                )
            paired[f"{r}_{t}"] = dd
    cnt = np.bincount(D.meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    mf = pd.read_csv(PROC / "manifest.csv").set_index("meeting")
    z = np.load(PROC / "pseudo_agent/test.npz")
    own = np.zeros(D.N, bool)
    for a in range(len(cnt)):
        va = np.load(data_path(mf.loc[str(z["agent_meeting"][a])].va_path), allow_pickle=True)["va"].astype(bool)[
            int(z["agent_x"][a])
        ]
        k = np.arange(cnt[a])
        own[starts[a] : starts[a + 1]] = va[5 * (k + 1) - 1]
    masks = {
        "primary_clean": D.lab[("clean", 50)] != -1,
        "secondary_old": D.lab[("old", 50)] != -1,
        "deployable_own_speech_only": ~own,
    }
    hours = D.N * 0.1 / 3600
    for nm, a in acts.items():
        for mk, m in masks.items():
            f = refractory(a, m, D.agent)
            key = f"fires_{nm}_{mk}"
            arrays[key] = f.astype(np.int32)
            streams[key] = dict(
                n=int(len(f)), per_hour=float(len(f) / hours), speak=int((a[f] == 2).sum()), bc=int((a[f] == 1).sum())
            )
    arrays["own_speech_mask"] = own
    arrays["act_sa"] = acts["sa"]
    arrays["act_gb"] = acts["gb"]
    meta = json.load(open(OUTD / "test_inference_meta.json"))
    lab = json.load(open(OUTD / "test_label_audit.json"))
    out = dict(
        split="test",
        hours=hours,
        systems=R,
        paired_sa_minus_gb=paired,
        fire_streams=streams,
        bootstrap=dict(seed=BOOT["seed"], replicates=BOOT["replicates"], unit="meeting", n_meetings=len(ms)),
        inference_meta=meta,
        label_audit_summary={k: v for k, v in lab.items() if k != "edge_cases"},
        thresholds=dict(sa=meta["sa"], gb=meta["gb"]),
        note="No selection/tuning in this script. Primary = clean ruler, 0<=t_ref-t_fire<=0.50 s; 0.70 s and 1.00 s and the old ruler are secondary/descriptive.",
    )
    REP.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REP / "TEST_RESULTS.json", "w"), indent=1, default=float)
    json.dump(
        dict(seed=BOOT["seed"], replicates=BOOT["replicates"], paired_sa_minus_gb=paired, meetings=list(map(str, ms))),
        open(REP / "TEST_BOOTSTRAP.json", "w"),
        indent=1,
    )
    for nm in ("sa", "gb"):
        print(
            nm,
            {
                k: round(R[nm]["anticipatory"]["clean_50"][k], 4)
                for k in ("speak_f1", "bc_f1", "macro_f1", "cutin_per_h", "falsestart_per_h", "missed_open")
            },
        )
    print(
        "paired clean_50",
        {k: (round(v["point"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in paired["clean_50"].items()},
    )


if __name__ == "__main__":
    main()
