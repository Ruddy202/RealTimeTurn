#!/usr/bin/env python
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, CONFIGS, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
from rtt.policy import targets as T
from rtt.policy.inputs import lane_features
from rtt.policy.data import labels_for, events_for
from rtt.eval.metrics import targets as fa_targets
from build_dev_labels import agent_onsets, labels_tau

OUT = PROC / "policy"
X, Y4, CF, YO, AUX, FA, META, AG = [], [], [], [], [], [], [], []


def main():
    global r, types, y4
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == "train"]
    assert len(mf) == 327 and set(mf.split_std) == {"train"}
    plan = json.load(open(CONFIGS / "oof_folds.json"))
    fold_of = {m: int(f) for f, ms in plan["folds"].items() for m in ms}
    assert set(fold_of) == set(mf.meeting)
    evs = {c: events_for(c) for c in ("ami", "alimeeting")}
    types = T.ami_da_types()
    t0 = time.time()
    for mi, r in enumerate(mf.itertuples()):
        zz = np.load(data_path(r.va_path), allow_pickle=True)
        va = zz["va"].astype(bool)
        spk = [str(s) for s in zz["speakers"]]
        keys = [str(k) for k in zz["speaker_keys"]]
        p = np.load(PROC / "fa_outputs_oof" / r.corpus / f"{r.meeting}.npy").astype(np.float32)
        fa_all = fa_targets(va)  # [S_t, K, 4]
        ev = evs[r.corpus]
        ev = ev[ev.meeting == r.meeting]
        if r.corpus == "ami":
            DA = {k: (T.ami_dialogue_acts(r.meeting, k, types) if T.ami_has_da(r.meeting, k) else None) for k in keys}
        else:
            ALI = T.ali_intervals(r.wav_paths.split(";"), keys)
        for x in range(va.shape[0]):
            sf, oc, c4, cf4, ev4 = agent_onsets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
            )
            yo, y4, cf = labels_tau(va, x, sf, oc, c4, cf4, ev4, 5)
            S = len(yo)
            y_ref, _ = labels_for(va, ev, spk, x)
            assert S == len(y_ref) and np.array_equal(yo, y_ref), f"old labels differ {r.meeting} {x}"
            f = lane_features(p, x)[:S]
            assert len(f) == S and np.isfinite(f).all()
            o = np.delete(va, x, 0).any(0)
            cs = np.concatenate([[0], np.cumsum(o)])
            k = np.arange(S)
            f0 = 5 * (k + 1)
            f1 = np.minimum(f0 + 50, len(o))
            aux = ((cs[f1] - cs[f0]) == 0).astype(np.int8)
            fa = np.full((S, 4), -1, np.int8)
            St = min(S, len(fa_all))
            fa[:St] = fa_all[:St, x, :].astype(np.int8)
            X.append(f.astype(np.float16))
            Y4.append(y4)
            CF.append(cf)
            YO.append(yo)
            AUX.append(aux)
            FA.append(fa)
            META.append(
                np.stack(
                    [
                        np.full(S, len(AG)),
                        k,
                        np.full(S, mi),
                        np.full(S, fold_of[r.meeting]),
                        np.full(S, r.corpus == "ami"),
                    ],
                    1,
                ).astype(np.int32)
            )
            AG.append((r.meeting, r.corpus, x, fold_of[r.meeting]))
        print(mi, r.meeting, f"{time.time() - t0:.0f}s", flush=True)
    for nm, a in (("X58", X), ("y4", Y4), ("conf", CF), ("y_old", YO), ("aux", AUX), ("fa", FA), ("meta", META)):
        np.save(OUT / f"train_{nm}.npy", np.concatenate(a))
    json.dump(
        dict(agents=AG, meetings=list(mf.meeting), meta_cols=["agent", "step", "meeting_idx", "fold", "is_ami"]),
        open(OUT / "train_index.json", "w"),
    )
    n = sum(len(a) for a in Y4)
    y4 = np.concatenate(Y4)
    cf = np.concatenate(CF)
    print(
        "rows",
        n,
        "hours",
        n * 0.1 / 3600,
        {k: int((y4 == v).sum()) for k, v in (("WAIT", 0), ("BC", 1), ("SPEAK", 2), ("OV", 3), ("MASK", -1))},
        "conf2 BC/SPEAK",
        int(((y4 == 1) & (cf == 2)).sum()),
        int(((y4 == 2) & (cf == 2)).sum()),
    )


if __name__ == "__main__":
    main()
