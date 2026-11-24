#!/usr/bin/env python
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rtt.paths import PROC, data_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
import build_dev_labels as B
from rtt.policy import targets as T

OUT = PROC / "heldout"
AS = {50: 5, 70: 7, 100: 10}
ON = []
a_i = 0
edge = []


def main():
    global DA, L, N, a_i, r, ref, z
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    split = sys.argv[1]
    assert split in ("dev", "test")
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(PROC / ("dev_tables/dev.npz" if split == "dev" else "pseudo_agent/test.npz"))
    y2, meta = z["y"], z["meta"]
    cnt = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(cnt)]
    N = len(y2)
    mf = pd.read_csv(PROC / "manifest.csv")
    mf = mf[mf.split_std == split]
    evs = {c: pd.read_parquet(PROC / f"events/{c}.parquet") for c in ("ami", "alimeeting")}
    types = T.ami_da_types()
    L = {f"{k}_{t}": np.zeros(N, np.int8) for t in AS for k in ("y_old", "y4", "conf")}
    t0 = time.time()
    for r in mf.itertuples():
        zz = np.load(data_path(r.va_path), allow_pickle=True)
        va = zz["va"].astype(bool)
        spk = [str(s) for s in zz["speakers"]]
        keys = [str(k) for k in zz["speaker_keys"]]
        ev = evs[r.corpus]
        ev = ev[ev.meeting == r.meeting]
        if r.corpus == "ami":
            DA = {
                k: (T.ami_dialogue_acts(r.meeting, k, T.ami_da_types()) if T.ami_has_da(r.meeting, k) else None)
                for k in keys
            }
            [
                edge.append(dict(meeting=r.meeting, key=k, issue="AMI speaker without dialogue-act file"))
                for k in keys
                if DA[k] is None
            ]
        else:
            ALI = T.ali_intervals(r.wav_paths.split(";"), keys)
        for x in range(va.shape[0]):
            assert (
                z["agent_meeting"][a_i] == r.meeting and z["agent_x"][a_i] == x
            ), f"agent table order mismatch at {r.meeting}/{x}"
            sf, oc, c4, cf4, ev4 = B.agent_onsets(
                va,
                r.corpus,
                ev[ev.next_speaker_id == spk[x]],
                x,
                DA[keys[x]] if r.corpus == "ami" else [],
                ALI[keys[x]] if r.corpus != "ami" else [],
            )
            sl = slice(starts[a_i], starts[a_i + 1])
            for t, A in AS.items():
                yo, y4, cf = B.labels_tau(va, x, sf, oc, c4, cf4, ev4, A)
                assert len(yo) == cnt[a_i], f"row count mismatch {r.meeting}/{x}: {len(yo)} vs {cnt[a_i]}"
                L[f"y_old_{t}"][sl], L[f"y4_{t}"][sl], L[f"conf_{t}"][sl] = yo, y4, cf
            ON.append(np.stack([np.full(len(sf), a_i), sf, oc, c4, cf4], 1))
            a_i += 1
        print(r.meeting, f"{time.time() - t0:.0f}s", flush=True)
    assert a_i == len(cnt)
    ONS = np.concatenate(ON)
    np.savez_compressed(OUT / f"{split}_tau_labels.npz", **L)
    np.savez_compressed(OUT / f"{split}_onsets.npz", onsets=ONS)
    aud = dict(
        split=split,
        meetings=int(len(mf)),
        agents=int(len(cnt)),
        rows=int(N),
        y_old_50_equals_stored_v2_labels=bool(np.array_equal(L["y_old_50"], y2)),
        edge_cases=edge,
        rows_by_label_y4_50={
            k: int((L["y4_50"] == v).sum()) for k, v in (("WAIT", 0), ("BC", 1), ("SPEAK", 2), ("OV", 3), ("MASK", -1))
        },
        rows_by_label_old_50={
            k: int((L["y_old_50"] == v).sum())
            for k, v in (("WAIT", 0), ("BC", 1), ("SPEAK", 2), ("OV", 3), ("MASK", -1))
        },
        onsets_total=int(len(ONS)),
        onsets_by_corpus={
            c: int(sum(len(o) for o, a in zip(ON, range(len(ON))) if str(z["agent_corpus"][a]) == c))
            for c in ("ami", "alimeeting")
        },
        old_onset_codes={str(k): int(v) for k, v in zip(*np.unique(ONS[:, 2], return_counts=True))},
        clean_onset_codes_high_conf={
            str(k): int(v) for k, v in zip(*np.unique(ONS[ONS[:, 4] == 2][:, 3], return_counts=True))
        },
    )
    if split == "dev":
        ref = np.load(PROC / "policy/dev_tau_labels.npz")
        refo = np.load(PROC / "policy/dev_onsets.npz")["onsets"]
        aud["identical_to_stored_dev_tau_labels"] = all(np.array_equal(L[k], ref[k]) for k in L)
        aud["identical_to_stored_dev_onsets"] = bool(np.array_equal(ONS, refo))
        print(
            "DEV structural identity:", aud["identical_to_stored_dev_tau_labels"], aud["identical_to_stored_dev_onsets"]
        )
        assert aud["identical_to_stored_dev_tau_labels"] and aud["identical_to_stored_dev_onsets"]
    else:
        d = np.flatnonzero(L["y_old_50"] != y2)
        import collections

        aud["EDGE_CONDITION_stored_test_npz_differs"] = dict(
            rows_differ=int(len(d)),
            share=float(len(d) / N),
            pairs_stored_vs_rebuilt={
                str(k): v for k, v in collections.Counter(zip(y2[d].tolist(), L["y_old_50"][d].tolist())).items()
            },
            agents_affected=int(len(set(meta[d, 0].tolist()))),
            meetings_top=collections.Counter(z["agent_meeting"][meta[d, 0]].tolist()).most_common(5),
            note="The test labels are rebuilt with the same procedure as the development labels; the earlier stored test table that differs from this rebuild is not used.",
        )
        print(
            "EDGE CONDITION: stored test.npz differs from the frozen-procedure rebuild in",
            len(d),
            "rows; keeping the rebuild (see audit json)",
        )
    json.dump(aud, open(OUT / f"{split}_label_audit.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in aud.items() if k != "edge_cases"})[:900], "edge cases:", len(edge))


if __name__ == "__main__":
    main()
