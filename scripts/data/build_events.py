#!/usr/bin/env python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rtt.paths import PROC, RESULTS, data_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

MIN_RUN = 0.2
HORIZON = 2.0
MIN_TAKE = 1.0
MIN_PREV = 1.0
MIN_OVERLAP = 0.2
BC_MIN, BC_MAX, BC_LEAD, BC_RESUME = 0.1, 1.0, 0.5, 1.0


def runs_of(m):
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def events_for(row):
    z = np.load(data_path(row["va_path"]))
    va, ids = z["va"].astype(bool), [str(s) for s in z["speakers"]]
    K, n = va.shape
    cnt = va.sum(0)
    R = [runs_of(va[i]) for i in range(K)]
    onsets = sorted((a, i, b) for i in range(K) for a, b in R[i])
    starts = np.array([o[0] for o in onsets])
    base = dict(
        corpus=row["corpus"],
        meeting=row["meeting"],
        language=row["language"],
        split=row["split"],
        split_std=row["split_std"],
        n_speakers=K,
    )
    out = []

    def rec(**kw):
        d = dict(base)
        d.update(kw)
        out.append(d)

    def resumes(h, after, within):
        return bool(va[h, after : min(after + int(round(within * FPS)), n)].any())

    for i in range(K):
        for a, b in R[i]:
            L = (b - a) * FR
            if L >= MIN_RUN and b < n:
                others = [j for j in range(K) if j != i and va[j, b]]
                if not others:  # PAUSE
                    k = int(np.searchsorted(starts, b, side="right"))
                    cand = [j for j in range(K) if j != i]
                    r = dict(
                        event_type="PAUSE",
                        t_ref=b * FR,
                        prev_speaker=i,
                        prev_speaker_id=ids[i],
                        prev_run_s=L,
                        candidates=cand,
                    )
                    if k < len(onsets) and (onsets[k][0] - b) * FR <= HORIZON:
                        c, j, d = onsets[k]
                        bc = j != i and (d - c) * FR <= BC_MAX and resumes(i, d, BC_RESUME)
                        rec(
                            **r,
                            outcome="HOLD" if j == i else "SHIFT",
                            next_speaker=j,
                            next_speaker_id=ids[j],
                            next_start=c * FR,
                            offset=(c - b) * FR,
                            next_run_s=(d - c) * FR,
                            bc_like=bool(bc),
                        )
                    else:
                        rec(
                            **r,
                            outcome="NONE",
                            next_speaker=-1,
                            next_speaker_id="",
                            next_start=np.nan,
                            offset=np.nan,
                            next_run_s=np.nan,
                            bc_like=False,
                        )
                elif L >= MIN_PREV - 1e-9:
                    best = None
                    for j in others:
                        for c, d in R[j]:
                            if (
                                c <= b < d
                                and a < c < b
                                and (b - c) * FR >= MIN_OVERLAP - 1e-9
                                and (d - b) * FR >= MIN_TAKE
                                and not resumes(i, b, BC_RESUME)
                                and not va[j, max(0, a - int(round(BC_LEAD * FPS))) : a].any()
                                and (best is None or d > best[2])
                            ):
                                best = (j, c, d)
                    if best:
                        j, c, d = best
                        rec(
                            event_type="OVERLAP_SHIFT",
                            t_ref=b * FR,
                            prev_speaker=i,
                            prev_speaker_id=ids[i],
                            prev_run_s=L,
                            candidates=[x for x in range(K) if x != i],
                            outcome="OVERLAP_SHIFT",
                            next_speaker=j,
                            next_speaker_id=ids[j],
                            next_start=c * FR,
                            offset=(c - b) * FR,
                            next_run_s=(d - c) * FR,
                            bc_like=False,
                            overlap_s=(b - c) * FR,
                        )
            if BC_MIN <= L <= BC_MAX:  # BACKCHANNEL candidate: speaker i, run (a,b)
                lead = int(round(BC_LEAD * FPS))
                for h in range(K):
                    if h == i:
                        continue
                    held = va[h, a] or va[h, max(0, a - lead) : a].any()
                    if held and resumes(h, b, BC_RESUME):
                        rec(
                            event_type="BACKCHANNEL",
                            t_ref=a * FR,
                            prev_speaker=h,
                            prev_speaker_id=ids[h],
                            prev_run_s=np.nan,
                            candidates=[h],
                            outcome="BACKCHANNEL",
                            next_speaker=i,
                            next_speaker_id=ids[i],
                            next_start=a * FR,
                            offset=np.nan,
                            next_run_s=L,
                            bc_like=True,
                            overlap_s=float(va[h, a:b].mean() * L),
                        )
                        break
    return out


def main():
    mf = pd.read_csv(PROC / "manifest.csv")
    allrows = []
    for r in mf.to_dict("records"):
        allrows += events_for(r)
    df = pd.DataFrame(allrows)
    df["overlap_s"] = df["overlap_s"].astype(float)
    for corpus, g in df.groupby("corpus"):
        out = PROC / "events" / f"{corpus}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        g.reset_index(drop=True).to_parquet(out)
    df["kind"] = np.where(df.event_type == "PAUSE", "PAUSE_" + df.outcome, df.event_type)
    cnt = df.pivot_table(index=["corpus", "split_std", "kind"], values="meeting", aggfunc="count").rename(
        columns={"meeting": "events"}
    )
    cnt["meetings"] = df.groupby(["corpus", "split_std", "kind"]).meeting.nunique()
    out = RESULTS / "labels"
    out.mkdir(parents=True, exist_ok=True)
    cnt.to_csv(out / "event_counts.csv")
    rng = np.random.default_rng(0)
    ex = pd.concat(
        [
            g.iloc[rng.choice(len(g), min(5, len(g)), replace=False)]
            for _, g in df.groupby("kind")
            if _ in ("PAUSE_SHIFT", "PAUSE_HOLD", "OVERLAP_SHIFT", "BACKCHANNEL")
        ]
    )
    ex = ex[
        [
            "corpus",
            "meeting",
            "split_std",
            "kind",
            "t_ref",
            "prev_speaker_id",
            "next_speaker_id",
            "next_start",
            "offset",
            "prev_run_s",
            "next_run_s",
            "bc_like",
        ]
    ].round(2)
    ex.to_csv(out / "event_examples.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(cnt.unstack("kind").fillna(0).astype(int).drop(columns="meetings", level=0, errors="ignore"))
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
