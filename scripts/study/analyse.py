import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rtt.paths import ROOT

NAMES = {"gb": "GB Policy", "sa": "SA Policy"}
SEED, REPLICATES = 20261123, 2000


def load_table(rows):
    rows = [r for r in rows if not int(r["cannot_judge"])]
    return dict(
        rater=np.array([r["rater"] for r in rows]),
        clip=np.array([r["clip"] for r in rows]),
        y=np.array([float(r["rating"]) for r in rows]),
        lang=np.array([r["language"] for r in rows]),
        sysB=np.array([r["system"] == "sa" for r in rows]),
        act=np.array([r["action"] for r in rows]),
        meet=np.array([r["meeting"] for r in rows]),
    )


def select_answers(rows, first):
    chosen = {}
    for r in rows:
        key = (r["rater"], r["clip"])
        order = int(r["answer_order"])
        if key not in chosen or (
            order < int(chosen[key]["answer_order"]) if first else order > int(chosen[key]["answer_order"])
        ):
            chosen[key] = r
    return list(chosen.values())


def group_mean(T, weights, mask, f):
    out = []
    for sel in (~T["sysB"] & mask, T["sysB"] & mask):
        w = weights[..., sel]
        den = w.sum(-1)
        out.append(np.where(den > 0, (w * f(T["y"][sel])).sum(-1) / np.where(den > 0, den, 1), np.nan))
    return out


def agreement(T, mask):
    clips = {}
    for c, y in zip(T["clip"][mask], T["y"][mask]):
        clips.setdefault(c, []).append(y)
    units = [np.array(v) for v in clips.values() if len(v) >= 2]
    allv = np.concatenate(units)
    N = len(allv)
    do = sum(((u[:, None] - u[None, :]) ** 2).sum() / (len(u) - 1) for u in units) / N
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (N * (N - 1))
    pairs = [abs(u[i] - u[j]) for u in units for i in range(len(u)) for j in range(i + 1, len(u))]
    return dict(
        krippendorff_alpha_interval=round(float(1 - do / de), 3),
        pair_exact=round(float(np.mean([p == 0 for p in pairs])), 3),
        pair_within1=round(float(np.mean([p <= 1 for p in pairs])), 3),
        n_pairs=len(pairs),
    )


def main():
    parser = argparse.ArgumentParser(description="Analyse the de-identified blind rating study.")
    parser.add_argument("--ratings", type=Path, default=ROOT / "data/study/ratings.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/study")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.ratings)))
    latest_raw = select_answers(rows, first=False)
    T = load_table(latest_raw)
    n_cannot = sum(1 for r in latest_raw if int(r["cannot_judge"]))
    n = len(T["y"])
    meets = sorted(set(T["meet"]))
    raters = sorted(set(T["rater"]))
    mi = np.array([meets.index(m) for m in T["meet"]])
    ri = np.array([raters.index(x) for x in T["rater"]])
    rater_lang = {x: T["lang"][T["rater"] == x][0] for x in raters}
    rng = np.random.default_rng(SEED)
    W = []
    for _ in range(REPLICATES):
        wm = np.bincount(rng.integers(0, len(meets), len(meets)), minlength=len(meets)).astype(float)
        wr = np.zeros(len(raters))
        for lg in ("en", "zh"):
            idx = [i for i, x in enumerate(raters) if rater_lang[x] == lg]
            if idx:
                wr[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
        W.append(wm[mi] * wr[ri])
    W = np.array(W)

    def contrast(mask, f):
        mean_a, mean_b = group_mean(T, np.ones(n), mask, f)
        boot_a, boot_b = group_mean(T, W, mask, f)
        diff = boot_b - boot_a
        diff = diff[~np.isnan(diff)]
        lo, hi = np.percentile(diff, [2.5, 97.5]) if len(diff) else (np.nan, np.nan)
        return dict(
            A=round(float(mean_a), 4),
            B=round(float(mean_b), 4),
            diff=round(float(mean_b - mean_a), 4),
            ci95=[round(float(lo), 4), round(float(hi), 4)],
            n_ratings=int(mask.sum()),
        )

    everything = np.ones(n, bool)
    mean_f = lambda y: y
    ok_f = lambda y: (y >= 4).astype(float)
    bad_f = lambda y: (y <= 2).astype(float)
    res = dict(
        seed=SEED,
        replicates=REPLICATES,
        n_ratings=int(n),
        n_cannot_tell=int(n_cannot),
        n_raters=len(raters),
        n_meetings=len(meets),
        n_clips=len(set(T["clip"])),
    )
    res["primary_mean_rating"] = contrast(everything, mean_f)
    lo, hi = res["primary_mean_rating"]["ci95"]
    res["verdict"] = "B_BETTER" if lo > 0 else ("A_BETTER" if hi < 0 else "NO_RELIABLE_DIFFERENCE")
    res["share_ok_4_5"] = contrast(everything, ok_f)
    res["share_not_ok_1_2"] = contrast(everything, bad_f)
    res["by_language"] = {lg: contrast(T["lang"] == lg, mean_f) for lg in ("en", "zh")}
    res["by_action"] = {ac: contrast(T["act"] == ac, mean_f) for ac in ("SPEAK", "BACKCHANNEL")}
    res["by_language_action"] = {
        f"{lg}/{ac}": contrast((T["lang"] == lg) & (T["act"] == ac), mean_f)
        for lg in ("en", "zh")
        for ac in ("SPEAK", "BACKCHANNEL")
    }
    per_rater = {}
    for x in raters:
        m = T["rater"] == x
        per_rater[x] = round(float(T["y"][m & T["sysB"]].mean() - T["y"][m & ~T["sysB"]].mean()), 3)
    res["per_rater_B_minus_A"] = per_rater
    res["raters_rating_B_higher"] = int(sum(v > 0 for v in per_rater.values()))
    res["raters_rating_A_higher"] = int(sum(v < 0 for v in per_rater.values()))
    res["rater_mean_rating"] = {x: round(float(T["y"][T["rater"] == x].mean()), 2) for x in raters}
    res["rating_distribution"] = {
        s: {int(k): int(((T["y"] == k) & (T["sysB"] == (s == "B"))).sum()) for k in range(1, 6)} for s in ("A", "B")
    }
    F = load_table(select_answers(rows, first=True))
    res["sensitivity_first_answer_diff"] = round(float(F["y"][F["sysB"]].mean() - F["y"][~F["sysB"]].mean()), 4)
    res["agreement"] = {
        "all": agreement(T, everything),
        "en": agreement(T, T["lang"] == "en"),
        "zh": agreement(T, T["lang"] == "zh"),
    }

    clip_scores = {}
    for c, y, b, ac, lg, mt in zip(T["clip"], T["y"], T["sysB"], T["act"], T["lang"], T["meet"]):
        clip_scores.setdefault(c, [b, ac, lg, mt, []])[4].append(y)
    with open(a.out / "clip_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "system", "action", "lang", "meeting", "n_ratings", "mean_rating", "ratings"])
        for c, (b, ac, lg, mt, ys) in sorted(clip_scores.items()):
            w.writerow(
                [
                    c,
                    NAMES["sa" if b else "gb"],
                    ac,
                    lg,
                    mt,
                    len(ys),
                    round(float(np.mean(ys)), 3),
                    " ".join(str(int(v)) for v in ys),
                ]
            )
    (a.out / "analysis_result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    p = res["primary_mean_rating"]
    print(
        f"A = {NAMES['gb']}, B = {NAMES['sa']}: {res['n_ratings']} ratings, {res['n_clips']} clips, {res['n_raters']} raters, {res['n_meetings']} meetings"
    )
    print(
        f"mean rating A {p['A']} B {p['B']} B-A {p['diff']:+} [{p['ci95'][0]}, {p['ci95'][1]}]  verdict {res['verdict']}"
    )


if __name__ == "__main__":
    main()
