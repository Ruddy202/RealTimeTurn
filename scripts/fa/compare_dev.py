#!/usr/bin/env python
import json, sys
from pathlib import Path
import numpy as np, torch
from rtt.paths import MODELS, RESULTS

import ablation as L  # noqa
from rtt.eval.metrics import pooled  # noqa
from rtt.models.tcn import TCN  # noqa


def load(path):
    m = TCN().to(L.dev)
    m.load_state_dict(torch.load(path, map_location=L.dev))
    m.eval()
    return m


def metrics(stats):
    p = pooled(stats)
    return dict(
        onset=L.onset_ap(stats),
        auroc200=p["shift_hold_auroc_200ms"],
        auprc=p["auprc"],
        top1_500=p["next_speaker_top1_500ms"],
    )


def main():
    global S, c, data, idx, k, macro, per, point
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    data = L.load_dev()
    models = {"reference": load(MODELS / "fa/fa_reference/best.pt"), "long": load(MODELS / "fa/fa_long/best.pt")}
    S = {
        n: {
            c: [L.meeting_stats(d, L.predict(m, d["x"], [], 0)) for d in data if d["corpus"] == c]
            for c in ("ami", "alimeeting")
        }
        for n, m in models.items()
    }
    point = {n: {c: metrics(S[n][c]) for c in S[n]} for n in S}
    macro = {n: {k: float(np.mean([point[n][c][k] for c in point[n]])) for k in point[n]["ami"]} for n in S}
    bce = {
        "reference": json.load(open(MODELS / "fa/fa_reference/train_log.json"))["best_dev_bce"],
        "long": json.load(open(MODELS / "fa/fa_long/train_log.json"))["best_dev_bce"],
    }
    rng = np.random.default_rng(0)
    B = 1000
    diffs = {k: [] for k in ("onset", "auroc200", "auprc", "top1_500")}
    for _ in range(B):
        per = {}
        for c in ("ami", "alimeeting"):
            idx = rng.integers(0, len(S["reference"][c]), len(S["reference"][c]))
            per[c] = [metrics([S[n][c][i] for i in idx]) for n in ("long", "reference")]
        for k in diffs:
            diffs[k].append(np.mean([per[c][0][k] - per[c][1][k] for c in per]))
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items()}
    rule = dict(
        bce_lower=bce["long"] < bce["reference"],
        onset_higher=macro["long"]["onset"] > macro["reference"]["onset"],
        auroc_higher=macro["long"]["auroc200"] > macro["reference"]["auroc200"],
    )
    adopt = all(rule.values())
    out = dict(
        point=point,
        macro=macro,
        dev_bce=bce,
        diff_macro={k: macro["long"][k] - macro["reference"][k] for k in macro["long"]},
        diff_ci95_paired=ci,
        rule=rule,
        adopt_long=bool(adopt),
        final_model="fa_long" if adopt else "fa_reference",
    )
    (RESULTS / "fa").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "fa/dev_comparison.json", "w"), indent=1)
    f = lambda x: f"{x:.4f}"
    lines = [
        "# Dev comparison: frozen reference vs longer run (24000 iterations)",
        "",
        "Development split only.",
        "",
        "| metric (macro over AMI and AliMeeting) | reference | long | difference | paired 95% CI of the difference |",
        "|---|---|---|---|---|",
        f"| dev BCE (checkpoint selection loss) | {f(bce['reference'])} | {f(bce['long'])} | {f(bce['long'] - bce['reference'])} | not computed |",
    ]
    for k, n in (
        ("onset", "onset AUPRC"),
        ("auroc200", "shift/hold AUROC@200"),
        ("auprc", "AUPRC"),
        ("top1_500", "next-speaker top-1@500"),
    ):
        lines.append(
            f"| {n} | {f(macro['reference'][k])} | {f(macro['long'][k])} | {f(macro['long'][k] - macro['reference'][k])} | [{ci[k][0]:+.4f}, {ci[k][1]:+.4f}] |"
        )
    lines += [
        "",
        "Per corpus (reference -> long): "
        + "; ".join(
            f"{c}: onset {point['reference'][c]['onset']:.3f}->{point['long'][c]['onset']:.3f}, AUROC@200 {point['reference'][c]['auroc200']:.3f}->{point['long'][c]['auroc200']:.3f}"
            for c in ("ami", "alimeeting")
        ),
        "",
        f"Rule checks: BCE lower = {rule['bce_lower']}, onset AUPRC higher = {rule['onset_higher']}, AUROC@200 higher = {rule['auroc_higher']}.",
        f"**Decision: final model = `{out['final_model']}`.**",
        "",
        "A difference whose paired CI includes 0 is not distinguishable from noise even when the rule (point estimates) selects the longer run.",
    ]
    (RESULTS / "fa/DEV_COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
