#!/usr/bin/env python
import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rtt.paths import ALIMEETING_ROOT, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_common as C  # noqa: E402

OFFICIAL_MEETINGS = {"train": 212, "eval": 8, "test": 20}
OFFICIAL_HOURS = {"train": 104.75, "eval": 4.0, "test": 10.0}
STEM = re.compile(r"^(R\d+_M\d+)_([FMN])_(SPK\d+)$")
INTERVAL = re.compile(r'xmin\s*=\s*([-\d.eE+]+)\s*\n\s*xmax\s*=\s*([-\d.eE+]+)\s*\n\s*text\s*=\s*"((?:[^"]|"")*)"')
HEAD = re.compile(r"xmax\s*=\s*([-\d.eE+]+)\s*\n\s*tiers\?")


def parse_textgrid(path):
    """(tier_xmax, [(start, end, text)], n_tiers). Minimal long-format TextGrid parser (no extra package needed)"""
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    h = HEAD.search(t)
    n_tiers = len(re.findall(r'class\s*=\s*"IntervalTier"', t))
    first_tier = t.find("item [1]")
    body = t[first_tier:] if first_tier >= 0 else t
    iv = [(float(a), float(b), x.replace('""', '"')) for a, b, x in INTERVAL.findall(body)]
    return (float(h.group(1)) if h else None), iv, n_tiers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ali-dir", default=str(ALIMEETING_ROOT))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-crosstalk", type=int, default=5)
    a = ap.parse_args()
    ali = Path(a.ali_dir).resolve()
    out = Path(a.out_dir).resolve() if a.out_dir else RESULTS / "data_audit"
    out.mkdir(parents=True, exist_ok=True)
    assert out != ali and ali not in out.parents, "output directory must not be inside the dataset folder"

    layout = {
        "train": ali / "Train_Ali_near",
        "eval": ali / "Eval_Ali" / "Eval_Ali_near",
        "test": ali / "Test_Ali" / "Test_Ali_near",
    }
    far = {
        k: p
        for k, p in (("eval", ali / "Eval_Ali" / "Eval_Ali_far"), ("test", ali / "Test_Ali" / "Test_Ali_far"))
        if p.exists()
    }
    checks = {}

    tars = sorted(str(p.relative_to(ali)) for p in ali.rglob("*.tar*"))
    missing_dirs = [
        str(p) for p in layout.values() if not (p / "audio_dir").is_dir() or not (p / "textgrid_dir").is_dir()
    ]
    checks["1 Extraction / layout"] = (
        "FAIL" if missing_dirs else ("WARN" if tars else "PASS"),
        f"leftover archives: {tars or 'none'}; missing audio_dir/textgrid_dir: {missing_dirs or 'none'}; far-field folders present (out of scope): {sorted(far) or 'none'}",
    )

    by_meeting = defaultdict(dict)  # (split, meeting) -> {stem: dict(wav=, tg=)}
    unpaired, bad_names = [], []
    n_wav = n_tg = 0
    for split, d in layout.items():
        wavs = {p.stem: p for p in (d / "audio_dir").glob("*.wav")}
        tgs = {p.stem: p for p in (d / "textgrid_dir").glob("*.TextGrid")}
        n_wav += len(wavs)
        n_tg += len(tgs)
        for stem in sorted(wavs.keys() | tgs.keys()):
            mm = STEM.match(stem)
            if not mm:
                bad_names.append(f"{split}/{stem}")
                continue
            if stem not in wavs or stem not in tgs:
                unpaired.append(f"{split}/{stem}: {'no WAV' if stem not in wavs else 'no TextGrid'}")
            by_meeting[(split, mm.group(1))][stem] = dict(
                wav=wavs.get(stem), tg=tgs.get(stem), gender=mm.group(2), spk=mm.group(3)
            )
    counts = Counter(s for s, _ in by_meeting)
    spk_hist = Counter(len(v) for v in by_meeting.values())
    checks["2 Meeting counts"] = (
        "PASS" if all(counts[k] == v for k, v in OFFICIAL_MEETINGS.items()) else "WARN",
        f"meetings per split {dict(counts)} (official {OFFICIAL_MEETINGS}); {n_wav} WAV, {n_tg} TextGrid",
    )
    checks["2b Speakers per meeting (2-4)"] = (
        "PASS" if all(2 <= k <= 4 for k in spk_hist) else "WARN",
        f"histogram {dict(sorted(spk_hist.items()))}",
    )
    checks["3 WAV/TextGrid pairing"] = (
        "FAIL" if unpaired or bad_names else "PASS",
        f"unpaired: {len(unpaired)} {unpaired[:5]}; unparseable names: {bad_names[:5]}",
    )

    rows, exclusions, ctx = [], {}, {}
    fmt_bad = unreadable = 0
    tg_empty = tg_overlap = tg_beyond = tg_xmax = tg_multi = 0
    pooled_gaps, speaker_speech, xmax_gap = [], [], []
    total_wav_hours = Counter()
    for i, ((split, mt), spks) in enumerate(sorted(by_meeting.items())):
        issues, fatal = [], []
        infos = {s: C.audio_info(v["wav"]) for s, v in spks.items() if v["wav"]}
        for s, inf in infos.items():
            fi = C.format_issues(inf, s)
            if not inf["ok"]:
                unreadable += 1
            elif fi:
                fmt_bad += 1
            issues += fi
        durs = {s: inf["dur"] for s, inf in infos.items() if inf["ok"]}
        dur = max(durs.values()) if durs else float("nan")
        if durs and max(durs.values()) - min(durs.values()) > 1.0:
            issues.append(f"speaker WAV durations differ by {max(durs.values()) - min(durs.values()):.1f} s")
        ivs = {}
        for s, v in spks.items():
            if not v["tg"]:
                continue
            xmax, iv, ntier = parse_textgrid(v["tg"])
            if ntier != 1:
                tg_multi += 1
                issues.append(f"{s}: {ntier} tiers (expected 1)")
            ne = [(x, y) for x, y, t in iv if t.strip()]
            if not ne:
                tg_empty += 1
                issues.append(f"{s}: no non-empty intervals")
            srt = sorted(ne)
            ov = sum(1 for p_, c_ in zip(srt, srt[1:]) if c_[0] < p_[1] - 1e-3)
            if ov:
                tg_overlap += 1
                issues.append(f"{s}: {ov} overlapping intervals within speaker")
            if s in durs and ne and max(e for _, e in ne) > durs[s] + 0.5:
                tg_beyond += 1
                issues.append(f"{s}: transcript ends {max(e for _, e in ne) - durs[s]:.1f} s beyond the audio")
            if s in durs and xmax is not None:
                xmax_gap.append(
                    durs[s] - xmax
                )  # TextGrid normally stops at the last utterance, i.e. before the audio ends
                if xmax > durs[s] + 1.0:
                    tg_xmax += 1
                    issues.append(f"{s}: TextGrid xmax {xmax:.1f}s is beyond the audio ({durs[s]:.1f}s)")
            ivs[s] = ne
            speaker_speech.append(C.merge(ne))
        if not infos or any(not v["wav"] or not v["tg"] for v in spks.values()):
            fatal.append("unpaired WAV/TextGrid")
        if any(not inf["ok"] for inf in infos.values()):
            fatal.append("unreadable WAV")
        if any(inf.get("truncated") for inf in infos.values()):
            fatal.append("truncated WAV")
        if len(spks) < 2:
            fatal.append(f"only {len(spks)} speaker(s)")
        if len(spks) > 4:
            issues.append(f"{len(spks)} speakers (expected 2-4)")

        speech_tot = sum(e - s_ for v in ivs.values() for s_, e in v)
        beyond_s = sum(max(0.0, e - max(s_, dur)) for v in ivs.values() for s_, e in v) if dur == dur else 0.0
        max_over = max([e for v in ivs.values() for _, e in v] + [0.0]) - dur if dur == dur else 0.0
        if beyond_s > 0 and max_over > 0.5:
            frac = beyond_s / speech_tot if speech_tot else 1.0
            (fatal if frac > 0.01 else issues).append(
                f"{beyond_s:.2f} s of transcribed speech ({frac:.2%}) lies past the audio end"
            )
        stats = dict(
            speech_h=float("nan"),
            overlap_ratio=float("nan"),
            silence_frac=float("nan"),
            n_changes=0,
            gap_median=float("nan"),
            gap_p10=float("nan"),
            gap_p90=float("nan"),
            frac_overlap_starts=float("nan"),
        )
        if ivs and dur == dur:
            stats, gaps = C.meeting_stats(ivs, dur)
            pooled_gaps += gaps
            if stats["speech_h"] == 0:
                fatal.append("no transcribed speech")
        for s, inf in infos.items():
            if inf["ok"]:
                total_wav_hours[split] += inf["dur"] / 3600
        spk_order = sorted(spks)
        ctx[(split, mt)] = dict(iv=ivs, wavs={s: spks[s]["wav"] for s in spk_order if spks[s]["wav"]})
        status = "EXCLUDE" if fatal else ("WARN" if issues else "OK")
        mid = f"{mt}"
        if fatal:
            exclusions[f"{split}/{mid}"] = "; ".join(fatal)
        rows.append(
            dict(
                id=mid,
                corpus="AliMeeting",
                language="zh",
                split=split,
                meeting_type="near-field",
                n_speakers=len(spks),
                speaker_ids=";".join(f"{spks[s]['spk']}({spks[s]['gender']})" for s in spk_order),
                wav_paths=";".join(
                    "AliMeeting_Dataset/" + spks[s]["wav"].relative_to(ali).as_posix()
                    for s in spk_order
                    if spks[s]["wav"]
                ),
                duration_s=round(dur, 2) if dur == dur else None,
                beyond_audio_speech_s=round(beyond_s, 3),
                speech_h=round(stats["speech_h"], 4) if stats["speech_h"] == stats["speech_h"] else None,
                overlap_ratio=(
                    round(stats["overlap_ratio"], 4) if stats["overlap_ratio"] == stats["overlap_ratio"] else None
                ),
                silence_frac=(
                    round(stats["silence_frac"], 4) if stats["silence_frac"] == stats["silence_frac"] else None
                ),
                n_changes=stats["n_changes"],
                gap_median_s=round(stats["gap_median"], 3),
                gap_p10_s=round(stats["gap_p10"], 3),
                gap_p90_s=round(stats["gap_p90"], 3),
                frac_overlap_starts=(
                    round(stats["frac_overlap_starts"], 3)
                    if stats["frac_overlap_starts"] == stats["frac_overlap_starts"]
                    else None
                ),
                status=status,
                issues=" | ".join(fatal + issues),
            )
        )
        if i % 30 == 0:
            print(f"  meetings {i}/{len(by_meeting)}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "alimeeting_meetings.csv", index=False)

    checks["4 Audio headers (16 kHz mono PCM16)"] = (
        "FAIL" if unreadable else ("WARN" if fmt_bad else "PASS"),
        f"{n_wav} WAVs; {unreadable} unreadable; {fmt_bad} with format issues",
    )
    checks["5 Transcript timings"] = (
        "WARN" if (tg_empty or tg_overlap or tg_beyond or tg_xmax or tg_multi) else "PASS",
        f"{n_tg} TextGrids; empty {tg_empty}; with within-speaker overlaps {tg_overlap}; beyond audio {tg_beyond}; xmax beyond audio {tg_xmax}; audio minus TextGrid xmax median {np.median(xmax_gap):.1f} s (min {np.min(xmax_gap):.1f}, max {np.max(xmax_gap):.1f}); multi-tier {tg_multi}",
    )

    ok_keys = sorted((s, m) for (s, m), g in zip(zip(df.split, df.id), df.status) if g != "EXCLUDE")
    sample = random.Random(a.seed).sample(ok_keys, min(a.n_crosstalk, len(ok_keys)))
    ct = {}
    for k in sample:
        print("  crosstalk", k)
        c = ctx[k]
        ct[f"{k[0]}/{k[1]}"] = C.crosstalk(c["wavs"], c["iv"])
    seps = [v["separation_db"] for r in ct.values() for v in r.values() if v["separation_db"] is not None]
    low = [
        (m, l, round(v["separation_db"], 1))
        for m, r in ct.items()
        for l, v in r.items()
        if v["separation_db"] is not None and v["separation_db"] < 10
    ]
    checks["Crosstalk spot check (5 meetings)"] = (
        "not checked" if not seps else ("WARN" if low else "PASS"),
        (
            f"separation dB per channel: median {np.median(seps):.1f}, min {np.min(seps):.1f}, max {np.max(seps):.1f}; {len(low)} channels < 10 dB"
            if seps
            else "no usable frames"
        ),
    )

    ok = df[df.status != "EXCLUDE"]
    pg = np.array([g for g in pooled_gaps if g >= 0])
    pct = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (10, 50, 90)} if len(x) else {}
    meeting_hours = {k: round(float(v), 2) for k, v in df.groupby("split").duration_s.sum().div(3600).items()}
    summary = dict(
        ali_dir="AliMeeting_Dataset",
        layout={k: str(p.relative_to(ali)) for k, p in layout.items()},
        far_field_present=sorted(far),
        leftover_archives=tars,
        checks={k: dict(status=v[0], detail=v[1]) for k, v in checks.items()},
        meetings_by_split=dict(counts),
        meetings_by_status=df.status.value_counts().to_dict(),
        speakers_per_meeting=dict(spk_hist),
        meeting_hours_by_split=meeting_hours,
        speaker_wav_hours_by_split={k: round(float(v), 2) for k, v in total_wav_hours.items()},
        official_hours=OFFICIAL_HOURS,
        speech_hours_by_split={k: round(float(v), 2) for k, v in ok.groupby("split").speech_h.sum().items()},
        overlap_ratio_median_over_meetings=float(ok.overlap_ratio.median()),
        silence_frac_median=float(ok.silence_frac.median()),
        gaps_pooled=dict(
            n=int(len(pg)),
            frac_overlap_starts=float(np.mean(np.array(pooled_gaps) < 0)) if pooled_gaps else None,
            **pct(pg),
            frac_le_500ms=float((pg <= 0.5).mean()) if len(pg) else None,
        ),
        crosstalk=ct,
        unpaired=unpaired,
        bad_names=bad_names,
    )
    C.dump_json(summary, out / "summary_alimeeting.json")
    C.update_exclusions(out / "exclusions.json", "AliMeeting", exclusions)
    print("\n=== AliMeeting checks ===")
    for k, v in checks.items():
        print(f"{v[0]:12s} {k}: {v[1]}")
    print(
        "statuses:",
        df.status.value_counts().to_dict(),
        "| meeting hours:",
        meeting_hours,
        "| speaker-wav hours:",
        {k: round(v, 1) for k, v in total_wav_hours.items()},
    )


if __name__ == "__main__":
    main()
