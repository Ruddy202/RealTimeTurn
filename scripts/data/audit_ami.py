#!/usr/bin/env python
import argparse
import importlib.util
import random
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rtt.paths import AMI_ROOT, RESULTS, audio_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_common as C  # noqa: E402

BEYOND_TOL = 0.5  # s a word may end after the audio before it counts
BEYOND_EXCLUDE_FRAC = 0.01  # exclude a meeting if more than 1% of its transcribed speech lies past the audio end
KNOWN_NO_HEADSET = {"IS1002a", "IS1005d", "IN1015"}  # documented AMI gaps
LETTERS = "ABCDE"


def parse_wget(path):
    """{meeting: set(file names)} requested by the AMI download script"""
    req = defaultdict(set)
    for line in open(path):
        m = re.search(r"-P\s+amicorpus/([^/\s]+)/audio\s+\S+/([^/\s]+\.wav)\s*$", line.strip())
        if m:
            req[m.group(1)].add(m.group(2))
    return req


def find_split_source(user_path):
    cands = [user_path] if user_path else []
    spec = importlib.util.find_spec("recipes")
    if spec and spec.submodule_search_locations:
        cands += [str(Path(p) / "AMI" / "ami_splits.py") for p in spec.submodule_search_locations]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def load_split(src, option="full_corpus"):
    """Standard AMI partition from SpeechBrain's recipe (meeting-group prefixes)"""
    if not src:
        return None, None
    spec = importlib.util.spec_from_file_location("ami_splits", src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tr, dv, te = m.get_AMI_split(option)
    lut = {}
    for name, lst in (("train", tr), ("dev", dv), ("eval", te)):
        for g in lst:
            lut[g] = name
    return lut, src


def split_of(meeting, lut):
    if lut is None:
        return "unknown"
    for key in (meeting, meeting[:-1]):
        if key in lut:
            return lut[key]
    return "unassigned"  # e.g. IB4005 is deliberately left out of the standard partition


def parse_meetings_xml(zf):
    root = ET.fromstring(zf.read("corpusResources/meetings.xml"))
    out = {}
    for m in root.iter("meeting"):
        out[m.get("observation")] = dict(
            type=m.get("type"),
            duration=float(m.get("duration") or "nan"),
            seen_type=m.get("seen_type"),
            speakers=[
                dict(
                    channel=int(s.get("channel")),
                    agent=s.get("nxt_agent"),
                    global_name=s.get("global_name"),
                    role=s.get("role"),
                )
                for s in m.iter("speaker")
            ],
        )
    return out


def parse_words(zf, meeting, letter, dur):
    """Timing statistics + intervals for one speaker's words file. Returns (stats, intervals) or (None, [])"""
    name = f"words/{meeting}.{letter}.words.xml"
    if name not in zf.namelist():
        return None, []
    root = ET.fromstring(zf.read(name))
    n_w = n_untimed = n_neg = n_nonmono = n_beyond = n_zero = 0
    other = Counter()
    iv, prev_start = [], -1.0
    for el in root:
        tag = el.tag.split("}")[-1]
        if tag != "w":
            other[tag] += 1
            continue
        if el.get("punc") == "true":
            continue
        n_w += 1
        s, e = el.get("starttime"), el.get("endtime")
        if s is None or e is None:
            n_untimed += 1
            continue
        s, e = float(s), float(e)
        if e < s:
            n_neg += 1
            continue
        if e == s:
            n_zero += 1
        if s < prev_start - 1e-6:
            n_nonmono += 1
        prev_start = max(prev_start, s)
        if e > dur + 0.5:
            n_beyond += 1
        if e > s:
            iv.append((s, e))
    return (
        dict(
            n_words=n_w,
            n_untimed=n_untimed,
            n_negative=n_neg,
            n_nonmonotonic=n_nonmono,
            n_beyond_audio=n_beyond,
            n_zero_dur=n_zero,
            other_elems=dict(other),
        ),
        iv,
    )


def parse_segments(zf, meeting, letter, dur):
    name = f"segments/{meeting}.{letter}.segments.xml"
    if name not in zf.namelist():
        return None, []
    root = ET.fromstring(zf.read(name))
    iv, bad, beyond = [], 0, 0
    for el in root:
        if el.tag.split("}")[-1] != "segment":
            continue
        s, e = el.get("transcriber_start"), el.get("transcriber_end")
        if s is None or e is None or float(e) <= float(s):
            bad += 1
            continue
        s, e = float(s), float(e)
        beyond += e > dur + 0.5
        iv.append((s, e))
    return dict(n_segments=len(iv), n_bad=bad, n_beyond_audio=int(beyond)), iv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami-dir", default=str(AMI_ROOT))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--split-source", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-crosstalk", type=int, default=5)
    a = ap.parse_args()
    ami = Path(a.ami_dir).resolve()
    out = Path(a.out_dir).resolve() if a.out_dir else RESULTS / "data_audit"
    out.mkdir(parents=True, exist_ok=True)
    assert out != ami and ami not in out.parents, "output directory must not be inside the dataset folder"

    corpus = ami / "amicorpus"
    wget = sorted(ami.glob("amiBuild-*.wget.sh"))
    zips = sorted(ami.glob("ami_public_manual_*.zip"))
    checks = {}  # check name -> (PASS/WARN/FAIL/not checked, detail)

    unzipped = any((ami / d).exists() for d in ("words", "segments", "corpusResources"))
    if not zips:
        print("FATAL: no ami_public_manual_*.zip found")
        sys.exit(1)
    zf = zipfile.ZipFile(zips[0])
    meet_xml = parse_meetings_xml(zf)
    print(f"annotations: {zips[0].name} (unzipped on disk: {unzipped}); meetings.xml has {len(meet_xml)} meetings")

    req = parse_wget(wget[0]) if wget else {}
    on_disk = {
        d.name: {p.name: p for p in (d / "audio").glob("*.wav")}
        for d in sorted(corpus.iterdir())
        if d.is_dir() and (d / "audio").is_dir()
    }
    missing, zero, small = [], [], []
    for m, files in req.items():
        for f in files:
            p = on_disk.get(m, {}).get(f)
            if p is None:
                missing.append(f"{m}/{f}")
            elif p.stat().st_size == 0:
                zero.append(f"{m}/{f}")
            elif p.stat().st_size < 1_000_000:
                small.append(f"{m}/{f} ({p.stat().st_size} B)")
    extra = [f"{m}/{f}" for m, fs in on_disk.items() for f in fs if f not in req.get(m, set())]
    meetings_no_dir = sorted(m for m in req if m not in on_disk)
    print(
        f"completeness: requested {sum(map(len, req.values()))} files / {len(req)} meetings; on disk {sum(map(len, on_disk.values()))} files / {len(on_disk)} meetings; missing {len(missing)}"
    )
    unexpected_missing_meet = [m for m in meetings_no_dir if m not in KNOWN_NO_HEADSET]
    checks["1 Completeness vs wget"] = (
        (
            "FAIL"
            if (missing or zero) and not set(missing) <= {f"{m}/{f}" for m in KNOWN_NO_HEADSET for f in req.get(m, [])}
            else ("WARN" if (missing or zero or small or extra) else "PASS")
        ),
        f"requested {sum(map(len, req.values()))} files in {len(req)} meetings; on disk {sum(map(len, on_disk.values()))} in {len(on_disk)}; missing {len(missing)}, zero-byte {len(zero)}, <1 MB {len(small)}, not-in-script {len(extra)}",
    )

    info = {}
    allf = [(m, f, p) for m, fs in on_disk.items() for f, p in fs.items()]
    for i, (m, f, p) in enumerate(allf):
        info[(m, f)] = C.audio_info(p)
        if i % 100 == 0:
            print(f"  headers {i}/{len(allf)}")
    fmt_issues = {k: C.format_issues(v, f"{k[0]}/{k[1]}") for k, v in info.items()}
    n_fmt = sum(1 for v in fmt_issues.values() if v)
    n_fail = sum(1 for v in info.values() if not v["ok"])
    checks["2 Audio headers (16 kHz mono PCM16)"] = (
        "FAIL" if n_fail else ("WARN" if n_fmt else "PASS"),
        f"{len(info)} WAVs checked; {n_fail} unreadable; {n_fmt} with format issues",
    )

    lut, split_src = load_split(find_split_source(a.split_source))
    lut_asr, _ = load_split(find_split_source(a.split_source), "full_corpus_asr")
    rows, exclusions = [], {}
    pooled_gaps, pooled_gaps_seg = [], []
    spk_count = Counter()
    timing_totals = Counter()
    mapping_problems, dur_mismatch, xml_dur_diff = [], [], []
    mapping_verification = {}
    per_meeting_ctx = {}
    for mi, m in enumerate(sorted(set(on_disk) | set(req))):
        issues, fatal = [], []
        files = on_disk.get(m, {})
        heads = {
            int(re.search(r"Headset-(\d+)\.wav$", f).group(1)): f for f in files if re.search(r"Headset-\d+\.wav$", f)
        }
        mix = [f for f in files if f.endswith("Mix-Headset.wav")]
        xm = meet_xml.get(m)
        if not files:
            fatal.append("no audio on disk" + (" (documented AMI gap)" if m in KNOWN_NO_HEADSET else ""))
        elif not heads:
            fatal.append("no headset audio" + (" (documented AMI gap)" if m in KNOWN_NO_HEADSET else ""))
        if xm is None:
            fatal.append("meeting missing from meetings.xml")
        for f in files:
            issues += fmt_issues.get((m, f), [])
        durs = {k: info[(m, f)]["dur"] for k, f in heads.items() if info[(m, f)]["ok"]}
        mix_ok = mix and info[(m, mix[0])]["ok"] and not info[(m, mix[0])].get("truncated")
        mix_dur = info[(m, mix[0])]["dur"] if mix_ok else None

        dur = mix_dur if mix_dur else (max(durs.values()) if durs else float("nan"))
        for f in files:
            if info[(m, f)].get("truncated"):
                fatal.append(f"{f} is truncated (partial download)")
        if durs and max(durs.values()) - min(durs.values()) > 1.0:
            issues.append(f"headset durations differ by {max(durs.values()) - min(durs.values()):.1f} s")
            dur_mismatch.append(m)
        short = [k for k, d in durs.items() if dur == dur and dur - d > 1.0]
        if short:
            fatal.append(
                f"headset(s) {short} shorter than the meeting ({', '.join(f'{durs[k]:.0f}s' for k in short)} vs {dur:.0f}s): partial download"
            )
        if xm and dur == dur and abs(xm["duration"] - dur) > 60:
            xml_dur_diff.append((m, round(xm["duration"], 1), round(dur, 1)))
        # speaker mapping: Headset-<N> <-> meetings.xml channel N <-> nxt_agent letter (words/segments file name)
        spk = []  # (letter, global_name, channel, wav relpath)
        unused, odd_letter = [], []
        if xm and heads:
            by_ch = {s_["channel"]: s_ for s_ in xm["speakers"]}
            if len(by_ch) != len(xm["speakers"]) or len({s_["agent"] for s_ in xm["speakers"]}) != len(xm["speakers"]):
                issues.append("duplicate channel or agent letter in meetings.xml")
                mapping_problems.append(m)
            for ch, f in sorted(heads.items()):
                s_ = by_ch.get(ch)
                if s_ is None:
                    unused.append(ch)
                    continue
                if s_["agent"] != LETTERS[ch]:
                    odd_letter.append(f"Headset-{ch}->{s_['agent']}")
                spk.append((s_["agent"], s_["global_name"], ch, "AMI_Dataset/" + files[f].relative_to(ami).as_posix()))
            gone = sorted(by_ch.keys() - heads.keys())
            if gone:
                fatal.append(f"meetings.xml lists channel(s) {gone} but Headset-{gone}.wav absent: incomplete download")
                mapping_problems.append(m)
            if unused:
                issues.append(f"Headset-{unused} has no participant in meetings.xml (spare headset, ignored)")
            if odd_letter:
                issues.append(
                    "agent letter != Headset index (" + ", ".join(odd_letter) + "); mapped via meetings.xml channel"
                )
        mapping_check_meetings = bool(unused or odd_letter)
        n_spk = len(spk)
        spk_count[n_spk] += 1
        # transcript timings
        iv_w, iv_s, w_stats = {}, {}, {}
        for letter, gname, ch, rel in spk:
            st, iv = parse_words(zf, m, letter, dur)
            if st is None:
                issues.append(f"no words file for speaker {letter}")
                continue
            w_stats[letter] = st
            iv_w[letter] = iv
            ss, ivs = parse_segments(zf, m, letter, dur)
            if ss is None:
                issues.append(f"no segments file for speaker {letter}")
            else:
                iv_s[letter] = ivs
                if ss["n_bad"] or ss["n_beyond_audio"]:
                    issues.append(f"{letter}: segments bad={ss['n_bad']} beyond-audio={ss['n_beyond_audio']}")
                timing_totals["segments_bad"] += ss["n_bad"]
                timing_totals["segments_beyond_audio"] += ss["n_beyond_audio"]
            timing_totals["words"] += st["n_words"]
            for k in ("n_untimed", "n_negative", "n_nonmonotonic", "n_beyond_audio", "n_zero_dur"):
                timing_totals[k] += st[k]
            if st["n_words"] and st["n_untimed"] / st["n_words"] > 0.02:
                issues.append(f"{letter}: {st['n_untimed'] / st['n_words']:.1%} words untimed")
            if st["n_negative"]:
                issues.append(f"{letter}: {st['n_negative']} negative-duration words")
            if st["n_nonmonotonic"]:
                issues.append(f"{letter}: {st['n_nonmonotonic']} non-monotonic word starts")
            if st["n_beyond_audio"]:
                issues.append(f"{letter}: {st['n_beyond_audio']} words end >0.5 s beyond audio")

        # speech time past the audio end is summed over all speakers. EXCLUDE if it exceeds BEYOND_EXCLUDE_FRAC of the

        speech_tot = sum(e - s_ for v in iv_w.values() for s_, e in v)
        beyond_s = sum(max(0.0, e - max(s_, dur)) for v in iv_w.values() for s_, e in v) if dur == dur else 0.0
        max_over = max([e for v in iv_w.values() for _, e in v] + [0.0]) - dur if dur == dur else 0.0
        if beyond_s > 0 and max_over > BEYOND_TOL:
            frac = beyond_s / speech_tot if speech_tot else 1.0
            if frac > BEYOND_EXCLUDE_FRAC:
                fatal.append(f"{beyond_s:.1f} s of transcribed speech ({frac:.1%}) lies past the audio end")
            else:
                issues.append(
                    f"{beyond_s:.2f} s of transcribed speech ({frac:.2%}) lies past the audio end (max overshoot {max_over:.1f} s); labels clipped to audio length"
                )
        mapping_ver = None
        if mapping_check_meetings and iv_w and not fatal:
            letter_ch = {l: ch for l, _, ch, _ in spk}
            res, spare = C.verify_mapping(
                {ch: files[f] for ch, f in heads.items()}, {letter_ch[l]: iv for l, iv in iv_w.items()}
            )
            bad = [ch for ch, r in res.items() if r["ok"] is False]
            mapping_ver = dict(
                per_channel={ch: dict(best_channel=r["best_channel"], ok=r["ok"]) for ch, r in res.items()},
                spare_median_db=spare,
            )
            if bad:
                fatal.append(
                    f"audio-energy check: channel(s) {bad} not loudest on their assigned headset: mapping unreliable"
                )
                mapping_problems.append(m)
            else:
                issues.append("mapping verified by audio energy (each speaker loudest on the assigned headset)")
            mapping_verification[m] = mapping_ver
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
        if iv_w and dur == dur:
            stats, gaps = C.meeting_stats(iv_w, dur)
            pooled_gaps += gaps
            sst, gaps_s = C.meeting_stats(iv_s, dur) if iv_s else (None, [])
            pooled_gaps_seg += gaps_s
            stats["overlap_ratio_segments"] = sst["overlap_ratio"] if sst else float("nan")
            if stats["speech_h"] == 0:
                fatal.append("no timed speech")
        per_meeting_ctx[m] = dict(
            iv_w=iv_w,
            wavs={l: audio_path(rel) for l, _, _, rel in spk},
            dur=dur,
            all_heads={ch: files[f] for ch, f in heads.items()},
            letter_ch={l: ch for l, _, ch, _ in spk},
            verify=mapping_check_meetings,
        )
        status = "EXCLUDE" if fatal else ("WARN" if issues else "OK")
        if fatal:
            exclusions[m] = "; ".join(fatal)
        rows.append(
            dict(
                id=m,
                corpus="AMI",
                language="en",
                split=split_of(m, lut),
                split_asr=split_of(m, lut_asr),
                meeting_type=(xm or {}).get("type"),
                n_speakers=n_spk,
                speaker_ids=";".join(f"{l}={g}" for l, g, _, _ in spk),
                wav_paths=";".join(r for _, _, _, r in spk),
                duration_s=round(dur, 2) if dur == dur else None,
                speech_h=round(stats["speech_h"], 4) if stats["speech_h"] == stats["speech_h"] else None,
                overlap_ratio=(
                    round(stats["overlap_ratio"], 4) if stats["overlap_ratio"] == stats["overlap_ratio"] else None
                ),
                beyond_audio_speech_s=round(beyond_s, 3),
                overlap_ratio_segments=(
                    round(stats.get("overlap_ratio_segments", float("nan")), 4)
                    if stats.get("overlap_ratio_segments", float("nan"))
                    == stats.get("overlap_ratio_segments", float("nan"))
                    else None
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
                meetings_xml_seen_type=(xm or {}).get("seen_type"),
                status=status,
                issues=" | ".join(fatal + issues),
            )
        )
        if mi % 20 == 0:
            print(f"  meetings {mi}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "ami_meetings.csv", index=False)

    n_spk_txt = ", ".join(f"{k} speakers: {v}" for k, v in sorted(spk_count.items()))
    checks["3 Speaker/channel mapping"] = (
        "FAIL" if mapping_problems else "PASS",
        f"{n_spk_txt}; mapping problems in {len(set(mapping_problems))} meetings",
    )
    tw = timing_totals["words"]
    bad_t = timing_totals["n_untimed"] + timing_totals["n_negative"] + timing_totals["n_beyond_audio"]
    checks["4 Transcript timings"] = (
        "WARN" if (bad_t or timing_totals["n_nonmonotonic"] or timing_totals["segments_bad"]) else "PASS",
        f"{tw} words; untimed {timing_totals['n_untimed']}, negative-dur {timing_totals['n_negative']}, non-monotonic {timing_totals['n_nonmonotonic']}, beyond audio {timing_totals['n_beyond_audio']}, zero-dur {timing_totals['n_zero_dur']}; segments bad {timing_totals['segments_bad']}, beyond audio {timing_totals['segments_beyond_audio']}",
    )
    checks["2b Headset duration consistency (<=1 s)"] = (
        "WARN" if dur_mismatch else "PASS",
        f"{len(dur_mismatch)} meetings differ by >1 s: {dur_mismatch[:10]}",
    )
    checks["5 Split assignment"] = (
        "not checked" if lut is None else "PASS" if (df.split == "unassigned").sum() == 0 else "WARN",
        (
            "no offline split list found"
            if lut is None
            else f"source: {split_src} (full_corpus); counts {df.split.value_counts().to_dict()}"
        ),
    )
    checks["1b meetings.xml duration vs Mix WAV (>60 s)"] = (
        "WARN" if xml_dur_diff else "PASS",
        f"{len(xml_dur_diff)} meetings differ: {xml_dur_diff[:8]}",
    )

    ok_meetings = sorted(df[(df.status != "EXCLUDE") & (df.n_speakers >= 2)].id)
    sample = random.Random(a.seed).sample(ok_meetings, min(a.n_crosstalk, len(ok_meetings)))
    ct = {}
    for m in sample:
        print(f"  crosstalk {m}")
        ctx = per_meeting_ctx[m]
        ct[m] = C.crosstalk(ctx["wavs"], ctx["iv_w"])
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

    pg, ps = np.array([g for g in pooled_gaps if g >= 0]), np.array([g for g in pooled_gaps_seg if g >= 0])
    pct = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (10, 50, 90)} if len(x) else {}
    ok_df = df[df.status != "EXCLUDE"]
    summary = dict(
        ami_dir="AMI_Dataset",
        annotations_zip=zips[0].name,
        annotations_unzipped_on_disk=unzipped,
        split_source=split_src,
        checks={k: dict(status=v[0], detail=v[1]) for k, v in checks.items()},
        meetings_total=len(df),
        meetings_by_status=df.status.value_counts().to_dict(),
        meetings_by_split=df.split.value_counts().to_dict(),
        speakers_per_meeting=dict(spk_count),
        hours_by_split={k: round(float(v), 2) for k, v in ok_df.groupby("split").duration_s.sum().div(3600).items()},
        speech_hours_by_split={k: round(float(v), 2) for k, v in ok_df.groupby("split").speech_h.sum().items()},
        total_hours=round(float(ok_df.duration_s.sum() / 3600), 2),
        total_speech_hours=round(float(ok_df.speech_h.sum()), 2),
        overlap_ratio_median_over_meetings=float(ok_df.overlap_ratio.median()),
        overlap_ratio_segments_median=float(ok_df.overlap_ratio_segments.median()),
        silence_frac_median=float(ok_df.silence_frac.median()),
        gaps_word_level_pooled=dict(
            n=int(len(pg)),
            frac_overlap_starts=float(np.mean(np.array(pooled_gaps) < 0)) if pooled_gaps else None,
            **pct(pg),
            frac_le_500ms=float((pg <= 0.5).mean()) if len(pg) else None,
        ),
        gaps_segment_level_pooled=dict(
            n=int(len(ps)), **pct(ps), frac_le_500ms=float((ps <= 0.5).mean()) if len(ps) else None
        ),
        mapping_verification=mapping_verification,
        crosstalk=ct,
        timing_totals=dict(timing_totals),
        missing_files=missing,
        zero_byte_files=zero,
        small_files=small,
        files_not_in_wget=extra,
        meetings_in_wget_not_on_disk=meetings_no_dir,
        unexpected_missing_meetings=unexpected_missing_meet,
        known_no_headset=sorted(KNOWN_NO_HEADSET),
    )
    C.dump_json(summary, out / "summary_ami.json")
    C.update_exclusions(out / "exclusions.json", "AMI", exclusions)
    print("\n=== AMI checks ===")
    for k, v in checks.items():
        print(f"{v[0]:12s} {k}: {v[1]}")
    print("statuses:", df.status.value_counts().to_dict(), "| splits:", df.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
