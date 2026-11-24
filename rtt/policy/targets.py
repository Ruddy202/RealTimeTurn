import re, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from rtt.paths import AMI_ROOT, audio_path

ROOT = Path(__file__).resolve().parents[2]
STEP, A_STEPS, FPS = 0.1, 5, 50
WAIT, BC, SPEAK, SPEAK_OV, MASK = 0, 1, 2, 3, -1
HIGH, MED, NONE = 2, 1, 0
# evidence codes
EV = {
    0: "none",
    1: "wait_clear",
    2: "speak_clean",
    3: "speak_medium",
    4: "bc_native_ami",
    5: "bc_timing_only_ami",
    6: "bc_lexicon_ali",
    7: "bc_native_only_ami",
    8: "overlap_shift",
    9: "bc_timing_only_no_native_da",
    20: "mask_x_speaking",
    21: "mask_unexplained_onset",
    22: "mask_bc_like_shift",
    23: "mask_ami_bc_disagree",
    24: "mask_ali_short_nonlexical",
    25: "mask_ali_long_or_no_text",
    26: "mask_speak_short",
    27: "mask_speak_is_native_bck",
    28: "mask_wait_near_onset",
    29: "mask_wait_x_recent",
}

# answer-like words (可以, 对吧, 是吗) are deliberately NOT in it: they are ambiguous and stay MASKED.
ACK_RE = re.compile(r"^(嗯+|嗯[，,]?(对|嗯|是)|对+|对[呀啊]|对[，,]对|是+|是的|是啊|行|好|好的|哦+|ok)$", re.I)
PUNCT = re.compile(r"[。，,！？!?、…\s\.]+")
_zip = None


def ami_zip():
    global _zip
    if _zip is None:
        _zip = zipfile.ZipFile(AMI_ROOT / "ami_public_manual_1.6.2.zip")
    return _zip


def ami_da_types():
    root = ET.fromstring(ami_zip().read("ontologies/da-types.xml"))
    return {el.get("{http://nite.sourceforge.net/}id"): el.get("name") for el in root.iter() if el.get("name")}


def ami_words(meeting, key):
    root = ET.fromstring(ami_zip().read(f"words/{meeting}.{key}.words.xml"))
    out = {}
    for el in root:
        if el.tag.split("}")[-1] != "w":
            continue
        i = int(re.search(r"words(\d+)$", el.get("{http://nite.sourceforge.net/}id")).group(1))
        s, e = el.get("starttime"), el.get("endtime")
        out[i] = (
            None if s is None else float(s),
            None if e is None else float(e),
            el.get("punc") == "true",
            (el.text or "").strip(),
        )
    return out


def ami_has_da(meeting, key):
    return f"dialogueActs/{meeting}.{key}.dialog-act.xml" in set(ami_zip().namelist())


def ami_dialogue_acts(meeting, key, types=None):
    types = types or ami_da_types()
    W = ami_words(meeting, key)
    out = []
    root = ET.fromstring(ami_zip().read(f"dialogueActs/{meeting}.{key}.dialog-act.xml"))
    for d in root:
        if d.tag.split("}")[-1] != "dact":
            continue
        ptr = [c for c in d if c.tag.endswith("pointer")]
        ch = [c for c in d if c.tag.endswith("child")]
        if not ptr or not ch:
            continue
        m = re.search(r"#id\((.+?)\)", ptr[0].get("href"))
        name = types.get(m.group(1), "?") if m else "?"
        m = re.search(r"words(\d+)\)(?:\.\.id\(.+?words(\d+)\))?", ch[0].get("href"))
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        ws = [W[i] for i in range(a, b + 1) if i in W and W[i][0] is not None and W[i][1] is not None and not W[i][2]]
        if ws:
            out.append((min(w[0] for w in ws), max(w[1] for w in ws), name, len(ws)))
    return out


def ali_intervals(wav_paths, keys):
    """{speaker key: [(start, end, text)]} from the AliMeeting TextGrids (non-empty intervals)"""
    import sys

    sys.path.insert(0, str(ROOT / "scripts/data"))
    from audit_alimeeting import parse_textgrid

    out = {}
    for w, k in zip(wav_paths, keys):
        p = audio_path(w)
        tg = p.parent.parent / "textgrid_dir" / (p.stem + ".TextGrid")
        _, iv, _ = parse_textgrid(tg)
        out[str(k)] = [(a, b, t.strip()) for a, b, t in iv if t.strip()]
    return out


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def classify_onset(corpus, ev, f, run_len_s, das, ali_iv, va, x, xid_key):
    t0 = f / FPS
    if ev is None:
        return MASK, NONE, 21
    et = ev.event_type
    if et == "OVERLAP_SHIFT":
        return SPEAK_OV, MED, 8
    if et == "BACKCHANNEL":
        t1 = t0 + float(ev.next_run_s)
        if corpus == "ami" and das is None:
            return BC, MED, 9  # this AMI meeting has no native dialogue-act file: timing evidence only
        if corpus == "ami":
            hit = [d for d in das if _overlap(d[0], d[1], t0, t1) > 0 or abs(d[0] - t0) <= 0.3]
            if any(
                d[2] == "bck" and (_overlap(d[0], d[1], t0, t1) >= 0.3 * (t1 - t0) or abs(d[0] - t0) <= 0.3)
                for d in hit
            ):
                return BC, HIGH, 4
            if any(d[2] != "bck" and _overlap(d[0], d[1], t0, t1) >= 0.5 * (t1 - t0) for d in hit):
                return MASK, NONE, 23
            return BC, MED, 5
        txt = " ".join(t for a, b, t in ali_iv if _overlap(a, b, t0, t1) > 0)
        if not txt:
            return MASK, NONE, 25
        s = PUNCT.sub("", txt)
        if ACK_RE.match(txt.replace("。", "").strip()) or ACK_RE.match(s):
            return BC, HIGH, 6
        return (MASK, NONE, 24) if len(s) <= 4 else (MASK, NONE, 25)
    if et == "PAUSE" and ev.outcome == "SHIFT":
        if ev.bc_like:
            return MASK, NONE, 22
        if corpus == "ami" and das is not None and any(d[2] == "bck" and abs(d[0] - t0) <= 0.3 for d in das):
            return MASK, NONE, 27
        off = float(ev.offset)
        if float(ev.next_run_s) >= 1.0 and 0.0 <= off <= 1.0:
            return SPEAK, HIGH, 2
        if float(ev.next_run_s) >= 0.6:
            return SPEAK, MED, 3
        return MASK, NONE, 26
    return MASK, NONE, 21


def agent_targets(va, corpus, ev_x, x, das_x, ali_x, old_code):
    """Tick-level targets for agent x"""
    K, n = va.shape
    S = n // 5 - A_STEPS
    a = va[x]
    starts = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    by_f = {}
    for r in ev_x.itertuples():
        if np.isfinite(r.next_start) and (
            r.event_type in ("BACKCHANNEL", "OVERLAP_SHIFT") or (r.event_type == "PAUSE" and r.outcome == "SHIFT")
        ):
            by_f[int(round(r.next_start * FPS))] = r
    runs_end = {}
    d = np.diff(np.r_[0, a.astype(np.int8), 0])
    rs, re_ = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s_, e_ in zip(rs, re_):
        runs_end[int(s_)] = int(e_)
    on4 = {}
    oldc = {}
    for f in starts:
        f = int(f)
        r = by_f.get(f)
        oldc[f] = old_code(r) if r is not None else MASK
        on4[f] = classify_onset(corpus, r, f, (runs_end.get(f, f) - f) / FPS, das_x, ali_x, va, x, None)

    if corpus == "ami" and das_x is not None:
        for s_, e_, nm, nw in das_x:
            if nm != "bck":
                continue
            f = int(round(s_ * FPS))
            cand = [g for g in on4 if abs(g - f) <= 15 and on4[g][2] == 21]
            if cand:
                g = min(cand, key=lambda q: abs(q - f))
                others = np.delete(va, x, 0).any(0)
                ctx = bool(others[max(g - 25, 0) : g + 1].any())
                on4[g] = (BC, HIGH if ctx else MED, 7)
    y_old = np.zeros(S, np.int8)
    y4 = np.zeros(S, np.int8)
    conf = np.zeros(S, np.int8)
    evid = np.zeros(S, np.int8)
    lab = {f: oldc[f] for f in oldc}
    sf = np.array(sorted(on4)) if on4 else np.zeros(0, int)
    for k in range(S):
        f0 = 5 * (k + 1)
        if a[f0 - 1]:
            y_old[k] = MASK
            y4[k] = MASK
            evid[k] = 20
            continue
        j = np.searchsorted(sf, f0)
        jn = np.searchsorted(sf, f0 + 5 * A_STEPS)
        if jn > j:
            f = int(sf[j])
            y_old[k] = lab[f]
            c, cf, ev = on4[f]
            y4[k], conf[k], evid[k] = c, cf, ev
        else:
            y_old[k] = WAIT
            near = (j < len(sf)) and sf[j] < f0 + 75  # any X onset within (t+0.5 s, t+1.5 s]
            recent = bool(a[max(f0 - 25, 0) : f0].any())  # X spoke within the last 0.5 s
            if near:
                y4[k], evid[k] = MASK, 28
            elif recent:
                y4[k], evid[k] = MASK, 29
            else:
                y4[k], conf[k], evid[k] = WAIT, HIGH, 1
    return y_old, y4, conf, evid
