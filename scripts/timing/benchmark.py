#!/usr/bin/env python
import argparse, json, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
from rtt.paths import RESULTS

from rtt.live.engine import LiveEngine
from rtt.live.sources import ReplaySource, load_wavs, manifest_wavs


def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


import torch


def stats(v):
    v = np.asarray(v, float)
    return dict(
        median=round(float(np.median(v)), 2),
        p95=round(float(np.percentile(v, 95)), 2),
        p99=round(float(np.percentile(v, 99)), 2),
        max=round(float(v.max()), 2),
        mean=round(float(v.mean()), 2),
    )


def main():
    global a, run
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--dur", type=float, default=300.0)
    ap.add_argument("--meetings", nargs="+", default=["ami:ES2003a", "alimeeting:R8001_M8004"])
    ap.add_argument("--out", type=Path, default=RESULTS / "timing")
    a = ap.parse_args()
    cpu = (
        sh("sysctl -n machdep.cpu.brand_string") or sh("lscpu | sed -n 's/^Model name:[ ]*//p'") or platform.processor()
    )
    mem = sh("sysctl -n hw.memsize") or sh("grep MemTotal /proc/meminfo | awk '{printf \"%.0f\", $2*1024}'")
    hw = dict(
        label=a.label,
        cpu=cpu,
        logical_cores=__import__("os").cpu_count(),
        ram_gb=round(int(mem) / 2**30, 1) if mem.isdigit() else None,
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        torch_threads=torch.get_num_threads(),
    )
    print(json.dumps(hw))
    a.out.mkdir(parents=True, exist_ok=True)
    eng = LiveEngine()
    hw["torch_threads_after_engine_init"] = torch.get_num_threads()
    res = dict(hardware=hw, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), dur_s=a.dur, runs=[])
    for m in a.meetings:
        paths, spk = manifest_wavs(m)
        x = load_wavs(paths, 0.0, a.dur)
        K = x.shape[0]
        eng.reset(K)
        src = ReplaySource(x, pace=True)
        lat, s1, ct, fires = [], [], [], 0
        print(f"{m}: K={K}, {x.shape[1] / 16000:.0f} s, running in real time ...", flush=True)
        for k, chunk, avail, info in src:
            r = eng.step(chunk)
            done = time.perf_counter()
            lat.append((done - avail) * 1e3)
            s1.append(r["ms_predictor"])
            ct.append(r["ms_policy"])
            fires += int(r["fired"].sum())
        lat, s1, ct = np.array(lat), np.array(s1), np.array(ct)
        run = dict(
            meeting=m,
            participants=K,
            steps=len(lat),
            seconds=len(lat) / 10,
            deadline_misses=int((lat > 100).sum()),
            fires=fires,
            end_to_end_latency_ms=stats(lat),
            compute_total_ms=stats(s1 + ct),
            fa_predictor_ms=stats(s1),
            policy_ms=stats(ct),
            first_20_steps_max_ms=round(float(lat[:20].max()), 2),
        )
        res["runs"].append(run)
        print(
            json.dumps(
                {
                    k: run[k]
                    for k in (
                        "meeting",
                        "steps",
                        "deadline_misses",
                        "end_to_end_latency_ms",
                        "fa_predictor_ms",
                        "policy_ms",
                    )
                }
            ),
            flush=True,
        )
        np.savetxt(
            a.out / f"steps_{a.label.split()[0].lower()}_{m.replace(':', '_')}.csv",
            np.c_[lat, s1, ct],
            delimiter=",",
            header="latency_ms,fa_predictor_ms,policy_ms",
            fmt="%.3f",
        )
    allL = np.concatenate(
        [
            np.loadtxt(
                a.out / f"steps_{a.label.split()[0].lower()}_{m.replace(':', '_')}.csv", delimiter=",", skiprows=1
            )[:, 0]
            for m in a.meetings
        ]
    )
    res["pooled"] = dict(steps=len(allL), deadline_misses=int((allL > 100).sum()), end_to_end_latency_ms=stats(allL))
    slug = "".join(c if c.isalnum() else "_" for c in a.label)[:40]
    out = a.out / f"TIMING_{slug}.json"
    out.write_text(json.dumps(res, indent=1))
    print("WROTE", out)


if __name__ == "__main__":
    main()
