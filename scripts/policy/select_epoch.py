import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score

from rtt.paths import CONFIGS, MODELS, PROC, RESULTS


def main():
    parser = argparse.ArgumentParser(description="Choose the training epoch on the held-out training meetings.")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    a = parser.parse_args()
    cfg = json.load(open(CONFIGS / "policies" / f"{a.policy}.json"))
    max_epochs = cfg["training"]["max_epochs"]
    y4 = np.load(PROC / "policy" / cfg["targets"]["labels"])
    base = MODELS / "policy" / "select" / a.policy
    rows = np.load(base / "val_rows.npy")
    y = y4[rows]
    per_epoch = []
    for ep in range(1, max_epochs + 1):
        f = base / f"val_scores_ep{ep:02d}.npz"
        if not f.exists():
            break
        z = np.load(f)
        assert z["Ps"].dtype == np.float32 and len(z["Ps"]) == len(rows)
        speak = float(average_precision_score(y == 2, z["Ps"]))
        backchannel = float(average_precision_score(y == 1, z["Pb"]))
        per_epoch.append(
            dict(epoch=ep, speak_auprc=speak, bc_auprc=backchannel, mean_auprc=0.5 * speak + 0.5 * backchannel)
        )
    out = dict(metric="0.5*SPEAK_AUPRC + 0.5*BC_AUPRC", per_epoch=per_epoch)
    if len(per_epoch) == max_epochs or a.allow_partial:
        best = max(per_epoch, key=lambda r: (r["mean_auprc"], -r["epoch"]))
        out["selected_epoch"] = best["epoch"]
        out["at_boundary"] = best["epoch"] == max_epochs
    (RESULTS / "policy").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "policy" / f"{a.policy}_epoch.json", "w"), indent=1)
    print(a.policy, [round(r["mean_auprc"], 4) for r in per_epoch], "selected", out.get("selected_epoch"))


if __name__ == "__main__":
    main()
