import argparse
import json

import numpy as np
import torch

from rtt.paths import CONFIGS, MODELS, PROC
from rtt.policy.net import PolicyNet
from rtt.policy.tables import PolicyInputs, TextTables, score_rows


def main():
    parser = argparse.ArgumentParser(description="Score the final policy checkpoint on the development meetings.")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint", help="path to model.pt (default: the trained final model)")
    parser.add_argument("--output", help="path of the scores file (default: next to the checkpoint)")
    a = parser.parse_args()
    cfg = json.load(open(CONFIGS / "policies" / f"{a.policy}.json"))
    dev = torch.device("cuda")
    ckpt = a.checkpoint or MODELS / "policy" / "final" / a.policy / "model.pt"
    model = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = PolicyNet(cfg).to(dev)
    net.load_state_dict(model["state"])
    net.eval()
    step = np.load(PROC / "dev_tables/dev.npz")["meta"][:, 1].astype(np.int64)
    X = np.load(PROC / "targets/dev_X58.npy")
    acoustic = text = None
    if cfg.get("branch") == "acoustic":
        acoustic = {
            "AC": np.load(PROC / "policy/dev_AC.npy"),
            "row": np.load(PROC / "policy/dev_ac_row.npy"),
            "ls": np.load(PROC / "policy/dev_ac_ls.npy"),
        }
    if cfg.get("branch") == "text":
        tx = cfg["text"]
        text = TextTables(
            PROC / "text/tab", step, tx["buckets"], tx["use_qwen"], prefix="dev_", history=tx["history_ticks"]
        )
    inputs = PolicyInputs(cfg, X, step, dev, acoustic=acoustic, text=text)
    inputs.load_stats(model)
    speak, backchannel = score_rows(net, inputs, np.arange(len(step)))
    assert np.isfinite(speak).all() and np.isfinite(backchannel).all()
    out = a.output or (MODELS / "policy" / "final" / a.policy / "dev_scores.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, Ps=speak, Pb=backchannel)
    print(a.policy, "development scores written (epoch", model["epoch"], ")")


if __name__ == "__main__":
    main()
