import argparse
import json
import time

import joblib
import numpy as np
import torch

from rtt.paths import CONFIGS, MODELS, PROC, RESULTS, WEIGHTS
from rtt.policy.gb import UNC_COL, decide3, features3, predict_variant
from rtt.policy.inputs import lane_features
from rtt.policy.net import PolicyNet
from rtt.policy.tables import PolicyInputs, score_rows


def main():
    parser = argparse.ArgumentParser(
        description="Run the GB and SA policies on a split and save every score and decision."
    )
    parser.add_argument("split", choices=("dev", "test"))
    a = parser.parse_args()
    out_dir = PROC / "heldout"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = np.load(PROC / ("dev_tables/dev.npz" if a.split == "dev" else "pseudo_agent/test.npz"))
    meta, y = table["meta"], table["y"]
    agent_meeting, agent_corpus, agent_x = table["agent_meeting"], table["agent_corpus"], table["agent_x"]
    counts = np.bincount(meta[:, 0])
    starts = np.r_[0, np.cumsum(counts)]
    n = len(y)

    X = np.zeros((n, 58), np.float16)
    cache = {}
    for i in range(len(counts)):
        meeting = str(agent_meeting[i])
        if meeting not in cache:
            cache = {meeting: np.load(PROC / "fa_outputs" / str(agent_corpus[i]) / f"{meeting}.npy").astype(np.float32)}
        feats = lane_features(cache[meeting], int(agent_x[i]))[: counts[i]]
        assert len(feats) == counts[i]
        X[starts[i] : starts[i + 1]] = feats.astype(np.float16)
    assert np.isfinite(X.astype(np.float32)).all()

    gb_cfg = json.load(open(CONFIGS / "gb_policy.json"))
    gb_models = joblib.load(WEIGHTS / "gb_policy.joblib")
    F46 = X[:, :46].astype(np.float32)
    p_speak_gb, p_bc_gb = predict_variant(gb_models, F46)
    act_gb = decide3(
        p_speak_gb,
        p_bc_gb,
        F46[:, UNC_COL],
        meta[:, 0],
        gb_cfg["thresholds"]["speak"],
        gb_cfg["thresholds"]["bc"],
        gb_cfg["persistence_steps"],
        gb_cfg["entropy_gate"],
    ).astype(np.int8)

    sa_cfg = json.load(open(CONFIGS / "policies/sa.json"))
    dev = torch.device("cuda")
    model = torch.load(MODELS / "policy/final/sa/model.pt", map_location="cpu", weights_only=False)
    net = PolicyNet(sa_cfg).to(dev)
    net.load_state_dict(model["state"])
    net.eval()
    inputs = PolicyInputs(sa_cfg, X, meta[:, 1].astype(np.int64), dev)
    inputs.load_stats(model)
    p_speak_sa, p_bc_sa = score_rows(net, inputs, np.arange(n))
    op = json.load(open(CONFIGS / "operating_points.json"))["sa"]
    act_sa = np.zeros(n, np.int8)
    act_sa[p_bc_sa > op["backchannel"]] = 1
    act_sa[p_speak_sa > op["speak"]] = 2

    np.savez_compressed(
        out_dir / f"{a.split}_inference.npz",
        meta=meta,
        Ps_gb=p_speak_gb.astype(np.float32),
        Pb_gb=p_bc_gb.astype(np.float32),
        act_gb=act_gb,
        Ps_sa=p_speak_sa,
        Pb_sa=p_bc_sa,
        act_sa=act_sa,
        agent_meeting=agent_meeting,
        agent_corpus=agent_corpus,
        agent_x=agent_x,
    )
    info = dict(
        split=a.split,
        rows=int(n),
        agents=int(len(counts)),
        meetings=sorted(set(map(str, agent_meeting))),
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        torch=torch.__version__,
        numpy=np.__version__,
        sa=dict(speak_threshold=op["speak"], backchannel_threshold=op["backchannel"], refractory_steps=15),
        gb=dict(
            speak_threshold=gb_cfg["thresholds"]["speak"],
            backchannel_threshold=gb_cfg["thresholds"]["bc"],
            refractory_steps=gb_cfg["refractory_steps"],
        ),
    )
    (RESULTS / "heldout").mkdir(parents=True, exist_ok=True)
    json.dump(info, open(out_dir / f"{a.split}_inference_meta.json", "w"), indent=1)
    print("saved", a.split, "rows", n)


if __name__ == "__main__":
    main()
