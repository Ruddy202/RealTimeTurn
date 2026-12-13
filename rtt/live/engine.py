import json
from io import BytesIO
import time

import joblib
import numpy as np

from rtt.models.predictor import LearnedTCN
from rtt.integrity import read_verified_demo_artifacts
from rtt.paths import CONFIGS, WEIGHTS
from rtt.policy.data import BC, SPEAK, WAIT, features
from rtt.policy.gb import UNC_COL, features3, predict_variant

HIST = 30
MIN_HIST = 25
NAMES = {WAIT: "WAIT", BC: "BACKCHANNEL", SPEAK: "SPEAK"}


class LiveEngine:
    """Streaming FA Predictor followed by the GB Policy, one 100 ms chunk per call."""

    def __init__(self):
        with open(CONFIGS / "gb_policy.json") as f:
            self.cfg = json.load(f)
        self.ts = self.cfg["thresholds"]["speak"]
        self.tb = self.cfg["thresholds"]["bc"]
        self.refract = self.cfg["refractory_steps"]
        self.persistence = self.cfg["persistence_steps"]
        self.gate = self.cfg["entropy_gate"]
        artifacts = read_verified_demo_artifacts(WEIGHTS)
        self.models = joblib.load(BytesIO(artifacts["gb_policy.joblib"]))
        self.predictor = LearnedTCN(
            name="fa_predictor",
            checkpoint=artifacts["fa_predictor.pt"],
            stats=artifacts["feature_stats.npz"],
        )
        self.warm()

    def warm(self):
        self.reset(2)
        silence = np.zeros((2, 1600), np.float32)
        for _ in range(3):
            self.step(silence)
        self.reset(2)

    def reset(self, K):
        assert K >= 2, "at least two participants are required"
        self.K, self.k = K, 0
        self.predictor.reset(dict(n_speakers=K))
        self.hist = np.zeros((K, 0, 4), np.float32)
        self.last_fire = np.full(K, -(10**9))
        self.run_s = np.zeros(K, int)
        self.run_b = np.zeros(K, int)

    def decide(self, h, S):
        K = self.K
        F = np.stack([features3(h, x)[S - 1] for x in range(K)])
        p_speak, p_bc = predict_variant(self.models, F)
        ok = np.ones(K, bool) if self.gate is None else F[:, UNC_COL] <= self.gate
        cand_s, cand_b = (p_speak > self.ts) & ok, (p_bc > self.tb) & ok
        self.run_s = np.where(cand_s, self.run_s + 1, 0)
        self.run_b = np.where(cand_b, self.run_b + 1, 0)
        action = np.zeros(K, np.int8)
        action[self.run_b >= self.persistence] = BC
        action[self.run_s >= self.persistence] = SPEAK
        probs = np.stack([np.maximum(1 - p_speak - p_bc, 0), p_bc, p_speak], 1).astype(np.float32)
        return probs, action

    def step(self, chunk):
        t0 = time.perf_counter()
        p, unc = self.predictor.step(np.ascontiguousarray(chunk, dtype=np.float32), (self.k + 1) * 0.1)
        t1 = time.perf_counter()
        self.hist = np.concatenate([self.hist, p[:, None]], 1)[:, -HIST:]
        voiced = np.asarray(self.predictor.sil.last_p) > 0.5
        S = self.hist.shape[1]
        h = self.hist
        if S < MIN_HIST:
            h = np.concatenate([h, np.full((self.K, MIN_HIST - S, 4), 0.5, np.float32)], 1)
        probs, action = self.decide(h, S)
        fired = np.zeros(self.K, bool)
        for x in range(self.K):
            if action[x] and not voiced[x] and self.k - self.last_fire[x] >= self.refract:
                fired[x] = True
                self.last_fire[x] = self.k
        out = dict(
            k=self.k,
            p=p,
            unc=unc,
            voiced=voiced,
            probs=probs,
            raw_action=action,
            fired=fired,
            action=np.where(fired, action, WAIT).astype(np.int8),
            ms_predictor=(t1 - t0) * 1e3,
            ms_policy=(time.perf_counter() - t1) * 1e3,
        )
        self.k += 1
        return out
