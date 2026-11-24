"""scorer_family.Dev generalised to a split WITHOUT changing any scoring function"""

import sys
from pathlib import Path
import numpy as np
from rtt.paths import PROC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
import rtt.policy.scoring as S
from rtt.policy import rules as P


class Split(S.Dev):
    def __init__(self, split):
        z = np.load(PROC / ("dev_tables/dev.npz" if split == "dev" else "pseudo_agent/test.npz"))
        self.meta = z["meta"]
        self.N = len(self.meta)
        self.mid = z["agent_meeting"][self.meta[:, 0]]
        self.um = list(np.unique(self.mid))
        self.rows = {m: np.flatnonzero(self.mid == m) for m in self.um}
        self.ami = {m: bool(self.meta[self.rows[m][0], 3] == 1) for m in self.um}
        L = np.load(PROC / f"heldout/{split}_tau_labels.npz")
        self.lab = {
            (r, t): P.eval_labels(L[f"y4_{t}"], L[f"conf_{t}"], L[f"y_old_{t}"], r) for r in S.RULERS for t in S.TAUS
        }
        on = np.load(PROC / f"heldout/{split}_onsets.npz")["onsets"]
        self.on = on
        self.events = {}
        for r in S.RULERS:
            code = on[:, 2] if r == "old" else on[:, 3]
            ok = np.ones(len(on), bool) if r == "old" else (on[:, 4] == 2)
            for c in (1, 2):
                sel = on[(code == c) & ok]
                self.events[(r, c)] = {int(a): sel[sel[:, 0] == a][:, 1] for a in np.unique(sel[:, 0])}
        self.agent = self.meta[:, 0]
