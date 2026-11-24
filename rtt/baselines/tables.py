"""State -> future-activity lookup tables for the rule baselines, fitted on the TRAIN split only"""

import numpy as np

NB = 41
BIN = 0.05


def roles_bins(active, since):
    """active/since [S, K] -> role [S, K] int, own_bin [S, K], glob_bin [S, K]"""
    key = np.where(active, -1.0, since)
    rank = np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1, kind="stable")
    n_act = active.sum(1, keepdims=True)
    r_in = rank - n_act
    role = np.where(active, 0, np.minimum(1 + r_in, 3))
    own = np.minimum((since / BIN + 1e-9).astype(int), NB - 1)
    glob = np.minimum((since.min(1, keepdims=True) / BIN + 1e-9).astype(int), NB - 1)
    glob = np.where(active.any(1, keepdims=True), 0, glob)
    return role, own, np.broadcast_to(glob, own.shape)


class Counts:
    def __init__(self):
        self.n = np.zeros((4, NB, NB))
        self.pos = np.zeros((4, NB, NB, 4))

    def add(self, role, own, glob, y):
        """role/own/glob [S, K]; y bool [S, K, 4]"""
        idx = (role * NB * NB + own * NB + glob).ravel()
        self.n += np.bincount(idx, minlength=4 * NB * NB).reshape(4, NB, NB)
        for b in range(4):
            self.pos[..., b] += np.bincount(idx, weights=y[:, :, b].ravel(), minlength=4 * NB * NB).reshape(4, NB, NB)

    def merge(self, o):
        self.n += o.n
        self.pos += o.pos

    def dense(self, group, alpha=5.0):
        r, o, g = np.meshgrid(np.arange(4), np.arange(NB), np.arange(NB), indexing="ij")
        cell = group(r, o, g)
        ncell = int(cell.max()) + 1
        n = np.bincount(cell.ravel(), weights=self.n.ravel(), minlength=ncell)
        pos = np.stack(
            [np.bincount(cell.ravel(), weights=self.pos[..., b].ravel(), minlength=ncell) for b in range(4)], 1
        )
        role_cell = np.zeros(ncell, int)
        role_cell[cell.ravel()] = r.ravel()
        prior = np.zeros((ncell, 4))
        for ro in range(4):
            sel = role_cell == ro
            if n[sel].sum():
                prior[sel] = pos[sel].sum(0) / n[sel].sum()
        p = (pos + alpha * prior) / (n[:, None] + alpha)
        return p[cell]
