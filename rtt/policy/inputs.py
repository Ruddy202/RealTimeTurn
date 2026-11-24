import numpy as np
from rtt.policy.gb import features3

HIST_V4, D_F46, D_EXTRA = 50, 46, 12
D = D_F46 + D_EXTRA
UNC_IDX = (20, 44, 45)


def extra_channels(p, x):
    oth = np.delete(p, x, axis=0)
    return np.concatenate([p[x], oth.max(0), 1 - np.prod(1 - oth, 0)], 1).astype(np.float32)


def lane_features(p, x):
    """[S, 58] float32 for agent x of one meeting"""
    return np.concatenate([features3(p, x), extra_channels(p, x)], 1)


def window_index(rows, lane_start, hist=HIST_V4):
    off = np.arange(-hist + 1, 1)[None, :]
    return np.maximum(rows[:, None] + off, lane_start[:, None])
