"""The interface every predictor implements"""

from abc import ABC, abstractmethod

import numpy as np

SR = 16000
CHUNK = 1600  # 100 ms
STEP_S = 0.1
BINS_MS = [
    (0, 200),
    (200, 600),
    (600, 1200),
    (1200, 2000),
]  # future windows relative to the end of the chunk just delivered
N_BINS = len(BINS_MS)


class Predictor(ABC):
    name = "predictor"
    needs_oracle_va = False
    # and the predictor must read it only up to frame 5*(k+1)-1 at step k (the evaluator cannot enforce this; the

    @abstractmethod
    def reset(self, meeting_meta: dict) -> None: ...

    @abstractmethod
    def step(self, audio_chunk: np.ndarray, t: float):
        """audio_chunk: float32 [n_speakers, 1600], the samples (t-0.1, t]"""
