"""Integrity checks for the frozen standalone demonstration artifacts."""

import hashlib
from pathlib import Path


FROZEN_DEMO_ARTIFACTS = {
    "fa_predictor.pt": (
        1_775_905,
        "386b8ee11839effecbc2c521950ff8a5fc378b23e3c2bc264aa410713bc36c62",
    ),
    "feature_stats.npz": (
        2_086,
        "fd9463d608af42523ef2b4750200b04d9cc581aeed0c9ac5a9095b6ede45aa57",
    ),
    "gb_policy.joblib": (
        1_258_585,
        "5e6a5a6f97e21d72240ec34fab6e08e46e9097b3ed7d43b972c9143faea125a1",
    ),
}


class ArtifactIntegrityError(RuntimeError):
    """A required frozen demonstration artifact is absent or has changed."""


def read_verified_demo_artifacts(directory):
    """Read and verify all demo assets before any model deserializer runs.

    Returning the verified bytes ensures subsequent deserializers consume the
    exact bytes that were hashed, rather than reopening a mutable path.
    """
    root = Path(directory)
    verified = {}
    for name, (expected_size, expected_sha256) in FROZEN_DEMO_ARTIFACTS.items():
        try:
            payload = (root / name).read_bytes()
        except OSError:
            raise ArtifactIntegrityError(f"Frozen demonstration artifact missing or unreadable: {name}") from None
        if len(payload) != expected_size or hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ArtifactIntegrityError(f"Frozen demonstration artifact checksum mismatch: {name}")
        verified[name] = payload
    return verified
