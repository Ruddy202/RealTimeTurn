import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

from rtt.paths import MODELS, PROC, WEIGHTS

DEFAULT_URL = ""
EXPECTED = json.loads("""{
 "fa_predictor.pt": "386b8ee11839effecbc2c521950ff8a5fc378b23e3c2bc264aa410713bc36c62",
 "feature_stats.npz": "fd9463d608af42523ef2b4750200b04d9cc581aeed0c9ac5a9095b6ede45aa57",
 "gb_policy.joblib": "5e6a5a6f97e21d72240ec34fab6e08e46e9097b3ed7d43b972c9143faea125a1",
 "policy_temporal.pt": "28ec1f5889519378fab3b86b565c006ca11c1f53034eec65c1aeececee1e54e8",
 "policy_sa.pt": "5bd180738f7ca0db77642e4ce0fe1ce515d408b2226034e74fe555b9592e8e59",
 "policy_sa_audio.pt": "2bb59799de80d5e326a7d00a41f52f9743957ace2108a078b8a33c671bf80856",
 "policy_sa_text.pt": "5aee48e7cfe27a86e656ae8dd31b5635c8d1530562182c95704c08a803d85ee5",
 "audio_projection.npz": "466c6db748e285141d34e7ff6bbea1a15e2e26a5fd22571a613de56aba61b0b5",
 "text_projection.npz": "b2d034e986aff004ccfda0b1c0fef13d9ef03cebf2865173f14b4d6c9f9e0376",
 "text_statistics.npz": "651d2419e63bd359d11f04e9d3d8f29cb212549ecfb9461c3d7f178896c2784b"
}""")
NOTICES = ("ATTRIBUTION.md", "LICENSE-CC-BY-SA-4.0.txt")
LOCATIONS = {
    "fa_predictor.pt": [WEIGHTS / "fa_predictor.pt", MODELS / "fa/fa_predictor/best.pt"],
    "feature_stats.npz": [WEIGHTS / "feature_stats.npz", PROC / "feats/stats.npz"],
    "gb_policy.joblib": [WEIGHTS / "gb_policy.joblib", PROC / "gb_policy/frozen/models.joblib"],
    "policy_temporal.pt": [MODELS / "policy/final/temporal/model.pt"],
    "policy_sa.pt": [MODELS / "policy/final/sa/model.pt"],
    "policy_sa_audio.pt": [MODELS / "policy/final/sa_audio/model.pt"],
    "policy_sa_text.pt": [MODELS / "policy/final/sa_text/model.pt"],
    "audio_projection.npz": [PROC / "policy/ac/pca.npz"],
    "text_projection.npz": [PROC / "text/tab/pca64.npz"],
    "text_statistics.npz": [PROC / "text/tab/text_std.npz"],
}


def read_archive(source):
    if source.startswith(("http://", "https://")):
        return urllib.request.urlopen(source).read()
    return Path(source).read_bytes()


def main():
    parser = argparse.ArgumentParser(description="Install and verify the RealTimeTurn weights.")
    parser.add_argument("--archive", default=DEFAULT_URL, help="path or URL of the weights archive")
    args = parser.parse_args()
    if not args.archive:
        sys.exit("Provide the weights archive with --archive PATH_OR_URL (see weights/README.md).")
    found = {}
    with tarfile.open(fileobj=io.BytesIO(read_archive(args.archive)), mode="r:*") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if member.isreg() and (name in EXPECTED or name in NOTICES):
                found[name] = tar.extractfile(member).read()
    errors = [f"missing {n}" for n in EXPECTED if n not in found]
    errors += [
        f"hash mismatch {n}" for n, h in EXPECTED.items() if n in found and hashlib.sha256(found[n]).hexdigest() != h
    ]
    if errors:
        sys.exit("Weights not installed: " + "; ".join(errors))
    for name, targets in LOCATIONS.items():
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(found[name])
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for name in NOTICES:
        (WEIGHTS / name).write_bytes(found[name])
    print("Installed and verified:", ", ".join(EXPECTED))


if __name__ == "__main__":
    main()
