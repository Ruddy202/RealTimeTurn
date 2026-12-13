# Weights

The frozen weights are distributed separately under [CC BY-SA 4.0](LICENSE-CC-BY-SA-4.0.txt). The archive contains trained parameters and statistics. [Training-data attribution and contents](ATTRIBUTION.md)

[Zenodo: latest release](https://doi.org/10.5281/zenodo.24487294) · [Version 1.1.0](https://doi.org/10.5281/zenodo.24853541)

The published version 1.1.0 includes both the original research weights archive and `RealTimeTurn-demo-final.zip`, a standalone Linux/macOS demonstration package containing the three frozen inference artifacts and six demonstration excerpts. The ZIP has its own installation and attribution documentation. The Zenodo metadata are public, but the archive files remain restricted and are not available for public download. Access is limited to authorised users; public file release requires separate authorisation.

The checksums and installation instructions below refer to the complete research weights archive, not the standalone demonstration ZIP.

**Archive:** `realtimeturn_weights_20261124.tar.gz`

**SHA-256:** `00a8f008e705e56564efc86cc3fa6f3b1372d43a919e44d3141ff67269d72ad5`

| File | Contents | SHA-256 |
|---|---|---|
| `fa_predictor.pt` | FA Predictor | `386b8ee11839effecbc2c521950ff8a5fc378b23e3c2bc264aa410713bc36c62` |
| `feature_stats.npz` | feature mean and standard deviation | `fd9463d608af42523ef2b4750200b04d9cc581aeed0c9ac5a9095b6ede45aa57` |
| `gb_policy.joblib` | GB Policy | `5e6a5a6f97e21d72240ec34fab6e08e46e9097b3ed7d43b972c9143faea125a1` |
| `policy_temporal.pt` | Temporal Policy | `28ec1f5889519378fab3b86b565c006ca11c1f53034eec65c1aeececee1e54e8` |
| `policy_sa.pt` | SA Policy | `5bd180738f7ca0db77642e4ce0fe1ce515d408b2226034e74fe555b9592e8e59` |
| `policy_sa_audio.pt` | SA + Audio | `2bb59799de80d5e326a7d00a41f52f9743957ace2108a078b8a33c671bf80856` |
| `policy_sa_text.pt` | SA + Text | `5aee48e7cfe27a86e656ae8dd31b5635c8d1530562182c95704c08a803d85ee5` |
| `audio_projection.npz` | acoustic feature projection for SA + Audio | `466c6db748e285141d34e7ff6bbea1a15e2e26a5fd22571a613de56aba61b0b5` |
| `text_projection.npz` | Qwen feature projection for SA + Text | `b2d034e986aff004ccfda0b1c0fef13d9ef03cebf2865173f14b4d6c9f9e0376` |
| `text_statistics.npz` | text feature standardisation for SA + Text | `651d2419e63bd359d11f04e9d3d8f29cb212549ecfb9461c3d7f178896c2784b` |

Install and verify for the research scripts and advanced USB demo:

```
python scripts/fetch_weights.py --archive PATH_OR_URL
python scripts/verify.py
```

`verify.py` checks the packaged English AMI and Mandarin AliMeeting excerpts over all 700 steps of each 70-second recording. It verifies the frozen engine outputs, repeats the inference runs and replays both recordings through the advanced local server. Set `RTT_WEIGHTS_ARCHIVE` to the locally authorised archive path to include the browser application's HTTP and WebSocket replay checks. Timing results include all steps above the 100 ms deadline.

`fetch_weights.py` installs nothing unless every file matches the hashes above. Files are placed where the scripts expect them (`weights/` for the demo; `data/models` and `data/processed` for the evaluation scripts).

The recommended browser demo reads the verified local archive directly at startup. It validates the archive and the three inference artifacts before loading them into a temporary directory. [Run the browser demo](../README.md#run-locally)
