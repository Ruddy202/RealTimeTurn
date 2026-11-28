# Weights: licence and attribution

The trained weights and feature statistics are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The code is licensed separately under Apache-2.0.

Suggested attribution: "RealTimeTurn trained weights and feature statistics, by the RealTimeTurn authors, licensed under CC BY-SA 4.0. Trained on the AMI Meeting Corpus and AliMeeting."

## Training data

| Corpus | Licence | Source | Reference |
|---|---|---|---|
| AMI Meeting Corpus | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | https://groups.inf.ed.ac.uk/ami/corpus/ | J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005 |
| AliMeeting (M2MeT, OpenSLR 119) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | https://www.openslr.org/119/ | F. Yu et al., "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge", ICASSP 2022 |

The corpus creators have not endorsed RealTimeTurn or these files. The corpora were processed into features, and the models were trained on those features.

## Contents

- No AMI or AliMeeting recordings or annotations are redistributed.
- The files hold only RealTimeTurn's own parameters and statistics: the FA Predictor state dictionary, the gradient-boosting classifiers of the GB Policy, the state dictionaries of the Temporal, SA, SA + Audio and SA + Text policies, and feature normalisation statistics.
- `audio_projection.npz` and `text_projection.npz` are principal components fitted to activations of XLS-R 300M and Qwen2.5-0.5B on training audio. They are our own statistics; no parameters of those models are included.
- No third-party pretrained parameters are included. Silero VAD, XLS-R, Qwen and Nemotron are separate dependencies under their own licences (see [third-party notices](../THIRD_PARTY_NOTICES.md)).
- The checkpoints load with `torch.load(..., weights_only=True)`, so they contain tensors and plain values only.

Verify the [frozen SHA-256 values](README.md) before loading the checkpoints and joblib artifact. The [installer](../scripts/fetch_weights.py) performs these checks.
