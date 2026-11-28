# Third-party notices

RealTimeTurn code is licensed under Apache-2.0 (`LICENSE`). The licences below belong to other projects and are not changed by it. None of the software below is included in the repository. The only corpus audio included is the two short demonstration excerpts described under Data; the repository also contains the de-identified rating-study responses (`data/study/ratings.csv`), which are our own data.

## Software

| Component | Use | Licence |
|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) (`silero-vad`) | per-participant speech probability used as an input feature | MIT, Copyright (c) 2020-present Silero Team |
| [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (`facebook/wav2vec2-xls-r-300m`) | frozen encoder for the SA + Audio features; downloaded separately | Apache-2.0 |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | frozen language model for the SA + Text features; downloaded separately | Apache-2.0 |
| [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | streaming speech recogniser for the SA + Text features; downloaded separately | OpenMDW-1.1 |
| PyTorch, torchaudio, NumPy, pandas, SciPy, scikit-learn, joblib, SoundFile, python-sounddevice | numerical code, model loading, audio input and output | their own open-source licences |

## Data

The complete corpora are not included. Two short excerpts (70 s each, four channels) are included in `data/demo_clips/` for the demo, each under the licence of its corpus and with attribution and a statement of changes in `data/demo_clips/ATTRIBUTION.md`. The licence texts are next to the audio. The separately maintained hosted demonstration serves the same two excerpts and, from a private store, further AMI and AliMeeting recordings (the 44 complete held-out meetings and five-minute windows of the other meetings), as lossless FLAC under the same licences, with credits on the application and a statement of the transformations; AliMeeting material remains under CC BY-SA 4.0. Corpus references: J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005 (doi:10.1007/11677482_3); F. Yu et al., "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge", ICASSP 2022 (doi:10.1109/ICASSP43922.2022.9746465).

| Corpus | Licence | Included in this repository |
|---|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | CC BY 4.0 | one 70 s excerpt of meeting ES2003a (`data/demo_clips/ami_ES2003a_980-1050/`) |
| [AliMeeting](https://www.openslr.org/119/) (M2MeT) | CC BY-SA 4.0 | one 70 s excerpt of meeting R8001_M8004 (`data/demo_clips/alimeeting_R8001_M8004_760-830/`), which stays under CC BY-SA 4.0 |

## Trained weights

The weights are distributed separately under CC BY-SA 4.0 with attribution to AMI and AliMeeting/M2MeT; see `weights/ATTRIBUTION.md`. They contain no third-party model parameters; the audio and text projections are principal components fitted to the activations of the encoders above on training audio, and are our own statistics. Silero VAD is not bundled and stays under its own MIT licence.
