# Third-party notices

RealTimeTurn code is licensed under Apache-2.0 (`LICENSE`). The licences below belong to other projects and are not changed by it. None of this material is included in the repository.

## Software

| Component | Use | Licence |
|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) (`silero-vad`) | per-participant speech probability used as an input feature | MIT, Copyright (c) 2020-present Silero Team |
| [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (`facebook/wav2vec2-xls-r-300m`) | frozen encoder for the SA + Audio features; downloaded separately | Apache-2.0 |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | frozen language model for the SA + Text features; downloaded separately | Apache-2.0 |
| [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | streaming speech recogniser for the SA + Text features; downloaded separately | OpenMDW-1.1 |
| PyTorch, torchaudio, NumPy, pandas, SciPy, scikit-learn, joblib, SoundFile, python-sounddevice | numerical code, model loading, audio input and output | their own open-source licences |

## Data (not included)

| Corpus | Licence |
|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | CC BY 4.0 |
| [AliMeeting](https://www.openslr.org/119/) (M2MeT) | CC BY-SA 4.0 |

## Trained weights

The weights are distributed separately under CC BY-SA 4.0 with attribution to AMI and AliMeeting/M2MeT; see `weights/ATTRIBUTION.md`. They contain no third-party model parameters; the audio and text projections are principal components fitted to the activations of the encoders above on training audio, and are our own statistics. Silero VAD is not bundled and stays under its own MIT licence.
