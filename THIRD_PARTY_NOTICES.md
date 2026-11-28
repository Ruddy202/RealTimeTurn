# Third-party notices

RealTimeTurn code is licensed under [Apache-2.0](LICENSE). Third-party software is installed separately under its own licences. The de-identified rating-study responses are project data. [Rating study](docs/rating_study.md)

## Software

| Component | Use | Licence |
|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) (`silero-vad`) | per-participant speech probability used as an input feature | MIT, Copyright (c) 2020-present Silero Team |
| [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (`facebook/wav2vec2-xls-r-300m`) | frozen encoder for the SA + Audio features; downloaded separately | Apache-2.0 |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | frozen language model for the SA + Text features; downloaded separately | Apache-2.0 |
| [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | streaming speech recogniser for the SA + Text features; downloaded separately | OpenMDW-1.1 |
| PyTorch, torchaudio, NumPy, pandas, SciPy, scikit-learn, joblib, SoundFile, python-sounddevice | numerical code, model loading, audio input and output | their own open-source licences |
| [PyArrow](https://arrow.apache.org/) | columnar tables | Apache-2.0 |
| [aiohttp](https://github.com/aio-libs/aiohttp) and [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) | browser server and optional Hub downloads | Apache-2.0 |
| [Transformers](https://github.com/huggingface/transformers) | optional audio and text feature extraction | Apache-2.0 |

## Data

This repository includes two 70 s excerpts, each under its corpus licence. The bundled attribution records the source, channels and changes. The hosted application also serves approved windows from a private FLAC library as WAV, with audio credits and transformation disclosures. [Packaged excerpt attribution](data/demo_clips/ATTRIBUTION.md) · [Hosted audio credits](https://ruddy-realtimeturn.hf.space/audio-attribution)

| Corpus | Licence | Included in this repository |
|---|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | CC BY 4.0 | one 70 s excerpt of meeting ES2003a (`data/demo_clips/ami_ES2003a_980-1050/`) |
| [AliMeeting](https://www.openslr.org/119/) (M2MeT) | CC BY-SA 4.0 | one 70 s excerpt of meeting R8001_M8004 (`data/demo_clips/alimeeting_R8001_M8004_760-830/`), which stays under CC BY-SA 4.0 |

## Trained weights

The weights are distributed separately under CC BY-SA 4.0 with attribution to AMI and AliMeeting/M2MeT; see [weights attribution](weights/ATTRIBUTION.md). They contain no third-party model parameters; the audio and text projections are principal components fitted to the activations of the encoders above on training audio, and are our own statistics. Silero VAD is not bundled and stays under its own MIT licence.
