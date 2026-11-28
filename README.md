<div align="center">

# RealTimeTurn

### An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection

Rutherford A. Patamia<sup>1</sup> &nbsp;·&nbsp; Tianyuan Liu<sup>1</sup> &nbsp;·&nbsp; Ming Liu<sup>1</sup> &nbsp;·&nbsp; Wei Luo<sup>1</sup> &nbsp;·&nbsp; Ye Zhu<sup>2</sup> &nbsp;·&nbsp; Akan Cosgun<sup>3</sup>

<sup>1</sup> School of Information Technology, Deakin University, Melbourne, VIC, Australia &nbsp;·&nbsp; <sup>2</sup> Frontier AI Limited, Hong Kong SAR &nbsp;·&nbsp; <sup>3</sup> Arm, Cambridge, United Kingdom

**[Overview](#overview)** &nbsp;·&nbsp; **[Results](#results)** &nbsp;·&nbsp; **[Installation](#installation)** &nbsp;·&nbsp; **[Weights](#weights)** &nbsp;·&nbsp; **[Demo](#demo)** &nbsp;·&nbsp; **[Try online](https://ruddy-realtimeturn.hf.space/)** &nbsp;·&nbsp; **[Reproducing](#reproducing-the-results)** &nbsp;·&nbsp; **[Citation](#citation)**

[![Code: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-lightgrey.svg)](weights/ATTRIBUTION.md)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab.svg?logo=python&logoColor=white)](#installation)

</div>

<p align="center">
  <img src="docs/images/demo_browser_replay.png" alt="The RealTimeTurn browser interface replaying a four-speaker Mandarin meeting excerpt with the GB Policy: one coloured lane per participant with four forecast rows, detected speech, uncertainty and selected BACKCHANNEL and SPEAK markers on a time axis ending at the audio playback position, with a summary row of current speech, the policy decision, server processing time and recent selections.">
</p>

<p align="center"><em>The live interface replaying an AMI meeting with the GB Policy. Left: the selected action and an explanation, then per-participant lanes with four future-activity bands, current speech, uncertainty and action markers. Right: how the system is built, and decision latency against the 100 ms deadline. Meeting audio: AMI Meeting Corpus (CC BY 4.0); only model outputs are shown.</em></p>

## Overview

A voice agent in a meeting must keep deciding, from the audio heard so far, whether to **WAIT**, **BACKCHANNEL** (a brief acknowledgement) or **SPEAK**. With several people, this is harder than in a two-party dialogue: there are several possible floor holders, a pause may be a hold, a yield or a competing entry, and a mistimed action becomes an interruption. RealTimeTurn works causally, using only information available up to the current moment, and shows what it predicts and why it acts.

```
multiparty audio → causal frontend → FA Predictor → action policy → WAIT / BACKCHANNEL / SPEAK
```

<p align="center">
  <img src="docs/images/architecture.png" alt="RealTimeTurn architecture: streaming input (replay, live or hybrid participant audio, 100 ms causal tick), causal frontend, future-activity predictor shared across participants, per-participant future activity, action policy selecting WAIT, BACKCHANNEL or SPEAK, and the live engine with UI, logging and real-time monitoring" width="100%">
</p>

<p align="center"><em>Architecture. Every 100 ms the causal frontend feeds the FA Predictor, and an action policy selects WAIT, BACKCHANNEL or SPEAK for a silent artificial participant. The live demo uses the GB Policy.</em></p>

- **FA Predictor** (floor-awareness predictor): for every participant, estimates speech activity in four future windows up to 2 s ahead, with an uncertainty value.
- **Action policy**: converts this causal state into an action for a silent artificial participant.
- **Live interface**: a browser page showing participant activity, the four future-activity horizons, uncertainty, the selected action and decision latency. The system selects actions; it produces no speech. It runs locally from this repository; a separately maintained browser-hosted deployment of the same frozen pipeline is described under [Demo](#demo).

This repository contains the implementation used in the accompanying paper: data preparation for AMI and AliMeeting, FA Predictor training and evaluation, baselines and ablations, the five action policies, held-out evaluation, the analysis of the blind rating study, a timing benchmark and the live demo.

## Causal streaming contract

- Each participant has a 16 kHz audio stream.
- The system updates once every 100 ms.
- Each decision uses only the audio available up to that update. No future audio, transcript or label is available to the deployed system.
- Latency is the time at which a decision is ready minus the time the chunk's last sample would exist live, compared with the 100 ms deadline.

## Policies

| Policy | `--policy` | Description |
|---|---|---|
| GB Policy | – | previous gradient-boosted policy: two classifiers on 46 causal features; **live-demo default** |
| Temporal Policy | `temporal` | transformer over the last 10 s of FA Predictor outputs, without support alignment |
| SA Policy | `sa` | the same network trained with support-aligned targets; **strongest policy in the primary automatic evaluation** |
| SA + Audio | `sa_audio` | SA Policy with a frozen XLS-R acoustic branch |
| SA + Text | `sa_text` | SA Policy with a causal streaming-ASR and Qwen text branch |

The live demo keeps the GB Policy. The SA Policy is better under the primary automatic evaluation, but the human study did not show a reliable overall preference for it, so the demo was not switched.

## Data

| Corpus | Language | Role |
|---|---|---|
| [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) | English | multiparty meetings |
| [AliMeeting](https://www.openslr.org/119/) | Mandarin | multiparty meetings |

Meetings from AMI and AliMeeting have distinct roles in the released policy pipeline. For the SA Policy, the training epoch is selected with 287 of the 327 training meetings used for fitting and 40 held out; the selected configuration is then retrained on all 327 training meetings to that epoch, and this final checkpoint is the one evaluated on the held-out meetings. The FA Predictor is fitted on the 327 training meetings; its checkpoint was selected on the 34 development meetings, which were not used to fit its parameters. The GB Policy is fitted on the same 34-meeting development set, on which the operating points of the temporal policies are also chosen. Final policy evaluation uses 44 held-out meetings (24 AMI, 20 AliMeeting). The held-out meetings were evaluated once after the models were frozen, but had been used for an earlier FA Predictor evaluation and an earlier policy generation, so they are not described as untouched. Two meetings are excluded according to `configs/exclusions.json`. The complete AMI and AliMeeting corpora are not included in this repository (two short demonstration excerpts are; see [Demo](#demo)); users must obtain the corpora from their official sources under the original licences. Please cite the corpora: J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005 ([doi:10.1007/11677482_3](https://doi.org/10.1007/11677482_3)); F. Yu et al., "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge", ICASSP 2022 ([doi:10.1109/ICASSP43922.2022.9746465](https://doi.org/10.1109/ICASSP43922.2022.9746465)).

## Results

All results are on held-out meetings, as reported in the paper. Intervals are 95% intervals.

### 1. FA Predictor

| | AMI (24 meetings) | AliMeeting (20 meetings) |
|---|---|---|
| Future-activity AUPRC | 0.823 [0.802, 0.843] | 0.855 [0.835, 0.875] |
| Best rule-baseline AUPRC | 0.620 | 0.709 |
| Shift/hold AUROC at 0 / 200 / 500 / 1000 ms | 0.781 / 0.822 / 0.842 / 0.835 | 0.828 / 0.838 / 0.838 / 0.831 |
| Next-speaker top-1 accuracy at 500 ms | 0.620 [0.588, 0.650] | 0.811 [0.693, 0.906] |
| Chance level for next-speaker accuracy | 0.34 | 0.72 |

These come from the single held-out FA Predictor evaluation performed after the model was frozen. The best rule baseline is the best of three rule baselines (speaker change, release plus a delay, silence threshold). On AMI the next-speaker accuracy is clearly above chance. On AliMeeting its interval includes the chance level (and a rule baseline reaches 0.792), so that metric does not show an advantage.

### 2. Action Policies

44 held-out meetings (24 AMI, 20 AliMeeting). Intervals are meeting-level bootstrap intervals.

| | GB Policy | SA Policy | SA − GB |
|---|---|---|---|
| Macro-F1, 0–0.50 s window | 0.329 | 0.369 | +0.040 [0.018, 0.061] |
| Cut-ins per agent-hour | 3.67 | 1.06 | −2.61 (about 71% fewer) |
| False starts per agent-hour | 16.90 | 4.06 | −12.84 (about 76% fewer) |
| Macro-F1, legacy corpus-event evaluation | 0.305 | 0.262 | −0.042 [−0.055, −0.028] |

- **The ordering depends on the evaluation.** The SA Policy is better under the primary plausibility-filtered evaluation; the legacy corpus-event evaluation orders the two policies the other way. Neither is presented as universally superior.

### 3. Human Study

Blind rating of emitted decisions: 12 raters (English and Mandarin) rated 120 clips of decisions made by the two policies.

- Mean rating difference SA − GB: **−0.29** on a 5-point scale, 95% CI [−0.80, 0.21].
- **There is no reliable overall difference**, so the study does not show a listener preference for either policy. The live demo therefore keeps the GB Policy.

### 4. Real-Time Performance

End-to-end decision latency (FA Predictor + GB Policy, four participants, 6,000 steps of replayed AMI and AliMeeting audio against the 100 ms deadline): median 27.2 ms, p95 28.3 ms, maximum 42.2 ms, no missed deadline on an Intel i7-12700 (Linux). On an Apple M4 (macOS) the median is 13.5 ms and 6 of 6,000 steps (0.1%, all on AliMeeting) exceeded the deadline, worst case 184.0 ms. Speech synthesis, network transport and microphone buffering are not included.

## Installation

Python 3.11 or 3.12.

```
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

The SA + Audio and SA + Text branches additionally need `pip install -e ".[audio]"` or `".[text]"` and the external models listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Their locations are read from the environment (`RTT_XLSR_MODEL`, `RTT_QWEN_MODEL`, `RTT_NEMOTRON_MODEL`) and default to the model identifiers on the Hugging Face Hub.

## Your own data paths

Point the code at your copies of the corpora and at working directories:

```
export RTT_AMI_ROOT=/path/to/AMI
export RTT_ALIMEETING_ROOT=/path/to/AliMeeting
export RTT_DATA_DIR=/path/to/work      # processed data and checkpoints
export RTT_RESULTS_DIR=/path/to/results
```

Every script also accepts the same settings as flags, for example `--ami-root`, `--alimeeting-root`, `--data-dir`, `--results-dir` and `--weights-dir`. Nothing depends on the location of the repository.

## Weights

The trained weights are distributed separately from the Apache-2.0 code and are not in this repository; see [weights/README.md](weights/README.md) for the files and checksums. During the paper review period, the frozen weights are provided through a restricted reviewer-access route; public distribution is handled separately. With the archive in hand:

```
python scripts/fetch_weights.py --archive PATH_OR_URL
python scripts/verify.py
```

`fetch_weights.py` installs nothing unless every file matches its checksum, and `verify.py` checks the installed weights against stored reference decisions.

## Demo

Two local interfaces run the same frozen causal frontend, FA Predictor and GB Policy.

**Browser interface (the same application as the hosted demonstration).** With the weights archive in hand:

```
pip install -r requirements.txt
RTT_WEIGHTS_ARCHIVE=/path/to/realtimeturn_weights_20261124.tar.gz python -m hosted.app
```

Open http://127.0.0.1:7860/. It offers Replay, Live + Replay and Live. The browser captures the microphone, and a dropdown lists the connected microphones once microphone access is allowed (tick the consent box). `localhost` counts as a secure context, so no certificate is needed. Replay includes the two excerpts below; if you hold a local copy of the recording library (`manifest.json` and `audio/`), add `RTT_AUDIO_DIR=/path/to/library`. The interface, timing contract and outputs are those of the hosted version; it serves one session at a time.

**USB multi-microphone interface.**

```
python scripts/demo/serve.py --port 8791
```

Open http://127.0.0.1:8791/. The page replays a meeting (or listens to a microphone) through the full pipeline and shows, per participant, current speech, the four future-activity bands, uncertainty and the selected actions, together with decision latency against the 100 ms deadline. Actions are shown as selections, not as judgements of correctness. USB microphones are detected automatically and offered only to a browser on the same machine; record people only with their consent. Locally, audio stays on your machine and only numerical states are logged by default. 

**The demo needs neither corpus.** The repository includes two short real-speech excerpts, one English (AMI ES2003a, 980-1050 s) and one Mandarin (AliMeeting R8001_M8004, 760-830 s), 70 s each, four sample-aligned participant channels, in [data/demo_clips/](data/demo_clips/). Pick an excerpt in the meeting menu (English is pre-selected) and press Start: the audio is replayed in real time through the frozen causal frontend, FA Predictor and GB Policy, and the forecasts, actions and latency on the page are computed during the replay. The excerpts are **separately licensed** (AMI: CC BY 4.0; AliMeeting: CC BY-SA 4.0; [data/demo_clips/ATTRIBUTION.md](data/demo_clips/ATTRIBUTION.md)); the complete corpora are not redistributed. If you have prepared the full corpora (`data/processed/manifest.csv`, created by the data preparation step), their meetings appear in the same menu with their partition label (`train`, `dev` or `test`; the 44 held-out meetings are `test`). The excerpts come from development meetings (used to select and fit the models), start from an empty model state, and are for illustration only; [data/demo_clips/README.md](data/demo_clips/README.md) says what that means.

### Browser-hosted demonstration (separate deployment)

**Try it online, without an account, access code or installation: <https://ruddy-realtimeturn.hf.space/>**

The same frozen causal frontend, FA Predictor and GB Policy also run in a separately maintained browser deployment on CPU-only hosting (a Protected Hugging Face Docker Space: the application is open to anyone, its source repository stays private). It is an additional way to try the system, not a replacement for this repository, which stays the reference for the code and its reproduction. Nothing here depends on it. It differs from the local demo as follows:

- **Recordings:** 1,126 selectable recordings from 405 AMI and AliMeeting meetings, plus the two quick-start excerpts above. They are the 44 complete held-out meetings (labelled *Held-out*) and, for each of the 361 TRAIN and DEV meetings, three continuous five-minute windows (start, middle and end of the meeting, chosen from its length alone; one window is withheld for a documented content concern). These are not complete meetings except for the held-out ones. You can choose the start, the length (up to 300 s) and the participant channel. Each recording is labelled with its partition (train, dev or held-out) and the page says what that means; every replay starts from an empty model state and recomputes the forecasts, so the demonstration illustrates the system and is not an evaluation. The private library stores lossless FLAC checked sample for sample against the source recordings. The application serves the selected audio window as WAV, with corpus credits and licence links.
- **Modes:** Replay; Live + Replay (the browser microphone plus one recorded participant); Live (one participant, with no separation of speakers who share the microphone). It selects actions and produces no speech, and it serves one session at a time (replay up to 300 s, Live up to 120 s).
- **Observation interface:** the same browser application as `python -m hosted.app` above. Participant forecasts, scores and policy actions share one time axis whose right edge is the audio playback position; Research details explain each element and can be opened during playback. The USB multi-microphone interface remains local only, because it reads microphones attached to the server machine.
- **Audio and privacy:** the browser streams 16 kHz microphone audio over an encrypted connection; the server processes it in memory and stores no audio or session history. Microphone modes ask for consent from everyone audible.
- **Frozen artifacts:** the three files it needs (`fa_predictor.pt`, `gb_policy.joblib`, `feature_stats.npz`) are the ones in the weights archive, fetched from a private model repository at a pinned revision and checked against their SHA-256 digests before loading.
- **Agreement with this repository:** with the same 1,600-sample chunks and an empty initial state, candidate, fired and final actions were identical to the local engine at every tested step (both 700-step excerpt replays and generated-audio microphone runs). Forecasts differ by at most 5.4e-6. Policy probabilities are identical except at Mandarin steps 255 and 572 (maximum difference 1.047e-3, above our 1e-3 tolerance), where CPU-backend arithmetic moves forecasts across tree splits; disabling oneDNN locally removes the difference. Agreement is therefore at the action level, not bitwise.
- **Server-side timing** (scheduled tick, or last live packet, to decision, on 2 vCPU): medians 16-37 ms and maxima 31-82 ms across runs, with no step over 100 ms in more than 8,000 steps without injected network stalls; one earlier 120 s browser microphone session had one step at 115 ms in 1,200. Live sessions tolerate up to 1 s of network delay (queue waits count in the timing). In a 300 s replay the displayed step stayed within -14 to +7 ms of the browser audio clock. Timing excludes network transport and microphone-to-playback alignment.

Details and the checks that were not run are in [docs/reproduce.md](docs/reproduce.md#8-browser-hosted-demonstration-separate-deployment).

## Reproducing the results

[docs/reproduce.md](docs/reproduce.md) lists the commands for each stage: data preparation, FA Predictor training and evaluation, baselines and ablations, the policies, held-out evaluation, the rating-study analysis and the timing benchmark. Scientific settings (seeds, grids, thresholds, model sizes, splits, excluded meetings) are in [configs/](configs/).

```
python scripts/study/analyse.py --ratings data/study/ratings.csv
```

reproduces the rating-study statistics from the de-identified ratings in this repository.

**Verification status.** The released code was checked stage by stage against stored inputs and frozen outputs: checkpoint loading, policy scoring and evaluation, policy training equivalence on short runs, the GB Policy fit, the live engine against a reference implementation, the corpus audits, and several data-preparation stages on real data. The whole pipeline was **not** re-run end to end from the raw corpora. In particular, the following were not freshly re-run for this release: complete retraining of any model, voice-activity labelling and feature extraction from raw audio, FA Predictor training, the nested GB selection, audio/ASR/Qwen feature extraction, held-out inference and evaluation, and the timing benchmark. Details are in the verification section of [docs/reproduce.md](docs/reproduce.md).

## Repository structure

```
configs/    scientific settings: seeds, grids, thresholds, splits, excluded meetings
rtt/        library: FA Predictor, frontend features, policies, evaluation, live engine
scripts/    data preparation, FA and policy training, held-out evaluation, timing, demo server, verification
demo/       USB multi-microphone interface (index.html) and the hosted browser interface (browser/)
hosted/     server for the browser interface, as deployed (python -m hosted.app)
docs/       reproduction guide and rating-study description
data/study/ de-identified rating-study responses
data/demo_clips/  two short, separately licensed excerpts (AMI, AliMeeting) for the demo, with checksums and attribution
weights/    checkpoint list, checksums and attribution (weights are distributed separately)
tests/      reference decisions used by scripts/verify.py
```

## Citation

If you use RealTimeTurn, please cite the paper (provisional entry; [CITATION.cff](CITATION.cff) is the machine-readable source):

```
@misc{patamia2026realtimeturn,
  title  = {{RealTimeTurn}: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection},
  author = {Patamia, Rutherford A. and Liu, Tianyuan and Liu, Ming and Luo, Wei and Zhu, Ye and Cosgun, Akan},
  year   = {2026},
  note   = {Publication details to be added}
}
```

## License

Code: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Weights: CC BY-SA 4.0 with attribution to AMI (CC BY 4.0) and AliMeeting/M2MeT (CC BY-SA 4.0) ([weights/ATTRIBUTION.md](weights/ATTRIBUTION.md)). Third-party software and data: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The only corpus material in this repository is the pair of short demonstration excerpts in [data/demo_clips/](data/demo_clips/), each under the licence of its corpus (AMI excerpt: CC BY 4.0; AliMeeting excerpt: CC BY-SA 4.0), with attribution and a list of changes in [data/demo_clips/ATTRIBUTION.md](data/demo_clips/ATTRIBUTION.md). The complete corpora are not redistributed, and the weights archive contains no corpus audio or annotations.
