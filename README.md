# RealTimeTurn

An inspectable real-time system for causal multiparty turn-taking: floor awareness and action selection for a voice agent that joins a group conversation.

A voice agent in a meeting must keep deciding, from the audio heard so far, whether to **WAIT**, **BACKCHANNEL** (a brief acknowledgement) or **SPEAK**. With several people, this is harder than in a two-party dialogue: there are several possible floor holders, a pause may be a hold, a yield or a competing entry, and a mistimed action becomes an interruption. RealTimeTurn works causally, using only information available up to the current moment, and shows what it predicts and why it acts.

```
multiparty audio → causal frontend → FA Predictor → action policy → WAIT / BACKCHANNEL / SPEAK
```

- **FA Predictor** (floor-awareness predictor): for every participant, estimates speech activity in four future windows up to 2 s ahead, with an uncertainty value.
- **Action policy**: converts this causal state into an action for a silent artificial participant.
- **Live interface**: a browser page showing participant activity, the four future-activity horizons, uncertainty, the selected action and decision latency. The system selects actions; it produces no speech.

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

Meetings from AMI and AliMeeting have distinct roles in the released policy pipeline. The SA Policy and its variants use 327 training meetings; 40 of them are held out to choose the training epoch, and the selected configuration is then trained under the frozen protocol. The GB Policy uses the separate 34-meeting development set, on which the operating points of the temporal policies are also chosen. Final policy evaluation uses 44 held-out meetings (24 AMI, 20 AliMeeting). Two meetings are excluded according to `configs/exclusions.json`. AMI and AliMeeting are not included in this repository; users must obtain them from their official sources under the original licences.

## Results

All results are on held-out meetings, as reported in the paper. Intervals are 95% intervals.

### FA Predictor

| | AMI (24 meetings) | AliMeeting (20 meetings) |
|---|---|---|
| Future-activity AUPRC | 0.823 [0.802, 0.843] | 0.855 [0.835, 0.875] |
| Best rule-baseline AUPRC | 0.620 | 0.709 |
| Shift/hold AUROC at 0 / 200 / 500 / 1000 ms | 0.781 / 0.822 / 0.842 / 0.835 | 0.828 / 0.838 / 0.838 / 0.831 |
| Next-speaker top-1 accuracy at 500 ms | 0.620 [0.588, 0.650] | 0.811 [0.693, 0.906] |
| Chance level for next-speaker accuracy | 0.34 | 0.72 |

These come from the single held-out FA Predictor evaluation performed after the model was frozen. The best rule baseline is the best of three rule baselines (speaker change, release plus a delay, silence threshold). On AMI the next-speaker accuracy is clearly above chance. On AliMeeting its interval includes the chance level (and a rule baseline reaches 0.792), so that metric does not show an advantage.

### Action policies

Intervals are meeting-level bootstrap intervals.

| | GB Policy | SA Policy | SA − GB |
|---|---|---|---|
| Macro-F1, 0–0.50 s window | 0.329 | 0.369 | +0.040 [0.018, 0.061] |
| Cut-ins per agent-hour | 3.67 | 1.06 | −2.61 (about 71% fewer) |
| False starts per agent-hour | 16.90 | 4.06 | −12.84 (about 76% fewer) |
| Macro-F1, legacy corpus-event evaluation | 0.305 | 0.262 | −0.042 [−0.055, −0.028] |

- **The ordering depends on the evaluation.** The SA Policy is better under the primary plausibility-filtered evaluation; the legacy corpus-event evaluation orders the two policies the other way. Neither is presented as universally superior.
- **Human study** (12 raters, English and Mandarin, 120 clips of emitted decisions): mean rating difference SA − GB of −0.29 on a 5-point scale, 95% CI [−0.80, 0.21]. There is no reliable overall difference.
- **Real-time latency** (FA Predictor + GB Policy, four participants, 6,000 steps of replayed AMI and AliMeeting audio against the 100 ms deadline): median 27.2 ms, p95 28.3 ms, maximum 42.2 ms, no missed deadline on an Intel i7-12700 (Linux). On an Apple M4 (macOS) the median is 13.5 ms and 6 of 6,000 steps (0.1%, all on AliMeeting) exceeded the deadline, worst case 184.0 ms. Speech synthesis, network transport and microphone buffering are not included.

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

```
python scripts/demo/serve.py --port 8791
```

Open http://127.0.0.1:8791/. The page replays a meeting (or listens to a microphone) through the full pipeline and shows, per participant, current speech, the four future-activity bands, uncertainty and the selected actions, together with decision latency against the 100 ms deadline. Actions are shown as selections, not as judgements of correctness. USB microphones are detected automatically and offered only to a browser on the same machine; record people only with their consent. Meetings are replayed from `data/processed/manifest.csv`, which the data preparation step creates.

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
demo/       browser interface of the live demo
docs/       reproduction guide and rating-study description
data/study/ de-identified rating-study responses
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

Code: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Weights: CC BY-SA 4.0 with attribution to AMI (CC BY 4.0) and AliMeeting/M2MeT (CC BY-SA 4.0) ([weights/ATTRIBUTION.md](weights/ATTRIBUTION.md)). Third-party software and data: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No AMI or AliMeeting recordings or annotations are redistributed.
