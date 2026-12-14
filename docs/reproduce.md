# Reproducing the experiments

Run these commands from the repository root after [installation from source](../README.md#run-locally). Training the neural models uses CUDA. The demo and evaluation of the frozen checkpoints can run on CPU.

The [Zenodo version 1.1.0 record](https://doi.org/10.5281/zenodo.24853541) provides the research weights archive and a separate standalone demonstration package to authorised users. The files are restricted; neither contains the complete meeting corpora. See [weights and access information](../weights/README.md).

Obtain [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) and [AliMeeting](https://www.openslr.org/119/) from their official sources for corpus-level reproduction. Set the paths to your copies and output directories:

```sh
export RTT_AMI_ROOT=/path/to/AMI
export RTT_ALIMEETING_ROOT=/path/to/AliMeeting
export RTT_DATA_DIR=/path/to/work
export RTT_RESULTS_DIR=/path/to/results
```

The tools that use these settings also accept `--ami-root`, `--alimeeting-root`, `--data-dir` and `--results-dir`. The corpus audit scripts take their own input flags as shown below. Install the model dependencies for SA + Audio with `python -m pip install -e ".[audio]"` or for SA + Text with `python -m pip install -e ".[text]"`. See the [model and licence notices](../THIRD_PARTY_NOTICES.md) for the external checkpoints.

## 1. Data preparation

```
python scripts/data/audit_ami.py --ami-dir $RTT_AMI_ROOT
python scripts/data/audit_alimeeting.py --ali-dir $RTT_ALIMEETING_ROOT
python scripts/data/build_va.py --workers 12        # 50 Hz voice-activity labels and manifest
python scripts/data/build_events.py                 # turn-taking events
```

`configs/exclusions.json` lists the two meetings that are excluded from all experiments (AMI IS1003b, AliMeeting R1019_M4056); the data scripts combine it with the exclusions found by the audit. Manifest paths keep the `AMI_Dataset/` and `AliMeeting_Dataset/` prefixes, which are resolved against `RTT_AMI_ROOT` and `RTT_ALIMEETING_ROOT`; below those roots, the directory layout follows the official downloads.

## 2. FA Predictor

```
python scripts/fa/build_features.py --workers 12
python scripts/fa/train.py --name fa_reference --iters 8000
python scripts/fa/train.py --name fa_long --iters 24000
python scripts/fa/run_baselines.py --workers 12     # rule baselines on the development meetings
python scripts/fa/compare_dev.py                    # development comparison of the two runs
cp -r $RTT_DATA_DIR/models/fa/fa_long $RTT_DATA_DIR/models/fa/fa_predictor
python scripts/fa/evaluate_test.py                  # single evaluation on the test meetings
python scripts/fa/summary.py --split test
bash scripts/fa/run_baselines_auc.sh                # threshold-free AUROC of the rule baselines
bash scripts/fa/run_ablations.sh                    # feature ablations
python scripts/fa/ablation.py
```

## 3. GB Policy

```
python scripts/gb/cache_fa_outputs.py --splits dev
python scripts/gb/build_pseudo_agent.py --split dev
python scripts/gb/tune_baseline.py
python scripts/gb/tune_dev.py
python scripts/gb/build_dev_features.py
python scripts/gb/nested_select.py                  # nested out-of-fold selection on the development meetings
python scripts/gb/fit.py                            # fits the policy on all development meetings
```

## 4. Temporal, SA, SA + Audio and SA + Text policies

```
for fold in 0 1 2 3 4; do python scripts/fa/train_fold.py --fold $fold; done     # out-of-fold FA Predictor outputs
python scripts/policy/make_split.py
python scripts/policy/build_dev_targets.py
python scripts/policy/build_dev_inputs.py
python scripts/policy/build_dev_labels.py
python scripts/policy/build_train_tables.py
python scripts/policy/build_evidence.py
python scripts/policy/build_next_onset.py
python scripts/policy/build_sa_targets.py

for policy in temporal sa; do
  python scripts/policy/train.py --policy $policy --mode select
  python scripts/policy/select_epoch.py --policy $policy
  python scripts/policy/train.py --policy $policy --mode final
  python scripts/policy/score.py --policy $policy
  python scripts/policy/evaluate.py --policy $policy
done
python scripts/heldout/audit_masks.py               # rates of the plausibility masks on the development meetings
```

SA + Audio needs the frozen XLS-R encoder (`RTT_XLSR_MODEL`):

```
python scripts/policy/extract_acoustic.py trainval
python scripts/policy/extract_acoustic.py dev
python scripts/policy/build_acoustic_tables.py
python scripts/policy/train.py --policy sa_audio --mode select
python scripts/policy/select_epoch.py --policy sa_audio
python scripts/policy/train.py --policy sa_audio --mode final
python scripts/policy/score.py --policy sa_audio
python scripts/policy/evaluate.py --policy sa_audio --compare sa
```

SA + Text needs the streaming ASR and language model (`RTT_NEMOTRON_MODEL`, `RTT_QWEN_MODEL`); the text stages run in order:

```
python scripts/text/gate_audio.py trainval
python scripts/text/extract_asr.py trainval 0 1
python scripts/text/build_context.py build trainval
python scripts/text/qwen_features.py extract
python scripts/text/build_tables.py pca
python scripts/text/build_tables.py assemble trainval
python scripts/text/build_tables.py stats
python scripts/policy/train.py --policy sa_text --mode select      # then select_epoch, final, score, evaluate as above
```

Operating points (speak and backchannel thresholds) selected on the development meetings are stored in `configs/operating_points.json`.

## 5. Held-out evaluation

```
python scripts/gb/cache_fa_outputs.py --splits test --allow_test
python scripts/gb/build_pseudo_agent.py --split test
python scripts/heldout/build_labels.py test
python scripts/heldout/infer.py test
python scripts/heldout/evaluate.py test
```

## 6. Rating study

```
python scripts/study/analyse.py --ratings data/study/ratings.csv
```

## 7. Local timing benchmark

```sh
python scripts/timing/benchmark.py --label "machine name" --meetings ami:ES2003a alimeeting:R8001_M8004
```

The benchmark uses the local inference engine. It measures from when the last sample of the 100 ms chunk would be available to when the decision is ready. The measurement includes feature extraction, the two models and engine overhead. Network transport, microphone buffering and speech synthesis are outside that measurement. The benchmark also accepts the [packaged excerpts](../data/demo_clips/README.md), for example `--meetings ami-excerpt:ES2003a_980-1050`.

## 8. Browser demonstration

The [online demo](https://ruddy-realtimeturn.hf.space/) and the local app use the same code in [hosted/](../hosted/) and [demo/browser/](../demo/browser/). The hosted demo is available without an account or access code. Locally, the app binds to loopback by default and can use the verified weights archive without Hub credentials.

### Run locally

Follow the [README setup instructions to launch and open the browser app](../README.md#run-locally). Both bundled 70 s recordings are available immediately.

- **Replay** plays a recording and shows each participant on a separate lane.
- **Live + Replay** pairs one to four browser microphones with one selected recorded channel. Use headphones in this mode.
- **Live** uses one to four browser microphones, each one participant; everyone sharing a microphone counts as that participant. With a single microphone the app adds a silent companion lane (the engine needs at least two lanes). Forecasts and uncertainty are shown, but the policy practically never selects an action: it was fitted on meetings with several active participants, and a lane of digital silence lies outside that data. Selections appear with two or more microphones or in Live + Replay.

Replay and Live + Replay can run for up to 300 s when the selected recording is long enough. Live can run for up to 120 s. The server runs one inference session at a time. For microphone modes, get consent from everyone audible, tick the consent box and grant microphone access in the browser. The device menu populates after permission. **Add microphone** adds up to three more devices; each must be different. The page captures all microphones in one Web Audio graph, so they share one clock, and sends one 20 ms block per microphone in each packet.

The base dependencies are defined in `pyproject.toml`. From the repository root, `python -m pip install -r requirements.txt` invokes the same editable install. The inference frontend uses Silero VAD 6.2.3 and the frozen GB Policy uses scikit-learn 1.9.0. These are pinned so a clean installation uses the verified frontend and can load the serialized policy. Use `python scripts/verify.py` after installing the [frozen weights](../weights/README.md) when validating a different machine.

### Recording sources

The online library includes 44 complete held-out recordings and selected five-minute windows from training and development meetings, plus the two packaged excerpts. One AMI opening window is withheld. Source audio is stored as lossless FLAC and served as WAV with credits and licence links. The interface labels each partition and lets visitors choose the meeting, window, start time, duration and participant channel.

If you already have an authorised local copy of the verified library, run `export RTT_AUDIO_DIR=/path/to/library` before starting the browser app. The directory must hold the approved `manifest.json` and its matching `audio/` FLAC tree. The default open mode requires the approved manifest digest and applies the same withheld-window exclusion as the hosted app. Preparing the research corpora for evaluation creates a different manifest for the advanced USB demo below.

Every replay starts from an empty engine state and recomputes predictions. Excerpt warm-up and the differences from continuous meeting replay are described in [the excerpt guide](../data/demo_clips/README.md). Demo replays illustrate the system; they are not part of the reported evaluation.

### Advanced local USB demo

Use the advanced USB interface when you want capture through PortAudio on the machine running the server (devices must record at 16 kHz natively), or want to replay from a prepared corpus manifest. It also supports the packaged excerpts. Install the verified weights with `scripts/fetch_weights.py`, then run the launcher from the repository root.

```sh
python scripts/demo/serve.py
```

Open the address printed by the launcher. The USB interface lists prepared meetings by partition when `processed/manifest.csv` exists under the data directory (`data/` by default, or `RTT_DATA_DIR`). For USB capture, the microphones must be visible to the host's PortAudio installation. Capture is local and the default logs contain numerical states.

### Verification and demo limits

Run `python scripts/verify.py` after installing the [frozen weights](../weights/README.md). The verifier checks all eight WAV hashes and the inference-artifact hashes before loading, repeats deterministic inference, compares actions exactly and per-step probabilities within `1e-3`, and replays both 70-second real-speech excerpts through the local engine and advanced server. Set `RTT_WEIGHTS_ARCHIVE` to an authorised local archive path to include browser HTTP and WebSocket replay. It reports processing latency and every step over 100 ms. Real-time performance is separate from functional and numerical agreement: the system is soft real time, and the 100 ms target is not guaranteed. These 700-step real-speech checks differ from the 300-step four-participant sequence described in the paper appendix; they do not reproduce that timing experiment.

A separate cross-environment comparison matched candidate, fired and final actions and voice flags on both 700-step excerpts and 300 generated-audio steps. An independent run matched actions and voice flags over 1,400 replay and 200 live steps. Forecasts and uncertainties differed by at most `5.4e-6`. Policy probabilities differed at Mandarin steps 255 and 572 by `1.0471e-3` and `6.6e-4`; the first exceeds the `1e-3` comparison tolerance, although final actions matched.

**Local engine benchmark.** In addition to the paper's machine-specific results above, a paced verifier run under the current pins (PyTorch 2.10.0) on an ARM host whose model was not recorded had 17/1,400 engine steps over 100 ms (English median 28.18 ms, p95 38.19 ms; Mandarin median 27.62 ms, p95 34.27 ms; maximum 234.77 ms). The browser WebSocket replay had 13/1,400 misses; the advanced server had 315/1,400. These results are not Apple M4 measurements.

**Hosted server and browser timing.** On a CPU Basic server (2 vCPU), more than 8,000 replay, simulated-microphone and paced-audio steps had medians of 16–37 ms and maxima of 31–82 ms, with no misses when stalls were not injected. Separate 1,200-step browser-microphone runs recorded one 115 ms step and zero misses. Server timing starts at the scheduled replay tick or the last live packet and includes queue wait, but excludes network transport, browser buffering and physical capture and playback. The server accepts up to 1 s of delayed microphone audio; longer stalls end the session. In a 300 s browser replay, displayed steps ranged from −14 to +7 ms against the browser audio-output clock (median −2 ms; drift 0.04 ms/min). The browser may not know output-device delay, for example from Bluetooth.

**Physical microphones and privacy.** On Linux, two USB microphones were tested together in Live and Live + Replay. Speech was detected on both channels; SPEAK and BACKCHANNEL actions occurred, with 9–11 ms median decision latency and no 100 ms misses. Three or four simultaneous physical microphones were not tested. Microphone-to-replay synchronisation, browser-to-server latency, concurrent inference and wake after platform inactivity remain unmeasured. Hosted microphone audio is streamed over an encrypted connection and processed in memory; the application does not write audio or session history to disk.

## Scientific protocol and results

The streaming engine receives 16 kHz audio for each participant, advances every 100 ms and uses only audio available by that tick. The deployed inference pipeline uses no transcript or label. The offline research comparison includes the acoustic and semantic extensions listed below.

### Policies

| Policy | `--policy` | Description |
|---|---|---|
| GB Policy | – | two classifiers on 46 causal features; **live-demo default** |
| Temporal Policy | `temporal` | transformer over the last 10 s of FA Predictor outputs, without support alignment |
| SA Policy | `sa` | the same network trained with support-aligned targets; **strongest policy in the primary automatic evaluation** |
| SA + Audio | `sa_audio` | SA Policy with a frozen XLS-R acoustic branch |
| SA + Text | `sa_text` | SA Policy with a causal streaming-ASR and Qwen text branch |

The live demo keeps the GB Policy because the human study showed no reliable overall preference for the SA Policy ([Human study](#human-study)).

### Corpora and split

| Corpus | Language | Role |
|---|---|---|
| [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) | English | multiparty meetings |
| [AliMeeting](https://www.openslr.org/119/) | Mandarin | multiparty meetings |

Meetings from AMI and AliMeeting have distinct roles in the released policy pipeline. For the SA Policy, the training epoch is selected with 287 of the 327 training meetings used for fitting and 40 held out; the selected configuration is then retrained on all 327 training meetings to that epoch, and this final checkpoint is the one evaluated on the held-out meetings. The FA Predictor is fitted on the 327 training meetings; its checkpoint was selected on the 34 development meetings, which were not used to fit its parameters. The GB Policy is fitted on the same 34-meeting development set, on which the operating points of the temporal policies are also chosen. Final policy evaluation uses 44 held-out meetings (24 AMI, 20 AliMeeting). The held-out meetings were evaluated once after the models were frozen, but had been used for an earlier FA Predictor evaluation and an earlier policy generation, so they are not described as untouched. Two meetings are excluded according to [the exclusion list](../configs/exclusions.json). The complete AMI and AliMeeting corpora are not included in this repository (two short demonstration excerpts are; see [Recording sources](#recording-sources)); users must obtain the corpora from their official sources under the original licences. Please cite the corpora: J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005 ([doi:10.1007/11677482_3](https://doi.org/10.1007/11677482_3)); F. Yu et al., "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge", ICASSP 2022 ([doi:10.1109/ICASSP43922.2022.9746465](https://doi.org/10.1109/ICASSP43922.2022.9746465)).

### Detailed results

All results are on held-out meetings, as reported in the paper. Intervals are 95% intervals.

#### FA Predictor

| | AMI (24 meetings) | AliMeeting (20 meetings) |
|---|---|---|
| Future-activity AUPRC | 0.823 [0.802, 0.843] | 0.855 [0.835, 0.875] |
| Best rule-baseline AUPRC | 0.620 | 0.709 |
| Shift/hold AUROC at 0 / 200 / 500 / 1000 ms | 0.781 / 0.822 / 0.842 / 0.835 | 0.828 / 0.838 / 0.838 / 0.831 |
| Next-speaker top-1 accuracy at 500 ms | 0.620 [0.588, 0.650] | 0.811 [0.693, 0.906] |
| Chance level for next-speaker accuracy | 0.34 | 0.72 |

These come from the single held-out FA Predictor evaluation performed after the model was frozen. The best rule baseline is the best of three rule baselines (speaker change, release plus a delay, silence threshold). On AMI the next-speaker accuracy is clearly above chance. On AliMeeting its interval includes the chance level (and a rule baseline reaches 0.792), so that metric does not show an advantage.

#### Action policies

44 held-out meetings (24 AMI, 20 AliMeeting). Intervals are meeting-level bootstrap intervals.

| | GB Policy | SA Policy | SA − GB |
|---|---|---|---|
| Macro-F1, 0–0.50 s window | 0.329 | 0.369 | +0.040 [0.018, 0.061] |
| Cut-ins per agent-hour | 3.67 | 1.06 | −2.61 (about 71% fewer) |
| False starts per agent-hour | 16.90 | 4.06 | −12.84 (about 76% fewer) |
| Macro-F1, legacy corpus-event evaluation | 0.305 | 0.262 | −0.042 [−0.055, −0.028] |

- **The ordering depends on the evaluation.** The SA Policy is better under the primary plausibility-filtered evaluation; the legacy corpus-event evaluation orders the two policies the other way. Neither is presented as universally superior.

#### Human study

Blind rating of emitted decisions: 12 raters (English and Mandarin) rated 120 clips of decisions made by the two policies.

- Mean rating difference SA − GB: **−0.29** on a 5-point scale, 95% CI [−0.80, 0.21].
- **There is no reliable overall difference**, so the study does not show a listener preference for either policy. The live demo therefore keeps the GB Policy.

#### Real-time performance

End-to-end decision latency (FA Predictor + GB Policy, four participants, 6,000 steps of replayed AMI and AliMeeting audio against the 100 ms deadline): median 27.2 ms, p95 28.3 ms, maximum 42.2 ms, no missed deadline on an Intel i7-12700 (Linux). On an Apple M4 (macOS) the median is 13.5 ms and 6 of 6,000 steps (0.1%, all on AliMeeting) exceeded the deadline, worst case 184.0 ms. Speech synthesis, network transport and microphone buffering are not included. RealTimeTurn is a soft real-time system: the 100 ms deadline is a target, not a guarantee, and misses depend on hardware and operating-system scheduling.

## Verification coverage

Validation was staged against stored inputs and outputs; the complete pipeline was not run from the raw corpora.

- Released checkpoints load with exact key and shape matching (`torch.load(..., weights_only=True)`). Re-scoring development meetings reproduces the stored Temporal, SA, SA + Audio and SA + Text scores (largest absolute difference `8e-7`, attributable to batch-size rounding; SA + Audio and SA + Text are identical).
- The evaluator reproduces the stored SA Policy results, including its decoder grid, selected operating point, paired comparisons and controls. Short training runs reproduce the reference weights, EMA weights, feature statistics and scores for all four policies. Refitting the GB Policy reproduces its thresholds and predictions on the development rows.
- Data audits reproduce the stored AMI and AliMeeting meeting tables and event tables byte for byte. The policy input, target, label, training, evidence and onset tables, development features and meeting split reproduce their stored versions.
- `scripts/study/analyse.py` reproduces the rating-study statistics in `data/study/ratings.csv`.

The reported checks do not include full model retraining or an end-to-end run from the raw corpora. They also do not run voice-activity labelling, every feature-extraction and model-training stage, nested GB selection, audio and text feature extraction, held-out inference and evaluation in one sequence.
