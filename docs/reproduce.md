# Reproducing the experiments

Run these commands from the repository root after [installation from source](../README.md#run-locally). Training the neural models uses CUDA. The demo and evaluation of the frozen checkpoints can run on CPU.

The [Zenodo release](https://doi.org/10.5281/zenodo.24853541) (version 1.1.0) includes the complete research weights archive, `realtimeturn_weights_20261124.tar.gz`, and the standalone demonstration package, `RealTimeTurn-demo-final.zip`. This guide covers the full research repository; the ZIP is intended for local demonstration and verification, not full corpus-level reproduction. Both archives remain restricted on Zenodo and are not publicly downloadable. See [weights and access information](../weights/README.md).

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

The recommended local demo and the [online demo](https://ruddy-realtimeturn.hf.space/) share the application code in [hosted/](../hosted/) and [demo/browser/](../demo/browser/). The Hugging Face Space's deployment repository, container configuration, credentials, pinned model repository and pinned recording store are private. The application itself is accessible online without an account or access code. Locally, the app binds to loopback by default and can use the same verified archive without Hub credentials.

### Run locally

Follow the [README setup instructions to launch and open the browser app](../README.md#run-locally). Both bundled 70 s recordings are available immediately.

- **Replay** plays a recording and shows each participant on a separate lane.
- **Live + Replay** pairs one to four browser microphones with one selected recorded channel. Use headphones in this mode.
- **Live** uses one to four browser microphones, each one participant; everyone sharing a microphone counts as that participant. With a single microphone the app adds a silent companion lane (the engine needs at least two lanes). Forecasts and uncertainty are shown, but the policy practically never selects an action: it was fitted on meetings with several active participants, and a lane of digital silence lies outside that data. Selections appear with two or more microphones or in Live + Replay.

Replay and Live + Replay can run for up to 300 s when the selected recording is long enough. Live can run for up to 120 s. The server runs one inference session at a time. For microphone modes, get consent from everyone audible, tick the consent box and grant microphone access in the browser. The device menu populates after permission. **Add microphone** adds up to three more devices; each must be different. The page captures all microphones in one Web Audio graph, so they share one clock, and sends one 20 ms block per microphone in each packet.

The base dependencies are defined in `pyproject.toml`. From the repository root, `python -m pip install -r requirements.txt` invokes the same editable install. The inference frontend uses Silero VAD 6.2.3 and the frozen GB Policy uses scikit-learn 1.9.0. These are pinned so a clean installation uses the verified frontend and can load the serialized policy. Use `python scripts/verify.py` after installing the [frozen weights](../weights/README.md) when validating a different machine.

### Recording sources

The online library contains 1,126 approved entries from 405 meetings, plus the two packaged excerpts. It includes 44 complete held-out recordings and three five-minute windows (start, middle and end, selected by meeting length) per TRAIN and DEV meeting, with one AMI opening window withheld. The library stores sample-verified lossless FLAC. The application serves selected windows as WAV with credits and licence links. The interface labels the partition and lets visitors choose the meeting, window, start time, duration and recorded participant channel.

If you already have an authorised local copy of the verified library, run `export RTT_AUDIO_DIR=/path/to/library` before starting the browser app. The directory must hold the approved `manifest.json` and its matching `audio/` FLAC tree. The default open mode requires the approved manifest digest and applies the same withheld-window exclusion as the hosted app. Preparing the research corpora for evaluation creates a different manifest for the advanced USB demo below.

Every replay begins from an empty engine state and recomputes predictions. For the packaged excerpts, the outputs match the corresponding window when the engine starts at the same sample in the full recording. Continuous replay from the start of a meeting has a different history. For the held-out recordings checked, replay forecasts differed from stored float16 evaluation arrays by about 1e-4 on average and at most a few 1e-3. These replays illustrate the system and are outside the reported evaluation. [Excerpt preparation, timing and warm-up](../data/demo_clips/README.md)

### Advanced local USB demo

Use the advanced USB interface when you want capture through PortAudio on the machine running the server (devices must record at 16 kHz natively), or want to replay from a prepared corpus manifest. It also supports the packaged excerpts. Install the verified weights with `scripts/fetch_weights.py`, then run the launcher from the repository root.

```sh
python scripts/demo/serve.py
```

Open the address printed by the launcher. The USB interface lists prepared meetings by partition when `processed/manifest.csv` exists under the data directory (`data/` by default, or `RTT_DATA_DIR`). For USB capture, the microphones must be visible to the host's PortAudio installation. Capture is local and the default logs contain numerical states.

### Hosted verification and limits

**Frozen output checks.** The three artifacts used for inference match the frozen archive digests and are verified before loading. Repeated Mandarin replays were bit-identical within each environment. Across environments, candidate, fired and final actions and voice flags matched on both 700-step excerpt replays and 300 generated-audio steps. An independent run agreed on 1,400 replay and 200 live steps. In the original replay comparison, forecasts and uncertainties differed by at most 5.4e-6. Policy probabilities differed at zero-based Mandarin steps 255 and 572 (1.0471e-3 and 6.6e-4). Step 255 exceeds the unchanged 1e-3 tolerance. CPU-backend differences moved forecasts across tree splits without changing the final actions. Disabling oneDNN locally eliminated the two probability differences.

**Server decision time.** On CPU Basic (2 vCPU), reported replays of 70–300 s, simulated browser microphone sessions and paced generated-audio sessions had medians of 16–37 ms and maxima of 31–82 ms, with no step above 100 ms in that series of more than 8,000 steps without injected stalls. In a separate earlier 1,200-step browser microphone run, one step took 115 ms. A later 1,200-step browser run on the updated deployment completed with zero misses. Two first-step misses occurred in direct-client runs that sent audio before the running notification. The measurement starts at the scheduled replay tick or the last live packet for that step. Queue wait is included. Network transport, browser buffering and physical capture and playback are outside this measurement. The server can absorb up to 1 s of delayed microphone audio, subject to queue and pacing limits. Longer stalls end the session.

**Browser playback alignment.** In one 300 s replay the 5th–95th percentile range of the displayed step relative to the browser’s audio output clock was −14 to +7 ms, with a −2 ms median and 0.04 ms/min drift. This compares browser clocks. Output-device delay, for example from Bluetooth, may be unavailable to the browser.

**Microphone tests.** *Physical, earlier deployment:* on 26 November the authors used the hosted English and Mandarin Replay, Live with a physical microphone, and Live + Replay with headphones and recorded speech. *Simulated, final deployment:* automated browser regressions exercised Replay, Live + Replay and Live with generated microphone input, including channel mapping and consent withdrawal. *Device access, final deployment:* Chrome listed and opened the physical microphones of a Linux test machine in both the online and local apps. *Physical, multiple microphones (30 November):* on a Linux machine with two USB microphones, the local app captured both together as two participants in Live and, with a recorded participant, in Live + Replay; speech was detected on each lane, SPEAK and BACKCHANNEL selections occurred, and no step exceeded 100 ms (medians 9-11 ms). The authors also tested the reviewer package independently. Three or four simultaneous physical microphones were not tested. Physical microphone-to-replay offset and drift, browser-to-server latency, concurrent inference and automatic wake after platform inactivity remain unmeasured.

**Privacy and origin checks.** Hosted microphone audio is streamed over an encrypted connection and processed in memory. The app writes neither microphone audio nor session history to disk. The hosting proxy may reflect the requesting origin in CORS headers without credentials. Application tickets and inference WebSockets still require the app’s own origin.

## Scientific protocol and results

The streaming engine receives 16 kHz audio for each participant, advances every 100 ms and uses only audio available by that tick. The deployed inference pipeline uses no transcript or label. The offline research comparison includes the acoustic and semantic extensions listed below.

### Policies

| Policy | `--policy` | Description |
|---|---|---|
| GB Policy | – | previous gradient-boosted policy: two classifiers on 46 causal features; **live-demo default** |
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

## Verification status

What has been checked, and what has not. Each stage was checked on its own, starting from the stored outputs of the preceding stage; the stages were not chained from the raw corpora.

Checked:

- The released checkpoints load with exact key and shape matching (`torch.load(..., weights_only=True)`).
- Re-scoring the development meetings with the released Temporal, SA, SA + Audio and SA + Text checkpoints reproduces the stored scores (largest absolute difference 8e-7, batch-size rounding; identical for SA + Audio and SA + Text).
- The evaluator reproduces the stored SA Policy result exactly (decoder grid, selected operating point, paired comparisons, controls).
- Short smoke-training runs of `scripts/policy/train.py` for all four policies produce the same weights, EMA weights, feature statistics and scores as the reference implementation of each policy.
- `scripts/gb/fit.py` refits the GB Policy from the development tables and the stored selection results and gives the same thresholds and identical predictions on all development rows.
- `scripts/verify.py` checks the live engine against deterministic full-length references for both packaged 70-second recordings (700 steps each). It checks exact action decisions and probability differences below 1e-3, then repeats inference and compares outputs. These two real-speech reference sequences supersede the 300-step four-participant test sequence described in the paper's appendix; the frozen artifacts and agreement criteria are unchanged. A weights archive with a wrong hash, and a missing or altered inference artifact, are refused before deserialisation.
- The demonstration excerpts hold exactly the samples of the original recordings (16 kHz, sample-aligned channels), and both interfaces can replay them without a corpus download. The verifier checks all eight WAV hashes, full-length frozen outputs, repeated inference, and complete 70-second replays of both excerpts through the advanced local server. When `RTT_WEIGHTS_ARCHIVE` is set, it also tests a full replay through the browser application's local HTTP and WebSocket interface. It reports latency distributions and every step over the 100 ms deadline. Replaying an excerpt gives forecasts, actions and fires identical to replaying the same 70 s of the full recording from the same start sample (both start from an empty state; maximum difference 0.0). Against a continuous replay from the start of the meeting, the fired action differs in 0 of 600 steps of the 60 s window of interest (English) and 7 of 600 (Mandarin).
- With the current pinned dependencies (PyTorch 2.10.0), on an ARM host whose processor model was not recorded, the verifier reproduced the exact reference actions on both 700-step recordings (largest probability difference about 5e-9). Its paced engine replay had 17 of 1,400 steps above 100 ms (medians 28.18 ms English and 27.62 ms Mandarin, p95 38.19 and 34.27 ms, maximum 234.77 ms). The browser WebSocket replay had 13 of 1,400 steps above 100 ms and the advanced local server 315 of 1,400. These timings are not Apple M4 results and are separate from the paced benchmark above.
- `scripts/data/audit_ami.py` and `scripts/data/audit_alimeeting.py` reproduce the stored meeting tables byte for byte, and `scripts/data/build_events.py` reproduces the stored event tables.
- `build_dev_targets`, `build_dev_inputs`, `build_dev_labels`, `build_train_tables`, `build_next_onset`, `build_evidence`, `build_sa_targets` and `scripts/gb/build_dev_features.py` reproduce the stored arrays exactly; `scripts/heldout/build_labels.py dev` reproduces the stored development labels and audit; `make_split.py` reproduces the stored meeting split.
- `scripts/study/analyse.py` reproduces the reported rating-study statistics from `data/study/ratings.csv`.

Not re-run end to end for this release:

- A complete retraining of any model from the raw corpora.
- Voice-activity labelling of the audio (`build_va.py`), feature extraction, FA Predictor training, the nested GB selection, the audio/ASR/Qwen feature extraction, held-out inference and evaluation, and the timing benchmark. These scripts were restored with configurable paths and were checked to compile, import without side effects and print `--help` where they take options; the stage order above follows their inputs and outputs and has not been executed in sequence.

## Identifiers kept for compatibility

Some names come from the experiment records and are kept so that stored results and checkpoints stay readable by the scripts: result and file names such as `P3C_QWEN_INVARIANCE.json`, the GB variant keys `v2` and `F46_2b`, the manifest column `split_std`, and the run names stored inside checkpoint files (for example `P1-SUP-T10` for the SA Policy). The table in [weights/README.md](../weights/README.md) maps each checkpoint file to its policy.
