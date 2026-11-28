# Reproducing the experiments

Set the data locations once (see the README), then run the stages below from the repository root. Every script accepts `--data-dir`, `--results-dir`, `--ami-root` and `--alimeeting-root` in place of the environment variables. Scripts without options take the positional arguments shown below, or none. Importing a script does not run it. The stage order follows the inputs and outputs of each script.

The corpora must be obtained from their official sources (the demo alone does not need them: `data/demo_clips/` holds two short, separately licensed excerpts). Training the neural models needs a CUDA GPU; evaluation of the released checkpoints and the demo run on a CPU or GPU.

## 1. Data preparation

```
python scripts/data/audit_ami.py --ami-dir $RTT_AMI_ROOT
python scripts/data/audit_alimeeting.py --ali-dir $RTT_ALIMEETING_ROOT
python scripts/data/build_va.py --workers 12        # 50 Hz voice-activity labels and manifest
python scripts/data/build_events.py                 # turn-taking events
```

`configs/exclusions.json` lists the two meetings that are excluded from all experiments (AMI IS1003b, AliMeeting R1019_M4056); the data scripts combine it with the exclusions found by the audit. Manifest paths keep the `AMI_Dataset/` and `AliMeeting_Dataset/` prefixes, which are resolved against `RTT_AMI_ROOT` and `RTT_ALIMEETING_ROOT`; the directory layout below those roots is the one of the official downloads.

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

## 7. Timing and demo

```
python scripts/timing/benchmark.py --label "machine name" --meetings ami:ES2003a alimeeting:R8001_M8004
python scripts/demo/serve.py --port 8791
```

The demo starts without any corpus. Its meeting menu lists the two excerpts in `data/demo_clips/` (`ami-excerpt:ES2003a_980-1050`, `alimeeting-excerpt:R8001_M8004_760-830`) and, if `data/processed/manifest.csv` exists, the prepared corpus meetings of every partition (`train`, `dev` and the 44 held-out `test` meetings), labelled with their partition. The excerpts can also be used with the benchmark (`--meetings ami-excerpt:ES2003a_980-1050`). `scripts/data/make_demo_clips.py` regenerates them byte for byte from the original corpora (`--ami-root`, `--alimeeting-root`, `--out data/demo_clips`); `data/demo_clips/README.md` explains how the windows were chosen and `ATTRIBUTION.md` records the sources, licences, timestamps, channel mapping and changes. Replaying a 70 s excerpt gives the same forecasts, actions and fires as replaying the same 70 s of the full recording from the same start sample (start 980 s and 760 s in the page); only the measured latency differs. Both start from an empty model state, so neither equals a continuous replay of the meeting from its beginning; `data/demo_clips/README.md` quantifies the difference.

## 8. Browser-hosted demonstration (separate deployment)

A separately maintained browser deployment (Protected Hugging Face Docker Space, CPU Basic, 2 vCPU; open to anyone at https://ruddy-realtimeturn.hf.space/ with no account or access code) runs the same frozen pipeline. Its source is not in this repository, and its model repository and audio dataset are private. The scientific code and the three frozen files it uses (`fa_predictor.pt`, `gb_policy.joblib`, `feature_stats.npz`) are unchanged from this release (byte-identical code copies; the files have the SHA-256 digests of the weights archive). Measured between the hosted application and the local engine of this repository (four properties, kept apart):

- **Checkpoint integrity:** the three artifacts match the archive digests and are verified before loading.
- **Repeated-run determinism:** two hosted replays of the Mandarin excerpt, and two local repeats, were bit-identical within their own environment.
- **Action agreement:** with 1,600-sample chunks from an empty state, candidate, fired and final actions and voice flags were identical at every step of both 700-step excerpt replays and 300 generated-audio steps; an independent re-run agreed on 1,400 replay and 200 microphone steps.
- **Numerical agreement across environments (not bitwise):** forecasts and uncertainties differ by at most 5.4e-6. Policy probabilities are identical except at zero-based Mandarin steps 255 (difference 1.0471e-3) and 572 (6.6e-4); the first exceeds the 1e-3 tolerance, which was kept. At both steps the forecast differences changed the route through some tree splits of the frozen GB Policy without crossing a decision threshold. Disabling oneDNN in the local run gives a probability difference of 0, which points to CPU-backend arithmetic.

**Running the browser application locally.** `RTT_WEIGHTS_ARCHIVE=/path/to/realtimeturn_weights_20261124.tar.gz python -m hosted.app` serves the hosted interface at http://127.0.0.1:7860/ with the two excerpts (add `RTT_AUDIO_DIR` for a local copy of the recording library). The server code in `hosted/` and the page in `demo/browser/` are the files deployed to the Space; the deployment differs only in configuration (origin, private Hub weights and audio, access mode). The weights are checked against their SHA-256 digests before loading, as in the deployment.

**Recording library (hosted only).** 1,126 options from 405 meetings: the 44 complete held-out meetings, and three continuous five-minute windows (start, middle, end of the available range, chosen from meeting length alone) from each of the 361 TRAIN and DEV meetings, with one window withheld for a documented content concern; plus the two excerpts. The private audio library stores lossless FLAC checked sample for sample against the source recordings. The application serves selected windows as WAV. Replay windows are at most 300 s, start from an empty model state, recompute the forecasts, and are not part of any evaluation. The 44 held-out meetings were never excluded from the local menu; they were left out of an earlier library inventory by scoping only. Replaying them recomputes forecasts that differ from the stored (float16) evaluation arrays by about 1e-4 on average and by at most a few 1e-3 in the cases checked, and changes no scored result.

Server-side decision time on CPU Basic (scheduled tick, or last live packet, to decision) varies between runs: medians 16-37 ms and maxima 31-82 ms across replays of 70-300 s, browser microphone sessions with a simulated device and paced generated-audio sessions, with no step over 100 ms in more than 8,000 steps without injected network stalls (earlier runs: English and Mandarin 700-step replays, medians 19.9 and 22.5 ms; independent repeat 33.6 and 34.2 ms). One earlier 120 s browser microphone session had one step at 115 ms in 1,200, and a non-browser client that sent audio before the running notification saw first-step misses. During a 300 s replay the displayed step stayed within -14 to +7 ms of the browser audio output clock (median -2 ms, drift 0.04 ms/min); device output latency (for example Bluetooth) is not always reported to the browser. Timing excludes network transport, browser buffering, capture and playback.

Live sessions need a steady connection: the server queues up to 1 s of 20 ms audio packets, so a brief network stall followed by a catch-up burst does not end the session, while longer stalls end it with a connection message. Time a queued step waits is included in the reported processing time and counts toward deadline misses. The Hugging Face proxy in front of the Space reflects the requesting origin in CORS headers (without credentials); this is an infrastructure behaviour, and the application itself accepts session tickets and WebSocket connections only from its own origin.

Not measured or not run: browser-to-server latency, microphone-to-playback offset and drift, sessions beyond 120 s, concurrent users beyond the busy response of the one-session policy, and wake-up after idle. Functional use of all three modes with physical microphones was checked by hand and is not a quantitative measurement.

## Verification status

What has been checked, and what has not. Each stage was checked on its own, starting from the stored outputs of the preceding stage; the stages were not chained from the raw corpora.

Checked:

- The released checkpoints load with exact key and shape matching (`torch.load(..., weights_only=True)`).
- Re-scoring the development meetings with the released Temporal, SA, SA + Audio and SA + Text checkpoints reproduces the stored scores (largest absolute difference 8e-7, batch-size rounding; identical for SA + Audio and SA + Text).
- The evaluator reproduces the stored SA Policy result exactly (decoder grid, selected operating point, paired comparisons, controls).
- Short smoke-training runs of `scripts/policy/train.py` for all four policies produce the same weights, EMA weights, feature statistics and scores as the reference implementation of each policy.
- `scripts/gb/fit.py` refits the GB Policy from the development tables and the stored selection results and gives the same thresholds and identical predictions on all development rows.
- The live engine produces bit-identical decisions to the reference implementation on 2,400 steps of AMI and AliMeeting audio, and `scripts/verify.py` passes on a clean installation. A weights archive with a wrong hash is refused.
- The demonstration excerpts hold exactly the samples of the original recordings (16 kHz, sample-aligned channels), the demo starts and replays both of them on a clean installation with no corpus present, and replaying an excerpt gives forecasts, actions and fires identical to replaying the same 70 s of the full recording from the same start sample (both start from an empty state; maximum difference 0.0). Against a continuous replay from the start of the meeting, the fired action differs in 0 of 600 steps of the 60 s window of interest (English) and 7 of 600 (Mandarin). `scripts/verify.py` checks the excerpt checksums and replays 10 s of each.
- `scripts/data/audit_ami.py` and `scripts/data/audit_alimeeting.py` reproduce the stored meeting tables byte for byte, and `scripts/data/build_events.py` reproduces the stored event tables.
- `build_dev_targets`, `build_dev_inputs`, `build_dev_labels`, `build_train_tables`, `build_next_onset`, `build_evidence`, `build_sa_targets` and `scripts/gb/build_dev_features.py` reproduce the stored arrays exactly; `scripts/heldout/build_labels.py dev` reproduces the stored development labels and audit; `make_split.py` reproduces the stored meeting split.
- `scripts/study/analyse.py` reproduces the reported rating-study statistics from `data/study/ratings.csv`.

Not re-run end to end for this release:

- A complete retraining of any model from the raw corpora.
- Voice-activity labelling of the audio (`build_va.py`), feature extraction, FA Predictor training, the nested GB selection, the audio/ASR/Qwen feature extraction, held-out inference and evaluation, and the timing benchmark. These scripts were restored with configurable paths and were checked to compile, import without side effects and print `--help` where they take options; the stage order above follows their inputs and outputs and has not been executed in sequence.

## Identifiers kept for compatibility

Some names come from the experiment records and are kept so that stored results and checkpoints stay readable by the scripts: result and file names such as `P3C_QWEN_INVARIANCE.json`, the GB variant keys `v2` and `F46_2b`, the manifest column `split_std`, and the run names stored inside checkpoint files (for example `P1-SUP-T10` for the SA Policy). The table in [weights/README.md](../weights/README.md) maps each checkpoint file to its policy.
