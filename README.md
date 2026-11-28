<div align="center">

# RealTimeTurn

### An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection

Rutherford A. Patamia<sup>1</sup> · Tianyuan Liu<sup>1</sup> · Ming Liu<sup>1</sup> · Wei Luo<sup>1</sup> · Ye Zhu<sup>2</sup> · Akan Cosgun<sup>3</sup>

<sup>1</sup> School of Information Technology, Deakin University, Melbourne, VIC, Australia · <sup>2</sup> Frontier AI Limited, Hong Kong SAR · <sup>3</sup> Arm, Cambridge, United Kingdom

**[Try the browser demo](https://ruddy-realtimeturn.hf.space/)** · **[Run locally](#run-locally)** · **[Results](#results)** · **[Reproduce](docs/reproduce.md)** · **[Citation](#citation)**

</div>

RealTimeTurn processes participant audio in 100 ms steps. Its causal future-activity predictor (FA Predictor) estimates each participant’s speech activity and uncertainty over four horizons up to two seconds ahead. A policy selects WAIT, BACKCHANNEL or SPEAK for a silent artificial participant. The interface shows these decisions and produces no speech.

<p align="center">
  <img src="docs/images/demo_browser_replay.png" alt="Four-participant Mandarin AliMeeting replay in RealTimeTurn. Participant lanes show four forecast horizons, detected speech, uncertainty and past policy selections. SPK8016 is speaking, and the current action is WAIT.">
</p>

*The browser demo replaying the AliMeeting R8001_M8004 quick-start excerpt using the GB Policy. The observation panel shows current speech, policy decisions, recent selections and server processing time. [AliMeeting excerpt credits and CC BY-SA 4.0 licence](data/demo_clips/ATTRIBUTION.md)*

## Architecture

![Participant audio flows through the causal frontend and shared FA Predictor to per-participant forecasts and uncertainty, then through an action policy to the live interface.](docs/images/architecture.png)

The diagram includes the support-aligned temporal policy (SA Policy), which performed best under the primary automatic evaluation. The live demo uses the previous gradient-boosted policy (GB Policy). [Policies, data splits and evaluation protocol](docs/reproduce.md#scientific-protocol-and-results)

## Results

| Evaluation | Main result |
|---|---|
| Future-activity prediction | Held-out AUPRC **0.823** on AMI English and **0.855** on AliMeeting Mandarin, compared with **0.620** and **0.709** for the best rule baselines. AliMeeting next-speaker accuracy at 500 ms did not separate from chance. |
| Action selection | On 44 held-out meetings, plausibility-filtered 0–0.50 s macro-F1 was **0.369** for SA and **0.329** for GB. The paired difference was **+0.040** (95% CI **[0.018, 0.061]**), with about 71% fewer cut-ins and 76% fewer false starts for SA. The legacy corpus-event evaluation reversed the ordering. |
| Human ratings | In a blind study of emitted decisions (12 raters, 120 clips), the mean SA − GB difference was **−0.29** on a five-point scale (95% CI **[−0.80, 0.21]**). There was no reliable overall preference, so the live demo retains GB. |
| Local real-time replay | For 6,000 steps, the Intel i7-12700 median was **27.2 ms** with no deadline misses. The Apple M4 median was **13.5 ms**, with 6 steps above 100 ms. These engine measurements exclude network transport and microphone buffering. |

The held-out meetings had been used in earlier evaluations. Acoustic and text extensions did not improve the SA Policy reliably. [Detailed results and limitations](docs/reproduce.md#scientific-protocol-and-results) · [Rating study](docs/rating_study.md)

## Demonstration

The online application opens without an account or access code. The same browser application runs locally and supports Replay, Live + Replay and Live. The hosted library has 1,126 approved options from 405 meetings, including 44 complete held-out recordings, plus the two quick-start excerpts. Local users start with the two packaged excerpts and can add a compatible local library. [Online demo](https://ruddy-realtimeturn.hf.space/) · [Demo modes, library and hosted verification](docs/reproduce.md#8-browser-demonstration)

## Run locally

From the repository root, use Python 3.11 or 3.12. The PyTorch wheel command below is for the verified Linux CPU setup. On another platform, use matching PyTorch and torchaudio builds for that platform.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
RTT_WEIGHTS_ARCHIVE=/path/to/realtimeturn_weights_20261124.tar.gz python -m hosted.app
```

Open [http://127.0.0.1:7860/](http://127.0.0.1:7860/) and choose English or Mandarin Replay. The archived weights are verified at startup. The frozen archive is distributed separately through the restricted reviewer route. [Weights and checksums](weights/README.md) · [CPU setup, optional library and advanced USB demo](docs/reproduce.md#8-browser-demonstration)

## Reproducibility

The reproduction guide covers official corpus access, data preparation, predictor and policy evaluation, the rating analysis and timing. To check a fresh installation with the frozen archive:

```sh
python scripts/fetch_weights.py --archive /path/to/realtimeturn_weights_20261124.tar.gz
python scripts/verify.py
```

The release was verified stage by stage against stored inputs and outputs. Complete retraining and an end-to-end reconstruction from raw corpora were outside those checks. [Reproduction guide](docs/reproduce.md) · [Verification scope](docs/reproduce.md#verification-status) · [Frozen settings](configs/)

## Citation

Use the provisional citation in [CITATION.cff](CITATION.cff).

```bibtex
@misc{patamia2026realtimeturn,
  title  = {{RealTimeTurn}: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection},
  author = {Patamia, Rutherford A. and Liu, Tianyuan and Liu, Ming and Luo, Wei and Zhu, Ye and Cosgun, Akan},
  year   = {2026}
}
```

## License

Code is Apache-2.0. The frozen weights are CC BY-SA 4.0 and the weights archive contains no corpus audio or annotations. The two demonstration excerpts are separately licensed (AMI CC BY 4.0, AliMeeting CC BY-SA 4.0). The complete corpora are not redistributed here. [Code licence](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Weights attribution](weights/ATTRIBUTION.md) · [Excerpt attribution and changes](data/demo_clips/ATTRIBUTION.md)
