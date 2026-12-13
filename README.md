<div align="center">

# RealTimeTurn

### An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection

Rutherford A. Patamia<sup>1</sup> · Tianyuan Liu<sup>1</sup> · Ye Zhu<sup>2</sup> · Akan Cosgun<sup>3</sup> · Wei Luo<sup>1</sup> · Ming Liu<sup>1</sup>

<sup>1</sup> School of Information Technology, Deakin University, Melbourne, VIC, Australia · <sup>2</sup> Frontier AI Limited, Hong Kong SAR · <sup>3</sup> Arm, Cambridge, United Kingdom

**[Try the browser demo](https://ruddy-realtimeturn.hf.space/)** · **[Run locally](#run-locally)** · **[Research artifacts](https://doi.org/10.5281/zenodo.24487294)** · **[Results](#results)** · **[Reproduce](docs/reproduce.md)** · **[Citation](#citation)**

<a href="https://ruddy-realtimeturn.hf.space/"><img alt="Demo: Hugging Face Space" src="https://img.shields.io/badge/Demo-Hugging%20Face%20Space-FFD21E?logo=huggingface&logoColor=000"></a>
<a href="docs/reproduce.md"><img alt="Reproduce: guide" src="https://img.shields.io/badge/Reproduce-guide-4B5563"></a>
<a href="#run-locally"><img alt="Python 3.11 or 3.12" src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=fff"></a>
<a href="LICENSE"><img alt="Code licence: Apache-2.0" src="https://img.shields.io/badge/Code-Apache--2.0-2563EB"></a>
<a href="weights/README.md"><img alt="Weights licence: CC BY-SA 4.0" src="https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-EF9421"></a>
<a href="data/demo_clips/ATTRIBUTION.md"><img alt="Excerpts: CC BY 4.0 and CC BY-SA 4.0" src="https://img.shields.io/badge/Excerpts-CC%20BY%20%7C%20CC%20BY--SA-6B7280"></a>

</div>

An artificial participant in a group conversation must anticipate who will speak and decide when to wait, acknowledge or take the floor. RealTimeTurn makes these forecasts and decisions inspectable as they happen. It processes participant audio in 100 ms steps. Its causal future-activity predictor (FA Predictor) estimates each participant’s speech activity and uncertainty over four horizons up to two seconds ahead. A policy selects WAIT, BACKCHANNEL or SPEAK for a silent artificial participant. The interface shows these decisions and produces no speech.

<p align="center">
  <img src="docs/images/demo_browser_replay.png" alt="Four-participant English AMI replay in RealTimeTurn, dark theme. Participant lanes show four forecast horizons, detected speech, uncertainty and past policy selections. MEE009 is speaking, and the current action is WAIT.">
</p>

*The browser demo 40 s into the English quick-start excerpt (AMI ES2003a) with the GB Policy, dark theme. Brighter forecast cells are likelier; circles mark BACKCHANNEL and triangles SPEAK selections; the right edge of each lane is the current audio position. [AMI excerpt credits and CC BY 4.0 licence](data/demo_clips/ATTRIBUTION.md)*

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

The [online demo](https://ruddy-realtimeturn.hf.space/) opens without an account or access code and runs the browser application in this repository ([hosted/](hosted/), [demo/browser/](demo/browser/)), in Replay, Live + Replay and Live modes. Its deployment configuration, credentials and private model and recording stores are not part of the repository. Online, the recording library offers 1,126 entries from 405 meetings, including 44 complete held-out recordings, plus the two quick-start excerpts. Locally, the same app starts with the two packaged excerpts and can use an approved local copy of the library. Live and Live + Replay accept one to four browser microphones, one per participant. An advanced local interface for USB microphones is also included. [Narrated demonstration video (2:23)](https://youtu.be/NlVddXWWJaI) · [Demo modes, recording sources, USB interface and verification](docs/reproduce.md#8-browser-demonstration)

## Run locally

**Standalone demonstration package (Linux and macOS).** The [Zenodo release, version 1.1.0](https://doi.org/10.5281/zenodo.24853541), includes `RealTimeTurn-demo-final.zip` with the frozen FA Predictor and GB Policy artifacts, the two quick-start excerpts and four 90 s held-out examples, installation instructions and reference-output verification. It supports offline operation after installation. The Zenodo record is public, but its files remain restricted and are not available for public download. Follow the README inside the ZIP if you already have authorised access to the package.

**From source.** From the repository root, use Python 3.11 or 3.12. The PyTorch wheel command below is for the verified Linux CPU setup. On another platform, use matching PyTorch and torchaudio builds for that platform.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0+cpu torchaudio==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
RTT_WEIGHTS_ARCHIVE=/path/to/realtimeturn_weights_20261124.tar.gz python -m hosted.app
```

Once the server reports that it is ready, [open the local browser demo](http://127.0.0.1:7860/) and choose English or Mandarin under **Quick start**. The app verifies every frozen artifact against its trusted size and SHA-256 before loading it. Obtain `realtimeturn_weights_20261124.tar.gz` from the [Zenodo record](https://doi.org/10.5281/zenodo.24487294) using authorised access. [Weights and checksums](weights/README.md) · [Optional recording library](docs/reproduce.md#recording-sources)

## Reproducibility

The reproduction guide covers official corpus access, data preparation, predictor and policy evaluation, the rating analysis and timing. To check a fresh installation with the frozen archive:

```sh
python scripts/fetch_weights.py --archive /path/to/realtimeturn_weights_20261124.tar.gz
python scripts/verify.py
```

The installation verifier uses the complete packaged 70-second English AMI and Mandarin AliMeeting recordings (700 100 ms steps each). These two real-speech reference sequences supersede the 300-step four-participant test sequence described in the paper's appendix; the three frozen inference artifacts, exact-action references and `1e-3` probability-agreement criterion are unchanged. It checks recording and model hashes, repeated deterministic runs, rejection of missing or altered model files before deserialisation, and paced replays through the advanced local server. If the authorised weights archive is available locally, set `RTT_WEIGHTS_ARCHIVE=/path/to/realtimeturn_weights_20261124.tar.gz` when running the verifier to also exercise the browser application's local HTTP and WebSocket replay path. RealTimeTurn is a soft real-time system: the 100 ms deadline is unchanged, but it is not guaranteed, and timing misses are reported separately from functional and numerical results.

The release was verified stage by stage against stored inputs and outputs. Complete retraining and an end-to-end reconstruction from raw corpora were outside those checks. [Reproduction guide](docs/reproduce.md) · [Verification scope](docs/reproduce.md#verification-status) · [Frozen settings](configs/)

## Citation

Use the provisional citation in [CITATION.cff](CITATION.cff).

```bibtex
@misc{patamia2026realtimeturn,
  title  = {{RealTimeTurn}: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection},
  author = {Patamia, Rutherford A. and Liu, Tianyuan and Zhu, Ye and Cosgun, Akan and Luo, Wei and Liu, Ming},
  year   = {2026}
}
```

## Licence

Code is Apache-2.0. The frozen weights are CC BY-SA 4.0 and the weights archive contains no corpus audio or annotations. The two demonstration excerpts are separately licensed (AMI CC BY 4.0, AliMeeting CC BY-SA 4.0). The complete corpora are not redistributed here. [Code licence](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Weights attribution](weights/ATTRIBUTION.md) · [Excerpt attribution and changes](data/demo_clips/ATTRIBUTION.md)
