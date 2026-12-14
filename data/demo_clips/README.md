# Demonstration excerpts

These two short real-speech excerpts let the browser demo run without downloading AMI or AliMeeting. They are separately licensed (see [ATTRIBUTION.md](ATTRIBUTION.md)); the complete corpora are not redistributed.

| Excerpt | Language | Source window | Speakers | Size |
|---|---|---|---|---|
| `ami_ES2003a_980-1050/` | English | AMI ES2003a, 980-1050 s | 4 (MEE011, MEE009, MEE012, MEE010) | 8.96 MB |
| `alimeeting_R8001_M8004_760-830/` | Mandarin | AliMeeting R8001_M8004 (Eval, near-field), 760-830 s | 4 (SPK8013-SPK8016) | 8.96 MB |

Each WAV is one participant's close-talk channel (16 kHz, 16-bit, mono, 70 s); the four channels in each excerpt are sample-aligned. The first 10 s provide a lead-in and the next 60 s are the window of interest. The lead-in is shorter than the FA Predictor's 12.7 s receptive field, so it does not fully warm the model. `manifest.csv` lists the excerpts used by the demo. `SHA256SUMS` contains the audio checksums; verify them with `sha256sum -c SHA256SUMS`. The directory is about 17.9 MB.

## Use

Follow the [browser demo instructions](../../README.md#run-locally) and select the English or Mandarin quick-start. Replay computes forecasts, actions and timing from the four channels as the audio plays. The excerpts are also available in the advanced USB demo and the timing benchmark, for example `--meetings ami-excerpt:ES2003a_980-1050`. The [demonstration guide](../../docs/reproduce.md#8-browser-demonstration) explains how the two interfaces use additional recordings.

The repository verifier uses both complete 70-second excerpts, or 700 processing steps per recording, for frozen-output checks and replay tests. See [verification instructions](../../README.md#reproducibility).

## Why these windows

Both windows were selected using the repository's per-speaker voice-activity labels (50 Hz), looking for multiple active speakers, speaker changes, short utterances during another speaker's turn and pauses. The choices were then checked against the human transcripts.

| 60 s window of interest | speaker changes | short utterances over another speaker | pauses of 0.4 s or more | share with more than one speaker |
|---|---|---|---|---|
| AMI ES2003a, 990-1050 s of the recording (excerpt 10-70 s) | 12 | 5 | 16 | 1.8% |
| AliMeeting R8001_M8004, 770-830 s (excerpt 10-70 s) | 24 | 20 | 10 | 15.3 % |

A speaker change is two successive speech onsets by different speakers. These counts come from our voice-activity labels, not the corpus annotations, and describe only the selected windows.

The English excerpt has few overlaps and shows turn changes, pauses and acknowledgements. ES2003a windows with more overlap contained opening introductions and were excluded after transcript review. The Mandarin excerpt includes more overlap and brief acknowledgements.

## Initial state and warm-up

A replay starts from an empty state: the FA Predictor's buffers and streaming voice-activity model are reset, as they are for a full meeting. The FA Predictor's 127-frame (12.7 s) receptive field is longer than the 10 s lead-in, so early forecasts may differ from a continuous meeting replay.

We measured the effect by comparing each excerpt with a continuous replay of the same recording from its start (t=0, the way the evaluation runs meetings), over the 60 s window of interest (600 steps):

| Excerpt | Steps where the fired action differs | Fires (excerpt vs continuous) | Largest forecast difference in any 10 s block |
|---|---|---|---|
| English (AMI ES2003a) | 0 of 600 | 9 vs 9 | 0.65 in the first 20 s, below 0.06 after 20 s and at most 0.004 after 30 s |
| Mandarin (AliMeeting R8001_M8004) | 7 of 600 | 31 vs 32 | about 0.2, still present late in the window |

Both excerpts start at a sample offset divisible by 512, aligning the voice-activity model's window grid with a continuous replay. With this alignment, fired actions differ in 0 of 600 English steps and 7 of 600 Mandarin steps (see table). Without it, the Mandarin comparison differed in 16 steps and produced 28 versus 32 fires. Replays are deterministic and match the same window started at the same sample in the full recording, but can differ from a continuous meeting replay. The excerpts illustrate the system; they are not evidence of model performance.

## Relation to the training and evaluation data

Both meetings are in the 34-meeting development split, not the 44-meeting held-out evaluation set. They were used to select the FA Predictor checkpoint, fit the demo's GB Policy and choose the temporal policies' operating points. The excerpts are therefore not independent evaluation data and are used only to illustrate the demo.

## Content check

The authors reviewed the time-aligned human transcripts of both excerpts (70 s each) for identifying or sensitive details and listened to both recordings in full.

- **AMI ES2003a, 980-1050 s:** the participants discuss, in the role of a product-design team, whether a remote control should use control-pad style keys and joystick-like navigation. No personal names, contact details, locations or personal statements appear.
- **AliMeeting R8001_M8004, 760-830 s:** the participants discuss promotion channels for a product (offline stores, advertising, point-of-sale materials, a brand image). No personal names, contact details or personal statements appear.
