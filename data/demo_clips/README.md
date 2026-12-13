# Demonstration excerpts

These two short real-speech excerpts let the browser demo run without downloading AMI or AliMeeting. They are separately licensed (see [ATTRIBUTION.md](ATTRIBUTION.md)); the complete corpora are not redistributed.

| Excerpt | Language | Source window | Speakers | Size |
|---|---|---|---|---|
| `ami_ES2003a_980-1050/` | English | AMI ES2003a, 980-1050 s | 4 (MEE011, MEE009, MEE012, MEE010) | 8.96 MB |
| `alimeeting_R8001_M8004_760-830/` | Mandarin | AliMeeting R8001_M8004 (Eval, near-field), 760-830 s | 4 (SPK8013-SPK8016) | 8.96 MB |

Each file is one participant's close-talk channel: 16 kHz, 16-bit, mono, 70 s, the four files of an excerpt sample-aligned. The first 10 s are a lead-in (which does not guarantee model warm-up; see below) and the next 60 s are the window of interest. `manifest.csv` lists the excerpts in the format the demo reads, and `SHA256SUMS` holds the checksum of every audio file (`sha256sum -c SHA256SUMS`). The whole directory is about 17.9 MB.

## Use

Follow the [browser demo instructions](../../README.md#run-locally) and select the English or Mandarin quick-start. Replay computes forecasts, actions and timing from the four channels as the audio plays. The excerpts are also available in the advanced USB demo and the timing benchmark, for example `--meetings ami-excerpt:ES2003a_980-1050`. The [demonstration guide](../../docs/reproduce.md#8-browser-demonstration) explains how the two interfaces use additional recordings.

The repository verifier uses both complete 70-second excerpts, or 700 processing steps per recording, for frozen-output checks and replay tests. See [verification instructions](../../README.md#reproducibility).

## Why these windows

Both windows were chosen from the voice-activity labels of the repository's own data preparation (50 Hz, per speaker), among 60 s windows with at least three active speakers, many speaker changes, short backchannel-like utterances made while someone else is speaking, and pauses; then checked against the human transcripts.

| 60 s window of interest | speaker changes | short utterances over another speaker | pauses of 0.4 s or more | share with more than one speaker |
|---|---|---|---|---|
| AMI ES2003a, 990-1050 s of the recording (excerpt 10-70 s) | 12 | 5 | 16 | 1.8 % |
| AliMeeting R8001_M8004, 770-830 s (excerpt 10-70 s) | 24 | 20 | 10 | 15.3 % |

A speaker change is two successive speech onsets by different speakers. These counts come from our own voice-activity labels, not from the corpora's annotations, and they are only a description of the window.

ES2003a is a low-overlap meeting: the English excerpt shows turn changes, pauses and a few acknowledgements, but little overlap. The more overlapping ES2003a windows (about 2.6% to 4.7%) contained opening introductions and were excluded after transcript review. The Mandarin excerpt offers more examples of overlap and brief acknowledgements.

## Initial state and warm-up

A replay always starts from an empty state: the FA Predictor's buffers and the streaming voice-activity model are reset, exactly as for a full meeting. The FA Predictor's receptive field is 127 frames (12.7 s), longer than the 10 s of pre-roll, so the pre-roll does not fully warm the model for the first seconds of the window of interest. The 10 s is a convenience, not a guarantee.

We measured the effect by comparing each excerpt with a continuous replay of the same recording from its start (t=0, the way the evaluation runs meetings), over the 60 s window of interest (600 steps):

| Excerpt | Steps where the fired action differs | Fires (excerpt vs continuous) | Largest forecast difference in any 10 s block |
|---|---|---|---|
| English (AMI ES2003a) | 0 of 600 | 9 vs 9 | 0.65 in the first 20 s, below 0.06 after 20 s and at most 0.004 after 30 s |
| Mandarin (AliMeeting R8001_M8004) | 7 of 600 | 31 vs 32 | about 0.2, still present late in the window |

Both excerpts start at a sample that is a multiple of 512, which keeps the 512-sample window grid of the voice-activity model identical to a continuous replay; a start that is not a multiple of 512 samples gave larger and longer-lasting differences (Mandarin: 16 steps differ, 28 fires vs 32). We did not establish why the differences persist longer in the Mandarin excerpt, and a longer pre-roll alone did not remove them (English, 14, 30 and 50 s of lead-in: 0.3 to 0.96 early in the window). Replays are exactly repeatable, and an excerpt replays exactly like the same 70 s started from the same sample in the full recording, but it is not guaranteed to match a continuous replay of the meeting. Treat what the demo does on the excerpts as an illustration.

## Relation to the training and evaluation data

Both meetings are in the 34-meeting development split, not among the 44 held-out meetings of the reported evaluation. The FA Predictor was not trained on them, but they were used to select its checkpoint (development loss), to fit the GB Policy that the demo runs, and to choose the operating points of the temporal policies. They are therefore not independent data for the demo's models. They enter no reported held-out result, and the excerpts are used only for illustrative replay: do not read the demo's behaviour on them as evidence of performance.

## Content check

The time-aligned human transcripts of both full excerpt windows (70 s each) were read for personal names, contact details, locations, health, financial or other sensitive statements, and for anything that would embarrass or identify a participant.

- **AMI ES2003a, 980-1050 s:** the participants discuss, in the role of a product-design team, whether a remote control should use control-pad style keys and joystick-like navigation. No personal names, contact details, locations or personal statements appear.
- **AliMeeting R8001_M8004, 760-830 s:** the participants discuss promotion channels for a product (offline stores, advertising, point-of-sale materials, a brand image). No personal names, contact details or personal statements appear.

In addition to this transcript review, the authors listened to both excerpts in full.
