# Demonstration excerpts

Two short real-speech excerpts that let the live demo run without downloading AMI or AliMeeting. They are separately licensed (see [ATTRIBUTION.md](ATTRIBUTION.md)); the complete corpora are not redistributed.

| Excerpt | Language | Source window | Speakers | Size |
|---|---|---|---|---|
| `ami_ES2003a_980-1050/` | English | AMI ES2003a, 980-1050 s | 4 (MEE011, MEE009, MEE012, MEE010) | 8.96 MB |
| `alimeeting_R8001_M8004_760-830/` | Mandarin | AliMeeting R8001_M8004 (Eval, near-field), 760-830 s | 4 (SPK8013-SPK8016) | 8.96 MB |

Each file is one participant's close-talk channel: 16 kHz, 16-bit, mono, 70 s, the four files of an excerpt sample-aligned. The first 10 s are pre-roll for model warm-up and the next 60 s are the window of interest. `manifest.csv` lists the excerpts in the format the demo reads, and `SHA256SUMS` holds the checksum of every audio file (`sha256sum -c SHA256SUMS`). The whole directory is about 17.9 MB.

## Use

```
python scripts/fetch_weights.py --archive PATH_OR_URL
python scripts/demo/serve.py --port 8791
```

The page lists both excerpts in its meeting menu (English is pre-selected). Pressing Start replays the four channels through the unchanged causal frontend, FA Predictor and GB Policy at real-time pace, so the displayed forecasts, actions and latency are computed during the replay and nothing is stored or scripted. The same two excerpts can be used with the timing benchmark, for example `--meetings ami-excerpt:ES2003a_980-1050`. If the full corpora are prepared, their meetings appear in the same menu.

## Why these windows

Both windows were chosen from the voice-activity labels of the repository's own data preparation (50 Hz, per speaker), among 60 s windows with at least three active speakers, many speaker changes, short backchannel-like utterances made while someone else is speaking, and pauses; then checked against the human transcripts.

| 60 s window of interest | speaker changes | short utterances over another speaker | pauses of 0.4 s or more | share with more than one speaker |
|---|---|---|---|---|
| AMI ES2003a, 990-1050 s of the recording (excerpt 10-70 s) | 12 | 5 | 16 | 1.8 % |
| AliMeeting R8001_M8004, 770-830 s (excerpt 10-70 s) | 24 | 20 | 10 | 15.3 % |

A speaker change is two successive speech onsets by different speakers. These counts come from our own voice-activity labels, not from the corpora's annotations, and they are only a description of the window.

ES2003a is a low-overlap meeting: the English excerpt shows turn changes, pauses and a few acknowledgements, but little overlap. The only ES2003a windows with more overlap (about 2.6 % to 4.7 %) are the opening introductions, which spell out participants' full names and a personal remark about where a speaker used to live, so they were not used. The Mandarin excerpt supplies the overlap and backchannel behaviour.

## Content check

The time-aligned human transcripts of both full excerpt windows (70 s each) were read for personal names, contact details, locations, health, financial or other sensitive statements, and for anything that would embarrass or identify a participant.

- **AMI ES2003a, 980-1050 s:** the participants discuss, in the role of a product-design team, whether a remote control should use control-pad style keys and joystick-like navigation. No personal names, contact details, locations or personal statements appear.
- **AliMeeting R8001_M8004, 760-830 s:** the participants discuss promotion channels for a product (offline stores, advertising, point-of-sale materials, a brand image). No personal names, contact details or personal statements appear.

This was a review of the transcripts; it does not replace listening to the audio. The authors should listen to both excerpts before the repository is made public.
