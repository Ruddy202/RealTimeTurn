# Attribution and licences of the demonstration excerpts

The two excerpts in this directory are licensed under the licences of their source corpora rather than the Apache-2.0 licence of the RealTimeTurn code: AMI under CC BY 4.0 and AliMeeting under CC BY-SA 4.0. The complete corpora are not redistributed here.

| Excerpt | Source | Licence | Licence text |
|---|---|---|---|
| `ami_ES2003a_980-1050/` | AMI Meeting Corpus, meeting ES2003a, close-talk headset channels 0-3 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `LICENSE-AMI-CC-BY-4.0.txt` (the text distributed with the corpus) |
| `alimeeting_R8001_M8004_760-830/` | AliMeeting (M2MeT, OpenSLR 119), Eval set, meeting R8001_M8004, near-field channels of speakers SPK8013-SPK8016 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `LICENSE-AliMeeting-CC-BY-SA-4.0.txt` |

Adaptations of the AliMeeting excerpt are shared under CC BY-SA 4.0. Keep this file with the audio when redistributing the excerpts.

## Credits

- **AMI Meeting Corpus.** J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005. Corpus: https://groups.inf.ed.ac.uk/ami/corpus/ . Licence: https://creativecommons.org/licenses/by/4.0/ .
- **AliMeeting / M2MeT.** F. Yu et al., "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge", ICASSP 2022. Corpus: https://www.openslr.org/119/ . Licence: https://creativecommons.org/licenses/by-sa/4.0/ .

## Changes made

For every channel the same sample range was cut from the original recording, and nothing else was done: no resampling, filtering, gain change, noise reduction or mixing, and no re-encoding beyond writing the unchanged 16-bit samples to a new WAV file. The files were renamed. No endorsement by the corpus creators is implied.

| Excerpt | Cut from the original | Length | Original file names |
|---|---|---|---|
| AMI ES2003a | 980.0 s to 1050.0 s | 70.0 s per channel (1,120,000 samples, 16 kHz, 16-bit mono) | `ES2003a.Headset-0.wav` to `ES2003a.Headset-3.wav` |
| AliMeeting R8001_M8004 | 760.0 s to 830.0 s | 70.0 s per channel (1,120,000 samples, 16 kHz, 16-bit mono) | `R8001_M8004_N_SPK8013.wav` to `..._SPK8016.wav` |

Each 70 s file is 10 s of lead-in followed by the 60 s of interest. The lead-in does not guarantee that the models are warmed up (the FA Predictor's receptive field is 12.7 s); see `README.md`. `scripts/data/make_demo_clips.py` reproduces the files byte for byte from the original corpora.

## Channel mapping

| File | Original channel | Speaker ID in the corpus |
|---|---|---|
| `Headset-0_MEE011.wav` | AMI ES2003a Headset-0 (agent A) | MEE011 |
| `Headset-1_MEE009.wav` | AMI ES2003a Headset-1 (agent B) | MEE009 |
| `Headset-2_MEE012.wav` | AMI ES2003a Headset-2 (agent C) | MEE012 |
| `Headset-3_MEE010.wav` | AMI ES2003a Headset-3 (agent D) | MEE010 |
| `N_SPK8013.wav` ... `N_SPK8016.wav` | AliMeeting R8001_M8004 near-field channel of that speaker | SPK8013 ... SPK8016 |

The AMI channel-to-speaker mapping is the one in the corpus metadata (`corpusResources/meetings.xml`). The channels of an excerpt are sample-aligned: they were cut with identical offsets, so replaying them together reproduces the meeting's timing.

## People and personal data

The excerpts contain the recorded speech of the meeting participants. Speakers are identified only by the corpora's own pseudonymous IDs, and RealTimeTurn adds no personal information. The authors checked the human transcripts of both excerpts for names, contact details, locations and personal or sensitive statements and found none (see `README.md`). For questions or recording-related enquiries, contact the authors listed in the paper.
