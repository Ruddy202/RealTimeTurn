# Blind rating study: analysis

Twelve raters (six English, six Mandarin) rated 120 eight-second clips, 60 per policy, on a five-point appropriateness scale. Each clip was rated by three raters. `data/study/ratings.csv` holds the de-identified ratings: one row per answer with a release-only rater identifier (`rater_001`...), a release-only clip identifier (`clip_001`...), language, policy, action, source meeting, answer order and rating. The identifiers are not linked to any study record, and rows carry no timestamps. No audio, names, contact details, access codes or administrative data are included. The meeting is the public AMI or AliMeeting meeting identifier. The analysis resamples raters and meetings in the sorted order of these identifiers, which the numbering preserves.

```
python scripts/study/analyse.py --ratings data/study/ratings.csv --out results/study
```

## Data rules

- Each rater's latest answer per clip counts. Earlier answers are kept in the table (`answer_order`) and used only for the first-answer sensitivity analysis.
- Ratings marked "cannot tell" are excluded from the means and counted. No rater, clip or meeting is excluded.

## Primary analysis

- Estimate: mean rating of the SA Policy minus mean rating of the GB Policy, over all valid ratings, both languages pooled.
- Uncertainty: crossed bootstrap, 2000 replicates, seed 20261123. Each replicate resamples meetings with replacement and, within each language, raters with replacement; the weight of a rating is the product of its meeting weight and rater weight. The 95% interval is the 2.5th to 97.5th percentile of the replicate differences.
- Reading rule: the SA Policy is better if the interval lies above zero, the GB Policy is better if it lies below zero, otherwise there is no reliable difference.

## Secondary analyses (descriptive)

- Share of ratings 4-5 and share of ratings 1-2, per policy and as a difference.
- Difference by language, by action (SPEAK, BACKCHANNEL) and by language and action.
- Per-rater difference, and the number of raters who rated each policy higher.
- Sensitivity: the primary estimate using each rater's first answer.
- Agreement: Krippendorff's alpha (interval), pairwise exact agreement and agreement within one point, overall and per language.
