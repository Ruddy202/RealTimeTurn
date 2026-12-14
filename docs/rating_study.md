# Blind rating study: analysis

Twelve raters (six English, six Mandarin) rated 120 eight-second clips (60 per policy) on a five-point appropriateness scale; each clip received three ratings. `data/study/ratings.csv` contains one de-identified row per answer, with a study-only rater ID, clip ID, language, policy, action, source meeting, answer order and rating. These IDs are not linked to study records. The file contains no timestamps, audio, names, contact details, access codes or administrative data. The analysis resamples raters and meetings in sorted ID order.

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

- Percentage of high ratings (4–5) and low ratings (1–2) for each policy, and the percentage-point differences between the two policies.
- Differences in mean ratings between policies by language, conversational action (SPEAK or BACKCHANNEL), and their combination.
- Difference in mean policy ratings for each rater, including how many raters rated each policy higher.
- Sensitivity analysis using each rater's first response per clip instead of their latest response.
- Agreement between raters using Krippendorff's alpha (interval scale), exact rating agreement and agreement within one rating point, overall and by language.
