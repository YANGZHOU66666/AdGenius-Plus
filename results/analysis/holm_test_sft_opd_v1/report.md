# Holm correction for the eight main tests

Paper Appendix D, Table 8. Made by `scripts/analysis/holm.py` from the committed test judgments, with no API calls.

The eight tests are the same-scale OPD-vs-SFT comparisons at 1k, 2k, 4k and 8k on two metrics: OPD's pairwise win rate (null 0.5) and the paired conflict-rate difference OPD − SFT (null 0). Each p-value is two-sided, twice the smaller tail mass of the exact product-bootstrap distribution on either side of the null, so p < 0.05 exactly when the paper's 95% interval excludes the null. The script also replays the paper's 2,000-resample bootstrap for the win rates and reproduces its intervals.

| Metric | Scale | Estimate | 95% interval | p | Holm, all 8 | Holm, per metric |
|---|---|---:|---|---:|---:|---:|
| OPD win rate | 1k | 0.486 | [0.459, 0.514] | 0.329 | 0.658 | 0.658 |
| | 2k | 0.467 | [0.443, 0.492] | 0.012 | 0.060 | 0.036* |
| | 4k | 0.493 | [0.469, 0.517] | 0.625 | 0.658 | 0.658 |
| | 8k | 0.446 | [0.421, 0.471] | 0.00003 | 0.0002* | 0.0001* |
| Conflict rate, OPD − SFT | 1k | −3.7 pt | [−5.9, −1.5] | 0.001 | 0.008* | 0.005* |
| | 2k | −3.0 pt | [−5.2, −0.8] | 0.008 | 0.048* | 0.024* |
| | 4k | −1.7 pt | [−3.7, +0.3] | 0.103 | 0.308 | 0.107 |
| | 8k | −1.9 pt | [−3.8, 0.0] | 0.054 | 0.215 | 0.107 |

\* adjusted p < 0.05.

Over all eight tests, three of the four results significant under the unadjusted rule remain: quality at 8k and conflicts at 1k and 2k. Quality at 2k does not. Correcting within each metric keeps all four.

**Conflict verdicts without a quote.** 14 of the 894 conflict verdicts across all ten systems lack the required quoted conflict. The paper counts them as conflicts. Counting them as no conflict gives OPD − SFT differences of −3.5 [−5.7, −1.3], −3.0 [−5.2, −0.8], −1.6 [−3.6, +0.4] and −1.7 [−3.6, +0.2] points at 1k to 8k (`facts_unquoted_as_no_conflict` in `metrics.json`).
