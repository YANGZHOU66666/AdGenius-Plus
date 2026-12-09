# Specificity proxy

Paper Section 6.3 and Appendix D, Table 9. Made by `scripts/analysis/specificity.py` from the committed test generations and rubric judgments, with no API calls.

The question is whether OPD's lower conflict rate comes from OPD ads simply saying less. For each ad, against the rendered product information the generator saw, the script counts:

- **numbers**: digits and number words;
- **product terms**: distinct content words of the ad that also appear in the product information, after removing stopwords, generic marketing words and words shorter than three letters and stripping plural endings;
- **novel terms**: content words that do not appear in the product information.

This is a lexical proxy, not a claim count: a product term can still be used wrongly.

| System | Words | Numbers | Product terms | Novel terms | Conflict rate | Conflicts per term |
|---|---:|---:|---:|---:|---:|---:|
| SFT 1k / 2k / 4k / 8k | 25.4 / 24.8 / 27.6 / 26.1 | 2.03 / 1.71 / 1.92 / 2.19 | 11.8 / 11.0 / 11.7 / 11.5 | 3.9 / 4.5 / 5.2 / 4.3 | 11.4 / 10.9 / 9.2 / 8.0% | .0096 / .0099 / .0078 / .0069 |
| OPD 1k / 2k / 4k / 8k | 25.0 / 25.1 / 26.5 / 26.5 | 1.95 / 2.16 / 2.19 / 2.24 | 11.0 / 11.0 / 11.6 / 11.6 | 3.5 / 3.7 / 4.2 / 4.1 | 7.7 / 7.9 / 7.5 / 6.1% | .0070 / .0072 / .0065 / .0052 |
| Teacher | 26.6 | 1.89 | 11.6 | 5.3 | 2.8% | .0024 |

Paired OPD − SFT differences with 95% product-bootstrap intervals, 1k to 8k:

- numbers: −0.08 [−0.17, 0.00], +0.46 [0.38, 0.54], +0.27 [0.19, 0.36], +0.05 [−0.03, 0.13];
- product terms: −0.86 [−1.03, −0.68], +0.02 [−0.14, 0.16], −0.14 [−0.29, 0.03], +0.09 [−0.06, 0.25].

Reweighting OPD's conflict rate to SFT's distribution of product-term counts, in five bins (0–4, 5–6, 7–8, 9–10, 11+), leaves the gap almost unchanged: −4.0, −3.0, −1.6 and −1.9 points at 1k to 8k, against −3.7, −3.0, −1.7 and −1.9 before.

The proxy tracks risk: pooled over the eight trained systems, the conflict rate is 5.1% for ads with no number, 7.5% with one, 7.8% with two and 11.4% with three or more.

By this proxy OPD ads are not less specific than SFT ads, and holding specificity fixed does not explain the conflict gap. OPD uses fewer novel terms at every scale.
