# Pairwise winners and rubric conflicts

Paper Section 6.4 and Appendix D, Table 10. Made by `scripts/analysis/disagree.py` from the committed test judgments, with no API calls.

The pairwise judge sees only the two ads, so it cannot notice a claim that contradicts the product. The script splits each same-scale OPD–SFT comparison by outcome, counting only products where one system won both orders, and looks up the rubric verdict of each ad.

| Scale | SFT won both orders | SFT ad conflicts | OPD ad clean | SFT conflict rate when won | when lost | OPD won both orders | OPD conflict rate when won | when lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1k | 382 | 39 | 28 | 10.2% | 13.8% | 355 | 6.5% | 8.6% |
| 2k | 374 | 34 | 24 | 9.1% | 9.7% | 308 | 4.9% | 9.4% |
| 4k | 333 | 26 | 17 | 7.8% | 10.6% | 320 | 5.6% | 8.4% |
| 8k | 390 | 21 | 16 | 5.4% | 10.7% | 281 | 6.4% | 5.6% |

"SFT ad conflicts" counts products where SFT won both orders but its ad fails the rubric; "OPD ad clean" counts those among them where the OPD ad passes. "When lost" refers to products where the other system won both orders.

Some winning SFT ads do contradict the product, but SFT ads that lost both orders contradict it more often. The pairwise judge does not prefer ads with contradictions; it does not penalize them either. `metrics.json` also lists up to three example products per scale.
