"""Holm correction for the eight main SFT-vs-OPD tests (4 scales x {quality, facts}). Paper Appendix D, Table 8.

No API calls. Reads the committed test judgments and writes metrics.json to --output-dir
(default results/analysis/holm_test_sft_opd_v1/).

For each test we need a two-sided p-value that agrees with the paper's interval rule
(significant <=> 95% product-bootstrap interval excludes the null):
  p = 2 * min(P*(stat >= null), P*(stat <= null)) under the product-bootstrap distribution.

Both statistics are means over 1,000 products of per-product values in {-1, 0, +1} (up to scale):
  quality: per-product score of OPD vs SFT (1 won both orders, 0.5 split, 0 lost both); win rate - 0.5
           = (W - L) / (2n)
  facts:   per-product conflict(OPD) - conflict(SFT) in {-1, 0, +1}
so the bootstrap distribution is computed exactly, as the paper already does for the conflict differences
(rubric_metrics.exact_difference_interval). For quality we also replay the paper's 2,000-resample Monte Carlo
bootstrap (same seed) to check that we reproduce its intervals.

It also reruns the facts tests with conflict verdicts that lack the required quote counted as no conflict
(paper Appendix D, "Conflict verdicts without a quote").

Usage, from the repository root: PYTHONPATH=src .venv/bin/python scripts/analysis/holm.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

from adgenius.eval import bradley_terry as bt
from adgenius.eval import rubric_metrics as rm

ROOT = Path(__file__).resolve().parents[2]
SCALES = ["1k", "2k", "4k", "8k"]


def exact_pmf(plus: int, minus: int, n: int, rm) -> dict[int, float]:
    """Exact bootstrap pmf of sum(d) for n products with `plus` +1s and `minus` -1s (rest 0)."""
    log_pmf: dict[int, list[float]] = {}
    for k, log_k in rm._binomial_log_pmf(n, (plus + minus) / n).items():
        if log_k < -60:
            continue
        for x, log_x in rm._binomial_log_pmf(k, plus / (plus + minus)).items():
            if log_k + log_x > -80:
                log_pmf.setdefault(2 * x - k, []).append(log_k + log_x)
    merged = {}
    for value, terms in log_pmf.items():
        peak = max(terms)
        merged[value] = peak + math.log(sum(math.exp(t - peak) for t in terms))
    top = max(merged.values())
    weights = {v: math.exp(lp - top) for v, lp in merged.items()}
    total = sum(weights.values())
    return {v: w / total for v, w in weights.items()}


def two_sided_p(pmf: dict[int, float]) -> float:
    ge = sum(p for v, p in pmf.items() if v >= 0)
    le = sum(p for v, p in pmf.items() if v <= 0)
    return min(1.0, 2 * min(ge, le))


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    order = sorted(pvalues, key=pvalues.get)
    m, out, running, stopped = len(order), {}, 0.0, False
    for i, name in enumerate(order):
        adjusted = min(1.0, (m - i) * pvalues[name])
        running = max(running, adjusted)  # Holm adjusted p-values are monotone
        reject = not stopped and pvalues[name] <= alpha / (m - i)
        stopped = stopped or not reject
        out[name] = {"rank": i + 1, "p": pvalues[name], "threshold": alpha / (m - i),
                     "p_holm": running, "significant_holm": reject}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/analysis/holm_test_sft_opd_v1")
    args = ap.parse_args()
    repo = ROOT
    os.chdir(repo)  # design and manifest paths are relative to the repository root

    tests, report = {}, {}

    # ---------------- quality: same-scale OPD vs SFT win rate (paper Table: OPD win rate)
    design = bt.load_design(repo / "configs/eval/bt/test_sft_opd_v1.toml")
    pairs = bt.read_jsonl(design["pairs"])
    results = bt.read_jsonl(repo / "results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl")
    rows, _ = bt.outcomes(design, pairs, results)
    rows = [*rows, *bt.plan(design)["forfeits"]]
    paper_bt = json.loads((repo / "results/bt/test_sft_opd_v1/metrics.json").read_text())
    paper_ci = {tuple(c["systems"]): c for c in paper_bt["comparisons"]}

    # replay the paper's Monte Carlo bootstrap (bradley_terry.summarize) for the edge win rates
    by_product = bt._aggregate(rows)
    products = sorted(by_product)
    rng = random.Random(paper_bt["bootstrap"]["seed"])
    edges = design["comparisons"]
    edge_draws = defaultdict(list)
    for _ in range(paper_bt["bootstrap"]["iterations"]):
        totals = defaultdict(lambda: [0, 0.0])
        for product in [products[rng.randrange(len(products))] for _ in products]:
            for index, (n, score) in by_product[product].items():
                totals[index][0] += n
                totals[index][1] += score
        for index, (n, score) in totals.items():
            if n:
                edge_draws[index].append(score / n)

    for scale in SCALES:
        a, b = f"opd_{scale}", f"sft_{scale}"
        index = next(i for i, e in enumerate(edges) if set(e["systems"]) == {a, b})
        first = edges[index]["systems"][0]
        per = [(p, cell[index]) for p, cell in by_product.items() if index in cell]
        assert all(n == 1 for _, (n, _) in per), "expected one pair per product per edge"
        scores = [s if first == a else 1 - s for _, (_, s) in per]  # OPD's score
        n = len(scores)
        wins, losses = sum(s == 1 for s in scores), sum(s == 0 for s in scores)
        pmf = exact_pmf(wins, losses, n, rm)
        exact_ci = [round(0.5 + v / 2, 4) for v in rm._exact_interval({k: math.log(p) for k, p in pmf.items() if p > 0}, n)]
        draws = edge_draws[index] if first == a else [1 - d for d in edge_draws[index]]
        mc_ci = bt._interval(draws)
        paper = paper_ci[tuple(edges[index]["systems"])]
        paper_win_ci = paper["win_rate_ci95"] if first == a else [round(1 - paper["win_rate_ci95"][1], 4),
                                                                   round(1 - paper["win_rate_ci95"][0], 4)]
        mc_p = min(1.0, 2 * min(sum(d >= 0.5 for d in draws), sum(d <= 0.5 for d in draws)) / len(draws))
        tests[f"quality_{scale}"] = {
            "statistic": "OPD win rate vs SFT", "n_products": n, "wins": wins, "ties": n - wins - losses,
            "losses": losses, "estimate": round(sum(scores) / n, 4), "null": 0.5,
            "paper_ci95": paper_win_ci, "replayed_mc_ci95": mc_ci, "exact_ci95": exact_ci,
            "p_exact": two_sided_p(pmf), "p_mc_2000": mc_p}

    # ---------------- facts: paired conflict-rate difference OPD - SFT
    rdir = repo / "results/rubric/deepseek41_rubric_v1_test"
    manifest = json.loads((rdir / "manifest.json").read_text())
    system_of = {}
    for key, info in manifest["specification"]["input_files"].items():
        if not key.startswith("candidates_"):
            continue
        path = info["path"]
        name = ("opd_" if "opd_formal" in path else "sft_" if "sft_formal" in path else "") + Path(path).stem.replace("scale_", "")
        for row in bt.read_jsonl(repo / path):
            system_of[row["candidate_id"]] = name
    conflict = defaultdict(dict)  # system -> product -> 0/1
    unquoted = defaultdict(set)  # system -> products whose conflict verdict lacks the quoted conflict
    for r in bt.read_jsonl(rdir / "results.jsonl"):
        verdict = rm.criterion(r)
        if verdict is not None:
            system = system_of[r["candidate_id"]]
            conflict[system][r["product_id"]] = int(verdict["value"] is False)
            if verdict["value"] is False and rm.QUOTE_MARKER not in (verdict["reason"] or ""):
                unquoted[system].add(r["product_id"])
    paper_rb = json.loads((rdir / "metrics.json").read_text())
    paper_diff = {tuple(p["generators"]): p for p in paper_rb["paired_differences"]}
    for scale in SCALES:
        a, b = f"opd_{scale}", f"sft_{scale}"
        shared = sorted(set(conflict[a]) & set(conflict[b]))
        diffs = [conflict[a][p] - conflict[b][p] for p in shared]
        plus, minus = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        pmf = exact_pmf(plus, minus, len(diffs), rm)
        paper = paper_diff[(a, b)]
        tests[f"facts_{scale}"] = {
            "statistic": "conflict rate OPD - SFT", "n_products": len(diffs), "opd_only_conflict": plus,
            "sft_only_conflict": minus, "estimate": round(sum(diffs) / len(diffs), 4), "null": 0.0,
            "paper_estimate": paper["false_rate_difference"], "paper_ci95": paper["difference_ci95"],
            "exact_ci95": rm.exact_difference_interval(diffs), "p_exact": two_sided_p(pmf)}

    # sensitivity: conflict verdicts without a quote counted as no conflict
    report["unquoted_conflicts"] = {"total": sum(len(v) for v in unquoted.values()),
                                    "per_system": {s: len(v) for s, v in sorted(unquoted.items())}}
    sensitivity = {}
    for scale in SCALES:
        a, b = f"opd_{scale}", f"sft_{scale}"
        shared = sorted(set(conflict[a]) & set(conflict[b]))
        diffs = [(conflict[a][p] and p not in unquoted[a]) - (conflict[b][p] and p not in unquoted[b]) for p in shared]
        sensitivity[scale] = {"estimate": round(sum(diffs) / len(diffs), 4),
                              "exact_ci95": rm.exact_difference_interval(diffs)}
    report["facts_unquoted_as_no_conflict"] = sensitivity

    pvals = {name: t["p_exact"] for name, t in tests.items()}
    report["tests"] = tests
    report["holm_all_8"] = holm(pvals)
    report["holm_per_family_4"] = {
        fam: holm({k: v for k, v in pvals.items() if k.startswith(fam)}) for fam in ("quality", "facts")}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{'test':<11} {'est':>7} {'paper CI':>18} {'exact CI':>18} {'p':>9} {'p_holm8':>8} sig_raw sig_holm8 sig_holm4")
    for name, t in tests.items():
        h8, h4 = report["holm_all_8"][name], report["holm_per_family_4"][name.split("_")[0]][name]
        raw = t["p_exact"] < 0.05
        print(f"{name:<11} {t['estimate']:>7.4f} {str(t['paper_ci95']):>18} {str(t['exact_ci95']):>18} "
              f"{t['p_exact']:>9.5f} {h8['p_holm']:>8.4f} {str(raw):>7} {str(h8['significant_holm']):>9} "
              f"{str(h4['significant_holm']):>9}")
    for name in (n for n in tests if n.startswith("quality")):
        t = tests[name]
        print(f"  {name}: replayed MC CI {t['replayed_mc_ci95']} (paper {t['paper_ci95']}), p_mc_2000 {t['p_mc_2000']:.4f}")
    print(f"conflict verdicts without a quote: {report['unquoted_conflicts']['total']}")
    for scale, s in sensitivity.items():
        print(f"  facts_{scale} with them counted as no conflict: {s['estimate']:+.4f} {s['exact_ci95']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
