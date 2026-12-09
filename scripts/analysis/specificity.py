"""Lexical proxy for ad specificity. Paper Section 6.3 and Appendix D, Table 9. No API calls.

Question: do OPD ads simply state fewer product facts than SFT ads, so that fewer conflicts follow
mechanically? We count, per ad, rough "fact markers" and compare SFT vs OPD at matched scale, then compare
conflict rates within strata of equal specificity.

Proxies (per ad, against the rendered product information the generator saw):
  nums      numbers in the ad (digits, fractions, number words like "four", "dozen", "pack")
  grounded  distinct content words of the ad that also occur in the product information
            (a rough count of product attributes the ad mentions)
  novel     distinct content words of the ad that do NOT occur in the product information
            (marketing words, paraphrases, or invented details)

Reads the committed test generations and rubric judgments and writes metrics.json to --output-dir
(default results/analysis/specificity_test_sft_opd_v1/).

Usage, from the repository root: PYTHONPATH=src .venv/bin/python scripts/analysis/specificity.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from adgenius.eval.rubric_metrics import criterion
from adgenius.shared.product import render_product_information

REPO = Path(__file__).resolve().parents[2]

SCALES = ["1k", "2k", "4k", "8k"]
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "dozen", "twenty", "thirty", "forty", "fifty", "hundred", "single", "pair", "double"}
STOP = set("""a an the and or but nor for so yet of to in on at by with from into onto over under about as is are
was were be been being it its this that these those your you our we they them their his her he she i my me
any all each every both more most less very just also too than then there here what which who whom whose
can will would should could may might must do does did has have had not no yes up out off own same such
only other another make makes making keep keeps keeping get gets getting let lets use uses using used
perfect ideal great perfectly easy easily ensure ensures help helps stay stays add adds bring brings
give gives your whether while whenever wherever without within through throughout across around""".split())
WORD = re.compile(r"[a-z][a-z'-]+")
NUM = re.compile(r"\d+(?:[.,/]\d+)*")


def stem(word: str) -> str:
    word = word.strip("'-")
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def content_words(text: str) -> set[str]:
    return {stem(w) for w in WORD.findall(text.lower()) if w not in STOP and len(w) >= 3}


def proxies(ad: str, info: str) -> dict[str, int]:
    info_words = content_words(info)
    words = content_words(ad)
    nums = len(NUM.findall(ad)) + sum(w in NUMBER_WORDS for w in WORD.findall(ad.lower()))
    return {"nums": nums, "grounded": len(words & info_words), "novel": len(words - info_words),
            "words": len(ad.split())}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def boot_ci(diffs: list[float], iters: int = 2000, seed: int = 20261206) -> list[float]:
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return [round(means[int(0.025 * iters)], 3), round(means[int(0.975 * iters) - 1], 3)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=REPO / "results/analysis/specificity_test_sft_opd_v1")
    args = ap.parse_args()
    os.chdir(REPO)
    products = {r["product_id"]: render_product_information(r) for r in read_jsonl(REPO / "data/eval/test/product_items.jsonl")}
    rdir = REPO / "results/rubric/deepseek41_rubric_v1_test"
    manifest = json.loads((rdir / "manifest.json").read_text())
    system_of, ads = {}, defaultdict(dict)  # system -> product -> ad text
    for key, info in manifest["specification"]["input_files"].items():
        if not key.startswith("candidates_"):
            continue
        path = info["path"]
        stem_ = Path(path).stem
        name = ("opd_" + stem_.replace("scale_", "") if "opd_formal" in path else
                "sft_" + stem_.replace("scale_", "") if "sft_formal" in path else
                "base" if "untrained" in stem_ else "teacher")
        for row in read_jsonl(REPO / path):
            system_of[row["candidate_id"]] = name
            if row["generation_result"]["status"] == "success":
                ads[name][row["product_id"]] = row["generation_result"]["text"] or ""
    conflict = defaultdict(dict)
    for r in read_jsonl(rdir / "results.jsonl"):
        v = criterion(r)
        if v is not None:
            conflict[system_of[r["candidate_id"]]][r["product_id"]] = int(v["value"] is False)

    feats = {s: {p: proxies(a, products[p]) for p, a in by_p.items()} for s, by_p in ads.items()}
    out = {"systems": {}, "paired": {}, "stratified": {}}

    print("Per system: mean words / numbers / grounded terms / novel terms; conflict rate")
    order = ["base", *[f"sft_{s}" for s in SCALES], *[f"opd_{s}" for s in SCALES], "teacher"]
    for s in order:
        f = feats[s]
        n = len(f)
        row = {k: round(sum(x[k] for x in f.values()) / n, 2) for k in ("words", "nums", "grounded", "novel")}
        row["conflict_rate"] = round(sum(conflict[s].values()) / len(conflict[s]), 4)
        row["conflicts_per_grounded_term"] = round(sum(conflict[s].values()) / sum(x["grounded"] for x in f.values()), 4)
        out["systems"][s] = row
        print(f"  {s:<8} words {row['words']:5.1f}  nums {row['nums']:4.2f}  grounded {row['grounded']:5.2f}  "
              f"novel {row['novel']:5.2f}  conflict {row['conflict_rate']:.3f}  per-grounded {row['conflicts_per_grounded_term']:.4f}")

    print("\nPaired OPD - SFT per product (mean diff, 95% bootstrap CI)")
    for sc in SCALES:
        a, b = feats[f"opd_{sc}"], feats[f"sft_{sc}"]
        shared = sorted(set(a) & set(b))
        res = {}
        for k in ("words", "nums", "grounded", "novel"):
            d = [a[p][k] - b[p][k] for p in shared]
            res[k] = {"diff": round(sum(d) / len(d), 3), "ci95": boot_ci(d)}
        out["paired"][sc] = res
        print(f"  {sc}: " + "  ".join(f"{k} {v['diff']:+.2f} {v['ci95']}" for k, v in res.items()))

    # Conflict rate by specificity stratum: does OPD still have fewer conflicts among ads that mention
    # the same number of product terms? Direct standardization of OPD's stratum rates to SFT's mix.
    def bin_of(x):  # grounded-term bins
        g = x["grounded"]
        return "0-4" if g <= 4 else "5-6" if g <= 6 else "7-8" if g <= 8 else "9-10" if g <= 10 else "11+"
    bins = ["0-4", "5-6", "7-8", "9-10", "11+"]
    print("\nConflict rate by grounded-term bin (n), pooled over 4 scales")
    pooled = {"sft": defaultdict(lambda: [0, 0]), "opd": defaultdict(lambda: [0, 0])}
    per_scale = {}
    for sc in SCALES:
        cell = {"sft": defaultdict(lambda: [0, 0]), "opd": defaultdict(lambda: [0, 0])}
        for m in ("sft", "opd"):
            s = f"{m}_{sc}"
            for p, x in feats[s].items():
                if p in conflict[s]:
                    for c in (cell[m][bin_of(x)], pooled[m][bin_of(x)]):
                        c[0] += conflict[s][p]
                        c[1] += 1
        per_scale[sc] = cell
    for b_ in bins:
        cs, co = pooled["sft"][b_], pooled["opd"][b_]
        print(f"  {b_:>5}: SFT {cs[0] / max(cs[1], 1):.3f} (n={cs[1]})   OPD {co[0] / max(co[1], 1):.3f} (n={co[1]})")
    print("\nPer scale: raw OPD-SFT conflict diff vs. OPD standardized to SFT's specificity mix")
    for sc in SCALES:
        cell = per_scale[sc]
        n_sft = sum(cell["sft"][b_][1] for b_ in bins)
        raw_sft = sum(cell["sft"][b_][0] for b_ in bins) / n_sft
        raw_opd = sum(cell["opd"][b_][0] for b_ in bins) / sum(cell["opd"][b_][1] for b_ in bins)
        std_opd = sum(cell["sft"][b_][1] / n_sft * (cell["opd"][b_][0] / cell["opd"][b_][1])
                      for b_ in bins if cell["opd"][b_][1])
        out["stratified"][sc] = {"raw_diff": round(raw_opd - raw_sft, 4), "standardized_diff": round(std_opd - raw_sft, 4)}
        print(f"  {sc}: raw {raw_opd - raw_sft:+.4f}   standardized {std_opd - raw_sft:+.4f}")

    # conflict rate vs number count (numbers are where most hard conflicts live)
    print("\nConflict rate by count of numbers in the ad (all 8 SFT/OPD systems)")
    by_num = defaultdict(lambda: [0, 0])
    for s in [f"{m}_{sc}" for m in ("sft", "opd") for sc in SCALES]:
        for p, x in feats[s].items():
            if p in conflict[s]:
                k = min(x["nums"], 3)
                by_num[k][0] += conflict[s][p]
                by_num[k][1] += 1
    for k in sorted(by_num):
        print(f"  nums {'3+' if k == 3 else k}: {by_num[k][0] / by_num[k][1]:.3f} (n={by_num[k][1]})")
    out["conflict_by_nums"] = {str(k): [v[0], v[1]] for k, v in sorted(by_num.items())}

    # a few examples for eyeballing the proxy
    rng = random.Random(1)
    sample = rng.sample(sorted(feats["opd_8k"]), 4)
    out["examples"] = [{"product": p, "system": s, "ad": ads[s][p], **feats[s][p]} for p in sample for s in ("sft_8k", "opd_8k")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("\nExamples (8k):")
    for e in out["examples"]:
        print(f"  [{e['system']}] nums={e['nums']} grounded={e['grounded']} novel={e['novel']}  {e['ad']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
