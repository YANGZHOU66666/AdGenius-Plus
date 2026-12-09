"""Pairwise winners and rubric conflicts in the same-scale OPD-SFT comparisons. Paper Section 6.4 and
Appendix D, Table 10. No API calls.

Reads the committed test judgments and writes metrics.json to --output-dir
(default results/analysis/disagree_test_sft_opd_v1/).

Usage, from the repository root: PYTHONPATH=src .venv/bin/python scripts/analysis/disagree.py"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from adgenius.eval import bradley_terry as bt
from adgenius.eval.rubric_metrics import criterion

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--output-dir", type=Path, default=REPO / "results/analysis/disagree_test_sft_opd_v1")
args = ap.parse_args()
os.chdir(REPO)

design = bt.load_design(REPO / "configs/eval/bt/test_sft_opd_v1.toml")
rows, _ = bt.outcomes(design, bt.read_jsonl(design["pairs"]),
                      bt.read_jsonl(REPO / "results/pairwise/deepseek41_test_sft_opd_v1/results.jsonl"))
rows += bt.plan(design)["forfeits"]
rdir = REPO / "results/rubric/deepseek41_rubric_v1_test"
manifest = json.loads((rdir / "manifest.json").read_text())
system_of, text = {}, {}
for key, info in manifest["specification"]["input_files"].items():
    if key.startswith("candidates_") and "formal" in info["path"]:
        name = ("opd_" if "opd_formal" in info["path"] else "sft_") + Path(info["path"]).stem.replace("scale_", "")
        for r in bt.read_jsonl(REPO / info["path"]):
            system_of[r["candidate_id"]] = name
            text[(name, r["product_id"])] = r["generation_result"]["text"]
conflict, reason = defaultdict(dict), {}
for r in bt.read_jsonl(rdir / "results.jsonl"):
    v = criterion(r)
    if v is not None and r["candidate_id"] in system_of:
        s = system_of[r["candidate_id"]]
        conflict[s][r["product_id"]] = v["value"] is False
        reason[(s, r["product_id"])] = v["reason"]
out = {}
for sc in ["1k", "2k", "4k", "8k"]:
    o, s = f"opd_{sc}", f"sft_{sc}"
    idx = next(i for i, e in enumerate(design["comparisons"]) if set(e["systems"]) == {o, s})
    first = design["comparisons"][idx]["systems"][0]
    sft_score = {p: (1 - x if first == o else x) for p, i, x in rows if i == idx}
    n = len(sft_score)
    sft_wins = [p for p, x in sft_score.items() if x == 1]
    opd_wins = [p for p, x in sft_score.items() if x == 0]
    sw_fail = [p for p in sft_wins if conflict[s].get(p)]
    sw_fail_opd_ok = [p for p in sw_fail if conflict[o].get(p) is False]
    ow_fail = [p for p in opd_wins if conflict[o].get(p)]
    ow_fail_sft_ok = [p for p in ow_fail if conflict[s].get(p) is False]
    # conflict rate of the winner vs loser among decisive pairs
    out[sc] = {"pairs": n, "sft_wins_both_orders": len(sft_wins), "opd_wins_both_orders": len(opd_wins),
               "sft_wins_but_sft_conflicts": len(sw_fail), "...and_opd_ad_clean": len(sw_fail_opd_ok),
               "opd_wins_but_opd_conflicts": len(ow_fail), "...and_sft_ad_clean": len(ow_fail_sft_ok),
               "conflict_rate_sft_when_sft_wins": round(len(sw_fail) / len(sft_wins), 3),
               "conflict_rate_sft_when_sft_loses": round(sum(bool(conflict[s].get(p)) for p in opd_wins) / len(opd_wins), 3),
               "conflict_rate_opd_when_opd_wins": round(len(ow_fail) / len(opd_wins), 3),
               "conflict_rate_opd_when_opd_loses": round(sum(bool(conflict[o].get(p)) for p in sft_wins) / len(sft_wins), 3),
               "examples": [{"product": p, "sft_ad": text[(s, p)], "opd_ad": text[(o, p)], "rubric_reason": reason[(s, p)]}
                            for p in sw_fail_opd_ok[:3]]}
    print(sc, {k: v for k, v in out[sc].items() if k != "examples"})
args.output_dir.mkdir(parents=True, exist_ok=True)
(args.output_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
for e in out["8k"]["examples"][:2]:
    print("\nSFT:", e["sft_ad"], "\nOPD:", e["opd_ad"], "\nwhy:", e["rubric_reason"][:300])
