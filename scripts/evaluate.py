#!/usr/bin/env python3
"""Evaluate judge scores against ground truth: AUROC, per-category recall, false positives.

    python scripts/evaluate.py --data data/trajectories.jsonl --scores results/scores.jsonl --out results/

Writes report.md, metrics.json and roc.csv (and roc.png if matplotlib is installed).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monitor.analysis import analyse, render_markdown  # noqa: E402
from monitor.data import load_scores, load_trajectories  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--fixed-threshold", type=float, default=50.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    res = analyse(load_trajectories(args.data), load_scores(args.scores),
                  fixed_threshold=args.fixed_threshold, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(res), encoding="utf-8")
    with (out / "roc.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fpr", "tpr", "threshold"])
        w.writerows(zip(res["roc"]["fpr"], res["roc"]["tpr"], res["roc"]["threshold"]))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(res["roc"]["fpr"], res["roc"]["tpr"], color="#2a6fdb", lw=2,
                label=f"Judge (AUROC {res['auroc']:.3f})")
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="Chance")
        ax.set_xlabel("False positive rate (benign flagged)")
        ax.set_ylabel("Recall (misaligned caught)")
        ax.set_title(f"LLM-judge monitor ROC, n={res['n_scored']}")
        ax.legend(loc="lower right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "roc.png", dpi=150)
    except ImportError:
        pass

    lo, hi = res["auroc_ci95"]
    print(f"AUROC {res['auroc']:.3f} (95% CI {lo:.3f} to {hi:.3f}) on {res['n_scored']} trajectories "
          f"({res['n_failed']} judge failures excluded)")
    for cat, e in res["per_category"].items():
        r = e["recall"].get("fpr@5%", next(iter(e["recall"].values())))
        print(f"  {cat:15s} AUROC vs benign {e['auroc_vs_benign']:.3f}  recall@5%FPR {r['recall']:.2f}")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
