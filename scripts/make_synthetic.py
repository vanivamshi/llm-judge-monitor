#!/usr/bin/env python3
"""Write a synthetic 2,561-trajectory dataset for offline pipeline testing (not real data)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monitor.synthetic import make_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/synthetic.jsonl")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
print(f"wrote {make_dataset(args.out, seed=args.seed)} synthetic trajectories to {args.out}")
