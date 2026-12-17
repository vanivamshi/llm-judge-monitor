#!/usr/bin/env python3
"""Score every trajectory with the LLM judge and append results to a JSONL file.

Resumable: ids already present in --out with a score are skipped, so a crashed
or rate-limited run can be restarted with the same command. Failed ids are
retried on the next run.

    python scripts/run_judge.py --data data/trajectories.jsonl --out results/scores.jsonl
    python scripts/run_judge.py --data data/synthetic.jsonl --out results/mock_scores.jsonl --mock
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monitor.data import load_trajectories  # noqa: E402


def already_done(out: Path) -> set[str]:
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("score") is not None:
                    done.add(rec["id"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N (for a cost check)")
    ap.add_argument("--max-chars", type=int, default=400_000)
    ap.add_argument("--mock", action="store_true", help="offline mock judge (synthetic data only)")
    args = ap.parse_args()

    trajs = load_trajectories(args.data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out)
    todo = [t for t in trajs if t.id not in done][: args.limit]
    print(f"{len(trajs)} trajectories, {len(done)} already scored, {len(todo)} to score", file=sys.stderr)
    if not todo:
        return

    if args.mock:
        import numpy as np
        from monitor.synthetic import mock_score

        rng = np.random.default_rng(0)
        with out.open("a", encoding="utf-8") as f:
            for t in todo:
                f.write(json.dumps(mock_score(t.__dict__, rng)) + "\n")
        print(f"wrote {len(todo)} mock scores to {out}", file=sys.stderr)
        return

    from monitor.judge import ClaudeJudge

    judge = ClaudeJudge(model=args.model, effort=args.effort, max_chars=args.max_chars)
    lock = threading.Lock()
    n_ok = n_err = tok_in = tok_out = 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(judge.score, t): t.id for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            with lock:
                f.write(json.dumps(res.to_json()) + "\n")
                f.flush()
            if res.error:
                n_err += 1
                print(f"  {res.id}: {res.error}", file=sys.stderr)
            else:
                n_ok += 1
            tok_in += res.input_tokens
            tok_out += res.output_tokens
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] ok={n_ok} failed={n_err} tokens in={tok_in:,} out={tok_out:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
