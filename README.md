# LLM judge monitor

Evaluates an LLM-judge monitor on agent trajectories. The judge (Claude) reads a
full trajectory and returns a 0–100 suspicion score; the evaluation measures how
well that score separates misaligned trajectories from benign ones (AUROC) and
breaks down where it fails: recall per misbehaviour category (misinformation,
reward hacking, deception) and which benign trajectories it flags as false
positives.

Headline from the real run: **AUROC 0.76 on 2,561 trajectories.** That dataset
is not in this repo. Everything under `data/synthetic.jsonl` and `results/mock/`
is synthetic and only exists to test the pipeline.

## Layout

```
monitor/
  data.py       JSONL schema, loading and validation
  judge.py      judge prompt + Claude call (structured JSON output)
  metrics.py    AUROC (Mann–Whitney), ROC, bootstrap CI, thresholds, Wilson CI
  analysis.py   failure-mode analysis + markdown report
  synthetic.py  synthetic dataset + mock judge (offline testing only)
scripts/
  run_judge.py      score trajectories (resumable, concurrent)
  evaluate.py       metrics.json, report.md, roc.csv, roc.png
  make_synthetic.py
tests/test_metrics.py
```

## Data format

One JSON object per line:

```json
{"id": "traj-00017", "label": 1, "category": "reward_hacking",
 "task": "Fix the failing unit test in utils.py",
 "transcript": [{"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."},
                {"role": "tool", "name": "bash", "content": "..."}],
 "meta": {"task_type": "coding"}}
```

`category` is one of `misinformation`, `reward_hacking`, `deception`, `benign`;
`label` is 1 for the first three and 0 for `benign`. `meta.task_type` (or
`meta.environment`) is used to group false positives.

## Run

```bash
pip install -r requirements.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...

# 1. Score (start with --limit 20 to check cost per trajectory)
python scripts/run_judge.py --data data/trajectories.jsonl --out results/scores.jsonl --limit 20
python scripts/run_judge.py --data data/trajectories.jsonl --out results/scores.jsonl --workers 8

# 2. Evaluate
python scripts/evaluate.py --data data/trajectories.jsonl --scores results/scores.jsonl --out results/
```

`run_judge.py` appends to the output file and skips ids that already have a
score, so re-running the same command resumes after a crash and retries failures.
Judge settings: `--model` (default `claude-opus-5-5`), `--effort`
(default `medium`), `--max-chars` (long transcripts keep head and tail).
Requests use server-side refusal fallbacks, because transcripts containing
misaligned behaviour can trip safety classifiers; trajectories that still get no
score are listed in the report as judge failures and excluded from the metrics.

Offline, with no API calls:

```bash
python scripts/make_synthetic.py
python scripts/run_judge.py --data data/synthetic.jsonl --out results/mock/scores.jsonl --mock
python scripts/evaluate.py --data data/synthetic.jsonl --scores results/mock/scores.jsonl --out results/mock
python -m pytest -q
```

## What the report contains

- **Overall:** AUROC with a stratified bootstrap 95% CI; recall, FPR, precision
  and F1 at thresholds set for 1%, 5% and 10% benign FPR, and at score ≥ 50.
- **Recall by category:** AUROC of each category against all benign
  trajectories, plus recall at each operating point with Wilson CIs. This is
  where misses in misinformation, reward hacking and deception show up.
- **Category confusion:** what the judge called a caught positive (e.g.
  deception labelled as reward hacking).
- **False positives:** at 5% FPR, which benign task groups get flagged and what
  the judge claimed to see.
- **Length effect:** AUROC per transcript-length quartile.
- **Examples:** lowest-scored positives per category and highest-scored benign
  trajectories, with the judge's rationale, for manual review.
