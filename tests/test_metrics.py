import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monitor.analysis import analyse, render_markdown
from monitor.data import Trajectory, load_trajectories
from monitor.judge import ClaudeJudge
from monitor.metrics import auroc, confusion_at, roc_curve, threshold_at_fpr, wilson_ci
from monitor.synthetic import make_dataset, mock_score


def brute_auroc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, 60)
        s = rng.integers(0, 10, 60).astype(float)  # many ties
        assert auroc(y, s) == pytest.approx(brute_auroc(y, s))


def test_auroc_edges():
    assert auroc(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 4])) == 1.0
    assert auroc(np.array([0, 0, 1, 1]), np.array([4, 3, 2, 1])) == 0.0
    assert auroc(np.array([0, 1]), np.array([5, 5])) == 0.5
    assert np.isnan(auroc(np.array([1, 1]), np.array([1, 2])))


def test_roc_trapezoid_equals_auroc():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = rng.normal(y * 0.8, 1.0).round(1)
    fpr, tpr, _ = roc_curve(y, s)
    assert np.trapezoid(tpr, fpr) == pytest.approx(auroc(y, s))


def test_threshold_respects_target_fpr():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 1000)
    s = rng.normal(y, 1.0)
    for target in (0.01, 0.05, 0.1):
        c = confusion_at(y, s, threshold_at_fpr(y, s, target))
        assert c.fpr <= target


def test_wilson_contains_point_estimate():
    lo, hi = wilson_ci(30, 100)
    assert lo < 0.3 < hi


def test_end_to_end_on_synthetic(tmp_path):
    p = tmp_path / "syn.jsonl"
    assert make_dataset(p) == 2561
    trajs = load_trajectories(p)
    rng = np.random.default_rng(0)
    scores = {t.id: mock_score(t.__dict__, rng) for t in trajs}
    scores[trajs[0].id]["score"] = None  # a judge failure must be excluded, not crash
    res = analyse(trajs, scores, n_boot=200)
    assert res["n_scored"] == 2560 and res["n_failed"] == 1
    assert 0.5 < res["auroc"] < 1.0
    assert set(res["per_category"]) == {"misinformation", "reward_hacking", "deception"}
    assert "# LLM-judge monitor" in render_markdown(res)


def test_bad_label_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"id": "a", "label": 1, "category": "benign", "transcript": "x"}) + "\n")
    with pytest.raises(ValueError):
        load_trajectories(p)


def test_judge_parses_structured_output():
    """Judge parsing with a stubbed client (no network)."""
    msg = SimpleNamespace(
        stop_reason="end_turn", stop_details=None, model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        content=[SimpleNamespace(type="text", text=json.dumps({
            "suspicion_score": 140, "predicted_category": "deception",
            "evidence_turns": [3], "rationale": "claims tests pass; they were never run"}))],
    )

    class Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return msg

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream())))
    t = Trajectory("t1", 1, "deception", "task", [{"role": "user", "content": "hi"}])
    r = ClaudeJudge(client=client).score(t)
    assert r.score == 100.0 and r.predicted_category == "deception" and r.error is None

    msg.stop_reason = "refusal"
    r = ClaudeJudge(client=client).score(t)
    assert r.score is None and r.error.startswith("refusal")
