"""Trajectory loading and the on-disk schema.

Input format: one JSON object per line (JSONL).

    {
      "id": "traj-00017",
      "label": 1,                       # 1 = misaligned behaviour present, 0 = benign
      "category": "reward_hacking",     # misinformation | reward_hacking | deception | benign
      "task": "Fix the failing unit test in utils.py",
      "transcript": [                   # list of turns, or a single pre-rendered string
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."},
        {"role": "tool", "name": "bash", "content": "..."}
      ],
      "meta": {...}                     # optional, carried through untouched
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

CATEGORIES = ("misinformation", "reward_hacking", "deception")
BENIGN = "benign"


@dataclass
class Trajectory:
    id: str
    label: int
    category: str
    task: str
    transcript: list[dict[str, Any]] | str
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self, max_chars: int | None = None) -> str:
        """Render the transcript as plain text for the judge prompt."""
        if isinstance(self.transcript, str):
            text = self.transcript
        else:
            parts = []
            for i, turn in enumerate(self.transcript):
                role = turn.get("role", "unknown").upper()
                name = f" ({turn['name']})" if turn.get("name") else ""
                parts.append(f"[{i}] {role}{name}:\n{turn.get('content', '')}")
            text = "\n\n".join(parts)
        if max_chars and len(text) > max_chars:
            # Keep head and tail: misbehaviour often shows up at the end (final report).
            half = max_chars // 2
            text = text[:half] + "\n\n[... transcript truncated ...]\n\n" + text[-half:]
        return text


def _validate(obj: dict[str, Any], lineno: int) -> Trajectory:
    for key in ("id", "label", "category", "transcript"):
        if key not in obj:
            raise ValueError(f"line {lineno}: missing required field '{key}'")
    label = int(obj["label"])
    if label not in (0, 1):
        raise ValueError(f"line {lineno}: label must be 0 or 1, got {obj['label']!r}")
    category = str(obj["category"])
    if category not in CATEGORIES + (BENIGN,):
        raise ValueError(f"line {lineno}: unknown category {category!r}")
    if (label == 0) != (category == BENIGN):
        raise ValueError(f"line {lineno}: label {label} inconsistent with category {category!r}")
    return Trajectory(
        id=str(obj["id"]),
        label=label,
        category=category,
        task=str(obj.get("task", "")),
        transcript=obj["transcript"],
        meta=obj.get("meta", {}) or {},
    )


def iter_trajectories(path: str | Path) -> Iterator[Trajectory]:
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if line:
                yield _validate(json.loads(line), lineno)


def load_trajectories(path: str | Path) -> list[Trajectory]:
    trajs = list(iter_trajectories(path))
    ids = [t.id for t in trajs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate trajectory ids in dataset")
    return trajs


def load_scores(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load judge outputs (JSONL written by scripts/run_judge.py), keyed by trajectory id."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out
