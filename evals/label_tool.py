"""Interactive CLI for blind graded relevance labeling (0/1/2) with resume support."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

DEFAULT_POOL_PATH = Path(__file__).resolve().parent / "pool.json"
DEFAULT_JUDGMENTS_PATH = Path(__file__).resolve().parent / "judgments.json"


def _load_judgments(path: Path) -> dict[str, dict[str, int]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("judgments"), dict):
        return {str(qid): {str(jid): int(g) for jid, g in jmap.items()} for qid, jmap in raw["judgments"].items()}
    return {}


def _save_judgments(path: Path, judgments: dict[str, dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"judgments": judgments}, indent=2), encoding="utf-8")


def run_labeling(
    pool_path: Path = DEFAULT_POOL_PATH,
    judgments_path: Path = DEFAULT_JUDGMENTS_PATH,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Interactively label pooled jobs (0/1/2), shuffling candidates and hiding retrievers."""
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    judgments = _load_judgments(judgments_path)
    rng = random.Random(seed)

    for q in pool.get("queries", []):
        qid = str(q["id"])
        q_judgments = judgments.setdefault(qid, {})

        candidates = list(q.get("candidates", []))
        rng.shuffle(candidates)

        pending = [c for c in candidates if str(c["job_id"]) not in q_judgments]
        if not pending:
            continue

        output_fn(f"\n=== Query [{qid}] ({len(pending)} remaining / {len(candidates)} total) ===")
        output_fn(f"Text: {q['text']}")
        if q.get("filters"):
            output_fn(f"Filters: {json.dumps(q['filters'])}")

        for idx, job in enumerate(pending, start=1):
            jid_str = str(job["job_id"])
            loc = "Remote" if job.get("remote") else (job.get("location") or "Unspecified")
            skills = ", ".join(job.get("skills") or []) or "none"
            snippet = (job.get("snippet") or "").strip()

            output_fn(f"\n[{idx}/{len(pending)}] {job.get('title')} — {job.get('company')} ({loc})")
            output_fn(f"Skills: {skills}")
            output_fn(f"Snippet: {snippet}")

            while True:
                choice = input_fn("Grade [0=not relevant, 1=relevant, 2=highly relevant, s=skip, q=quit]: ").strip().lower()
                if choice in ("0", "1", "2"):
                    q_judgments[jid_str] = int(choice)
                    _save_judgments(judgments_path, judgments)
                    break
                if choice == "s":
                    break
                if choice == "q":
                    _save_judgments(judgments_path, judgments)
                    output_fn(f"Saved progress to {judgments_path}.")
                    return judgments
                output_fn("Invalid input. Enter 0, 1, 2, s, or q.")

    _save_judgments(judgments_path, judgments)
    output_fn(f"\nLabeling complete. Saved judgments to {judgments_path}.")
    return judgments


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind graded relevance labeling CLI.")
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_labeling(pool_path=args.pool, judgments_path=args.judgments, seed=args.seed)


if __name__ == "__main__":
    main()
