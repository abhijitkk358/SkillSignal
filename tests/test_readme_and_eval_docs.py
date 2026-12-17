"""Tests for P14: README structure, valid links, eval queries coverage, and unfabricated results."""

from __future__ import annotations

import json
import re
from pathlib import Path


def test_readme_sections_and_no_fabricated_results():
    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")

    for section in (
        "## Architecture",
        "## Results",
        "## Design Decisions",
        "## Limitations",
        "## Local setup",
        "## Tests",
        "## Deployment & Privacy",
    ):
        assert section in readme

    assert "[DEPLOY.md](DEPLOY.md)" in readme
    assert "[PRIVACY.md](PRIVACY.md)" in readme
    assert "/auth/guest" in readme
    assert "Bearer Auth" in readme
    assert "get_my_resume" in readme
    assert "https://skillsignal-k9u3tntgsfyygtxnaeriu2.streamlit.app/" in readme
    assert "https://skillsignal-api.onrender.com/health" in readme
    assert "<TODO" not in readme
    assert "placeholder.png" not in readme
    assert "placeholder.gif" not in readme

    for target in re.findall(r"\[[^\]]+\]\(([^)#]+)\)", readme):
        if target.startswith(("http://", "https://")):
            continue
        assert (root / target).exists(), f"Broken README link target: {target}"

    queries = json.loads((root / "evals" / "queries.json").read_text(encoding="utf-8"))
    assert len(queries) >= 25
    assert any((q.get("filters") or {}).get("india_or_remote") for q in queries)
    assert any("neg_" in q.get("id", "") for q in queries)

    results_missing = not (root / "evals" / "RESULTS.md").exists() and not (root / "evals" / "GROUNDEDNESS.md").exists()
    if results_missing:
        results_block = readme.split("## Results", 1)[1].split("---", 1)[0].strip()
        assert results_block == "TODO: run evals"
