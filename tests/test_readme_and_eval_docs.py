"""Tests for P14: README structure and unfabricated Results section."""

from __future__ import annotations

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

    results_missing = not (root / "evals" / "RESULTS.md").exists() and not (root / "evals" / "GROUNDEDNESS.md").exists()
    if results_missing:
        results_block = readme.split("## Results", 1)[1].split("---", 1)[0].strip()
        assert results_block == "TODO: run evals"
