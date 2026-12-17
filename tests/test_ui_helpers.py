import ast
from pathlib import Path

from ui.helpers import (
    SOURCE_LABELS,
    STARTER_PROMPTS,
    format_salary_range,
    format_source_label,
    render_skill_chips_html,
    score_tier,
    toggle_saved_job,
)


def test_format_source_label():
    assert SOURCE_LABELS["greenhouse"] == "Greenhouse"
    assert format_source_label("greenhouse:stripe") == "Greenhouse · Stripe"
    assert format_source_label("remotive") == "Remotive"
    assert format_source_label("adzuna:in") == "Adzuna · In"
    assert format_source_label(None) == "Unknown"
    assert format_source_label("") == "Unknown"


def test_format_salary_range_inr_and_usd():
    assert format_salary_range(None, None) == ""
    assert format_salary_range(120000, 150000, location="San Francisco, CA", source="greenhouse:stripe") == "$120k–$150k/yr"
    assert format_salary_range(900000, 1200000, location="Bengaluru, India", source="adzuna:in") == "₹9.0L–₹12.0L/yr"
    assert format_salary_range(50000, None, location="Pune, India", source="greenhouse:foo") == "₹50,000+/yr"
    assert format_salary_range(None, 180000, location="Remote", source="lever:bar") == "$180k+/yr"


def test_score_tier():
    assert score_tier(0.82) == ("82% Match", "#10B981")
    assert score_tier(0.60) == ("60% Match", "#6366F1")
    assert score_tier(0.42) == ("42% Match", "#F59E0B")


def test_render_skill_chips_html_escapes_and_truncates():
    empty_html = render_skill_chips_html([], variant="missing")
    assert "none" in empty_html

    skills = ["python", "<script>alert(1)</script>", "fastapi", "docker"]
    html = render_skill_chips_html(skills, variant="matched", limit=2)
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "+2 more" in html


def test_toggle_saved_job():
    saved: dict[str, dict] = {}
    job = {"job_id": 42, "title": "Backend Engineer", "company": "Acme"}

    assert toggle_saved_job(saved, job) is True
    assert "42" in saved
    assert saved["42"]["app_status"] == "Saved"

    assert toggle_saved_job(saved, job) is False
    assert "42" not in saved


def test_starter_prompts_non_empty():
    assert len(STARTER_PROMPTS) >= 4
    for label, prompt in STARTER_PROMPTS:
        assert label.strip()
        assert prompt.strip()


def test_streamlit_app_parses_cleanly():
    app_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source)
