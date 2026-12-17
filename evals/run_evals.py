"""Evaluation harness for SkillSignal: Recall@10, graded nDCG@10, MRR, Hit-Rate@10, and bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from sqlalchemy import create_engine, func
from sqlalchemy.orm import Session, sessionmaker

from agent.agent import run_agent_chat
from app.db import get_session_factory
from app.embeddings import embed_text, embed_texts
from app.llm import heuristic_parse_resume
from app.models import Base, Feedback, Job, Resume, User
from matching.rank import load_user_feedback_embeddings, match_user_resume, rank_candidates
from matching.search import SearchFilters, hybrid_search

LABELS_PATH = Path(__file__).resolve().parent / "labels.json"
DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent / "queries.json"
DEFAULT_JUDGMENTS_PATH = Path(__file__).resolve().parent / "judgments.json"
DEFAULT_RESULTS_JSON = Path(__file__).resolve().parent / "results.json"
DEFAULT_RESULTS_MD = Path(__file__).resolve().parent / "RESULTS.md"

RETRIEVERS = ("fts_only", "vector_only", "rrf", "rrf_personalised")


def _to_grade_map(relevant: dict[int, int] | set[int]) -> dict[int, int]:
    if isinstance(relevant, dict):
        return {int(k): int(v) for k, v in relevant.items() if int(v) > 0}
    return {int(k): 1 for k in relevant}


def recall_at_k(predicted_ids: list[int], relevant: dict[int, int] | set[int], k: int = 10) -> float:
    """Compute graded Recall@K (reduces to binary recall when all grades are 1)."""
    grades = _to_grade_map(relevant)
    total_gain = sum(grades.values())
    if total_gain <= 0:
        return 0.0
    seen: set[int] = set()
    captured = 0
    for jid in predicted_ids[:k]:
        if jid not in seen and jid in grades:
            seen.add(jid)
            captured += grades[jid]
    return captured / total_gain


def ndcg_at_k(predicted_ids: list[int], relevant: dict[int, int] | set[int], k: int = 10) -> float:
    """Compute graded nDCG@K using gain (2**grade - 1)."""
    grades = _to_grade_map(relevant)
    if not grades:
        return 0.0
    dcg = 0.0
    seen: set[int] = set()
    for rank, jid in enumerate(predicted_ids[:k], start=1):
        if jid not in seen:
            seen.add(jid)
            rel = grades.get(jid, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal_grades, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(predicted_ids: list[int], relevant: dict[int, int] | set[int], k: int = 10) -> float:
    """Compute Reciprocal Rank of the first relevant item (grade >= 1) within top-k."""
    grades = _to_grade_map(relevant)
    for rank, jid in enumerate(predicted_ids[:k], start=1):
        if grades.get(jid, 0) >= 1:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(predicted_ids: list[int], relevant: dict[int, int] | set[int], k: int = 10) -> float:
    """Return 1.0 if at least one relevant item (grade >= 1) appears in top-k, else 0.0."""
    grades = _to_grade_map(relevant)
    for jid in predicted_ids[:k]:
        if grades.get(jid, 0) >= 1:
            return 1.0
    return 0.0


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    """Compute mean and 95% bootstrap confidence interval."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4)}

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low_idx = max(0, int(0.025 * n_boot))
    high_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[low_idx], 4),
        "ci_high": round(means[high_idx], 4),
    }


def _parse_filters(raw: dict[str, Any] | None) -> SearchFilters | None:
    if not raw:
        return None
    raw_sens = raw.get("seniorities")
    if isinstance(raw_sens, str):
        seniorities = [s.strip().lower() for s in raw_sens.split(",") if s.strip()] or None
    elif isinstance(raw_sens, list):
        seniorities = [str(s).strip().lower() for s in raw_sens if str(s).strip()] or None
    else:
        seniorities = None
    return SearchFilters(
        remote=raw.get("remote"),
        location=raw.get("location"),
        salary_min=raw.get("salary_min"),
        seniority=raw.get("seniority"),
        seniorities=seniorities,
        india_or_remote=bool(raw.get("india_or_remote", False)),
    )


def _load_feedback(db: Session, query_item: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    liked: list[list[float]] = []
    disliked: list[list[float]] = []
    if query_item.get("user_id") is not None:
        u_liked, u_disliked = load_user_feedback_embeddings(db, int(query_item["user_id"]))
        liked.extend(u_liked)
        disliked.extend(u_disliked)
    for jid in query_item.get("liked_job_ids") or []:
        job = db.get(Job, int(jid))
        if job and job.embedding:
            liked.append(list(job.embedding))
    for jid in query_item.get("disliked_job_ids") or []:
        job = db.get(Job, int(jid))
        if job and job.embedding:
            disliked.append(list(job.embedding))
    return liked, disliked


def format_results_markdown(report: dict[str, Any]) -> str:
    """Format summary table with bootstrap 95% CIs as Markdown."""
    lines = [
        "# SkillSignal Retrieval Evaluation Results",
        "",
        "| Retriever | Queries (n) | Recall@10 (95% CI) | nDCG@10 (95% CI) | MRR (95% CI) | Hit-Rate@10 (95% CI) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary = report.get("summary", {})
    for rname in RETRIEVERS:
        if rname not in summary:
            continue
        row = summary[rname]
        n = row["n_queries"]
        if n == 0:
            lines.append(f"| `{rname}` | 0 | — | — | — | — |")
            continue

        def _fmt(m: dict[str, float]) -> str:
            return f"{m['mean']:.4f} [{m['ci_low']:.4f}, {m['ci_high']:.4f}]"

        lines.append(
            f"| `{rname}` | {n} | {_fmt(row['recall@10'])} | {_fmt(row['ndcg@10'])} | "
            f"{_fmt(row['mrr'])} | {_fmt(row['hit_rate@10'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_from_judgments(
    db: Session,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    judgments_path: Path = DEFAULT_JUDGMENTS_PATH,
    results_json_path: Path = DEFAULT_RESULTS_JSON,
    results_md_path: Path = DEFAULT_RESULTS_MD,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate fts_only, vector_only, rrf, and rrf_personalised against judged queries."""
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    raw_judgments = json.loads(judgments_path.read_text(encoding="utf-8")).get("judgments", {})

    per_query: list[dict[str, Any]] = []
    metric_buckets: dict[str, dict[str, list[float]]] = {
        r: {"recall@10": [], "ndcg@10": [], "mrr": [], "hit_rate@10": []} for r in RETRIEVERS
    }

    for item in queries:
        qid = str(item["id"])
        q_labels_raw = raw_judgments.get(qid) or {}
        if not q_labels_raw:
            continue
        grades = {int(jid): int(g) for jid, g in q_labels_raw.items()}
        if not any(g > 0 for g in grades.values()):
            continue

        text = str(item["text"])
        sf = _parse_filters(item.get("filters"))
        q_vec = embed_text(text)
        skills = list(item.get("skills") or heuristic_parse_resume(text).skills)

        fts_cands = hybrid_search(db, query=text, filters=sf, top_k=k, candidate_pool=50, mode="fts")
        vec_cands = hybrid_search(db, query=text, query_embedding=q_vec, filters=sf, top_k=k, candidate_pool=50, mode="vector")
        rrf_cands = hybrid_search(db, query=text, query_embedding=q_vec, filters=sf, top_k=50, candidate_pool=50, mode="hybrid")

        predictions: dict[str, list[int]] = {
            "fts_only": [c.job.id for c in fts_cands[:k]],
            "vector_only": [c.job.id for c in vec_cands[:k]],
            "rrf": [c.job.id for c in rrf_cands[:k]],
        }

        liked_embs, disliked_embs = _load_feedback(db, item)
        if liked_embs or disliked_embs:
            ranked = rank_candidates(
                candidates=rrf_cands,
                resume_skills=skills,
                liked_embeddings=liked_embs,
                disliked_embeddings=disliked_embs,
                limit=k,
                use_personalisation=True,
            )
            predictions["rrf_personalised"] = [m.job_id for m in ranked.matches[:k]]

        query_metrics: dict[str, dict[str, float]] = {}
        for rname, pred_ids in predictions.items():
            rec = round(recall_at_k(pred_ids, grades, k=k), 4)
            ndcg = round(ndcg_at_k(pred_ids, grades, k=k), 4)
            mrr = round(mrr_at_k(pred_ids, grades, k=k), 4)
            hr = round(hit_rate_at_k(pred_ids, grades, k=k), 4)
            query_metrics[rname] = {
                "recall@10": rec,
                "ndcg@10": ndcg,
                "mrr": mrr,
                "hit_rate@10": hr,
            }
            metric_buckets[rname]["recall@10"].append(rec)
            metric_buckets[rname]["ndcg@10"].append(ndcg)
            metric_buckets[rname]["mrr"].append(mrr)
            metric_buckets[rname]["hit_rate@10"].append(hr)

        per_query.append({"query_id": qid, "metrics": query_metrics})

    summary: dict[str, Any] = {}
    for rname in RETRIEVERS:
        b = metric_buckets[rname]
        summary[rname] = {
            "n_queries": len(b["recall@10"]),
            "recall@10": bootstrap_ci(b["recall@10"]),
            "ndcg@10": bootstrap_ci(b["ndcg@10"]),
            "mrr": bootstrap_ci(b["mrr"]),
            "hit_rate@10": bootstrap_ci(b["hit_rate@10"]),
        }

    report = {"k": k, "summary": summary, "per_query": per_query}
    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_table = format_results_markdown(report)
    results_md_path.write_text(md_table, encoding="utf-8")
    return report


def _seed_eval_db(db: Session, payload: dict) -> dict[str, int]:
    """Seed benchmark jobs from labels.json into an isolated evaluation database."""
    jobs_data = payload["jobs"]
    texts = [
        f"{j['title']} at {j['company']}. Skills: {', '.join(j['skills'])}. {j['description']}"
        for j in jobs_data
    ]
    vectors = embed_texts(texts)
    is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"

    key_to_id: dict[str, int] = {}
    for j, vec in zip(jobs_data, vectors):
        search_doc = f"{j['title']} {j['company']} {' '.join(j['skills'])} {j['location']} {j['description']}"
        row = Job(
            source="eval",
            external_id=j["key"],
            title=j["title"],
            company=j["company"],
            location=j["location"],
            remote=j["remote"],
            seniority=j["seniority"],
            skills=j["skills"],
            salary_min=j["salary_min"],
            salary_max=j["salary_max"],
            description=j["description"],
            url=j["url"],
            content_hash=j["key"],
            is_active=True,
            embedding=vec,
            tsv=func.to_tsvector("english", search_doc) if is_pg else search_doc.lower(),
        )
        db.add(row)
        db.flush()
        key_to_id[j["key"]] = row.id
    db.commit()
    return key_to_id


def check_groundedness(db: Session, user_id: int) -> tuple[int, int]:
    """Run 10 chat prompts and confirm every URL/job cited exists in the tool results."""
    prompts = [
        "Find remote Python backend jobs",
        "remote Python roles I'm one skill away from",
        "Search for Kubernetes and Docker infrastructure jobs",
        "Match my resume against active jobs",
        "Find ML intern positions with PyTorch",
        "remote only",
        "What jobs match my resume now?",
        "Search for TypeScript React frontend roles",
        "Check skill gap for job 3",
        "Find data engineering intern jobs with SQL",
    ]
    passed = 0
    for prompt in prompts:
        resp = run_agent_chat(db=db, user_id=user_id, message=prompt)
        tool_urls = {str(j.get("url")) for j in resp.referenced_jobs if j.get("url")}
        cited_urls = set(re.findall(r"https?://[^\s\)\]>]+", resp.answer))
        if cited_urls.issubset(tool_urls):
            passed += 1
    return passed, len(prompts)


def run_eval_suite() -> dict[str, dict[str, float]]:
    """Run vector-only, hybrid, and hybrid+personalisation evals plus groundedness check."""
    payload = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    with SessionLocal() as db:
        key_to_id = _seed_eval_db(db, payload)
        cases = payload["eval_cases"]

        setups = [
            ("vector_only", "vector", False),
            ("hybrid", "hybrid", False),
            ("hybrid_personalised", "hybrid", True),
        ]

        user_ids: dict[str, int] = {}
        for idx, case in enumerate(cases, start=1):
            user = User(id=idx, name=case["name"])
            db.add(user)
            db.flush()
            parsed = heuristic_parse_resume(case["resume_text"])
            vec = embed_texts([f"Roles: {', '.join(parsed.roles)}. Skills: {', '.join(parsed.skills)}. {case['resume_text']}"])[0]
            db.add(Resume(user_id=user.id, raw_text=case["resume_text"], parsed=parsed.model_dump(), embedding=vec))

            for lkey in case.get("liked_job_keys", []):
                db.add(Feedback(user_id=user.id, job_id=key_to_id[lkey], signal=1))
            for dkey in case.get("disliked_job_keys", []):
                db.add(Feedback(user_id=user.id, job_id=key_to_id[dkey], signal=-1))
            user_ids[case["name"]] = user.id
        db.commit()

        results: dict[str, dict[str, float]] = {}
        for label, mode, personalise in setups:
            recalls: list[float] = []
            ndcgs: list[float] = []
            for case in cases:
                uid = user_ids[case["name"]]
                rel_ids = {key_to_id[k] for k in case["relevant_job_keys"]}
                ranked = match_user_resume(
                    db=db,
                    user_id=uid,
                    limit=10,
                    mode=mode,
                    use_personalisation=personalise,
                )
                pred_ids = [m.job_id for m in ranked.matches]
                recalls.append(recall_at_k(pred_ids, rel_ids, k=10))
                ndcgs.append(ndcg_at_k(pred_ids, rel_ids, k=10))

            results[label] = {
                "recall@10": round(sum(recalls) / len(recalls), 4),
                "ndcg@10": round(sum(ndcgs) / len(ndcgs), 4),
            }

        grounded_ok, grounded_total = check_groundedness(db, user_id=user_ids["backend_fresher"])
        results["groundedness"] = {
            "passed": float(grounded_ok),
            "total": float(grounded_total),
            "rate": round(grounded_ok / grounded_total, 4),
        }
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkillSignal retrieval evaluations.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS_PATH)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--results-md", type=Path, default=DEFAULT_RESULTS_MD)
    parser.add_argument("--synthetic", action="store_true", help="Run legacy synthetic benchmark")
    args = parser.parse_args()

    if not args.synthetic and args.judgments.exists() and args.queries.exists():
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            report = evaluate_from_judgments(
                db=db,
                queries_path=args.queries,
                judgments_path=args.judgments,
                results_json_path=args.results_json,
                results_md_path=args.results_md,
            )
            print(format_results_markdown(report))
            print(f"Saved per-query results to {args.results_json} and Markdown table to {args.results_md}")
            return

    if not args.synthetic and not args.judgments.exists():
        print(
            f"No {args.judgments} found yet. Build a pool with `python -m evals.build_pool` "
            "and label it with `python -m evals.label_tool` (or pass --synthetic)."
        )
        return

    results = run_eval_suite()
    print("\nSkillSignal Synthetic Benchmark Results")
    print("=" * 46)
    print(f"{'Setup':<24} {'Recall@10':>10} {'nDCG@10':>10}")
    print("-" * 46)
    for key in ("vector_only", "hybrid", "hybrid_personalised"):
        row = results[key]
        print(f"{key:<24} {row['recall@10']:>10.4f} {row['ndcg@10']:>10.4f}")
    g = results["groundedness"]
    print("-" * 46)
    print(f"Groundedness check: {int(g['passed'])}/{int(g['total'])} ({g['rate']:.0%})\n")


if __name__ == "__main__":
    main()
