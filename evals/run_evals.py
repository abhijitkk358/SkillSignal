"""Evaluation harness for SkillSignal: recall@10, nDCG@10, and chat groundedness."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from sqlalchemy import create_engine, func
from sqlalchemy.orm import Session, sessionmaker

from agent.agent import run_agent_chat
from app.embeddings import embed_texts
from app.llm import heuristic_parse_resume
from app.models import Base, Feedback, Job, Resume, User
from matching.rank import match_user_resume

LABELS_PATH = Path(__file__).resolve().parent / "labels.json"


def recall_at_k(predicted_ids: list[int], relevant_ids: set[int], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(predicted_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(predicted_ids: list[int], relevant_ids: set[int], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for rank, jid in enumerate(predicted_ids[:k], start=1):
        if jid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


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
    results = run_eval_suite()
    print("\nSkillSignal Evaluation Results")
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
