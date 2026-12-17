# SkillSignal

SkillSignal is a production-ready AI job-matching and career assistant built with FastAPI, PostgreSQL (`pgvector`), and Streamlit. It ingests live postings from public Greenhouse, Lever, Ashby, SmartRecruiters, Remotive, and optional Adzuna India APIs, parses job and resume skills with Pydantic-validated LLM extraction, retrieves candidates using hybrid full-text + vector search (Reciprocal Rank Fusion) with personalised thumbs-up/down re-ranking, and exposes a 5-tool conversational agent (`search_jobs`, `match_resume`, `skill_gap`, `get_my_resume`, `save_preference`) guarded by bearer tokens, rate limits, daily LLM budgets, and a runtime groundedness filter.

- **Live Demo (Streamlit Cloud):** https://skillsignal-k9u3tntgsfyygtxnaeriu2.streamlit.app/
- **API Docs & Health (Render):** https://skillsignal-api.onrender.com/docs · https://skillsignal-api.onrender.com/health

---

## Architecture

```mermaid
flowchart LR
    Sources["Job Sources\n(Greenhouse, Lever, Ashby, SmartRecruiters, Remotive, Adzuna)"] --> Ingest["Ingestion Worker\n(India/fresher priority, hash, parse, embed, upsert)"]
    Ingest --> DB[("Postgres 16 + pgvector\n(HNSW + GIN indexes)")]
    UI["Streamlit UI\n(Guest Auth, Sample Resume, India/Fresher Filters, Chat)"] <--> API["FastAPI Backend\n(CORS, Bearer Auth, Admin Key, Rate Limiter, Daily Budget)"]
    API <--> DB
    API <--> Agent["5-Tool Agent Loop\n(search_jobs, match_resume, skill_gap, get_my_resume, save_preference)"]
    Agent --> Guardrail["Runtime Groundedness Guardrail\n(strip ungrounded URLs, flag violations)"]
    Guardrail --> API
    Agent --> Match["Matching Engine\n(OR-FTS + pgvector + RRF + Overlap + Feedback)"]
    Match --> DB
```

---

## Results

TODO: run evals

---

## Design Decisions

- **Why Reciprocal Rank Fusion (RRF):** Cosine vector distance captures semantic similarity (e.g., *REST APIs* vs *backend services*) while full-text search catches exact stack terms (*FastAPI*, *pgvector*). RRF merges rank positions (`1 / (60 + rank)`) cleanly without brittle score-scale normalization across Postgres `ts_rank_cd` and cosine distance.
- **Why OR-semantics Full-Text Search:** Resume-derived queries typically include 10–25 skills. Postgres `websearch_to_tsquery` defaults to `AND`, returning zero hits whenever a job lacks even one skill. Tokenizing, deduplicating, sanitizing, capping at 30 terms, and joining with `|` in `to_tsquery('english', ...)` preserves high recall while `ts_rank_cd` ranks multi-skill matches higher.
- **Why Auth + Rate Limits + Daily Budget:** Guest sessions are provisioned via IP-rate-limited `POST /auth/guest` (storing only SHA-256 token hashes in `user_tokens`) and every user endpoint (`/resume`, `/match`, `/feedback`, `/chat`, `/me`, `/me/export`) derives `current_user` strictly from `Authorization: Bearer <token>` with no client-supplied `user_id`. Admin-only endpoints (`/ingest`, `/stats`) require constant-time `X-Admin-Key` verification (disabled with `403` when unset), and sliding-window rate limits + `MAX_LLM_CALLS_PER_DAY` protect free-tier LLM quotas by falling back gracefully to deterministic parsing/planning.
- **Why a Runtime Grounding Guardrail:** System prompts alone do not stop LLMs from fabricating links or company names under adversarial prompts. Enforcing URL and `Title at Company` verification in `agent/agent.py` strips ungrounded links (`[link removed: not from search results]`) and flags violations before returning any response.

---

## Limitations

- **US-heavy job sources:** Public Greenhouse and Lever boards skew toward US/global companies; India/fresher filters (`India or Remote`, `intern/junior/mid` defaults, India-first ingestion sorting, plus Groww/Slice/Druva/Sarvam/Atlan/Swiggy/Freshworks/Paytm/Meesho/Cred boards and optional Adzuna India API) improve coverage, but broader Indian job portals remain gated behind CAPTCHAs.
- **Free-tier cold starts:** Render free web services spin down after inactivity; the Streamlit client retries transient connection/503 errors with a wakeup spinner, taking up to ~60 seconds on the first request.
- **Dictionary-based skill normalization:** `app/skills.py` normalizes ~50+ common aliases (`postgres` -> `postgresql`, `k8s` -> `kubernetes`, `sklearn` -> `scikit-learn`) rather than full ontology inference, so rare acronyms outside the dictionary rely on vector similarity.
- **In-memory limits & counters:** Sliding-window rate limits, daily LLM/violation counters, and chat counts live in-memory per API process and reset on container restart.

---

## Local setup

### 1. Run with Docker Compose (Postgres 16 + `pgvector`)

```bash
cp .env.example .env
# Optional: configure LLM_PROVIDER, LLM_API_KEY, ADMIN_API_KEY in .env
docker compose up --build -d
docker compose ps
```

Run the end-to-end smoke test against the running Compose stack (requires `ADMIN_API_KEY` in `.env` or environment):

```bash
ADMIN_API_KEY=your-admin-key bash scripts/smoke_test.sh
```

- FastAPI docs: `http://localhost:18000/docs`
- Streamlit UI: `http://localhost:18501`

### 2. Run Locally (Python Virtual Environment)

```bash
cp .env.example .env
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m ingestion.run
uvicorn app.main:app --reload --port 8000
streamlit run ui/streamlit_app.py
```

---

## Tests

```bash
# SQLite & unit test suite
pytest -q --ignore=tests/pg

# Full suite including real Postgres + pgvector integration tests
docker compose -f docker-compose.test.yml up -d --wait
TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5434/skillsignal_test pytest -q
docker compose -f docker-compose.test.yml down -v
```

---

## Deployment & Privacy

- **Deployment Guide (Neon + Render + Streamlit Community Cloud):** [DEPLOY.md](DEPLOY.md)
- **Privacy Notice & Data Controls (`/me`, `/me/export`):** [PRIVACY.md](PRIVACY.md)
- **Engineering Rules:** [AGENTS.md](AGENTS.md)
