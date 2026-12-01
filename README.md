# SkillSignal

An LLM job-matching agent over a live hybrid-search index (PostgreSQL + `pgvector`, full-text search with Reciprocal Rank Fusion, personalised skill-overlap + thumbs feedback ranking, 4-tool agent with persistent `user_memory`, and Streamlit UI).

## Architecture

```mermaid
flowchart LR
    Sources["Job Sources\n(Greenhouse, Lever, Remotive)"] --> Ingest["Ingestion Worker\n(hash, dedupe, parse, embed, upsert)"]
    Ingest --> DB[("Postgres + pgvector\n(jobs, users, resumes, feedback, user_memory)")]
    DB <--> API["FastAPI Backend\n(/health, /ingest, /resume, /match, /feedback, /chat)"]
    API <--> UI["Streamlit UI\n(Upload, Matches + Thumbs, Chat)"]
    API <--> Agent["LLM Agent\n(4 tools + user_memory)"]
    Agent --> Match["Matching Engine\n(Hybrid RRF + Skill Overlap + Feedback)"]
    Evals["Eval Script\n(recall@10, nDCG@10, groundedness)"] --> Match
    Match --> DB
```

## Project Structure

```text
skillsignal/
├── docker-compose.yml        # pgvector/pgvector:pg16 + FastAPI + Streamlit
├── Dockerfile
├── render.yaml               # Render web service blueprint
├── requirements.txt
├── .env.example
├── app/
│   ├── config.py             # Environment settings
│   ├── db.py                 # SQLAlchemy engine, pgvector extension & HNSW/GIN indexes
│   ├── models.py             # 5 tables: jobs, users, resumes, feedback, user_memory
│   ├── schemas.py            # JobParsed, ResumeParsed, API request/response models
│   ├── llm.py                # OpenAI/Anthropic structured outputs (2 retries) + tool calling
│   ├── embeddings.py         # OpenAI, sentence-transformers, or local hashing embeddings
│   └── main.py               # FastAPI routes
├── ingestion/
│   ├── sources.py            # JobSource interface + Greenhouse, Lever, Remotive adapters
│   └── run.py                # fetch -> hash -> skip unchanged -> parse -> embed -> upsert -> deactivate
├── matching/
│   ├── search.py             # Hybrid search (pgvector + FTS) merged via Reciprocal Rank Fusion
│   └── rank.py               # Skill overlap, feedback boost, final score, one-skill-away
├── agent/
│   ├── tools.py              # search_jobs, match_resume, skill_gap, save_preference
│   └── agent.py              # 5-step tool-calling loop + user_memory + groundedness rule
├── evals/
│   ├── labels.json           # 5 test resume profiles + benchmark job corpus & relevance labels
│   └── run_evals.py          # recall@10, nDCG@10, and 10-prompt groundedness check
├── ui/
│   └── streamlit_app.py      # Resume upload, match cards with thumbs up/down, agent chat
└── tests/
    ├── test_ingestion.py
    ├── test_matching_and_api.py
    └── test_agent_and_evals.py
```

## Quickstart

### 1. Run Locally (Python Virtual Environment)

```bash
cp .env.example .env
# Edit .env with your LLM_API_KEY and DATABASE_URL (or omit for local SQLite + offline fallback)

python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) Run job ingestion (Greenhouse, Lever, Remotive)
python -m ingestion.run

# 2) Start FastAPI backend
uvicorn app.main:app --reload --port 8000

# 3) Start Streamlit UI (in another terminal)
streamlit run ui/streamlit_app.py
```

### 2. Run with Docker Compose (Postgres 16 + `pgvector`)

```bash
cp .env.example .env
# Set LLM_API_KEY in .env
docker compose up --build
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

## Evaluation Results

Run the evaluation suite (using local benchmark embeddings in `evals/run_evals.py`):

```bash
python -m evals.run_evals
```

| Setup | Recall@10 | nDCG@10 |
| --- | ---: | ---: |
| `vector_only` | 1.0000 | 0.9966 |
| `hybrid` | 1.0000 | 1.0000 |
| `hybrid_personalised` | 1.0000 | 0.9609 |

- **Groundedness check:** `10/10` (`100%`) of chat responses cited only job URLs returned by tool calls.

Run unit & API integration tests:

```bash
pytest -v
```

## Deploy to Neon + Render + Streamlit Community Cloud

1. **Neon (Postgres + `pgvector`)**: Create a free Neon project and run `CREATE EXTENSION IF NOT EXISTS vector;` in the SQL Editor (also executed automatically on startup by `init_db()`).
2. **Render (FastAPI Backend)**: Push this repo to GitHub, create a Web Service from `Dockerfile` (or use `render.yaml`), and set `DATABASE_URL` and `LLM_API_KEY`.
3. **Seed Live Index**: Run `python -m ingestion.run` locally pointing `DATABASE_URL` to your Neon connection string (or call `POST /ingest`).
4. **Streamlit Community Cloud**: Deploy `ui/streamlit_app.py` and set `API_BASE_URL` to your Render API URL.
