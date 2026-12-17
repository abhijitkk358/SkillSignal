# Deploying SkillSignal (Neon + Render + Streamlit Community Cloud)

Follow these steps to deploy SkillSignal end-to-end on free tiers. Never commit real keys or `.env` files to Git.

## Deployment Checklist

- [ ] **1. Create Neon Postgres database**
  - Sign in to [Neon](https://neon.tech) and create a new project/database.
  - Open the Neon **SQL Editor** and run:
    ```sql
    CREATE EXTENSION IF NOT EXISTS vector;
    ```
  - Copy the pooled/direct connection string and format it for SQLAlchemy + psycopg:
    `postgresql+psycopg://<user>:<password>@<host>/<db>?sslmode=require`

- [ ] **2. Configure Render Web Service (FastAPI Backend)**
  - Push your repository to GitHub.
  - In [Render](https://render.com), create a **New Web Service** from your GitHub repo using [Dockerfile](Dockerfile) (or [render.yaml](render.yaml)).
  - Verify `Health Check Path` is `/health`.
  - Set these environment variables on Render:
    - `DATABASE_URL` = your Neon `postgresql+psycopg://...` URL
    - `ADMIN_API_KEY` = a strong random secret (for `/ingest` and `/stats`)
    - `LLM_PROVIDER` = `openai`, `openai_compatible`, or `anthropic`
    - `LLM_BASE_URL` = e.g. `https://api.groq.com/openai/v1` or `https://generativelanguage.googleapis.com/v1beta/openai/` (when using `openai_compatible`)
    - `LLM_MODEL` = model name for your provider (e.g. `gemini-3.5-flash-lite` or `llama-3.3-70b-versatile`)
    - `LLM_API_KEY` = your provider API key
    - `EMBEDDING_PROVIDER` = `openai` or `openai_compatible`
    - `EMBEDDING_BASE_URL` = embeddings base URL (if using `openai_compatible`)
    - `EMBEDDING_API_KEY` = embeddings API key (if different from `LLM_API_KEY`)
    - `EMBEDDING_MODEL` = e.g. `text-embedding-3-small` or `gemini-embedding-001`
    - `EMBEDDING_DIM` = `1536` (must match the vector length returned by `EMBEDDING_MODEL` before first startup; max `2000` for pgvector HNSW)
    - `CORS_ORIGINS` = your Streamlit Cloud app URL (e.g. `https://your-app.streamlit.app`)
    - `MAX_LLM_CALLS_PER_DAY` = `200`

- [ ] **3. Deploy Streamlit Community Cloud (UI)**
  - Go to [Streamlit Community Cloud](https://share.streamlit.io) and create a new app pointing to:
    - Repository: your GitHub repo
    - Branch: `main`
    - Main file path: `ui/streamlit_app.py`
  - In **App Settings → Secrets**, add:
    ```toml
    API_BASE_URL = "https://<your-render-service>.onrender.com"
    ```

- [ ] **4. Run First Ingestion**
  - Trigger initial job indexing (using your `ADMIN_API_KEY`):
    ```bash
    curl -sS -X POST "https://<your-render-service>.onrender.com/ingest" \
      -H "Content-Type: application/json" \
      -H "X-Admin-Key: <your-admin-api-key>" \
      -d '{"use_llm": false, "max_llm_parse": 0}'
    ```
  - Optional: add GitHub repository secrets `API_URL` and `ADMIN_API_KEY` so [.github/workflows/ingest.yml](.github/workflows/ingest.yml) refreshes jobs daily at `03:00 UTC`.

- [ ] **5. Run Smoke Test Against Production**
  ```bash
  curl -sS -f "https://<your-render-service>.onrender.com/health"
  curl -sS -H "X-Admin-Key: <your-admin-api-key>" "https://<your-render-service>.onrender.com/stats"
  ```
  - Open your Streamlit Cloud URL, click **Try with a sample resume**, verify ranked matches load, and test a chat prompt.
