#!/usr/bin/env bash
set -u

API_URL="${API_URL:-http://localhost:18000}"
FAILURES=0

pass() {
  echo "PASS: $1"
}

fail() {
  echo "FAIL: $1"
  FAILURES=$((FAILURES + 1))
}

# 1. Health check
HEALTH_RESP="$(curl -sS -w "\n%{http_code}" --max-time 10 "${API_URL}/health" || true)"
HEALTH_CODE="$(printf '%s' "$HEALTH_RESP" | tail -n1)"
HEALTH_BODY="$(printf '%s' "$HEALTH_RESP" | sed '$d')"
if [ "$HEALTH_CODE" = "200" ] && printf '%s' "$HEALTH_BODY" | grep -q '"ok"'; then
  pass "GET /health -> $HEALTH_BODY"
else
  fail "GET /health (HTTP $HEALTH_CODE) -> $HEALTH_BODY"
fi

# 2. Ingest jobs (no LLM)
INGEST_RESP="$(curl -sS -w "\n%{http_code}" --max-time 300 -X POST "${API_URL}/ingest" \
  -H "Content-Type: application/json" \
  -d '{"use_llm": false, "max_llm_parse": 0}' || true)"
INGEST_CODE="$(printf '%s' "$INGEST_RESP" | tail -n1)"
INGEST_BODY="$(printf '%s' "$INGEST_RESP" | sed '$d')"
if [ "$INGEST_CODE" = "200" ] && printf '%s' "$INGEST_BODY" | grep -q '"fetched"'; then
  pass "POST /ingest -> $INGEST_BODY"
else
  fail "POST /ingest (HTTP $INGEST_CODE) -> $INGEST_BODY"
fi

# 3. Upload sample resume text
RESUME_RESP="$(curl -sS -w "\n%{http_code}" --max-time 30 -X POST "${API_URL}/resume" \
  -F "name=Smoke Test User" \
  -F "raw_text=Backend Engineer with 2 years of experience in Python, FastAPI, PostgreSQL, SQL, Docker, and Git. Seeking remote roles." || true)"
RESUME_CODE="$(printf '%s' "$RESUME_RESP" | tail -n1)"
RESUME_BODY="$(printf '%s' "$RESUME_RESP" | sed '$d')"
USER_ID="$(printf '%s' "$RESUME_BODY" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('user_id',''))" 2>/dev/null || true)"
if [ "$RESUME_CODE" = "200" ] && [ -n "$USER_ID" ]; then
  pass "POST /resume -> user_id=$USER_ID"
else
  fail "POST /resume (HTTP $RESUME_CODE) -> $RESUME_BODY"
fi

# 4. Match jobs for uploaded user
if [ -n "$USER_ID" ]; then
  MATCH_RESP="$(curl -sS -w "\n%{http_code}" --max-time 30 "${API_URL}/match/${USER_ID}" || true)"
  MATCH_CODE="$(printf '%s' "$MATCH_RESP" | tail -n1)"
  MATCH_BODY="$(printf '%s' "$MATCH_RESP" | sed '$d')"
  MATCH_COUNT="$(printf '%s' "$MATCH_BODY" | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d.get('matches',[])))" 2>/dev/null || echo 0)"
  if [ "$MATCH_CODE" = "200" ] && [ "${MATCH_COUNT:-0}" -gt 0 ]; then
    pass "GET /match/${USER_ID} -> ${MATCH_COUNT} matches"
  else
    fail "GET /match/${USER_ID} (HTTP $MATCH_CODE, matches=$MATCH_COUNT) -> $MATCH_BODY"
  fi
else
  fail "GET /match/<user_id> skipped because POST /resume failed"
fi

if [ "$FAILURES" -gt 0 ]; then
  echo "Smoke test finished with $FAILURES failure(s)."
  exit 1
fi

echo "All smoke test steps passed."
