# Privacy Notice

SkillSignal is a job-matching assistant. This document explains what data is stored, how it is processed, and how you can export or delete it.

## What Data We Store
When you use SkillSignal, the PostgreSQL database stores only the records tied to your user account:
- **User profile & session tokens:** user ID, display name, creation timestamp (`users`), and SHA-256 hashed bearer tokens (`user_tokens`; raw tokens are never stored).
- **Resumes:** extracted resume text (truncated to 8,000 characters), parsed skills/roles/locations, and the resume embedding vector (`resumes`).
- **Job feedback:** thumbs-up / thumbs-down signals on job listings (`feedback`).
- **Agent memory:** saved job preferences such as remote-only or minimum salary (`user_memory`).

Raw resume text, user IDs, and API tokens are never written to application logs.

## Third-Party LLM & Embedding Providers
- When a hosted LLM or embedding provider is configured (`openai`, `openai_compatible`, or `anthropic`), your uploaded resume text and chat messages are sent to that provider's API to parse skills, compute embeddings, and generate agent replies.
- When running in offline/local mode (`LLM_PROVIDER=mock`, `EMBEDDING_PROVIDER=local`), no resume or chat data leaves your machine.

## No Selling of Data
SkillSignal **does not sell, rent, or share** your resume, preferences, or feedback with third-party advertisers, brokers, or recruiters.

## How to Export or Delete Your Data
- **Download:** Click **Download my data** in the Streamlit sidebar or call `GET /me/export` to receive a JSON export of your profile, resumes, feedback, and preferences.
- **Delete:** Click **Delete my data** (and confirm) in the Streamlit sidebar or call `DELETE /me`. This permanently removes your user row and cascades to delete all of your resumes, feedback, and saved memory.
