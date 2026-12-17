"""Canonical skill name normalization and alias mapping."""

from __future__ import annotations

ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "pg": "postgresql",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "nextjs": "next.js",
    "next": "next.js",
    "reactjs": "react",
    "react.js": "react",
    "golang": "go",
    "k8s": "kubernetes",
    "k8": "kubernetes",
    "kube": "kubernetes",
    "js": "javascript",
    "es6": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "dl": "deep learning",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "gh actions": "github actions",
    "github-actions": "github actions",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "py": "python",
    "py3": "python",
    "python3": "python",
    "tf": "terraform",
    "torch": "pytorch",
    "cv": "computer vision",
    "llms": "llm",
    "large language models": "llm",
    "retrieval augmented generation": "rag",
    "retrieval-augmented generation": "rag",
    "gql": "graphql",
    "restful": "rest",
    "rest api": "rest",
    "rest apis": "rest",
    "cplusplus": "c++",
    "cpp": "c++",
    "csharp": "c#",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "apache spark": "spark",
    "pyspark": "spark",
    "apache kafka": "kafka",
    "apache airflow": "airflow",
    "elastic": "elasticsearch",
    "opensearch": "elasticsearch",
    "data eng": "data engineering",
    "ml ops": "mlops",
    "ml-ops": "mlops",
    "html5": "html",
    "css3": "css",
    "fast api": "fastapi",
    "mongo": "mongodb",
    "docker compose": "docker",
    "docker-compose": "docker",
}

# Ambiguous short/English tokens excluded from naive free-text matching
AMBIGUOUS_FREE_TEXT_TERMS: frozenset[str] = frozenset({
    "rest",
    "go",
    "next",
    "cv",
    "ts",
    "pg",
    "node",
})


def normalize_skill(s: str) -> str:
    """Lowercase, strip whitespace, and map known skill aliases to canonical names."""
    cleaned = " ".join(str(s or "").strip().lower().split())
    return ALIASES.get(cleaned, cleaned)
