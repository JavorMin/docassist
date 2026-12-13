"""All tunables in one place. Values come from the environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


DATA_DIR = ROOT / _env("DATA_DIR", "data")  # relative values resolve against the project folder
MODEL_CACHE = ROOT / _env("MODEL_CACHE", ".cache/models")
WEB_DIST = ROOT / "web" / "dist"

# LLM. One model value for every Claude call (answer, rewrite, eval judge).
CLAUDE_MODEL = _env("CLAUDE_MODEL", "claude-opus-5-5")
# Env name is DOCASSIST_EFFORT, not CLAUDE_EFFORT: Claude Code exports CLAUDE_EFFORT to every process it starts.
CLAUDE_EFFORT = _env("DOCASSIST_EFFORT", "medium")
# auto: real Claude when ANTHROPIC_API_KEY is set, offline stand-in otherwise.
# claude: force real (e.g. after `ant auth login`, which needs no env key).
LLM_MODE = _env("LLM_MODE", "auto")
# USD per million tokens (input, output). Cached 2026-11-03 from the claude-api skill; verify before quoting.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Retrieval
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
EMBED_MAX_TOKENS = 480  # hard cap below e5-small's 512-token window (prefix + section path included)
RERANK_MODEL = _env("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RETRIEVAL_MODE = _env("RETRIEVAL_MODE", "hybrid")  # dense | hybrid | hybrid_rerank
CHUNK_SIZE = int(_env("CHUNK_SIZE", "1600"))
CHUNK_OVERLAP = 200
CANDIDATES = 30  # per retriever, before fusion
TOP_K = 8  # chunks sent to the LLM
RRF_K = 60
# Abstain before calling the LLM when the best dense cosine similarity is below this.
# Calibrated on the golden set's unanswerable questions; see DECISIONS.md.
ABSTAIN_THRESHOLD = float(_env("ABSTAIN_THRESHOLD", "0.82"))

# Upload limits
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PAGES = 2000
MAX_QUESTION_CHARS = 2000

# Demo guard (public deployment only; off locally so evals can hammer /api/query)
DEMO_GUARD = _env("DEMO_GUARD", "false").lower() == "true"
DEMO_DAILY_BUDGET_USD = float(_env("DEMO_DAILY_BUDGET_USD", "2"))
DEMO_RATE_PER_IP_PER_HOUR = int(_env("DEMO_RATE_PER_IP_PER_HOUR", "20"))


def llm_mode() -> str:
    if LLM_MODE in ("claude", "offline"):
        return LLM_MODE
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") else "offline"
