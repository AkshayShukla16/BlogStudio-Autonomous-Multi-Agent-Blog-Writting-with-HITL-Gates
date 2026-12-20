"""Configuration and LLM initialization for BlogStudio."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# LangSmith project default
os.environ.setdefault("LANGSMITH_PROJECT", "BlogStudio_MultiAgent_HITL")

GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_CONCURRENCY: int = int(os.getenv("MAX_CONCURRENCY", "1"))
CHECKPOINT_DB_PATH: str = os.getenv("CHECKPOINT_DB_PATH", "checkpoints.db")
OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", "outputs"))


def get_llm() -> ChatGroq:
    """Return the configured ChatGroq instance."""
    return ChatGroq(model=GROQ_MODEL, max_retries=2)
