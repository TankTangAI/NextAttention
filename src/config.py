"""Configuration management via environment variables and .env file."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


LLM_BACKEND: str = _env("LLM_BACKEND", "openai")

# OpenAI
OPENAI_API_KEY: str = _env("OPENAI_API_KEY")
OPENAI_MODEL: str = _env("OPENAI_MODEL", "gpt-4o-mini")

# DeepSeek
DEEPSEEK_API_KEY: str = _env("DEEPSEEK_API_KEY")
DEEPSEEK_MODEL: str = _env("DEEPSEEK_MODEL", "deepseek-chat")

# Ollama
OLLAMA_HOST: str = _env("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = _env("OLLAMA_MODEL", "qwen2.5:7b")

# Agent-specific model overrides (optional)
AGENT_A_MODEL: str = _env("AGENT_A_MODEL", "")
AGENT_B_MODEL: str = _env("AGENT_B_MODEL", "")

MAX_HISTORY_MESSAGES: int = int(_env("MAX_HISTORY_MESSAGES", "20"))

# Database
DB_PATH: str = str(_project_root / "conversations.db")
