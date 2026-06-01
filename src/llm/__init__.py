"""LLM backend factory."""

from src.llm.base import LLMBackend
from src.llm.openai_backend import OpenAIBackend
from src.llm.deepseek_backend import DeepSeekBackend
from src.llm.ollama_backend import OllamaBackend
from src import config


def create_backend() -> LLMBackend:
    backend_name = config.LLM_BACKEND.lower()
    if backend_name == "openai":
        return OpenAIBackend()
    elif backend_name == "deepseek":
        return DeepSeekBackend()
    elif backend_name == "ollama":
        return OllamaBackend()
    else:
        raise ValueError(
            f"Unknown LLM_BACKEND: {backend_name}. Use 'openai', 'deepseek', or 'ollama'."
        )
