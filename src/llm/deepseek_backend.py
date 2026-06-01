"""DeepSeek LLM backend (OpenAI-compatible API)."""

from src.llm.openai_backend import OpenAIBackend
from src import config
from openai import OpenAI


class DeepSeekBackend(OpenAIBackend):
    def __init__(self):
        self._client = OpenAI(
            base_url="https://api.deepseek.com",
            api_key=config.DEEPSEEK_API_KEY,
        )
        self._default_model = config.DEEPSEEK_MODEL
