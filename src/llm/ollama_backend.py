"""Ollama LLM backend."""

from typing import Iterator
from openai import OpenAI

from src.llm.base import LLMBackend
from src import config


class OllamaBackend(LLMBackend):
    def __init__(self):
        self._client = OpenAI(
            base_url=f"{config.OLLAMA_HOST}/v1",
            api_key="ollama",  # Ollama doesn't require a real key
        )
        self._default_model = config.OLLAMA_MODEL

    def chat(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        model = model or self._default_model
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
        )
        return response.choices[0].message.content or ""

    def chat_stream(self, messages: list[dict[str, str]], model: str | None = None) -> Iterator[str]:
        model = model or self._default_model
        stream = self._client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
