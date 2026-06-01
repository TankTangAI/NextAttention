"""Abstract base class for LLM backends."""

from abc import ABC, abstractmethod
from typing import Iterator


class LLMBackend(ABC):
    """Interface for LLM chat completion with optional streaming."""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        """Non-streaming chat completion."""
        ...

    @abstractmethod
    def chat_stream(self, messages: list[dict[str, str]], model: str | None = None) -> Iterator[str]:
        """Streaming chat completion, yielding tokens."""
        ...
