"""Agent A — Dialogue Agent.

Responsible for generating assistant replies using conversation history
and the current summary (maintained by Agent B). Supports streaming output.
"""

from typing import Iterator
from src.llm.base import LLMBackend
from src.db.repository import get_recent_messages, get_latest_summary
from sqlalchemy.orm import Session


SYSTEM_PROMPT = """\
你是一个乐于助人的对话 AI 助手。以下是当前对话的摘要，请基于此摘要理解上下文，保持对话连贯性。\r\n\r\n{summary}\r\n\r\n请自然回应用户的最新消息，保持尽可能的简洁有用。"""


def _build_messages(
    session: Session,
    conv_id: int,
    user_message: str,
    max_history: int,
) -> list[dict[str, str]]:
    summary = get_latest_summary(session, conv_id)
    summary_text = summary.content if summary else "（暂无对话记录。）"

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(summary=summary_text)}
    ]

    # Load recent history
    history = get_recent_messages(session, conv_id, max_history)
    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    # Add current user message
    messages.append({"role": "user", "content": user_message})

    return messages


class AgentA:
    """Dialogue agent that generates responses with summary-aware context."""

    def __init__(self, backend: LLMBackend, model: str | None = None, debug: bool = False):
        self._backend = backend
        self._model = model
        self.debug = debug

    def respond(
        self,
        session: Session,
        conv_id: int,
        user_message: str,
        max_history: int = 20,
    ) -> str:
        """Generate a non-streaming response."""
        messages = _build_messages(session, conv_id, user_message, max_history)
        if self.debug:
            from src.debug import log_prompt
            log_prompt("Agent A (chat)", messages, model=self._model or "")
        response = self._backend.chat(messages, model=self._model)
        if self.debug:
            from src.debug import log_response
            log_response("Agent A (chat)", response, model=self._model or "")
        return response

    def respond_stream(
        self,
        session: Session,
        conv_id: int,
        user_message: str,
        max_history: int = 20,
    ) -> Iterator[str]:
        """Generate a streaming response, yielding tokens."""
        messages = _build_messages(session, conv_id, user_message, max_history)
        if self.debug:
            from src.debug import log_prompt
            log_prompt("Agent A (stream)", messages, model=self._model or "")
        accumulated = ""
        for token in self._backend.chat_stream(messages, model=self._model):
            accumulated += token
            yield token
        if self.debug:
            from src.debug import log_response
            log_response("Agent A (stream)", accumulated, model=self._model or "")
