"""
FastAPI backend for the Web chat interface.

Provides REST endpoints for conversations, messages, and SSE streaming for agent responses.
"""

import json
import asyncio
from typing import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.db.models import get_session, init_db
from src.db import repository as repo
from src.llm import create_backend
from src.agent_a import AgentA
from src.agent_b import AgentB
from src import config
import json as _json

def _parse_predicted(raw: str):
    """Parse predicted_content from JSON list or return as plain string."""
    if not raw:
        return []
    try:
        parsed = _json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except (_json.JSONDecodeError, TypeError):
        pass
    return [raw]


# ── Models ────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str


class ConversationSummary(BaseModel):
    id: int
    title: str
    message_count: int
    updated_at: str

    @classmethod
    def from_orm_obj(cls, conv):
        return cls(
            id=conv.id,
            title=conv.title or "（Untitled）",
            message_count=len(conv.messages) if conv.messages else 0,
            updated_at=conv.updated_at.isoformat() if conv.updated_at else "",
        )


# ── Global agent instances ────────────────────────────────────

def _get_default_model() -> str:
    backend = config.LLM_BACKEND.lower()
    if backend == "deepseek":
        return config.DEEPSEEK_MODEL
    elif backend == "ollama":
        return config.OLLAMA_MODEL
    else:
        return config.OPENAI_MODEL


_backend = create_backend()
_default_model = _get_default_model()
_agent_a = AgentA(_backend, model=config.AGENT_A_MODEL or _default_model, debug=True)
_agent_b = AgentB(_backend, model=config.AGENT_B_MODEL or _default_model, debug=True)


# ── App setup ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="nextAttention", lifespan=lifespan)


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/api/conversations")
def list_conversations():
    session: Session = get_session()
    try:
        convs = repo.list_conversations(session, limit=50)
        return [ConversationSummary.from_orm_obj(c) for c in convs]
    finally:
        session.close()


@app.post("/api/conversations")
def create_conversation():
    session: Session = get_session()
    try:
        conv = repo.create_conversation(session)
        return {"id": conv.id}
    finally:
        session.close()


@app.get("/api/conversations/{conv_id}")
def get_conversation_detail(conv_id: int):
    """Get full conversation: messages, predictions, summaries."""
    session: Session = get_session()
    try:
        conv = repo.get_conversation(session, conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

        messages = []
        for msg in conv.messages:
            messages.append({
                "id": msg.id,
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at.isoformat() if msg.created_at else "",
            })

        predictions = []
        for pred in conv.predictions:
            predictions.append({
                "id": pred.id,
                "predicted_content": _parse_predicted(pred.predicted_content),
                "actual_content": pred.actual_content,
                "similarity_result": pred.similarity_result,
                "llm_reason": pred.llm_reason,
                "created_at": pred.created_at.isoformat() if pred.created_at else "",
            })

        summaries = []
        for s in conv.summaries:
            summaries.append({
                "id": s.id,
                "content": s.content,
                "version": s.version,
                "created_at": s.created_at.isoformat() if s.created_at else "",
            })

        return {
            "id": conv.id,
            "title": conv.title or "",
            "messages": messages,
            "predictions": predictions,
            "summaries": summaries,
        }
    finally:
        session.close()


@app.post("/api/conversations/{conv_id}/chat")
async def chat(conv_id: int, req: ChatRequest):
    """Send a message and stream the Agent A response via SSE, with Agent B data."""
    user_input = req.message.strip()
    if not user_input:
        raise HTTPException(status_code=400, detail="Message is empty")

    async def event_stream() -> AsyncGenerator[str, None]:
        session: Session = get_session()
        try:
            # ── Agent B: Compare prediction with actual ──
            latest_pred = repo.get_latest_prediction(session, conv_id)
            if latest_pred and latest_pred.predicted_content:
                result = _agent_b.compare_and_update(session, conv_id, user_input)
                yield f"data: {json.dumps({'type': 'agent_b_compare', 'predicted': _parse_predicted(latest_pred.predicted_content), 'actual': user_input, 'similarity': result['similarity'], 'reason': result['reason']})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'agent_b_compare', 'similarity': 'first_message'})}\n\n"

            # ── Save user message ──
            repo.add_message(session, conv_id, "user", user_input)

            # ── Auto-title ──
            conv = repo.get_conversation(session, conv_id)
            if conv and not conv.title and repo.message_count(session, conv_id) >= 2:
                title = user_input[:60].replace("\n", " ")
                repo.update_conversation_title(session, conv_id, title)

            # ── Agent A: Stream response ──
            accumulated = ""
            for token in _agent_a.respond_stream(session, conv_id, user_input, config.MAX_HISTORY_MESSAGES):
                accumulated += token
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                await asyncio.sleep(0)

            # ── Save assistant message ──
            repo.add_message(session, conv_id, "assistant", accumulated)

            # ── Agent B: Predict next ──
            prediction = _agent_b.predict_next(session, conv_id, accumulated)
            yield f"data: {json.dumps({'type': 'agent_b_predict', 'predicted': prediction})}\n\n"

            # ── Done ──
            summary = repo.get_latest_summary(session, conv_id)
            yield f"data: {json.dumps({'type': 'done', 'reply': accumulated, 'summary_version': summary.version if summary else 0})}\n\n"

        finally:
            session.close()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/conversations/{conv_id}/summary")
def get_summary(conv_id: int):
    session: Session = get_session()
    try:
        summary = repo.get_latest_summary(session, conv_id)
        if not summary:
            return {"content": "", "version": 0}
        return {"content": summary.content, "version": summary.version}
    finally:
        session.close()


# ── Static frontend ───────────────────────────────────────────

import os as _os
_web_dir = _os.path.join(_os.path.dirname(__file__), "ui", "web")

@app.get("/")
def index():
    return FileResponse(_os.path.join(_web_dir, "index.html"))
