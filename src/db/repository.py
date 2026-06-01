"""Data access layer for conversations, messages, predictions, and summaries."""

from typing import Optional
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.db.models import Conversation, Message, Prediction, Summary


# ── Conversation ──────────────────────────────────────────────

def create_conversation(session: Session, title: str = "") -> Conversation:
    conv = Conversation(title=title)
    session.add(conv)
    session.commit()
    return conv


def get_conversation(session: Session, conv_id: int) -> Optional[Conversation]:
    return session.get(Conversation, conv_id)


def list_conversations(session: Session, limit: int = 20) -> list[Conversation]:
    return (
        session.query(Conversation)
        .order_by(desc(Conversation.updated_at))
        .limit(limit)
        .all()
    )


def update_conversation_title(session: Session, conv_id: int, title: str):
    conv = session.get(Conversation, conv_id)
    if conv:
        conv.title = title
        session.commit()


# ── Message ───────────────────────────────────────────────────

def add_message(session: Session, conv_id: int, role: str, content: str) -> Message:
    msg = Message(conversation_id=conv_id, role=role, content=content)
    session.add(msg)
    # Touch conversation updated_at
    conv = session.get(Conversation, conv_id)
    if conv:
        from datetime import datetime
        conv.updated_at = datetime.utcnow()
    session.commit()
    return msg


def get_messages(session: Session, conv_id: int, limit: int = 20) -> list[Message]:
    return (
        session.query(Message)
        .filter(Message.conversation_id == conv_id)
        .order_by(desc(Message.id))
        .limit(limit)
        .all()[::-1]
    )


def get_recent_messages(session: Session, conv_id: int, limit: int = 10) -> list[Message]:
    return get_messages(session, conv_id, limit)


def get_all_messages(session: Session, conv_id: int) -> list[Message]:
    return (
        session.query(Message)
        .filter(Message.conversation_id == conv_id)
        .order_by(Message.id)
        .all()
    )


def message_count(session: Session, conv_id: int) -> int:
    return (
        session.query(Message)
        .filter(Message.conversation_id == conv_id)
        .count()
    )


# ── Prediction ────────────────────────────────────────────────

def save_prediction(session: Session, conv_id: int, predicted_content: str) -> Prediction:
    pred = Prediction(conversation_id=conv_id, predicted_content=predicted_content)
    session.add(pred)
    session.commit()
    return pred


def get_latest_prediction(session: Session, conv_id: int) -> Optional[Prediction]:
    return (
        session.query(Prediction)
        .filter(Prediction.conversation_id == conv_id)
        .order_by(desc(Prediction.id))
        .first()
    )


def update_prediction_result(
    session: Session,
    pred_id: int,
    actual_content: str,
    similarity_result: str,
    llm_reason: str = "",
):
    pred = session.get(Prediction, pred_id)
    if pred:
        pred.actual_content = actual_content
        pred.similarity_result = similarity_result
        pred.llm_reason = llm_reason
        session.commit()


# ── Summary ───────────────────────────────────────────────────

def save_summary(session: Session, conv_id: int, content: str) -> Summary:
    latest = get_latest_summary(session, conv_id)
    version = latest.version + 1 if latest else 1
    s = Summary(conversation_id=conv_id, content=content, version=version)
    session.add(s)
    session.commit()
    return s


def get_latest_summary(session: Session, conv_id: int) -> Optional[Summary]:
    return (
        session.query(Summary)
        .filter(Summary.conversation_id == conv_id)
        .order_by(desc(Summary.version))
        .first()
    )
