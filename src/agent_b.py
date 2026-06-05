"""
Agent B — Prediction & Summary Agent.

Responsible for:
1. Predicting the user's next message from 3 different angles after each assistant reply.
2. Comparing all 3 predictions with actual user message (any match → similar).
3. Generating/updating the conversation summary (with divergence context when prediction fails).
"""

from typing import Optional
import json
from src.llm.base import LLMBackend
from src.db import repository as repo
from sqlalchemy.orm import Session


PREDICT_PROMPT = """\
你是一个预测 agent。基于当前对话历史和助手的最新回复，从以下三个不同的角度分别预测用户最可能说的下一句话：

角度1 —— 延续话题：用户自然地延续当前对话主题，继续深入或追问。
角度2 —— 转折/质疑：用户提出不同意见、质疑助手的回答，或转向相关但不同的方向。
角度3 —— 全新方向：用户可能跳出当前话题，开启一个全新的话题或提出新的需求。

对话摘要：
{summary}

近期对话：
{history}

助手的最新回复：
{assistant_reply}

请严格按照以下格式输出三行（每行一个预测，不要编号，不要额外说明）：
<预测1的内容>
<预测2的内容>
<预测3的内容>"""


COMPARE_PROMPT = """\
你是一个对话分析员。之前从三个角度预测了用户可能说的下一句话，请逐一对比预测与实际用户消息。

预测1（延续话题）："{p1}"
预测2（转折/质疑）："{p2}"
预测3（全新方向）："{p3}"

实际消息："{actual}"

判断以上三个预测中，是否有任何一个与实际消息在语义和意图上相似。

- 相似（similar）：至少有一个预测传达了与实际消息相同的核心意图、话题方向或后续走向。
- 不相似（dissimilar）：三个预测都与实际消息有实质差异。

请严格按照以下格式回复：
第一行：仅输出 "similar" 或 "dissimilar"
第二行：一句话简要说明理由。"""


SUMMARY_PROMPT = """\
你是一个对话摘要生成器。请审阅以下最近的对话记录，在此基础上更新摘要。摘要应涵盖：

1. 交流的关键事实和信息
2. 用户明确表达的目标、偏好和决策
3. 尚未解决的问题或待处理事项
4. 整体话题脉络

摘要应精炼易读，控制在 150-300 字以内。

近期对话：
{history}

请仅输出摘要文本，不要添加任何标签或前缀。"""


SUMMARY_WITH_REFLECT_PROMPT = """\
你是一个对话摘要生成器。请审阅以下最近的对话记录，在此基础上更新摘要。

本次对话中发生了一次预测偏差，请注意关注对话走向发生转折的地方。

预测的用户下一句话："{predicted}"
实际的用户下一句话："{actual}"

请在摘要中特别注意：
1. 分析为什么会出现上述预测偏差（用户意图改变？助手误导？话题自然转折？）
2. 交流的关键事实和信息
3. 用户明确表达的目标、偏好和决策
4. 尚未解决的问题或待处理事项
5. 整体话题脉络

摘要应精炼易读，控制在 150-300 字以内。

近期对话：
{history}

请仅输出摘要文本，不要添加任何标签或前缀。"""


def _format_history(messages: list) -> str:
    lines = []
    for m in messages:
        role = "用户" if m.role == "user" else "助手"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


def _parse_predictions(raw: str) -> list[str]:
    """Parse 3 predictions from LLM output — one per line."""
    lines = [l.strip() for l in raw.strip().split("\n") if l.strip()]
    # Remove any leading numbering like "1. " or "1. "
    cleaned = []
    for l in lines:
        # Strip common prefixes
        for prefix in ["1.", "2.", "3.", "1)", "2)", "3)", "角度1", "角度2", "角度3",
                        "预测1", "预测2", "预测3", "预测1：", "预测2：", "预测3："]:
            if l.startswith(prefix):
                l = l[len(prefix):].strip()
                break
        if l:
            cleaned.append(l)
    # Ensure we have exactly 3
    while len(cleaned) < 3:
        cleaned.append("")
    return cleaned[:3]


class AgentB:
    """Prediction and summary maintenance agent."""

    def __init__(self, backend: LLMBackend, model: str | None = None, debug: bool = False):
        self._backend = backend
        self._model = model
        self.debug = debug

    def predict_next(
        self,
        session: Session,
        conv_id: int,
        assistant_reply: str,
    ) -> list[str]:
        """Predict 3 possible next messages from 3 angles, store them."""
        summary = repo.get_latest_summary(session, conv_id)
        summary_text = summary.content if summary else "（暂无对话摘要。）"

        recent = repo.get_recent_messages(session, conv_id, 10)
        history_text = _format_history(recent)

        prompt_messages = [
            {"role": "user", "content": PREDICT_PROMPT.format(
                summary=summary_text,
                history=history_text,
                assistant_reply=assistant_reply,
            )}
        ]
        if self.debug:
            from src.debug import log_prompt
            log_prompt("Agent B (predict x3)", prompt_messages, model=self._model or "")
        raw = self._backend.chat(prompt_messages, model=self._model).strip()
        if self.debug:
            from src.debug import log_response
            log_response("Agent B (predict x3)", raw, model=self._model or "")

        predictions = _parse_predictions(raw)
        # Store all 3 in one row as JSON
        pred_json = json.dumps(predictions, ensure_ascii=False)
        repo.save_prediction(session, conv_id, pred_json)
        return predictions

    def compare_and_update(
        self,
        session: Session,
        conv_id: int,
        user_actual: str,
    ) -> dict:
        """
        Compare all 3 predictions with the actual user message.
        Any one match → overall similar. All 3 miss → dissimilar.
        """
        latest_pred = repo.get_latest_prediction(session, conv_id)
        if not latest_pred or not latest_pred.predicted_content:
            return {"similarity": "no_prediction", "reason": "No prediction to compare."}

        try:
            predictions = json.loads(latest_pred.predicted_content)
        except json.JSONDecodeError:
            predictions = [latest_pred.predicted_content, "", ""]

        p1, p2, p3 = (predictions + ["", "", ""])[:3]

        # ── Step 1: Compare all 3 at once ──
        prompt_messages = [
            {"role": "user", "content": COMPARE_PROMPT.format(
                p1=p1, p2=p2, p3=p3, actual=user_actual,
            )}
        ]
        if self.debug:
            from src.debug import log_prompt
            log_prompt("Agent B (compare x3)", prompt_messages, model=self._model or "")
        response = self._backend.chat(prompt_messages, model=self._model).strip()
        if self.debug:
            from src.debug import log_response
            log_response("Agent B (compare x3)", response, model=self._model or "")

        lines = response.split("\n")
        result_line = lines[0].strip().lower()
        reason = lines[1].strip() if len(lines) > 1 else ""

        if "similar" in result_line and "dissimilar" not in result_line:
            similarity = "similar"
        else:
            similarity = "dissimilar"

        repo.update_prediction_result(
            session, latest_pred.id, user_actual, similarity, reason
        )

        if self.debug:
            from src.debug import log_judgment
            predicted_display = f"1) {p1}\n2) {p2}\n3) {p3}"
            log_judgment("Similarity Judgment (x3)", predicted_display, user_actual, similarity, reason)

        # ── Step 2: Update summary ──
        self._regenerate_summary(
            session, conv_id,
            predicted=f"1) {p1}\n2) {p2}\n3) {p3}" if similarity == "dissimilar" else None,
            actual=user_actual if similarity == "dissimilar" else None,
        )

        return {"similarity": similarity, "reason": reason}

    def _regenerate_summary(
        self,
        session: Session,
        conv_id: int,
        predicted: str | None = None,
        actual: str | None = None,
    ):
        """Generate a new summary. Uses divergence-aware prompt when prediction was wrong."""
        if predicted and actual:
            messages = repo.get_recent_messages(session, conv_id, 20)
        else:
            messages = repo.get_recent_messages(session, conv_id, 4)
        history_text = _format_history(messages)

        if predicted and actual:
            prompt_content = SUMMARY_WITH_REFLECT_PROMPT.format(
                history=history_text,
                predicted=predicted,
                actual=actual,
            )
            label = "Agent B (summary+reflect)"
        else:
            prompt_content = SUMMARY_PROMPT.format(history=history_text)
            label = "Agent B (summary)"

        prompt_messages = [{"role": "user", "content": prompt_content}]
        if self.debug:
            from src.debug import log_prompt
            log_prompt(label, prompt_messages, model=self._model or "")
        summary_text = self._backend.chat(prompt_messages, model=self._model).strip()
        if self.debug:
            from src.debug import log_response
            log_response(label, summary_text, model=self._model or "")

        repo.save_summary(session, conv_id, summary_text)
