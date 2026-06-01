"""
Agent B — Prediction & Summary Agent.

Responsible for:
1. Predicting the user's next message after each assistant reply.
2. Comparing prediction with actual user message to decide if summary needs updating.
3. Generating/updating the conversation summary (with divergence context when prediction fails).
"""

from typing import Optional
from src.llm.base import LLMBackend
from src.db import repository as repo
from sqlalchemy.orm import Session


PREDICT_PROMPT = """\
你是一个预测 agent。基于当前对话历史和助手的最新回复，预测用户最可能说的下一句话。

对话摘要：
{summary}

近期对话：
{history}

助手的最新回复：
{assistant_reply}

请仅输出用户最可能说的下一句话，不要添加任何额外说明或标签。"""


COMPARE_PROMPT = """\
你是一个对话分析员。请对比预测的用户消息和实际的用户消息。

预测消息："{predicted}"
实际消息："{actual}"

判断预测消息和实际消息在语义和意图上是相似还是不相似。

- 相似（similar）：两者传达相同的核心意图、话题方向或后续走向。
- 不相似（dissimilar）：实际消息转向了明显不同的方向，引入了新话题，或与预测相矛盾。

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

摘要应精炼易读，控制在 500 字以内。

近期对话：
{history}

开始生成摘要，仅输出摘要文本，不要添加任何标签或前缀。"""


def _format_history(messages: list) -> str:
    lines = []
    for m in messages:
        role = "用户" if m.role == "user" else "助手"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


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
    ) -> str:
        """Predict what the user will say next, return the prediction and store it."""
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
            log_prompt("Agent B (predict)", prompt_messages, model=self._model or "")
        prediction = self._backend.chat(prompt_messages, model=self._model)
        prediction = prediction.strip()
        if self.debug:
            from src.debug import log_response
            log_response("Agent B (predict)", prediction, model=self._model or "")

        pred_record = repo.save_prediction(session, conv_id, prediction)
        return prediction

    def compare_and_update(
        self,
        session: Session,
        conv_id: int,
        user_actual: str,
    ) -> dict:
        """
        Compare the latest prediction with the actual user message.
        Returns a dict with keys: similarity, reason.
        Regenerates summary — with divergence context if dissimilar.
        """
        latest_pred = repo.get_latest_prediction(session, conv_id)
        if not latest_pred:
            return {"similarity": "no_prediction", "reason": "No previous prediction to compare."}

        predicted = latest_pred.predicted_content
        if not predicted:
            return {"similarity": "no_prediction", "reason": "Empty prediction."}

        # ── Step 1: Compare ──
        prompt_messages = [
            {"role": "user", "content": COMPARE_PROMPT.format(
                predicted=predicted,
                actual=user_actual,
            )}
        ]
        if self.debug:
            from src.debug import log_prompt
            log_prompt("Agent B (compare)", prompt_messages, model=self._model or "")
        response = self._backend.chat(prompt_messages, model=self._model).strip()
        if self.debug:
            from src.debug import log_response
            log_response("Agent B (compare)", response, model=self._model or "")

        # Parse response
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
            log_judgment("Similarity Judgment", predicted, user_actual, similarity, reason)

        # ── Step 2: Update summary ──
        self._regenerate_summary(
            session, conv_id,
            predicted=predicted if similarity == "dissimilar" else None,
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
            # Dissimilar: use last 10 rounds for deeper context
            messages = repo.get_recent_messages(session, conv_id, 20)
            history_text = _format_history(messages)
            prompt_content = SUMMARY_WITH_REFLECT_PROMPT.format(
                history=history_text,
                predicted=predicted,
                actual=actual,
            )
            label = "Agent B (summary+reflect)"
        else:
            # Similar: use last 2 rounds for lightweight update
            messages = repo.get_recent_messages(session, conv_id, 4)
            history_text = _format_history(messages)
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
