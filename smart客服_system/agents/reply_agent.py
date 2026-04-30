"""
回复生成 Agent
Reply Agent - 基于RAG检索结果和对话历史，生成最终客服回复
"""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from config import get_config
from prompts import (
    REPLY_AGENT_SYSTEM_PROMPT,
    REPLY_AGENT_USER_PROMPT,
)


@dataclass
class ConversationTurn:
    role: str  # "user" / "assistant"
    content: str
    timestamp: Optional[str] = None


@dataclass
class ReplyResult:
    reply_text: str
    confidence_level: str  # "high" / "medium" / "low"
    escalation_needed: bool
    escalation_reason: str
    strategy_used: str
    tokens_used: int = 0


class ReplyAgent:
    """
    回复生成 Agent：结合 RAG 检索结果，生成最终客服回复。
    根据置信度分级采用不同回复策略。
    """

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(
                api_key=self.cfg.openai_api_key,
                base_url=self.cfg.openai_base_url,
            )
        return self._client

    def generate_reply(
        self,
        user_message: str,
        intent_result: dict,
        rag_result: dict,
        conversation_history: List[ConversationTurn] = None,
    ) -> ReplyResult:
        """
        生成客服回复。

        Args:
            user_message: 用户当前消息
            intent_result: 意图分类Agent的输出
            rag_result: RAG检索Agent的输出
            conversation_history: 最近的对话历史

        Returns:
            ReplyResult: 最终回复结果
        """
        cfg = self.cfg.reply
        history_turns = conversation_history[-cfg.max_history_turns:] if conversation_history else []

        # 格式化对话历史
        history_text = self._format_history(history_turns)

        user_prompt = REPLY_AGENT_USER_PROMPT.format(
            user_message=user_message,
            intent_result=json.dumps(intent_result, ensure_ascii=False, indent=2),
            rag_result=json.dumps(rag_result, ensure_ascii=False, indent=2),
            conversation_history=history_text,
            history_turns=cfg.max_history_turns,
            high_threshold=cfg.high_confidence_threshold,
            medium_threshold=cfg.medium_confidence_threshold,
        )

        raw_output = self._call_llm(
            system_prompt=REPLY_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return self._parse_reply_result(
            raw_output,
            intent_result,
            cfg.high_confidence_threshold,
            cfg.medium_confidence_threshold,
        )

    def _format_history(self, history: List[ConversationTurn]) -> str:
        if not history:
            return "（无历史对话）"
        lines = []
        for turn in history:
            role = "用户" if turn.role == "user" else "客服"
            lines.append(f"[{role}] {turn.content}")
        return "\n".join(lines)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            cfg = self.cfg.reply
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=cfg.temperature,
                max_tokens=cfg.max_response_tokens,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="reply_agent",
                )

            return content

        except Exception as e:
            return f"回复生成失败：{e}"

    def _parse_reply_result(
        self,
        raw_output: str,
        intent_result: dict,
        high_threshold: float,
        medium_threshold: float,
    ) -> ReplyResult:
        """解析回复结果。"""
        import re

        # 提取回复文本
        reply_match = re.search(
            r"【客服回复】[^\n]*\n([\s\S]+?)(?=\n【回复策略】)",
            raw_output
        )
        reply_text = reply_match.group(1).strip() if reply_match else raw_output

        # 提取回复策略
        strategy_match = re.search(r"【回复策略】[^\n]*\n(.+)", raw_output)
        strategy = strategy_match.group(1).strip() if strategy_match else "未知"

        # 提取转人工建议
        escalate_match = re.search(r"【转人工建议】[^\n]*\n(.+)", raw_output)
        escalate_text = escalate_match.group(1).strip() if escalate_match else "否"
        escalation_needed = "是" in escalate_text or "转人工" in escalate_text

        # 判断置信度等级
        confidence = intent_result.get("confidence", 0.5)
        if confidence >= high_threshold:
            confidence_level = "high"
        elif confidence >= medium_threshold:
            confidence_level = "medium"
        else:
            confidence_level = "low"

        # 如果LLM建议转人工，或置信度过低，直接转人工
        if escalation_needed or confidence < medium_threshold:
            escalation_needed = True

        return ReplyResult(
            reply_text=reply_text,
            confidence_level=confidence_level,
            escalation_needed=escalation_needed,
            escalation_reason=intent_result.get("escalate_reason", ""),
            strategy_used=strategy,
        )
