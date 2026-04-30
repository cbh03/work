"""
意图分类 Agent
Intent Agent - 负责用户意图识别、置信度评估、转人工判断
"""

import json
import re
from typing import List, Optional
from dataclasses import dataclass

from config import get_config, IntentConfig
from prompts import INTENT_AGENT_SYSTEM_PROMPT, INTENT_AGENT_USER_PROMPT


@dataclass
class IntentResult:
    primary_intent: str
    confidence: float
    reasoning_chain: str
    escalate_to_human: bool
    escalate_reason: str
    entities: dict
    raw_llm_output: str = ""


class IntentAgent:
    """
    意图分类 Agent：通过长链推理，分析用户真实意图。
    决策树：
    1. 关键词快速匹配（规则引擎）
    2. LLM 深度推理（长链推理）
    3. 置信度阈值判断
    4. 转人工关键词检测
    """

    # 转人工关键词（优先于所有检测）
    ESCALATE_KEYWORDS = [
        "投诉", "紧急", "人工", "客服", "升级", "领导",
        "媒体", "曝光", "退款", "律师", "法律", "报警",
    ]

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

    def classify(
        self,
        user_message: str,
        conversation_history: List[dict] = None,
    ) -> IntentResult:
        """
        执行意图分类。

        Args:
            user_message: 用户当前消息
            conversation_history: 对话历史

        Returns:
            IntentResult: 意图分类结果
        """
        # Step 1: 快速规则匹配（优先检测转人工关键词）
        if self._quick_escalate_check(user_message):
            return IntentResult(
                primary_intent="human_escalation",
                confidence=1.0,
                reasoning_chain="命中紧急关键词，直接转人工",
                escalate_to_human=True,
                escalate_reason="用户表达了投诉/紧急意向",
                entities={},
            )

        # Step 2: 规则意图快速匹配
        quick_intent = self._quick_intent_match(user_message)

        # Step 3: LLM 深度推理
        raw_output = self._llm_classify(
            user_message,
            quick_intent,
            conversation_history,
        )

        return self._parse_intent_result(raw_output, user_message)

    def _quick_escalate_check(self, message: str) -> bool:
        """快速检测是否需要转人工。"""
        msg_lower = message.lower()
        for kw in self.ESCALATE_KEYWORDS:
            if kw in msg_lower:
                return True
        return False

    def _quick_intent_match(self, message: str) -> Optional[str]:
        """基于关键词的快速意图匹配（不走LLM）。"""
        msg_lower = message.lower()
        best_match = None
        best_score = 0

        for intent_cfg in self.cfg.intents:
            score = sum(1 for kw in intent_cfg.keywords if kw in msg_lower)
            if score > best_score:
                best_score = score
                best_match = intent_cfg.name

        return best_match if best_score > 0 else "general_chat"

    def _llm_classify(
        self,
        user_message: str,
        quick_intent: str,
        conversation_history: List[dict],
    ) -> str:
        """调用 LLM 进行意图分类。"""
        # 格式化意图列表
        available_intents = []
        for intent_cfg in self.cfg.intents:
            available_intents.append(
                f"- {intent_cfg.name}: 关键词={intent_cfg.keywords}"
            )

        # 格式化对话历史
        history_text = ""
        if conversation_history:
            for turn in conversation_history[-self.cfg.reply.max_history_turns:]:
                role = "用户" if turn.get("role") == "user" else "客服"
                history_text += f"[{role}] {turn.get('content', '')}\n"

        user_prompt = INTENT_AGENT_USER_PROMPT.format(
            user_message=user_message,
            available_intents="\n".join(available_intents),
            conversation_history=history_text or "（无历史对话）",
            history_turns=self.cfg.reply.max_history_turns,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": INTENT_AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=800,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="intent_agent",
                )

            return content

        except Exception:
            # 降级：返回规则匹配结果
            return json.dumps({
                "primary_intent": quick_intent,
                "confidence": 0.5,
                "reasoning_chain": "LLM不可用，使用规则匹配",
                "escalate_to_human": False,
                "escalate_reason": "",
                "entities": {},
            }, ensure_ascii=False)

    def _parse_intent_result(self, raw_output: str, user_message: str) -> IntentResult:
        """解析 LLM 输出。"""
        try:
            # 尝试解析 JSON
            json_match = re.search(r"\{[\s\S]*\}", raw_output)
            if json_match:
                data = json.loads(json_match.group())
                return IntentResult(
                    primary_intent=data.get("primary_intent", "unknown"),
                    confidence=float(data.get("confidence", 0.5)),
                    reasoning_chain=data.get("reasoning_chain", ""),
                    escalate_to_human=data.get("escalate_to_human", False),
                    escalate_reason=data.get("escalate_reason", ""),
                    entities=data.get("entities", {}),
                    raw_llm_output=raw_output,
                )
        except json.JSONDecodeError:
            pass

        # 降级解析
        return IntentResult(
            primary_intent="unknown",
            confidence=0.3,
            reasoning_chain=f"解析失败：{raw_output[:100]}",
            escalate_to_human=True,
            escalate_reason="意图解析失败，需人工介入",
            entities={},
            raw_llm_output=raw_output,
        )
