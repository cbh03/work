"""
工作流编排器
Orchestrator - 协调三个 Agent 完成一次完整的客服交互
"""

import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from config import get_config
from agents.intent_agent import IntentAgent, IntentResult
from agents.rag_agent import RAGAgent, RAGResult
from agents.reply_agent import ReplyAgent, ReplyResult, ConversationTurn


@dataclass
class SessionContext:
    """会话上下文，管理多轮对话"""
    session_id: str
    history: List[ConversationTurn] = field(default_factory=list)
    intent_results: List[IntentResult] = field(default_factory=list)
    rag_results: List[RAGResult] = field(default_factory=list)
    escalate_count: int = 0
    start_time: float = field(default_factory=time.time)
    token_usage: Dict[str, int] = field(default_factory=lambda: {
        "intent": 0, "rag": 0, "reply": 0
    })


@dataclass
class InteractionResult:
    """单次交互结果"""
    reply: ReplyResult
    intent_result: IntentResult
    rag_result: RAGResult
    escalated: bool
    escalate_reason: str
    session_summary: str


class CustomerServiceOrchestrator:
    """
    智能客服工作流编排器

    流程（三层 Agent 架构）：
    1. 意图分类 Agent → 判断用户意图 + 置信度 + 转人工评估
    2. RAG 知识检索 Agent → 从知识库检索相关内容
    3. 回复生成 Agent → 基于检索结果生成最终回复

    决策逻辑：
    - 意图置信度 >= 0.85 → 直接给出答案
    - 意图置信度 0.65-0.85 → 给出答案 + 补充说明
    - 意图置信度 < 0.65 → 给出参考建议 + 询问是否转人工
    - 命中转人工关键词 → 立即转人工
    """

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self.intent_agent = IntentAgent(self.cfg)
        self.rag_agent = RAGAgent(self.cfg)
        self.reply_agent = ReplyAgent(self.cfg)

    def process_message(
        self,
        user_message: str,
        session_id: str = None,
    ) -> InteractionResult:
        """
        处理单条用户消息。

        Args:
            user_message: 用户消息
            session_id: 会话ID

        Returns:
            InteractionResult: 交互结果
        """
        session_id = session_id or f"session_{int(time.time())}"
        session = SessionContext(session_id=session_id)

        # 注册 Token 回调
        self.cfg.token_callback = session.token_usage.__setitem__

        # ─── Stage 1: 意图分类 ───
        print(f"  [{session_id}] Stage 1: 意图分类...")
        intent_result = self.intent_agent.classify(
            user_message=user_message,
            conversation_history=[
                {"role": t.role, "content": t.content}
                for t in session.history
            ],
        )
        session.intent_results.append(intent_result)

        print(f"    → 意图: {intent_result.primary_intent} (置信度: {intent_result.confidence:.0%})")

        # 命中转人工关键词，直接转人工
        if intent_result.escalate_to_human:
            return self._handle_escalation(session, user_message, intent_result)

        # ─── Stage 2: RAG 检索 ───
        print(f"  [{session_id}] Stage 2: RAG 知识检索...")
        rag_result = self.rag_agent.retrieve(
            user_message=user_message,
            intent_result={
                "primary_intent": intent_result.primary_intent,
                "confidence": intent_result.confidence,
                "entities": intent_result.entities,
            },
        )
        session.rag_results.append(rag_result)

        print(f"    → 检索到 {len(rag_result.chunks)} 条内容 | 充足度: {rag_result.sufficiency_level}")

        # ─── Stage 3: 回复生成 ───
        print(f"  [{session_id}] Stage 3: 回复生成...")
        reply_result = self.reply_agent.generate_reply(
            user_message=user_message,
            intent_result={
                "primary_intent": intent_result.primary_intent,
                "confidence": intent_result.confidence,
                "escalate_to_human": intent_result.escalate_to_human,
                "escalate_reason": intent_result.escalate_reason,
                "entities": intent_result.entities,
            },
            rag_result={
                "chunks": [(c.chunk_id, c.content, c.score, c.source) for c in rag_result.chunks],
                "sufficient": rag_result.sufficient,
                "summary": rag_result.summary,
            },
            conversation_history=session.history,
        )

        # 更新会话历史
        session.history.append(ConversationTurn(role="user", content=user_message))
        session.history.append(ConversationTurn(role="assistant", content=reply_result.reply_text))

        # ─── 决策：是否需要转人工 ───
        escalated = False
        escalate_reason = ""

        if reply_result.escalation_needed:
            session.escalate_count += 1
            escalated = True
            escalate_reason = reply_result.escalation_reason

            # 生成转人工引导回复
            reply_result.reply_text = (
                f"{reply_result.reply_text}\n\n"
                f"--- \n"
                f"根据您的问题，我为您转接人工客服，请稍候... "
                f"(工单已记录，{session.session_id})"
            )

        session_summary = (
            f"意图:{intent_result.primary_intent} | "
            f"置信度:{intent_result.confidence:.0%} | "
            f"检索:{len(rag_result.chunks)}条 | "
            f"策略:{reply_result.confidence_level} | "
            f"转人工:{'是' if escalated else '否'}"
        )

        return InteractionResult(
            reply=reply_result,
            intent_result=intent_result,
            rag_result=rag_result,
            escalated=escalated,
            escalate_reason=escalate_reason,
            session_summary=session_summary,
        )

    def _handle_escalation(
        self,
        session: SessionContext,
        user_message: str,
        intent_result: IntentResult,
    ) -> InteractionResult:
        """处理转人工流程。"""
        session.escalate_count += 1

        # 生成标准转人工话术
        escalate_reply = ReplyResult(
            reply_text=(
                "您好，我理解您的问题需要人工处理。\n"
                "正在为您转接专业客服代表，请稍候片刻...\n"
                f"\n（会话ID: {session.session_id} | "
                f"已记录您的诉求：{intent_result.primary_intent}）"
            ),
            confidence_level="low",
            escalation_needed=True,
            escalation_reason=intent_result.escalate_reason or "用户主动要求",
            strategy_used="立即转人工",
        )

        session.history.append(ConversationTurn(role="user", content=user_message))
        session.history.append(ConversationTurn(role="assistant", content=escalate_reply.reply_text))

        return InteractionResult(
            reply=escalate_reply,
            intent_result=intent_result,
            rag_result=RAGResult(chunks=[], sufficient=False, sufficiency_level="严重不足", summary="转人工，无需检索"),
            escalated=True,
            escalate_reason=intent_result.escalate_reason,
            session_summary=f"直接转人工: {intent_result.primary_intent}",
        )

    def export_session_log(self, result: InteractionResult, filepath: str = None) -> str:
        """导出会话记录（JSON格式）。"""
        filepath = filepath or f"session_log_{int(time.time())}.json"
        log = {
            "session_id": result.reply.reply_text.split("会话ID: ")[-1][:20] if "会话ID" in result.reply.reply_text else "unknown",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "escalated": result.escalated,
            "intent": {
                "type": result.intent_result.primary_intent,
                "confidence": result.intent_result.confidence,
                "reasoning": result.intent_result.reasoning_chain,
            },
            "rag": {
                "chunks_count": len(result.rag_result.chunks),
                "sufficient": result.rag_result.sufficient,
            },
            "reply": {
                "text": result.reply.reply_text[:200],
                "confidence_level": result.reply.confidence_level,
                "strategy": result.reply.strategy_used,
            },
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        return filepath
