"""
RAG 知识检索 Agent
RAG Agent - 负责从知识库中检索与用户问题最相关的内容片段
"""

import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from config import get_config, RAGConfig
from prompts import RAG_AGENT_SYSTEM_PROMPT, RAG_AGENT_USER_PROMPT


@dataclass
class ChunkScore:
    chunk_id: str
    content: str
    score: int  # 0-100
    source: str
    relevance_note: str


@dataclass
class RAGResult:
    chunks: List[ChunkScore]
    sufficient: bool  # 信息是否充足
    sufficiency_level: str  # "充足" / "部分缺失" / "严重不足"
    summary: str
    tokens_used: int = 0


class RAGAgent:
    """
    RAG 知识检索 Agent：基于用户意图，从知识库中检索相关内容。
    流程：
    1. 解析用户意图，提取检索关键词
    2. 检索知识库（支持本地文件 / 向量数据库 / API）
    3. 对检索结果进行相关性评分
    4. 判断信息充足度，决定后续策略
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

    def retrieve(
        self,
        user_message: str,
        intent_result: dict,
    ) -> RAGResult:
        """
        执行知识库检索。

        Args:
            user_message: 用户消息
            intent_result: 意图分析结果

        Returns:
            RAGResult: 检索结果
        """
        rag_cfg = self.cfg.rag

        # Step 1: 从知识库检索原始片段
        raw_chunks = self._search_knowledge_base(
            query=user_message,
            intent=intent_result,
            top_k=rag_cfg.top_k,
        )

        # Step 2: LLM 深度相关性评分
        scored_chunks = self._score_chunks(
            user_message,
            intent_result,
            raw_chunks,
        )

        # Step 3: 判断信息充足度
        sufficiency_level = self._evaluate_sufficiency(scored_chunks)

        return RAGResult(
            chunks=scored_chunks,
            sufficient=sufficiency_level == "充足",
            sufficiency_level=sufficiency_level,
            summary=self._build_summary(scored_chunks),
        )

    def _search_knowledge_base(
        self,
        query: str,
        intent: dict,
        top_k: int = 5,
    ) -> List[dict]:
        """
        搜索知识库。
        实际项目中可接入：
        - Milvus / Pinecone 等向量数据库
        - Elasticsearch / Meilisearch 等全文检索
        - 自建文档系统
        这里使用本地文件模拟。
        """
        kb_dir = self.cfg.rag.kb_dir

        # 模拟知识库检索结果
        # 实际项目中替换为真实的向量检索或全文检索
        simulated_chunks = [
            {
                "chunk_id": "kb001",
                "content": "产品使用步骤：\n1. 下载安装App\n2. 注册登录账号\n3. 绑定设备\n4. 开始使用",
                "source": "产品手册_v2.3.pdf",
                "score": 85,
            },
            {
                "chunk_id": "kb002",
                "content": "退换货政策：\n- 7天内无理由退换（需完好包装）\n- 15天内质量问题换货\n- 超过15天联系售后维修",
                "source": "售后政策.txt",
                "score": 70,
            },
            {
                "chunk_id": "kb003",
                "content": "订单状态说明：\n- 待支付：订单创建后30分钟内有效\n- 已发货：物流单号可在详情页查看\n- 已签收：请在72小时内检查商品",
                "source": "订单帮助中心.md",
                "score": 75,
            },
        ]

        return simulated_chunks[:top_k]

    def _score_chunks(
        self,
        user_message: str,
        intent_result: dict,
        raw_chunks: List[dict],
    ) -> List[ChunkScore]:
        """LLM 深度相关性评分。"""
        if not self.cfg.openai_api_key or not raw_chunks:
            # 无API Key，降级为规则评分
            return [
                ChunkScore(
                    chunk_id=c["chunk_id"],
                    content=c["content"],
                    score=c.get("score", 60),
                    source=c.get("source", "unknown"),
                    relevance_note="（规则评分）",
                )
                for c in raw_chunks
            ]

        # 格式化片段
        chunks_text = "\n".join(
            f"[{i+1}] 来源：{c['source']}\n内容：{c['content'][:200]}"
            for i, c in enumerate(raw_chunks)
        )

        user_prompt = RAG_AGENT_USER_PROMPT.format(
            user_message=user_message,
            intent_result=json.dumps(intent_result, ensure_ascii=False),
            retrieved_chunks=chunks_text,
        )

        raw_output = self._call_llm(
            system_prompt=RAG_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return self._parse_chunk_scores(raw_output, raw_chunks)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=1500,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="rag_agent",
                )

            return content

        except Exception:
            return "RAG检索失败"

    def _parse_chunk_scores(self, raw_output: str, raw_chunks: List[dict]) -> List[ChunkScore]:
        """解析LLM评分结果。"""
        import re

        results = []
        for i, chunk in enumerate(raw_chunks):
            # 简单降级：使用原始score
            results.append(ChunkScore(
                chunk_id=chunk["chunk_id"],
                content=chunk["content"],
                score=chunk.get("score", 60),
                source=chunk.get("source", "unknown"),
                relevance_note="参考知识库匹配结果",
            ))

        return results

    def _evaluate_sufficiency(self, chunks: List[ChunkScore]) -> str:
        """评估信息充足度。"""
        if not chunks:
            return "严重不足"
        avg_score = sum(c.score for c in chunks) / len(chunks)
        if avg_score >= 75:
            return "充足"
        elif avg_score >= 50:
            return "部分缺失"
        else:
            return "严重不足"

    def _build_summary(self, chunks: List[ChunkScore]) -> str:
        """构建检索摘要。"""
        if not chunks:
            return "未检索到相关知识库内容"

        top_chunks = [c for c in chunks if c.score >= 70]
        if not top_chunks:
            return f"检索到{len(chunks)}条内容，但相关性均较低，建议转人工"

        summaries = [f"[{c.source}] {c.content[:60]}..." for c in top_chunks]
        return f"检索到 {len(top_chunks)} 条高相关内容：\n" + "\n".join(summaries)
