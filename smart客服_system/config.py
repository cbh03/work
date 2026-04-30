"""
智能客服系统 - 配置
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class IntentConfig:
    name: str
    keywords: List[str]
    escalate_keywords: List[str]  # 触发转人工的关键词
    escalation_threshold: float  # 置信度低于此值则转人工


@dataclass
class RAGConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.75
    # 知识库文件路径（支持 markdown / txt / PDF）
    kb_dir: str = "knowledge_base"


@dataclass
class ReplyConfig:
    max_history_turns: int = 5  # 保留最近N轮对话历史
    temperature: float = 0.7
    max_response_tokens: int = 500
    # 置信度分级
    high_confidence_threshold: float = 0.85
    medium_confidence_threshold: float = 0.65


@dataclass
class SystemConfig:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    model_name: str = "gpt-4o"

    # 意图分类配置
    intents: List[IntentConfig] = field(default_factory=lambda: [
        IntentConfig(
            name="product_inquiry",
            keywords=["产品", "功能", "怎么用", "使用方法", "特点", "规格", "参数"],
            escalate_keywords=["投诉", "紧急", "退款", "法律", "媒体"],
            escalation_threshold=0.6,
        ),
        IntentConfig(
            name="order_tracking",
            keywords=["订单", "物流", "快递", "发货", "到货", "签收", "运输"],
            escalate_keywords=[],
            escalation_threshold=0.65,
        ),
        IntentConfig(
            name="refund_exchange",
            keywords=["退款", "退货", "换货", "售后", "维修", "赔偿"],
            escalate_keywords=["投诉", "差评", "曝光"],
            escalation_threshold=0.7,
        ),
        IntentConfig(
            name="technical_support",
            keywords=["打不开", "报错", "bug", "故障", "无法", "问题", "异常"],
            escalate_keywords=["紧急", "系统崩溃", "数据丢失"],
            escalation_threshold=0.55,
        ),
        IntentConfig(
            name="general_chat",
            keywords=["你好", "在吗", "了解", "咨询", "请问"],
            escalate_keywords=[],
            escalation_threshold=0.5,
        ),
    ])

    # RAG 配置
    rag: RAGConfig = field(default_factory=RAGConfig)

    # 回复配置
    reply: ReplyConfig = field(default_factory=ReplyConfig)

    # 转人工配置
    auto_escalate_keywords: List[str] = field(default_factory=lambda: [
        "人工", "客服", "投诉", "升级", "领导", "媒体", "曝光",
    ])

    token_callback: Optional[callable] = None


_config: Optional[SystemConfig] = None


def get_config() -> SystemConfig:
    global _config
    if _config is None:
        _config = SystemConfig()
    return _config


def update_config(**kwargs):
    global _config
    if _config is None:
        _config = SystemConfig()
    for k, v in kwargs.items():
        if hasattr(_config, k):
            setattr(_config, k, v)
