"""
系统配置
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PlatformConfig:
    name: str
    prompt_template_key: str
    tone_keywords: List[str]
    min_length: int
    max_length: int


@dataclass
class ReviewThresholds:
    brand_consistency_min: float = 0.8
    compliance_min: float = 0.95
    readability_min: float = 0.7


@dataclass
class SystemConfig:
    # OpenAI / LLM 配置
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    model_name: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4096

    # 选题配置
    hot_topic_sources: List[str] = field(default_factory=lambda: [
        "https://weibo.com/_hot",  # 微博热搜
        "https://www.douyin.com/discover",  # 抖音飙升
    ])
    top_topics_count: int = 5
    tfidf_brand_keywords: List[str] = field(default_factory=lambda: [
        "品牌调性", "核心价值", "目标用户", "品牌故事",
    ])

    # 平台配置
    platforms: dict = field(default_factory=lambda: {
        "wechat": PlatformConfig(
            name="微信公众号",
            prompt_template_key="wechat_deep",
            tone_keywords=["深度", "信任感", "专业", "逻辑层次"],
            min_length=800,
            max_length=2000,
        ),
        "xiaohongshu": PlatformConfig(
            name="小红书",
            prompt_template_key="xhs_purchase",
            tone_keywords=["种草", "颜值", "emoji", "利益点"],
            min_length=300,
            max_length=800,
        ),
        "douyin": PlatformConfig(
            name="抖音",
            prompt_template_key="douyin_short",
            tone_keywords=["悬念钩子", "节奏快", "视觉冲击", "短平快"],
            min_length=100,
            max_length=300,
        ),
    })

    # 审核阈值
    review_thresholds: ReviewThresholds = field(default_factory=ReviewThresholds)

    # 输出目录
    output_dir: str = "output"
    # Token 上报回调（可选）
    token_callback: Optional[callable] = None


# 全局单例配置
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
