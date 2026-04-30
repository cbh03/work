"""
代码评审系统 - 配置
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CheckCategory:
    name: str
    severity: str  # "critical" / "warning" / "info"
    description: str


@dataclass
class RuleConfig:
    max_line_length: int = 120
    check_categories: List[CheckCategory] = field(default_factory=lambda: [
        CheckCategory("security", "critical", "安全漏洞扫描"),
        CheckCategory("style", "warning", "代码风格规范"),
        CheckCategory("performance", "warning", "性能问题检测"),
        CheckCategory("logic", "info", "逻辑错误检测"),
        CheckCategory("architecture", "info", "架构规范检测"),
    ])


@dataclass
class RefactorConfig:
    temperature: float = 0.5
    max_tokens: int = 3000
    preserve_logic: bool = True  # 是否保持原有逻辑


@dataclass
class TestConfig:
    confidence_threshold: float = 0.8  # 置信度 >= 此值才认定重构成功
    max_retries: int = 3
    min_test_coverage: float = 0.7  # 最低测试覆盖率


@dataclass
class SystemConfig:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    model_name: str = "gpt-4o"
    max_tokens: int = 4096

    # 代码扫描配置
    rule_config: RuleConfig = field(default_factory=RuleConfig)

    # 重构配置
    refactor: RefactorConfig = field(default_factory=RefactorConfig)

    # 测试配置
    test: TestConfig = field(default_factory=TestConfig)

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
