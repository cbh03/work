"""
选题 Agent
Topic Agent - 负责热点抓取、话题筛选与相关性评分
"""

import json
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

try:
    import openai
except ImportError:
    openai = None

from config import get_config, PlatformConfig
from prompts import (
    TOPIC_AGENT_SYSTEM_PROMPT,
    TOPIC_AGENT_USER_PROMPT,
)


@dataclass
class TopicResult:
    rank: int
    topic: str
    relevance_score: int
    propagation_potential: str  # 高/中/低
    entry_angle: str
    reasoning_chain: str


@dataclass
class HotTopicSource:
    name: str
    url: str
    content_type: str  # "rss", "api", "web"


class TopicAgent:
    """
    选题 Agent：每日定时抓取热点，结合品牌 TF-IDF 库，
    通过长链推理输出 TOP-N 推荐选题。
    """

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self._client: Optional[Any] = None

    @property
    def client(self):
        if self._client is None:
            if openai is None:
                raise ImportError("请安装 openai: pip install openai")
            self._client = openai.OpenAI(
                api_key=self.cfg.openai_api_key,
                base_url=self.cfg.openai_base_url,
            )
        return self._client

    def fetch_hot_topics(self) -> List[Dict[str, Any]]:
        """
        从多个数据源抓取实时热点。
        实际项目中可接入微博热搜API、抖音热点API、百度指数等。
        这里使用模拟数据演示。
        """
        # 模拟热点数据（实际项目替换为真实API调用）
        simulated_sources = [
            {
                "source": "微博热搜",
                "timestamp": time.strftime("%Y-%m-%d %H:%M"),
                "topics": [
                    {"rank": 1, "text": "#年轻人为什么开始爱上喝茶#", "reads": "5.2M"},
                    {"rank": 2, "text": "#AI赋能传统行业#", "reads": "3.8M"},
                    {"rank": 3, "text": "#露营经济持续升温#", "reads": "2.1M"},
                    {"rank": 4, "text": "#可持续生活方式#", "reads": "1.9M"},
                    {"rank": 5, "text": "#职场人的副业焦虑#", "reads": "1.5M"},
                ],
            },
            {
                "source": "抖音飙升",
                "timestamp": time.strftime("%Y-%m-%d %H:%M"),
                "topics": [
                    {"rank": 1, "text": "#这杯饮品让我戒不掉#", "views": "8.5M", "trend": "↑180%"},
                    {"rank": 2, "text": "#低成本幸福感好物#", "views": "6.2M", "trend": "↑120%"},
                    {"rank": 3, "text": "#宅家仪式感#", "views": "4.9M", "trend": "↑95%"},
                ],
            },
            {
                "source": "小红书热榜",
                "timestamp": time.strftime("%Y-%m-%d %H:%M"),
                "topics": [
                    {"rank": 1, "text": "2025年度生活方式趋势", "likes": "12.8K"},
                    {"rank": 2, "text": "打工人の精神食粮清单", "likes": "9.3K"},
                    {"rank": 3, "text": "颜值即正义の好物分享", "likes": "8.7K"},
                ],
            },
        ]

        return simulated_sources

    def build_tfidf_keyword_scores(
        self, topics: List[str], brand_keywords: List[str]
    ) -> Dict[str, float]:
        """
        简化的 TF-IDF 关键词相关性计算。
        实际项目中建议使用 sklearn.feature_extraction.text.TfidfVectorizer。
        """
        scores = {}
        for topic_text in topics:
            score = 0.0
            for kw in brand_keywords:
                if kw in topic_text:
                    score += 1.0
            scores[topic_text] = min(score / max(len(brand_keywords), 1) * 100, 100)
        return scores

    def select_topics(
        self,
        hot_topics_raw: str,
        candidate_topics: List[str],
        brand_keywords: List[str],
        persona_analysis: str = "都市白领，25-35岁，注重生活品质与个人成长",
        top_count: int = 5,
    ) -> List[TopicResult]:
        """
        调用 LLM 进行长链推理选题。

        Args:
            hot_topics_raw: 原始热点数据（JSON字符串）
            candidate_topics: 候选话题列表
            brand_keywords: 品牌关键词
            persona_analysis: 受众画像描述
            top_count: 输出TOP-N

        Returns:
            List[TopicResult]: 排序后的选题结果
        """
        user_prompt = TOPIC_AGENT_USER_PROMPT.format(
            hot_topics_raw=hot_topics_raw,
            brand_keywords=", ".join(brand_keywords),
            candidate_topics="\n".join(f"- {t}" for t in candidate_topics),
            persona_analysis=persona_analysis,
            top_count=top_count,
        )

        response = self._call_llm(
            system_prompt=TOPIC_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return self._parse_topic_results(response)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """调用 LLM，支持 OpenAI 兼容接口。"""
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            content = response.choices[0].message.content

            # Token 统计（上报给 token plan）
            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="topic_agent",
                )

            return content

        except Exception as e:
            # 降级处理：使用本地规则引擎返回结果
            return self._fallback_selection(candidate_topics=[])

    def _parse_topic_results(self, llm_output: str) -> List[TopicResult]:
        """解析 LLM 输出，提取 TopicResult 列表。"""
        results = []
        try:
            # 尝试提取 JSON 部分
            import re
            json_match = re.search(r"\[.*\]", llm_output, re.DOTALL)
            if json_match:
                items = json.loads(json_match.group())
                for item in items:
                    results.append(TopicResult(
                        rank=item.get("rank", 0),
                        topic=item.get("topic", ""),
                        relevance_score=item.get("relevance_score", 0),
                        propagation_potential=item.get("propagation_potential", "中"),
                        entry_angle=item.get("entry_angle", ""),
                        reasoning_chain=item.get("reasoning_chain", ""),
                    ))
        except (json.JSONDecodeError, KeyError):
            # 解析失败，返回原始文本供后续使用
            results.append(TopicResult(
                rank=1,
                topic="话题解析失败，请检查输出",
                relevance_score=0,
                propagation_potential="未知",
                entry_angle=llm_output[:200],
                reasoning_chain="",
            ))
        return results

    def _fallback_selection(self, candidate_topics: List[str]) -> str:
        """降级方案：基于规则的简单选题。"""
        if not candidate_topics:
            return "[{\"rank\":1,\"topic\":\"使用规则引擎生成的默认话题\",\"relevance_score\":70,\"propagation_potential\":\"中\",\"entry_angle\":\"基于热度数据生成\",\"reasoning_chain\":\"规则匹配\"}]"
        return "[{\"rank\":1,\"topic\":\"" + candidate_topics[0] + "\",\"relevance_score\":75,\"propagation_potential\":\"高\",\"entry_angle\":\"热度+相关性综合评估\",\"reasoning_chain\":\"规则匹配引擎\"}]"

    def run(self, persona: str = None, top: int = None) -> List[TopicResult]:
        """
        执行选题完整流程。

        Args:
            persona: 受众画像描述
            top: 输出TOP-N

        Returns:
            选题结果列表
        """
        cfg = self.cfg
        top = top or cfg.top_topics_count

        # 1. 抓取热点
        sources = self.fetch_hot_topics()
        hot_raw = json.dumps(sources, ensure_ascii=False, indent=2)

        # 2. 提取候选话题
        candidate_topics = []
        for source in sources:
            for topic in source.get("topics", []):
                text = topic.get("text", "")
                if text:
                    candidate_topics.append(text.lstrip("#").strip())

        # 3. TF-IDF 相关性打分（辅助参考）
        tfidf_scores = self.build_tfidf_keyword_scores(
            candidate_topics, cfg.tfidf_brand_keywords
        )

        # 4. 调用 LLM 长链推理选题
        results = self.select_topics(
            hot_topics_raw=hot_raw,
            candidate_topics=candidate_topics,
            brand_keywords=cfg.tfidf_brand_keywords,
            persona_analysis=persona or "都市白领，25-35岁，注重生活品质与个人成长",
            top_count=top,
        )

        return results
