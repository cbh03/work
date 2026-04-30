"""
工作流编排器
Orchestrator - 协调三个 Agent 完成完整的「选题 → 创作 → 审核 → 修改」闭环
"""

import json
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from config import get_config, SystemConfig
from agents.topic_agent import TopicAgent, TopicResult, CreationInput
from agents.creation_agent import CreationAgent, CreationOutput
from agents.review_agent import ReviewAgent, ReviewResult
from prompts import ORCHESTRATOR_SYSTEM_PROMPT, ORCHESTRATOR_USER_PROMPT


class WorkflowStage(Enum):
    TOPIC = "topic"
    CREATION = "creation"
    REVIEW = "review"
    REVISION = "revision"
    COMPLETE = "complete"


@dataclass
class WorkflowContext:
    """工作流上下文，贯穿整个流程"""
    stage: WorkflowStage = WorkflowStage.TOPIC
    topics: List[TopicResult] = field(default_factory=list)
    creations: Dict[str, CreationOutput] = field(default_factory=dict)  # topic -> output
    reviews: Dict[str, ReviewResult] = field(default_factory=dict)  # topic -> result
    revision_count: Dict[str, int] = field(default_factory=lambda: {})  # topic -> count
    errors: List[str] = field(default_factory=list)
    token_usage: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        "topic_agent": {"prompt": 0, "completion": 0},
        "creation_agent": {"prompt": 0, "completion": 0},
        "review_agent": {"prompt": 0, "completion": 0},
    })
    start_time: float = field(default_factory=time.time)

    def add_token_usage(self, agent: str, prompt_tokens: int, completion_tokens: int):
        self.token_usage[agent]["prompt"] += prompt_tokens
        self.token_usage[agent]["completion"] += completion_tokens

    def get_total_tokens(self) -> int:
        total = 0
        for agent_data in self.token_usage.values():
            total += agent_data["prompt"] + agent_data["completion"]
        return total


@dataclass
class WorkflowOutput:
    """工作流最终输出"""
    topics: List[TopicResult]
    contents: List[Dict[str, Any]]  # 包含 platform/Title/body/tags/image/overall_score
    total_tokens: int
    duration_seconds: float
    success_count: int
    revision_count: int
    workflow_log: List[str]


class ContentOrchestrator:
    """
    内容运营工作流编排器

    流程：
    1. 选题 Agent → 输出高价值话题列表
    2. 创作 Agent → 基于每个话题，为每个目标平台生成适配文案
    3. 审核 Agent → 对每篇文案进行三维度检测
    4. 若审核不通过 → 触发创作 Agent 修订 → 重新审核（最多 N 轮）
    5. 全部通过 → 输出最终内容包

    特点：
    - 支持多平台并行创作
    - 支持多轮修订闭环
    - 实时 Token 统计
    """

    MAX_REVISION_ROUNDS = 3  # 最多修订轮数

    def __init__(self, config: SystemConfig = None):
        self.cfg = config or get_config()
        self.topic_agent = TopicAgent(self.cfg)
        self.creation_agent = CreationAgent(self.cfg)
        self.review_agent = ReviewAgent(self.cfg)

    def run(
        self,
        persona: str = None,
        platforms: List[str] = None,
        top_topics: int = 5,
    ) -> WorkflowOutput:
        """
        执行完整的工作流。

        Args:
            persona: 受众画像描述
            platforms: 目标平台列表，默认为 ["wechat", "xiaohongshu", "douyin"]
            top_topics: 选题数量

        Returns:
            WorkflowOutput: 工作流最终输出
        """
        ctx = WorkflowContext()
        platforms = platforms or ["wechat", "xiaohongshu", "douyin"]

        # 注册 Token 回调
        self.cfg.token_callback = ctx.add_token_usage

        log = []

        # ─── Stage 1: 选题 ───
        print("=" * 50)
        print("Stage 1: 选题 Agent")
        print("=" * 50)
        ctx.stage = WorkflowStage.TOPIC
        ctx.topics = self.topic_agent.run(persona=persona, top=top_topics)
        log.append(f"[{ctx.stage.value}] 选题完成，共 {len(ctx.topics)} 个话题")

        for t in ctx.topics:
            print(f"  #{t.rank} {t.topic} (相关性:{t.relevance_score} 传播力:{t.propagation_potential})")

        # ─── Stage 2-4: 创作 → 审核 → 修订（每个话题 × 每个平台）───
        final_contents = []

        for topic_result in ctx.topics:
            print(f"\n{'=' * 50}")
            print(f"处理话题: {topic_result.topic}")
            print(f"{'=' * 50}")

            topic_key = f"{topic_result.rank}_{topic_result.topic[:20]}"

            for platform_key in platforms:
                print(f"\n  [{platform_key}] 平台创作中...")
                ctx.stage = WorkflowStage.CREATION

                # 构建创作输入
                topic_input = CreationInput(
                    topic=topic_result.topic,
                    topic_rank=topic_result.rank,
                    relevance_score=topic_result.relevance_score,
                    propagation_potential=topic_result.propagation_potential,
                    entry_angle=topic_result.entry_angle,
                    platform_key=platform_key,
                )

                # 创作
                creation_output = self.creation_agent.generate(topic_input)
                ctx.creations[topic_key] = creation_output

                # 审核
                ctx.stage = WorkflowStage.REVIEW
                print(f"  [{platform_key}] 审核中...")
                review_result = self.review_agent.review(
                    content_to_review={
                        "title": creation_output.title,
                        "body": creation_output.body,
                        "platform": platform_key,
                    },
                    brand_keywords=self.cfg.tfidf_brand_keywords,
                    platform_key=platform_key,
                )
                ctx.reviews[topic_key] = review_result

                # 修订循环
                revision_rounds = 0
                current_creation = creation_output

                while not review_result.passed and revision_rounds < self.MAX_REVISION_ROUNDS:
                    revision_rounds += 1
                    ctx.revision_count[topic_key] = revision_rounds
                    ctx.stage = WorkflowStage.REVISION

                    print(f"  [{platform_key}] 修订第 {revision_rounds} 轮...")
                    log.append(
                        f"[{topic_result.topic}][{platform_key}] 第{revision_rounds}轮修订，"
                        f"原因：品牌{review_result.brand_consistency_score} | "
                        f"合规{review_result.compliance_score} | "
                        f"可读{review_result.readability_score}"
                    )

                    # 执行修订
                    revised = self.creation_agent.revise(
                        original=current_creation,
                        revision_instructions=review_result.revision_instructions,
                    )
                    current_creation = revised

                    # 重新审核
                    ctx.stage = WorkflowStage.REVIEW
                    review_result = self.review_agent.review(
                        content_to_review={
                            "title": revised.title,
                            "body": revised.body,
                            "platform": platform_key,
                        },
                        brand_keywords=self.cfg.tfidf_brand_keywords,
                        platform_key=platform_key,
                    )
                    ctx.reviews[topic_key] = review_result

                # 记录最终结果
                platform_cfg = self.cfg.platforms.get(platform_key)
                platform_name = platform_cfg.name if platform_cfg else platform_key

                final_contents.append({
                    "topic": topic_result.topic,
                    "rank": topic_result.rank,
                    "platform": platform_name,
                    "platform_key": platform_key,
                    "title": current_creation.title,
                    "body": current_creation.body,
                    "tags": current_creation.tags,
                    "image_keywords": current_creation.image_keywords,
                    "video_script": current_creation.video_script,
                    "overall_score": review_result.overall_score,
                    "review_passed": review_result.passed,
                    "revision_rounds": revision_rounds,
                    "brand_score": review_result.brand_consistency_score,
                    "compliance_score": review_result.compliance_score,
                    "readability_score": review_result.readability_score,
                })

                status_emoji = "✅" if review_result.passed else "⚠️"
                print(f"  [{platform_key}] {status_emoji} 综合评分: {review_result.overall_score}/100")

        # ─── Stage 5: 完成 ───
        ctx.stage = WorkflowStage.COMPLETE
        duration = time.time() - ctx.start_time

        log.append(f"[complete] 工作流完成，耗时 {duration:.1f}秒，总Token: {ctx.get_total_tokens():,}")

        print(f"\n{'=' * 50}")
        print("工作流完成")
        print(f"{'=' * 50}")
        print(f"总 Token 消耗: {ctx.get_total_tokens():,}")
        print(f"总耗时: {duration:.1f}秒")
        print(f"成功内容: {sum(1 for c in final_contents if c['review_passed'])}/{len(final_contents)}")

        return WorkflowOutput(
            topics=ctx.topics,
            contents=final_contents,
            total_tokens=ctx.get_total_tokens(),
            duration_seconds=duration,
            success_count=sum(1 for c in final_contents if c["review_passed"]),
            revision_count=sum(ctx.revision_count.values()),
            workflow_log=log,
        )

    def export_content_package(self, output: WorkflowOutput, output_dir: str = None) -> str:
        """
        将工作流输出导出为内容包（JSON）。
        """
        import os
        output_dir = output_dir or self.cfg.output_dir
        os.makedirs(output_dir, exist_ok=True)

        filepath = os.path.join(output_dir, f"content_package_{int(time.time())}.json")

        export_data = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_tokens": output.total_tokens,
            "duration_seconds": round(output.duration_seconds, 1),
            "success_count": output.success_count,
            "revision_count": output.revision_count,
            "topics": [
                {"rank": t.rank, "topic": t.topic, "score": t.relevance_score}
                for t in output.topics
            ],
            "contents": output.contents,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return filepath
