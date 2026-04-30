"""
创作 Agent
Creation Agent - 负责多平台内容结构化生成
"""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from config import get_config
from prompts import (
    CREATION_AGENT_SYSTEM_PROMPT,
    CREATION_AGENT_USER_PROMPT,
)


@dataclass
class CreationInput:
    topic: str
    topic_rank: int
    relevance_score: int
    propagation_potential: str
    entry_angle: str
    platform_key: str  # "wechat", "xiaohongshu", "douyin"


@dataclass
class CreationOutput:
    platform: str
    title: str
    body: str
    image_keywords: str
    tags: List[str]
    video_script: Optional[str] = None
    raw_llm_output: str = ""


class CreationAgent:
    """
    创作 Agent：基于选题信息，生成平台适配的完整内容。
    流程：长链推理生成大纲 → 填充完整文案 → 输出配图/素材建议
    """

    # 各平台的钩子策略配置
    HOOK_STRATEGIES = {
        "wechat": "痛点共鸣 + 数据背书型：先用统计数据或痛点描述引发共鸣",
        "xiaohongshu": "颜值即正义型：首图/首句必须高颜值、有代入感",
        "douyin": "悬念/冲突型：前3秒必须抛出悬念或制造认知冲突",
    }

    # 各平台的逻辑展开策略
    LOGIC_STRATEGIES = {
        "wechat": "金字塔结构：结论先行 → 分论点展开 → 案例支撑 → 情感升华",
        "xiaohongshu": "利他清单型：先给读者带来什么好处 → 分点罗列 → 个人体验",
        "douyin": "场景化叙事：起承转合控制在30秒内，快节奏切换",
    }

    # 各平台的CTA策略
    CTA_STRATEGIES = {
        "wechat": "深度互动型：引导评论+收藏，文末设置讨论话题",
        "xiaohongshu": "购买转化型：评论区置顶购买链接，强调限时/限量",
        "douyin": "行为引导型：关注账号、一键三连（点赞/评论/收藏）",
    }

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

    def generate(
        self,
        topic_input: CreationInput,
        content_type: str = "种草/干货",
        pain_point: str = "对生活品质有追求但缺乏时间和经验",
        resolution: str = "提供经过验证的方法和好物推荐",
        brand_connection: str = "倡导精致但不贵的生活方式",
    ) -> CreationOutput:
        """
        生成平台适配内容。

        Args:
            topic_input: 选题输入
            content_type: 内容类型（种草/干货/故事/测评）
            pain_point: 受众痛点描述
            resolution: 话题如何回应痛点
            brand_connection: 品牌如何与话题建立连接

        Returns:
            CreationOutput: 创作结果
        """
        platform_key = topic_input.platform_key
        platform_cfg = self.cfg.platforms.get(platform_key)
        if not platform_cfg:
            raise ValueError(f"未知平台：{platform_key}")

        topic_info = {
            "rank": topic_input.rank if hasattr(topic_input, "rank") else topic_input.topic_rank,
            "topic": topic_input.topic,
            "relevance_score": topic_input.relevance_score,
            "propagation_potential": topic_input.propagation_potential,
            "entry_angle": topic_input.entry_angle,
        }

        user_prompt = CREATION_AGENT_USER_PROMPT.format(
            topic_info=json.dumps(topic_info, ensure_ascii=False, indent=2),
            platform_name=platform_cfg.name,
            tone_keywords=", ".join(platform_cfg.tone_keywords),
            min_length=platform_cfg.min_length,
            max_length=platform_cfg.max_length,
            content_type=content_type,
            pain_point=pain_point,
            resolution=resolution,
            brand_connection=brand_connection,
            hook_strategy=self.HOOK_STRATEGIES.get(platform_key, ""),
            logic_strategy=self.LOGIC_STRATEGIES.get(platform_key, ""),
            cta_strategy=self.CTA_STRATEGIES.get(platform_key, ""),
        )

        raw_output = self._call_llm(
            system_prompt=CREATION_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=platform_cfg.max_length * 2,  # 生成内容通常是字数的2倍tokens
        )

        return self._parse_output(raw_output, platform_cfg.name)

    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.cfg.temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="creation_agent",
                )

            return content

        except Exception as e:
            return f"错误：{e}"

    def _parse_output(self, raw_output: str, platform_name: str) -> CreationOutput:
        """解析 LLM 输出，提取结构化内容。"""
        import re

        # 提取标题
        title_match = re.search(r"【文案标题】[^\n]*\n(.+)", raw_output)
        title = title_match.group(1).strip() if title_match else "未生成标题"

        # 提取正文
        body_match = re.search(r"【正文】[^\n]*\n([\s\S]+?)(?=\n=== 【配图)", raw_output)
        body = body_match.group(1).strip() if body_match else raw_output

        # 提取配图关键词
        img_match = re.search(r"【配图建议】[^\n]*\n(.+?)(?=\n=== 【标签】)", raw_output, re.DOTALL)
        image_keywords = img_match.group(1).strip() if img_match else ""

        # 提取标签
        tags_match = re.search(r"【标签】[^\n]*\n(.+)", raw_output)
        tags_raw = tags_match.group(1).strip() if tags_match else ""
        tags = [t.strip().lstrip("#") for t in tags_raw.split() if t.strip()]

        # 提取视频脚本（可选）
        video_match = re.search(r"【视频脚本】[^\n]*\n([\s\S]+)", raw_output)
        video_script = video_match.group(1).strip() if video_match else None

        return CreationOutput(
            platform=platform_name,
            title=title,
            body=body,
            image_keywords=image_keywords,
            tags=tags,
            video_script=video_script,
            raw_llm_output=raw_output,
        )

    def revise(
        self,
        original: CreationOutput,
        revision_instructions: str,
    ) -> CreationOutput:
        """
        根据审核 Agent 的修改意见，对文案进行定向修改。

        Args:
            original: 原始创作结果
            revision_instructions: 审核 Agent 返回的修改指令

        Returns:
            修改后的 CreationOutput
        """
        revision_prompt = f"""你是一个内容修订专家。请严格按照以下修改意见，修订文案。

## 修改意见（来自审核Agent）
{revision_instructions}

## 原始文案
标题：{original.title}
正文：
{original.body}

## 要求
1. 只修改被指出的问题，不要改动其他内容
2. 修改后保持平台调性不变
3. 输出格式与原格式一致

## 输出格式
=== 【文案标题】 ===
{{标题}}

=== 【正文】 ===
{{正文}}

=== 【配图建议】 ===
{{配图关键词}}

=== 【标签】 ===
{{标签列表}}"""

        raw_output = self._call_llm(
            system_prompt="你是内容修订专家，严格按照修改指令进行局部修订。",
            user_prompt=revision_prompt,
            max_tokens=3000,
        )

        return self._parse_output(raw_output, original.platform)
