"""
审核 Agent
Review Agent - 负责内容三维度质量检测
"""

import re
import json
from typing import Optional
from dataclasses import dataclass

from config import get_config
from prompts import (
    REVIEW_AGENT_SYSTEM_PROMPT,
    REVIEW_AGENT_USER_PROMPT,
)


@dataclass
class ReviewScore:
    dimension: str
    score: int  # 0-100
    issues: list  # 发现的问题列表
    suggestions: list  # 修复建议列表


@dataclass
class ReviewResult:
    brand_consistency_score: int
    compliance_score: int
    readability_score: int
    overall_score: int  # 综合评分
    passed: bool
    brand_issues: list
    brand_suggestions: list
    compliance_issues: list
    compliance_suggestions: list
    readability_issues: list
    readability_suggestions: list
    revision_instructions: str  # 需要回传创作Agent的修改指令
    raw_llm_output: str = ""


class ReviewAgent:
    """
    审核 Agent：对创作内容进行三维度质量检测。
    维度1：品牌一致性（及格线80）
    维度2：合规性（及格线95）
    维度3：可读性（及格线70）

    任一维度不达标 → 返回不通过 + 修改指令 → 触发创作Agent修订
    全部达标 → 返回通过 + 综合评分
    """

    # 内置违禁词列表（实际项目建议维护更大的词库）
    FORBIDDEN_WORDS = [
        "最", "第一", "国家级", "顶级", "顶尖", "极品",
        "绝佳", "绝佳", "绝对", "永久", "彻底治愈",
        "政治", "色情", "暴力", "赌博", "毒品",
        "迷信", "邪教",
    ]

    # 广告法禁用词列表（简化版）
    AD_LAW_FORBIDDEN = [
        "最", "第一", "国家级", "最佳", "最优", "最强",
        "顶级", "顶尖", "极品", "极端", "绝对", "永久",
        "全网", "宇宙", "全球",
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

    def review(
        self,
        content_to_review: dict,
        brand_keywords: list = None,
        style_guide: str = None,
        platform_key: str = "wechat",
    ) -> ReviewResult:
        """
        执行三维度内容审核。

        Args:
            content_to_review: 待审核内容（dict，需包含 title/body/platform）
            brand_keywords: 品牌关键词列表
            style_guide: 品牌风格指南
            platform_key: 平台标识

        Returns:
            ReviewResult: 审核结果
        """
        brand_keywords = brand_keywords or self.cfg.tfidf_brand_keywords
        style_guide = style_guide or "积极向上、专业可信、贴近生活"

        # 平台名称
        platform_cfg = self.cfg.platforms.get(platform_key)
        platform_name = platform_cfg.name if platform_cfg else platform_key

        # 快速规则检测（并行执行，不走LLM）
        quick_brand_issues = self._quick_brand_check(
            content_to_review.get("body", ""),
            brand_keywords,
        )
        quick_compliance_issues = self._quick_compliance_check(
            content_to_review.get("body", ""),
            content_to_review.get("title", ""),
        )

        # 构建LLM审核Prompt（包含快速检测结果作为参考）
        content_json = json.dumps(content_to_review, ensure_ascii=False, indent=2)
        quick_check_summary = json.dumps({
            "品牌一致性快速检测": {
                "brand_keyword_hits": quick_brand_issues,
                "notes": "命中越多表示品牌相关性越强"
            },
            "合规性快速检测": {
                "ad_law_hits": quick_compliance_issues,
                "notes": "以下词需特别关注"
            }
        }, ensure_ascii=False, indent=2)

        user_prompt = REVIEW_AGENT_USER_PROMPT.format(
            content_to_review=content_json,
            brand_keywords=", ".join(brand_keywords),
            style_guide=style_guide,
            platform_name=platform_name,
        ) + f"\n\n## 快速规则检测结果（仅供参考）\n{quick_check_summary}"

        raw_output = self._call_llm(
            system_prompt=REVIEW_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return self._parse_review_result(
            raw_output,
            quick_brand_issues,
            quick_compliance_issues,
            platform_key,
        )

    def _quick_brand_check(self, body: str, brand_keywords: list) -> list:
        """快速品牌一致性检查（规则引擎，不走LLM）。"""
        hits = []
        body_lower = body.lower()
        for kw in brand_keywords:
            if kw.lower() in body_lower:
                hits.append(f"✅ 命中品牌关键词：{kw}")
        return hits

    def _quick_compliance_check(self, body: str, title: str) -> list:
        """快速合规性检查（规则引擎，不走LLM）。"""
        issues = []
        combined_text = body + title

        for word in self.AD_LAW_FORBIDDEN:
            if word in combined_text:
                # 检查是否为完整词语（避免误杀）
                pattern = rf".{{0,10}}{re.escape(word)}.{{0,10}}"
                matches = re.findall(pattern, combined_text)
                for match in matches:
                    issues.append(f"⚠️ 广告法敏感词「{word}」出现在：...{match}...")

        for word in self.FORBIDDEN_WORDS:
            if word in combined_text:
                pattern = rf".{{0,10}}{re.escape(word)}.{{0,10}}"
                matches = re.findall(pattern, combined_text)
                for match in matches:
                    issues.append(f"🚫 违禁词「{word}」出现在：...{match}...")

        return issues

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,  # 审核用低温保证一致性
                max_tokens=self.cfg.max_tokens,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="review_agent",
                )

            return content

        except Exception as e:
            return f"审核失败：{e}"

    def _parse_review_result(
        self,
        raw_output: str,
        quick_brand_issues: list,
        quick_compliance_issues: list,
        platform_key: str,
    ) -> ReviewResult:
        """解析 LLM 审核输出。"""
        import re

        thresholds = self.cfg.review_thresholds

        # 提取评分
        def extract_score(dimension: str) -> int:
            pattern = rf"【{dimension}】.*?(\d+)/100"
            match = re.search(pattern, raw_output, re.DOTALL)
            return int(match.group(1)) if match else 0

        brand_score = extract_score("品牌一致性")
        compliance_score = extract_score("合规性")
        readability_score = extract_score("可读性")

        # 提取问题和建议
        def extract_section(section_name: str) -> tuple:
            pattern = rf"【{section_name}】.*?(?:评分:.*?\n|)\n?问题:([^\n]*(?:\n(?!建议:)[^\n]*)*)\n?建议:([^\n]*(?:\n(?!【)[^\n]*)*)"
            match = re.search(pattern, raw_output, re.DOTALL)
            if match:
                issues_text = match.group(1).strip()
                suggestions_text = match.group(2).strip()
                issues = [i.strip() for i in issues_text.split("\n") if i.strip() and i.strip() != "..."]
                suggestions = [s.strip() for s in suggestions_text.split("\n") if s.strip() and s.strip() != "..."]
                return issues, suggestions
            return [], []

        brand_issues, brand_suggestions = extract_section("品牌一致性")
        compliance_issues, compliance_suggestions = extract_section("合规性")
        readability_issues, readability_suggestions = extract_section("可读性")

        # 综合评分 = 品牌×0.3 + 合规×0.4 + 可读性×0.3
        overall = int(brand_score * 0.3 + compliance_score * 0.4 + readability_score * 0.3)

        # 判断是否通过
        passed = (
            brand_score >= int(thresholds.brand_consistency_min * 100)
            and compliance_score >= int(thresholds.compliance_min * 100)
            and readability_score >= int(thresholds.readability_min * 100)
        )

        # 生成修改指令（不通过时）
        if not passed:
            revision_instructions = self._build_revision_instructions(
                brand_issues, brand_suggestions,
                compliance_issues, compliance_suggestions,
                readability_issues, readability_suggestions,
                platform_key,
            )
        else:
            revision_instructions = ""

        return ReviewResult(
            brand_consistency_score=brand_score,
            compliance_score=compliance_score,
            readability_score=readability_score,
            overall_score=overall,
            passed=passed,
            brand_issues=brand_issues,
            brand_suggestions=brand_suggestions,
            compliance_issues=compliance_issues,
            compliance_suggestions=compliance_suggestions,
            readability_issues=readability_issues,
            readability_suggestions=readability_suggestions,
            revision_instructions=revision_instructions,
            raw_llm_output=raw_output,
        )

    def _build_revision_instructions(
        self,
        brand_issues: list,
        brand_sUGgestions: list,
        compliance_issues: list,
        compliance_suggestions: list,
        readability_issues: list,
        readability_suggestions: list,
        platform_key: str,
    ) -> str:
        """生成回传创作Agent的修改指令。"""
        instructions = []

        if brand_issues:
            instructions.append("【品牌一致性修改】")
            for issue, suggestion in zip(brand_issues, brand_suggestions):
                instructions.append(f"- {issue} → {suggestion}")

        if compliance_issues:
            instructions.append("【合规性修改】")
            for issue, suggestion in zip(compliance_issues, compliance_suggestions):
                instructions.append(f"- {issue} → {suggestion}")

        if readability_issues:
            instructions.append("【可读性修改】")
            for issue, suggestion in zip(readability_issues, readability_suggestions):
                instructions.append(f"- {issue} → {suggestion}")

        return "\n".join(instructions) if instructions else "整体需优化，请参考审核意见修改。"
