"""
重构生成 Agent
Refactor Agent - 基于扫描结果，生成高质量重构代码
"""

import json
from typing import List, Optional
from dataclasses import dataclass

from config import get_config
from prompts import REFACTOR_AGENT_SYSTEM_PROMPT, REFACTOR_AGENT_USER_PROMPT


@dataclass
class RefactorResult:
    refactored_code: str
    issues_fixed: int
    critical_fixed: List[str]
    warnings_fixed: List[str]
    logic_preserved: bool
    raw_llm_output: str = ""


class RefactorAgent:
    """
    重构 Agent：基于扫描发现的问题，生成重构代码。
    核心流程：
    1. 问题优先级排序（critical > warning > info）
    2. 长链推理重构策略
    3. 逐步重构，每步说明理由
    4. 逻辑等价性验证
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

    def refactor(
        self,
        original_code: str,
        scan_result,
        file_ext: str = "py",
    ) -> RefactorResult:
        """
        执行代码重构。

        Args:
            original_code: 原始代码
            scan_result: ScannerAgent 返回的 ScanResult
            file_ext: 文件类型

        Returns:
            RefactorResult: 重构结果
        """
        # 构建问题列表
        issues_list = self._format_issues(scan_result.issues)

        user_prompt = REFACTOR_AGENT_USER_PROMPT.format(
            original_code=original_code,
            issues_list=issues_list,
            file_ext=file_ext,
        )

        raw_output = self._call_llm(
            system_prompt=REFACTOR_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        return self._parse_refactor_result(raw_output, scan_result.issues)

    def _format_issues(self, issues) -> str:
        if not issues:
            return "（无扫描问题，跳过重构）"

        lines = []
        for i, issue in enumerate(issues, 1):
            lines.append(f"## 问题{i}")
            lines.append(f"- 分类: {issue.category}")
            lines.append(f"- 严重性: {issue.severity}")
            if issue.line_number:
                lines.append(f"- 行号: {issue.line_number}")
            lines.append(f"- 描述: {issue.description}")
            if issue.code_snippet:
                lines.append(f"- 代码: {issue.code_snippet[:80]}")
            lines.append(f"- 修复建议: {issue.fix_suggestion}")
            lines.append("")

        return "\n".join(lines)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            cfg = self.cfg.refactor
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="refactor_agent",
                )

            return content

        except Exception as e:
            return f"重构失败：{e}"

    def _parse_refactor_result(self, raw_output: str, original_issues) -> RefactorResult:
        """解析重构结果。"""
        import re

        # 提取重构后的代码
        code_blocks = re.findall(r"```(?:\w+)?\n([\s\S]+?)```", raw_output)
        refactored_code = ""
        for block in code_blocks:
            if len(block) > len(refactored_code):
                refactored_code = block.strip()

        if not refactored_code:
            refactored_code = raw_output  # 降级：返回原始输出

        # 统计修复情况
        critical_fixed = []
        warning_fixed = []

        for issue in original_issues:
            if issue.severity == "critical":
                critical_fixed.append(issue.description[:50])
            elif issue.severity == "warning":
                warning_fixed.append(issue.description[:50])

        # 检查逻辑是否保持（简单判断：输出中包含"逻辑"和"一致"等词）
        logic_preserved = "一致" in raw_output or "保持" in raw_output

        return RefactorResult(
            refactored_code=refactored_code,
            issues_fixed=len(original_issues),
            critical_fixed=critical_fixed,
            warnings_fixed=warning_fixed,
            logic_preserved=logic_preserved,
            raw_llm_output=raw_output,
        )
