"""
代码扫描 Agent
Scanner Agent - 负责代码质量检测、安全漏洞识别、规范问题发现
"""

import re
import json
from typing import List, Optional
from dataclasses import dataclass

from config import get_config, CheckCategory
from prompts import SCANNER_AGENT_SYSTEM_PROMPT, SCANNER_AGENT_USER_PROMPT


@dataclass
class Issue:
    """扫描发现的问题"""
    category: str  # "security" / "style" / "performance" / "logic"
    severity: str  # "critical" / "warning" / "info"
    line_number: Optional[int]
    description: str
    code_snippet: str
    fix_suggestion: str
    rule_id: Optional[str] = None


@dataclass
class ScanResult:
    """扫描结果"""
    file_path: str
    total_lines: int
    issues: List[Issue]
    overall_score: int  # 0-100
    summary: str
    raw_llm_output: str = ""


class ScannerAgent:
    """
    扫描 Agent：结合规则引擎（快速检测）+ LLM（深度分析），
    对代码进行全面扫描，输出问题列表和综合评分。
    """

    # 内置规则：安全类关键词（快速扫描）
    SECURITY_PATTERNS = [
        (re.compile(r"(?<!req\.)f[\"'].*?\{.*?\}", re.DOTALL), "SQL注入风险"),
        (re.compile(r"eval\s*\("), "eval注入风险"),
        (re.compile(r"exec\s*\("), "代码注入风险"),
        (re.compile(r"os\.system\s*\("), "系统命令注入风险"),
        (re.compile(r"subprocess\.(call|run|Popen)\s*\(.*shell\s*=\s*True", re.DOTALL), "Shell注入风险"),
        (re.compile(r"password\s*=\s*[\"'][^\"']+[\"']"), "硬编码密码风险"),
        (re.compile(r"api[_-]?key\s*=\s*[\"'][^\"']+[\"']", re.IGNORECASE), "硬编码API密钥"),
        (re.compile(r"import\s+pickle"), "pickle反序列化风险"),
        (re.compile(r"\.format\s*\(.*\{.*\}", re.DOTALL), "可能的格式化字符串漏洞"),
    ]

    # 内置规则：性能类（快速扫描）
    PERFORMANCE_PATTERNS = [
        (re.compile(r"for\s+.*\s+in\s+.*:\s*\n\s*for\s+", re.DOTALL), "嵌套循环（O(n²)）"),
        (re.compile(r"\+\s*[\"'][^\"]{100,}[\"']\s*\+"), "字符串拼接性能问题"),
        (re.compile(r"\.append\s*\(.*\+\s*\[", re.DOTALL), "列表拼接性能问题"),
    ]

    # 内置规则：代码风格类（快速扫描）
    STYLE_PATTERNS = [
        (re.compile(r"^.{120,}$", re.MULTILINE), "单行过长（>120字符）"),
        (re.compile(r"\bdef\s+[a-z][A-Z]", re.MULTILINE), "函数命名不符合PEP8（应使用snake_case）"),
        (re.compile(r"\bclass\s+[a-z][a-z]", re.MULTILINE), "类命名不符合PEP8（应使用CapWords）"),
        (re.compile(r"^\s*(except|finally):\s*$", re.MULTILINE), "裸except语句（未指定异常类型）"),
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

    def scan(
        self,
        code_content: str,
        file_path: str = "main.py",
        file_ext: str = "py",
        rule_config: dict = None,
    ) -> ScanResult:
        """
        执行代码扫描。

        Args:
            code_content: 待扫描的代码内容
            file_path: 文件路径（用于上下文）
            file_ext: 文件扩展名（用于确定语言）
            rule_config: 规则配置

        Returns:
            ScanResult: 扫描结果
        """
        rule_config = rule_config or self.cfg.rule_config

        # Step 1: 快速规则扫描（不走LLM，极速）
        quick_issues = self._quick_scan(code_content, file_ext)

        # Step 2: LLM 深度扫描（长链推理）
        llm_issues, llm_summary = self._llm_scan(
            code_content,
            file_path,
            file_ext,
            quick_issues,
            rule_config,
        )

        # Step 3: 合并结果
        all_issues = quick_issues + llm_issues
        overall_score = self._calculate_score(all_issues, len(code_content.splitlines()))

        # 去重（基于描述）
        seen = set()
        unique_issues = []
        for issue in all_issues:
            key = (issue.category, issue.severity, issue.description[:50])
            if key not in seen:
                seen.add(key)
                unique_issues.append(issue)

        return ScanResult(
            file_path=file_path,
            total_lines=len(code_content.splitlines()),
            issues=unique_issues,
            overall_score=overall_score,
            summary=llm_summary,
        )

    def _quick_scan(self, code: str, file_ext: str) -> List[Issue]:
        """快速规则扫描（毫秒级）。"""
        issues = []
        lines = code.splitlines()

        patterns_by_category = {
            "security": self.SECURITY_PATTERNS,
            "performance": self.PERFORMANCE_PATTERNS,
            "style": self.STYLE_PATTERNS,
        }

        for category, patterns in patterns_by_category.items():
            for pattern, description in patterns:
                matches = pattern.finditer(code)
                for match in matches:
                    line_num = code[:match.start()].count("\n") + 1
                    snippet_lines = max(0, line_num - 1), min(len(lines), line_num + 2)
                    snippet = "\n".join(lines[snippet_lines[0]:snippet_lines[1]])

                    severity = "critical" if category == "security" else "warning"

                    issues.append(Issue(
                        category=category,
                        severity=severity,
                        line_number=line_num,
                        description=description,
                        code_snippet=snippet[:100],
                        fix_suggestion=self._get_fix_suggestion(category, description),
                        rule_id=f"QUICK_{category.upper()}",
                    ))

        return issues

    def _llm_scan(
        self,
        code: str,
        file_path: str,
        file_ext: str,
        quick_issues: List[Issue],
        rule_config: dict,
    ) -> tuple:
        """LLM 深度扫描。"""
        if not self.cfg.openai_api_key:
            # 无API Key，降级为规则扫描结果
            return [], self._generate_summary(quick_issues)

        quick_summary = json.dumps([
            {
                "category": i.category,
                "severity": i.severity,
                "line": i.line_number,
                "desc": i.description,
            } for i in quick_issues
        ], ensure_ascii=False, indent=2)

        user_prompt = SCANNER_AGENT_USER_PROMPT.format(
            code_content=code,
            file_path=file_path,
            file_ext=file_ext,
            quick_scan_summary=quick_summary,
            check_categories=json.dumps([
                {"name": c.name, "severity": c.severity, "description": c.description}
                for c in rule_config.check_categories
            ], ensure_ascii=False, indent=2),
        )

        raw_output = self._call_llm(
            system_prompt=SCANNER_AGENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # 解析结果
        issues, summary = self._parse_llm_output(raw_output)

        return issues, summary

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=self.cfg.max_tokens,
            )
            content = response.choices[0].message.content

            if self.cfg.token_callback and hasattr(response, "usage"):
                self.cfg.token_callback(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    agent="scanner_agent",
                )

            return content

        except Exception:
            return "LLM扫描不可用，仅返回快速规则扫描结果。"

    def _parse_llm_output(self, raw_output: str) -> tuple:
        issues = []
        import re

        # 提取问题列表（简化解析）
        issue_blocks = re.findall(
            r"## 问题\d+\n([\s\S]*?)(?=## 问题\d+|$)",
            raw_output
        )

        for block in issue_blocks:
            category_match = re.search(r"分类[:：]\s*(\w+)", block)
            severity_match = re.search(r"严重性[:：]\s*(\w+)", block)
            line_match = re.search(r"行号[:：]\s*(\d+)", block)
            desc_match = re.search(r"描述[:：]\s*(.+)", block)
            fix_match = re.search(r"修复建议[:：]\s*(.+)", block)

            if desc_match:
                issues.append(Issue(
                    category=category_match.group(1) if category_match else "logic",
                    severity=severity_match.group(1) if severity_match else "warning",
                    line_number=int(line_match.group(1)) if line_match else None,
                    description=desc_match.group(1).strip(),
                    code_snippet="",
                    fix_suggestion=fix_match.group(1).strip() if fix_match else "需人工审查",
                    rule_id="LLM_SCAN",
                ))

        # 提取摘要
        summary_match = re.search(r"## 综合评估\n([\s\S]+)$", raw_output)
        summary = summary_match.group(1).strip() if summary_match else self._generate_summary(issues)

        return issues, summary

    def _get_fix_suggestion(self, category: str, description: str) -> str:
        suggestions = {
            "SQL注入风险": "使用参数化查询或 ORM 替代字符串拼接",
            "硬编码密码风险": "使用环境变量或密钥管理服务",
            "硬编码API密钥": "使用 os.getenv() 或密钥管理服务",
            "嵌套循环": "考虑使用字典/集合优化，或拆分为独立函数",
            "裸except语句": "改为 except SpecificException",
            "单行过长": "拆分为多行，遵循 PEP8（≤79字符）",
        }
        return suggestions.get(description, "请参考 PEP8 / 最佳实践规范修改")

    def _calculate_score(self, issues: List[Issue], total_lines: int) -> int:
        """计算代码健康度评分。"""
        if not issues:
            return 100

        weights = {"critical": 15, "warning": 5, "info": 1}
        penalty = sum(weights.get(i.severity, 3) for i in issues)
        density = penalty / max(total_lines, 1)
        score = max(0, 100 - int(density * 10))

        return min(100, score)

    def _generate_summary(self, issues: List[Issue]) -> str:
        if not issues:
            return "未发现问题，代码质量良好。"
        by_severity = {}
        for issue in issues:
            by_severity.setdefault(issue.severity, []).append(issue.description)
        lines = [f"{k.upper()} × {len(v)}: {', '.join(set(v))}" for k, v in by_severity.items()]
        return "发现：" + " | ".join(lines)
