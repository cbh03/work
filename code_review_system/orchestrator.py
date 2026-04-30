"""
工作流编排器
Orchestrator - 协调三个 Agent 完成「扫描 → 重构 → 测试 → 修复」闭环
"""

import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from config import get_config
from agents.scanner_agent import ScannerAgent, ScanResult
from agents.refactor_agent import RefactorAgent, RefactorResult
from agents.test_agent import TestAgent, TestResult


@dataclass
class WorkflowContext:
    """工作流上下文"""
    scan_result: Optional[ScanResult] = None
    refactor_result: Optional[RefactorResult] = None
    test_result: Optional[TestResult] = None
    refactor_rounds: int = 0
    token_usage: Dict[str, int] = field(default_factory=lambda: {
        "scanner": 0, "refactor": 0, "test": 0
    })
    start_time: float = field(default_factory=time.time)
    errors: List[str] = field(default_factory=list)


@dataclass
class WorkflowOutput:
    """工作流最终输出"""
    original_code: str
    refactored_code: str
    scan_result: ScanResult
    refactor_rounds: int
    test_passed: bool
    test_result: TestResult
    total_tokens: int
    duration_seconds: float
    issues_summary: Dict[str, int]


class CodeReviewOrchestrator:
    """
    代码评审工作流编排器

    流程：
    1. 扫描 Agent → 发现问题 + 综合评分
    2. 重构 Agent → 生成重构代码
    3. 测试 Agent → 验证行为一致性
    4. 若测试失败 → 触发重构修复 → 重新测试（最多 N 轮）
    5. 测试通过 → 输出最终重构代码

    特点：
    - 规则引擎（快速扫描）+ LLM（深度分析）双引擎
    - 置信度驱动的多轮修订闭环
    - Token 消耗实时统计
    """

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self.scanner = ScannerAgent(self.cfg)
        self.refactor = RefactorAgent(self.cfg)
        self.test = TestAgent(self.cfg)

    def run(
        self,
        code_content: str,
        file_path: str = "main.py",
        repo_name: str = "unknown",
    ) -> WorkflowOutput:
        """
        执行完整的代码评审与重构工作流。

        Args:
            code_content: 待评审的代码内容
            file_path: 文件路径
            repo_name: 仓库名称（用于上下文）

        Returns:
            WorkflowOutput: 工作流最终输出
        """
        ctx = WorkflowContext()

        # 注册 Token 回调
        self.cfg.token_callback = ctx.token_usage.__setitem__

        file_ext = file_path.rsplit(".", 1)[-1] if "." in file_path else "py"

        print(f"📂 文件: {file_path} | 仓库: {repo_name} | 代码行数: {len(code_content.splitlines())}")

        # ─── Stage 1: 扫描 ───
        print("\n" + "=" * 50)
        print("Stage 1: 扫描 Agent")
        print("=" * 50)
        scan_result = self.scanner.scan(
            code_content=code_content,
            file_path=file_path,
            file_ext=file_ext,
        )
        ctx.scan_result = scan_result

        print(f"  综合评分: {scan_result.overall_score}/100")
        print(f"  发现问题: {len(scan_result.issues)} 个")
        for issue in scan_result.issues[:5]:  # 只打印前5个
            print(f"    [{issue.severity.upper():8}] #{issue.category} {issue.description[:50]}")
        if len(scan_result.issues) > 5:
            print(f"    ... 还有 {len(scan_result.issues) - 5} 个问题")

        if not scan_result.issues:
            print("  ✅ 无需重构，代码质量良好")
            return WorkflowOutput(
                original_code=code_content,
                refactored_code=code_content,
                scan_result=scan_result,
                refactor_rounds=0,
                test_passed=True,
                test_result=TestResult(
                    tests_generated=0, tests_passed=0, tests_failed=0,
                    overall_pass=True, confidence_score=1.0,
                    failure_analysis="", improvement_suggestions=[],
                ),
                total_tokens=sum(ctx.token_usage.values()),
                duration_seconds=time.time() - ctx.start_time,
                issues_summary={},
            )

        # ─── Stage 2: 重构 ───
        print("\n" + "=" * 50)
        print("Stage 2: 重构 Agent")
        print("=" * 50)
        refactor_result = self.refactor.refactor(
            original_code=code_content,
            scan_result=scan_result,
            file_ext=file_ext,
        )
        ctx.refactor_result = refactor_result

        print(f"  修复问题数: {refactor_result.issues_fixed}")
        print(f"  严重问题修复: {len(refactor_result.critical_fixed)} 个")
        print(f"  逻辑保持: {'✅ 是' if refactor_result.logic_preserved else '⚠️ 需确认'}")
        print(f"\n  重构后代码片段预览：")
        lines = refactor_result.refactored_code.splitlines()
        preview = "\n".join(lines[:10])
        print(f"  {preview[:200]}...")

        # ─── Stage 3: 测试 ───
        print("\n" + "=" * 50)
        print("Stage 3: 测试 Agent")
        print("=" * 50)
        test_result = self.test.run_tests(
            original_code=code_content,
            refactored_code=refactor_result.refactored_code,
            test_code=self._generate_test_code(refactor_result.refactored_code),
            file_ext=file_ext,
        )
        ctx.test_result = test_result

        print(f"  测试用例: {test_result.tests_generated} 个")
        print(f"  通过: {test_result.tests_passed} | 失败: {test_result.tests_failed}")
        print(f"  置信度: {test_result.confidence_score:.0%}")
        print(f"  测试结果: {'✅ 通过' if test_result.overall_pass else '❌ 失败'}")

        # ─── Stage 4: 多轮修订（测试失败时）───
        refactor_rounds = 0
        current_refactored = refactor_result.refactored_code

        while not test_result.overall_pass and refactor_rounds < self.cfg.test.max_retries:
            refactor_rounds += 1
            ctx.refactor_rounds = refactor_rounds

            print(f"\n" + "=" * 50)
            print(f"Stage 4: 修订第 {refactor_rounds} 轮（测试失败，触发修复）")
            print("=" * 50)

            # 分析失败原因，生成修复指令
            fix_instructions = self._build_fix_instructions(
                test_result, scan_result.issues
            )

            print(f"  失败原因: {test_result.failure_analysis[:100]}")

            # 重新扫描（针对新代码）
            current_scan = self.scanner.scan(
                code_content=current_refactored,
                file_path=file_path,
                file_ext=file_ext,
            )

            # 重新重构（纳入失败分析）
            current_refactor = self.refactor.refactor(
                original_code=current_refactored,
                scan_result=current_scan,
                file_ext=file_ext,
            )
            current_refactored = current_refactor.refactored_code

            # 重新测试
            current_test = self.test.run_tests(
                original_code=code_content,
                refactored_code=current_refactored,
                test_code=self._generate_test_code(current_refactored),
                file_ext=file_ext,
            )
            test_result = current_test

            print(f"  第{refactor_rounds}轮结果: {'✅ 通过' if test_result.overall_pass else '❌ 失败'}")

        # ─── 最终输出 ───
        duration = time.time() - ctx.start_time

        # 问题汇总
        issues_summary = {}
        for issue in scan_result.issues:
            issues_summary[issue.severity] = issues_summary.get(issue.severity, 0) + 1

        return WorkflowOutput(
            original_code=code_content,
            refactored_code=current_refactored,
            scan_result=scan_result,
            refactor_rounds=refactor_rounds,
            test_passed=test_result.overall_pass,
            test_result=test_result,
            total_tokens=sum(ctx.token_usage.values()),
            duration_seconds=duration,
            issues_summary=issues_summary,
        )

    def _generate_test_code(self, code: str) -> str:
        """根据代码自动生成基础测试代码。"""
        import re
        func_matches = re.findall(r"def (\w+)\s*\((.*?)\)", code)
        test_lines = ["import unittest", ""]
        for func_name, args in func_matches:
            test_lines.append(f"class Test{func_name.title()}(unittest.TestCase):")
            test_lines.append(f"    def test_{func_name}_basic(self):")
            test_lines.append(f"        result = {func_name}()")
            test_lines.append(f"        self.assertIsNotNone(result)")
            test_lines.append("")
        return "\n".join(test_lines)

    def _build_fix_instructions(self, test_result: TestResult, original_issues) -> str:
        """基于测试失败原因，构建修复指令。"""
        instructions = []
        instructions.append("## 上一轮测试失败，请修复以下问题：")
        instructions.append(f"失败原因：{test_result.failure_analysis}")
        if test_result.improvement_suggestions:
            instructions.append("改进建议：")
            for s in test_result.improvement_suggestions:
                instructions.append(f"- {s}")
        return "\n".join(instructions)

    def export_refactored_code(self, output: WorkflowOutput, output_path: str = None) -> str:
        """导出重构后的代码文件。"""
        import os
        if not output_path:
            output_path = f"refactored_{int(time.time())}.py"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(output.refactored_code)
        return output_path
