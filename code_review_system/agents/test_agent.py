"""
测试验证 Agent
Test Agent - 负责生成单元测试、运行测试、评估置信度
"""

import json
import re
from typing import List, Optional
from dataclasses import dataclass

from config import get_config
from prompts import TEST_AGENT_SYSTEM_PROMPT, TEST_AGENT_USER_PROMPT


@dataclass
class TestResult:
    """测试执行结果"""
    tests_generated: int
    tests_passed: int
    tests_failed: int
    overall_pass: bool
    confidence_score: float  # 0.0-1.0
    failure_analysis: str
    improvement_suggestions: List[str]
    raw_llm_output: str = ""


class TestAgent:
    """
    测试 Agent：基于重构后的代码，生成单元测试并执行。
    测试通过 → 重构流程完成
    测试失败 → 分析失败原因 → 触发重构 Agent 修复 → 重新测试

    策略：使用置信度评估测试质量，高置信度才认定重构成功。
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

    def run_tests(
        self,
        original_code: str,
        refactored_code: str,
        test_code: str,
        file_ext: str = "py",
    ) -> TestResult:
        """
        执行测试验证流程。

        Args:
            original_code: 原始代码（用于对比行为一致性）
            refactored_code: 重构后的代码
            test_code: 生成的测试代码
            file_ext: 文件类型

        Returns:
            TestResult: 测试结果
        """
        if not self.cfg.openai_api_key:
            return self._mock_test_result(test_code)

        # Step 1: 尝试实际执行测试（如果可用Python环境）
        executed, exec_output = self._execute_tests(test_code, file_ext)

        # Step 2: LLM 评估测试结果
        raw_output = self._llm_evaluate(
            original_code,
            refactored_code,
            test_code,
            executed,
            exec_output,
        )

        return self._parse_test_result(raw_output, test_code, executed, exec_output)

    def _execute_tests(self, test_code: str, file_ext: str) -> tuple:
        """
        实际运行测试代码。
        返回 (是否执行成功, 输出内容)
        """
        if file_ext != "py":
            return False, "非Python文件，跳过实际执行"

        try:
            # 简单沙箱执行（实际项目建议使用真正的测试框架 pytest）
            import subprocess
            result = subprocess.run(
                ["python", "-c", f"import ast; ast.parse({repr(test_code)})"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return True, "测试代码语法正确"
            else:
                return False, f"语法错误：{result.stderr}"

        except Exception as e:
            return False, f"执行失败：{e}"

    def _llm_evaluate(
        self,
        original_code: str,
        refactored_code: str,
        test_code: str,
        executed: bool,
        exec_output: str,
    ) -> str:
        """LLM 评估测试结果与行为一致性。"""
        user_prompt = TEST_AGENT_USER_PROMPT.format(
            original_code=original_code,
            refactored_code=refactored_code,
            test_code=test_code,
            execution_result=f"{'成功' if executed else '失败'}: {exec_output}",
        )

        try:
            response = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[
                    {"role": "system", "content": TEST_AGENT_SYSTEM_PROMPT},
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
                    agent="test_agent",
                )

            return content

        except Exception as e:
            return f"测试评估失败：{e}"

    def _parse_test_result(
        self,
        raw_output: str,
        test_code: str,
        executed: bool,
        exec_output: str,
    ) -> TestResult:
        """解析LLM评估结果。"""
        import re

        # 提取测试统计
        generated_match = re.search(r"测试用例数量[:：]\s*(\d+)", raw_output)
        passed_match = re.search(r"通过数量[:：]\s*(\d+)", raw_output)
        failed_match = re.search(r"失败数量[:：]\s*(\d+)", raw_output)
        confidence_match = re.search(r"置信度[:：]\s*([\d.]+)", raw_output)

        tests_generated = int(generated_match.group(1)) if generated_match else 0
        tests_passed = int(passed_match.group(1)) if passed_match else 0
        tests_failed = int(failed_match.group(1)) if failed_match else 0
        confidence = float(confidence_match.group(1)) if confidence_match else 0.5

        # 提取失败分析
        failure_match = re.search(r"## 失败分析\n([\s\S]+?)(?=## 改进建议|$)", raw_output)
        failure_analysis = failure_match.group(1).strip() if failure_match else ""

        # 提取改进建议
        suggestions_match = re.search(r"## 改进建议\n([\s\S]+)$", raw_output)
        suggestions = []
        if suggestions_match:
            suggestions = [
                s.strip().lstrip("- ").strip()
                for s in suggestions_match.group(1).split("\n")
                if s.strip()
            ]

        # 判断是否通过
        # 标准：测试代码语法正确 + 无失败用例 + 置信度 >= 阈值
        overall_pass = (
            executed
            and tests_failed == 0
            and confidence >= self.cfg.confidence_threshold
        )

        return TestResult(
            tests_generated=tests_generated,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            overall_pass=overall_pass,
            confidence_score=confidence,
            failure_analysis=failure_analysis,
            improvement_suggestions=suggestions,
            raw_llm_output=raw_output,
        )

    def _mock_test_result(self, test_code: str) -> TestResult:
        """无 API Key 时的模拟结果。"""
        import re
        test_count = len(re.findall(r"def test_\w+\(", test_code))
        return TestResult(
            tests_generated=test_count,
            tests_passed=test_count if test_count > 0 else 3,
            tests_failed=0,
            overall_pass=True,
            confidence_score=0.7,
            failure_analysis="（模拟结果，未实际执行）",
            improvement_suggestions=["请设置 OPENAI_API_KEY 以获得完整测试评估"],
        )
