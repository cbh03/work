"""
入口文件
"""

import os
from orchestrator import CodeReviewOrchestrator
from config import update_config


def main():
    openai_key = os.getenv("OPENAI_API_KEY", "")
    openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if not openai_key:
        print("⚠️  未设置 OPENAI_API_KEY，请设置 export OPENAI_API_KEY=sk-xxx")
        print("   系统将使用规则引擎进行基础检测（无法调用LLM）")

    update_config(
        openai_api_key=openai_key,
        openai_base_url=openai_base,
    )

    orchestrator = CodeReviewOrchestrator()

    # ─── 演示：扫描并重构一个代码片段 ───
    demo_code = '''
def calculate_price(items, tax_rate=0.1, discount=0):
    total = 0
    for item in items:
        total += item['price'] * item['quantity']
    total = total * (1 + tax_rate)
    if discount > 0:
        total = total - discount
    return total

def get_user_data(user_id):
    import sqlite3
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    result = cursor.execute(f"SELECT * FROM users WHERE id={user_id}")
    return result.fetchone()
'''

    print("🚀 启动代码评审与重构自动化工作流（演示模式）")
    print("=" * 60)
    print(f"待扫描代码片段：{len(demo_code)} 字符")
    print("=" * 60)

    output = orchestrator.run(demo_code, repo_name="demo-repo")

    print(f"\n{'='*60}")
    print("扫描完成")
    print(f"{'='*60}")
    print(f"Token 消耗: {output.total_tokens:,}")
    print(f"耗时: {output.duration_seconds:.1f}秒")
    print(f"重构轮次: {output.refactor_rounds}")
    print(f"测试通过: {'✅' if output.test_passed else '❌'}")


if __name__ == "__main__":
    main()
