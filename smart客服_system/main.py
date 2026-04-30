"""
入口文件
"""

import os
from orchestrator import CustomerServiceOrchestrator
from config import update_config


def main():
    openai_key = os.getenv("OPENAI_API_KEY", "")
    openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if not openai_key:
        print("⚠️  未设置 OPENAI_API_KEY，请设置环境变量 export OPENAI_API_KEY=sk-xxx")

    update_config(
        openai_api_key=openai_key,
        openai_base_url=openai_base,
    )

    orchestrator = CustomerServiceOrchestrator()

    # ─── 演示：处理多个用户消息 ───
    demo_messages = [
        "你好，请问你们的产品怎么使用？",
        "我的订单什么时候发货？单号是20240601001",
        "我想要退款，昨天刚买的还没拆封",
        "APP打不开了，一直报错500，怎么回事？",
        "在吗？有点急事要处理",
    ]

    print("🚀 启动智能客服系统（演示模式）")
    print("=" * 60)

    for msg in demo_messages:
        result = orchestrator.process_message(msg)
        print(f"\n【用户】{msg}")
        print(f"【客服】{result.reply_text}")
        print(f"  → 意图: {result.intent_result.get('primary_intent', '未知')}")
        print(f"  → 置信度: {result.intent_result.get('confidence', 0):.0%}")
        print(f"  → 策略: {result.confidence_level} | 转人工: {'是 ⚠️' if result.escalation_needed else '否'}")
        print("-" * 60)


if __name__ == "__main__":
    main()
