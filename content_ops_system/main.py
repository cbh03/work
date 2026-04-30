"""
入口文件
"""

import os
import json
from orchestrator import ContentOrchestrator
from config import update_config


def main():
    # 配置 API Key（推荐通过环境变量设置）
    openai_key = os.getenv("OPENAI_API_KEY", "")
    openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if not openai_key:
        print("⚠️  未设置 OPENAI_API_KEY，将使用降级规则引擎（无法调用LLM）")
        print("   请设置环境变量：export OPENAI_API_KEY=sk-xxx")
        print("   或修改 .env 文件")

    # 更新配置
    update_config(
        openai_api_key=openai_key,
        openai_base_url=openai_base,
    )

    # 创建编排器
    orchestrator = ContentOrchestrator()

    # 运行工作流
    print("🚀 启动内容运营自动化工作流")
    print("=" * 60)

    output = orchestrator.run(
        persona="一二线城市白领，25-38岁，关注健康生活方式，有消费升级需求",
        platforms=["wechat", "xiaohongshu", "douyin"],
        top_topics=5,
    )

    # 导出内容包
    output_path = orchestrator.export_content_package(output)
    print(f"\n📦 内容包已导出：{output_path}")

    # 打印摘要
    print("\n" + "=" * 60)
    print("📊 工作流摘要")
    print("=" * 60)
    for content in output.contents:
        status = "✅" if content["review_passed"] else "⚠️"
        print(
            f"{status} [{content['platform']}] {content['title'][:30]}... "
            f"(评分:{content['overall_score']} | 修订:{content['revision_rounds']}轮)"
        )


if __name__ == "__main__":
    main()
