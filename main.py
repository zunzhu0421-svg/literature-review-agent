#!/usr/bin/env python3
"""
文献综述智能体 - 主运行脚本

使用方法：
    python main.py <research_topic>

示例：
    python main.py "无人机路径规划"
    python main.py "深度学习在医学影像中的应用"
"""

import sys
import json
import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from master_agent import run_literature_review_agent
from review_tool import format_review_with_references

# 加载环境变量
load_dotenv()


def ensure_env_config():
    """检查和提示环境变量配置"""
    required_env = ["DEEPSEEK_API_KEY"]
    missing = [env for env in required_env if not os.getenv(env)]

    if missing:
        print("⚠️  缺少必要的环境变量配置：")
        for env in missing:
            print(f"   - {env}")
        print("\n请在项目根目录创建 .env 文件，内容如下：")
        print("   DEEPSEEK_API_KEY=your_api_key_here")
        print("   DEEPSEEK_BASE_URL=https://api.deepseek.com")
        return False
    return True


def save_results(topic: str, result: dict, output_dir: str = "results") -> str:
    """保存结果到文件"""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = "".join(c for c in topic if c.isalnum() or c in "- ")[:50]
    base_name = f"{safe_topic}_{timestamp}"

    # 保存完整的JSON结果
    json_path = os.path.join(output_dir, f"{base_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # 保存文本版本的综述
    if "review" in result and result["review"]:
        review = result["review"]
        text_path = os.path.join(output_dir, f"{base_name}_review.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(format_review_with_references(review))

    return json_path


def main():
    """主函数"""

    # 检查环境配置
    if not ensure_env_config():
        sys.exit(1)

    # 获取研究主题
    if len(sys.argv) > 1:
        research_topic = " ".join(sys.argv[1:])
    else:
        print("文献综述智能体")
        print("-" * 40)
        research_topic = input("请输入研究主题：").strip()

    if not research_topic:
        print("错误：研究主题不能为空")
        sys.exit(1)

    # 运行智能体
    try:
        print("\n正在启动文献综述智能体...\n")
        result = run_literature_review_agent(research_topic)

        # 检查是否有错误
        if "error" in result:
            print(f"\n❌ 处理失败：{result['error']}")
            sys.exit(1)

        # 保存结果
        json_path = save_results(research_topic, result)

        # 输出总结
        print("\n" + "=" * 80)
        print("✅ 处理完成！")
        print("=" * 80)

        if "review" in result and result["review"]:
            review = result["review"]
            print(f"\n📊 综述统计：")
            print(f"   - 论文总数：{result.get('papers_count', 'N/A')}")
            print(f"   - 研究主题数：{len(result.get('topics', {}).get('topics', []))}")
            print(f"   - 补充检索轮数：{result.get('supplementary_rounds', 0)}")

            reflection = review.get("reflection", {})
            print(f"\n📈 质量评估：")
            print(f"   - 综述质量评分：{reflection.get('quality_score', 'N/A')}")
            print(f"   - 主题覆盖评估：{reflection.get('coverage_assessment', 'N/A')}")

        print(f"\n📁 结果已保存至：{json_path}")
        print("\n综述文本已保存至相同目录的 _review.txt 文件")

    except KeyboardInterrupt:
        print("\n\n⚠️  用户中止了处理")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 处理过程中发生错误：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
