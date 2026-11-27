#!/usr/bin/env python3
"""
完整的端到端测试脚本
运行两个不同的研究主题，并生成包含所有必要信息的输出

这个脚本完成以下工作：
1. ✅ 运行两个不同的研究主题
2. ✅ 验证每个主题都有完整的输出（论文、主题、综述）
3. ✅ 保存完整的结果文件
4. ✅ 生成可用于技术报告的统计数据
5. ✅ 验证核心功能的实现
"""

import sys
import os
import json
from datetime import datetime
from pathlib import Path

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))

from master_agent import LiteratureReviewAgent

# 创建结果保存目录
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# 测试主题列表
TOPICS = [
    "无人机路径规划",
    "深度学习在医学影像中的应用"
]

class CompleteSystemTest:
    """完整的端到端系统测试"""

    def __init__(self):
        self.results = {}
        self.summary_stats = {}

    def test_topic(self, topic: str) -> bool:
        """运行单个主题的完整流程"""

        print(f"\n{'='*80}")
        print(f"【测试主题】{topic}")
        print(f"{'='*80}\n")

        try:
            # 1. 运行 Agent
            agent = LiteratureReviewAgent()
            result = agent.run(topic)

            # 2. 检查是否有错误
            if "error" in result:
                print(f"❌ 错误：{result['error']}")
                return False

            # 3. 验证关键输出
            print("\n【验证输出】")
            checks = {
                "review": "综述文本",
                "papers_count": "论文数量",
                "topics": "主题结构",
                "supplementary_rounds": "补充检索轮数"
            }

            for key, desc in checks.items():
                if key in result:
                    print(f"  ✓ {desc}")
                else:
                    print(f"  ✗ {desc} 缺失")
                    return False

            # 4. 详细验证
            print("\n【详细检查】")

            # 检查候选论文数量（为筛选30篇保留质量余量）
            candidate_count = len(result.get("retrieval", {}).get("papers", []))
            candidate_ok = candidate_count >= 40
            print(f"  候选论文数：{candidate_count} {'✓' if candidate_ok else '✗ 少于40'}")

            # 检查筛选论文数量（本版本固定保留30篇）
            papers_count = result.get("papers_count", 0)
            papers_ok = papers_count >= 30
            print(f"  筛选论文数：{papers_count} {'✓' if papers_ok else '✗ 少于30'}")

            # 检查主题数
            topics_list = result.get("topics", {}).get("topics", [])
            topic_count = len(topics_list)
            topics_ok = 3 <= topic_count <= 6
            print(f"  主题数：{topic_count} {'✓' if topics_ok else '✗ 不在3-6范围'}")

            # 检查补充检索
            supplementary_rounds = result.get("supplementary_rounds", 0)
            print(f"  补充检索轮数：{supplementary_rounds}")

            # 检查综述质量评分
            review = result.get("review", {})
            reflection = review.get("reflection", {})
            quality_score = reflection.get("quality_score", 0)
            print(f"  综述质量评分：{quality_score:.2f}")

            review_text = review.get("review_text", "").strip()
            references = review.get("references", [])
            review_ok = len(review_text) >= 1500 and len(references) >= 30
            print(f"  综述与参考文献：{'✓' if review_ok else '✗ 不完整'}")

            if not all([candidate_ok, papers_ok, topics_ok, review_ok]):
                print("  ✗ 未通过作业硬性验收条件")
                return False

            # 5. 保存详细结果
            print("\n【保存结果】")
            self._save_results(topic, result)

            # 6. 汇总统计
            self._collect_statistics(topic, result)

            print(f"  ✓ 结果已保存")

            return True

        except Exception as e:
            print(f"❌ 异常：{e}")
            import traceback
            traceback.print_exc()
            return False

    def _save_results(self, topic: str, result: dict):
        """保存结果到文件"""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = "".join(c if c.isalnum() or c in "-_ " else "_" for c in topic)[:50]
        base_name = f"{safe_topic}_{timestamp}"

        # 1. 保存完整的 JSON 结果
        json_file = RESULTS_DIR / f"{base_name}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            # 深拷贝以便序列化
            result_copy = self._make_serializable(result)
            json.dump(result_copy, f, indent=2, ensure_ascii=False)

        # 2. 保存综述文本和参考文献
        if "review" in result and result["review"]:
            review = result["review"]
            text_file = RESULTS_DIR / f"{base_name}_review.txt"

            with open(text_file, "w", encoding="utf-8") as f:
                f.write(f"研究主题：{topic}\n")
                f.write(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*80 + "\n\n")

                # 综述正文
                f.write("【文献综述】\n\n")
                f.write(review.get("review_text", ""))

                # 参考文献
                f.write("\n\n" + "="*80 + "\n")
                f.write("【参考文献】\n\n")

                references = review.get("references", [])
                for ref in references:
                    authors_str = ", ".join(ref.get("authors", ["Unknown"]))
                    venue = ref.get("venue", "")
                    year = ref.get("year", "")
                    doi = ref.get("doi", "")

                    line = f"[{ref['id']}] {authors_str}. {ref['title']}. "
                    if venue:
                        line += f"{venue}. "
                    if year:
                        line += f"{year}. "
                    if doi:
                        line += f"DOI: {doi}"

                    f.write(line + "\n")

                # 质量评估
                f.write("\n" + "="*80 + "\n")
                f.write("【综述质量评估】\n\n")
                reflection = review.get("reflection", {})
                f.write(f"覆盖评估：{reflection.get('coverage_assessment', 'N/A')}\n")
                f.write(f"质量评分：{reflection.get('quality_score', 'N/A')}\n")
                if reflection.get("supplementary_needed"):
                    f.write(f"建议补充关键词：{', '.join(reflection.get('supplementary_keywords', []))}\n")

        # 3. 保存统计信息
        stats_file = RESULTS_DIR / f"{base_name}_stats.json"
        stats = {
            "topic": topic,
            "timestamp": timestamp,
            "papers_count": result.get("papers_count", 0),
            "candidate_papers": len(result.get("retrieval", {}).get("papers", [])),
            "topics": len(result.get("topics", {}).get("topics", [])),
            "supplementary_rounds": result.get("supplementary_rounds", 0),
            "quality_score": result.get("review", {}).get("reflection", {}).get("quality_score", 0)
        }
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

    def _collect_statistics(self, topic: str, result: dict):
        """收集用于技术报告的统计数据"""

        self.summary_stats[topic] = {
            "papers_count": result.get("papers_count", 0),
            "topics_count": len(result.get("topics", {}).get("topics", [])),
            "supplementary_rounds": result.get("supplementary_rounds", 0),
            "quality_score": result.get("review", {}).get("reflection", {}).get("quality_score", 0),
            "review_length": len(result.get("review", {}).get("review_text", "")),
            "topics_list": [t.get("topic_name") for t in result.get("topics", {}).get("topics", [])]
        }

    def _make_serializable(self, obj):
        """将对象转换为可序列化的格式"""

        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        else:
            return str(obj)

    def print_summary(self):
        """打印汇总报告"""

        print("\n" + "="*80)
        print("【系统测试汇总】")
        print("="*80)

        for topic, stats in self.summary_stats.items():
            print(f"\n📌 {topic}")
            print(f"   - 论文总数：{stats['papers_count']}")
            print(f"   - 识别主题数：{stats['topics_count']}")
            print(f"   - 主题列表：{', '.join(stats['topics_list']) if stats['topics_list'] else 'N/A'}")
            print(f"   - 补充检索轮数：{stats['supplementary_rounds']}")
            print(f"   - 综述质量评分：{stats['quality_score']:.2f}")
            print(f"   - 综述长度：{stats['review_length']} 字符")

        print("\n【输出文件位置】")
        print(f"   {RESULTS_DIR.absolute()}/")
        print("\n   包含以下文件：")
        for f in sorted(RESULTS_DIR.glob("*")):
            print(f"   - {f.name}")

        print("\n【数据可用于技术报告】")
        print("   可直接在技术报告第三部分【运行结果展示】中使用这些数据和输出文件。")


def main():
    """主测试函数"""

    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║                 文献综述智能体 - 完整端到端测试                      ║
    ║                                                                    ║
    ║  本测试将：                                                         ║
    ║  1. 运行两个不同的研究主题                                           ║
    ║  2. 验证所有核心功能的实现                                           ║
    ║  3. 生成可用于技术报告的输出                                        ║
    ║  4. 保存完整的结果文件                                              ║
    ║                                                                    ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)

    # 检查环境
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("❌ 错误：未设置 DEEPSEEK_API_KEY")
        print("   请在 .env 文件中设置：DEEPSEEK_API_KEY=your_key_here")
        sys.exit(1)

    print("✓ 环境配置检查通过\n")

    # 运行测试
    tester = CompleteSystemTest()
    all_passed = True

    for topic in TOPICS:
        if not tester.test_topic(topic):
            all_passed = False
            print(f"❌ 主题 '{topic}' 测试失败")
        else:
            print(f"✅ 主题 '{topic}' 测试通过")

    # 打印汇总
    tester.print_summary()

    # 返回结果
    if all_passed:
        print("\n" + "="*80)
        print("✅ 所有测试通过！系统已验证可以运行。")
        print("="*80)
        print("\n📋 后续步骤：")
        print("   1. 查看 results/ 目录下的输出文件")
        print("   2. 使用这些数据和文件编写技术报告")
        print("   3. 在技术报告第三部分【运行结果展示】中引用这些结果")
        sys.exit(0)
    else:
        print("\n" + "="*80)
        print("❌ 部分测试失败")
        print("="*80)
        sys.exit(1)


if __name__ == "__main__":
    main()
