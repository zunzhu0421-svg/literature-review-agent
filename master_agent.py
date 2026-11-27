"""
Master Agent - 文献综述系统协调中心
基于LangChain框架，负责调度五个核心模块

流程：
  用户输入研究主题
         ↓
  ① 调用 Retrieval Tool - 检索论文
         ↓
  ② 调用 Extraction Tool - 筛选和信息抽取
         ↓
  ③ 调用 Topic Tool - 主题发现与组织
         ↓
  ④ 调用 Review Tool - 综述生成
         ↓
  ⑤ 调用 Reflection Tool - 反思与补充检查
         ↓
  若需补充：回到第①步进行补充检索
  否则：输出最终综述
"""

import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

# 导入各个模块
from retrieval_tool import retrieve_papers, RetrievalTool
from extraction_tool import ExtractionTool
from topic_tool import topic_discovery, paper_relation_analysis
from review_tool import generate_review, format_review_with_references

load_dotenv()


# ==================== 系统Prompt ====================

SYSTEM_PROMPT = """
你是一个文献综述智能体，由五个专业模块组成。你的职责是根据用户输入的研究主题，
自动完成从论文检索、筛选、信息抽取、主题组织到综述撰写的全流程。

可用的工具（模块）：
1. retrieve_papers - 论文检索（输出≥40篇候选论文）
2. analyze_papers - 论文分析和筛选（输出30篇高相关论文的结构化信息）
3. organize_topics - 主题组织（发现3-6个研究主题，组织论文）
4. generate_literature_review - 综述生成（生成完整的文献综述）
5. reflect_and_check - 反思和补充检查（检查是否需要补充检索）

工作流程：
1. 接收研究主题
2. 按顺序调用各模块
3. 检查反思结果 - 如果需要补充检索，重新调用论文检索
4. 输出最终的结构化综述

请严格按照这个流程执行，并在每一步记录关键信息。
"""


# ==================== 工具定义 ====================

class LiteratureReviewAgent:
    """文献综述智能体主类"""

    def __init__(self):
        """初始化Agent和各个工具"""
        # 各工具按需初始化自己的客户端；此处不创建无用的占位客户端。
        self.llm = None

        # 初始化各个工具（不在构造函数中创建extraction_tool，因为需要在方法中使用）

        # 工作状态
        self.state = {
            "research_topic": None,
            "retrieval_results": None,
            "analysis_results": None,
            "topics_structure": None,
            "review_result": None,
            "reflection_result": None,
            "supplementary_rounds": 0,
            "max_supplementary_rounds": 2,
            "supplementary_history": [],
        }

    def run(self, research_topic: str) -> Dict[str, Any]:
        """
        执行完整的文献综述流程

        Args:
            research_topic: 用户输入的研究主题

        Returns:
            包含最终综述和相关信息的字典
        """

        print("\n" + "=" * 80)
        print("文献综述智能体启动")
        print("=" * 80)
        print(f"研究主题：{research_topic}\n")

        self.state["research_topic"] = research_topic

        # 第一阶段：论文检索
        print("[阶段 1/5] 论文检索...")
        retrieval_results = self._step_retrieve(research_topic)
        if not retrieval_results:
            return {"error": "论文检索失败"}
        if len(retrieval_results.get("papers", [])) < 40:
            return {"error": "候选论文不足40篇，无法为30篇高相关文献保留充分筛选余量"}

        # 第二阶段：论文分析与筛选
        print("\n[阶段 2/5] 论文分析与筛选...")
        analysis_results = self._step_analyze(retrieval_results)
        if not analysis_results or len(analysis_results) < 30:
            return {"error": "高相关论文不足30篇，未通过本版本的质量验收条件"}

        # 第三阶段：主题组织
        print("\n[阶段 3/5] 主题组织...")
        topics_structure = self._step_organize_topics(analysis_results)
        if not topics_structure:
            return {"error": "主题组织失败"}
        topic_count = len(topics_structure.get("topics", []))
        if not 3 <= topic_count <= 6:
            return {"error": f"主题数量为{topic_count}，不符合3-6个主题的要求"}

        # 第四阶段：综述生成
        print("\n[阶段 4/5] 综述生成...")
        review_result = self._step_generate_review(
            research_topic, analysis_results, topics_structure
        )
        if not review_result:
            return {"error": "综述生成失败"}

        # 第五阶段：反思与补充检查
        print("\n[阶段 5/5] 反思与补充检查...")
        final_result = self._step_reflection_and_supplement(
            research_topic, analysis_results, topics_structure, review_result
        )

        print("\n" + "=" * 80)
        print("文献综述智能体完成")
        print("=" * 80)

        return final_result

    def _step_retrieve(self, research_topic: str) -> Optional[Dict[str, Any]]:
        """第一步：论文检索"""
        try:
            print(f"  └─ 生成检索关键词...")
            print(f"  └─ 调用arXiv API检索论文...")
            print(f"  └─ 去重和排序...")

            # 调用检索工具 - 使用 retrieve_papers 函数
            retrieval_results = retrieve_papers(research_topic, output_file=None)

            if retrieval_results and "papers" in retrieval_results:
                paper_count = len(retrieval_results["papers"])
                print(f"  └─ ✓ 检索成功！获得 {paper_count} 篇论文")
                self.state["retrieval_results"] = retrieval_results
                return retrieval_results
            else:
                print(f"  └─ ✗ 检索失败")
                return None
        except Exception as e:
            print(f"  └─ ✗ 检索异常：{e}")
            return None

    def _step_analyze(self, retrieval_results: Dict) -> Optional[List[Dict]]:
        """第二步：论文分析与筛选"""
        try:
            print(f"  └─ 计算论文相关性...")
            print(f"  └─ 从候选集中筛选30篇高相关论文...")
            print(f"  └─ 提取论文结构化信息...")

            # 调用分析工具 - ExtractionTool 返回 JSON 字符串
            extraction_tool = ExtractionTool()
            result_json_str = extraction_tool._run(retrieval_results)

            # 解析 JSON 字符串
            analysis_results = json.loads(result_json_str)

            # 获取论文列表
            papers = analysis_results.get("papers", []) if isinstance(analysis_results, dict) else analysis_results

            if papers:
                # 转换数据格式以兼容 Topic Tool 的期望
                papers = self._convert_paper_format(papers)

                paper_count = len(papers)
                print(f"  └─ ✓ 分析成功！获得 {paper_count} 篇高相关论文")
                self.state["analysis_results"] = papers
                return papers
            else:
                print(f"  └─ ✗ 分析失败或无高相关论文")
                return None
        except Exception as e:
            print(f"  └─ ✗ 分析异常：{e}")
            import traceback
            traceback.print_exc()
            return None

    def _convert_paper_format(self, papers: List[Dict]) -> List[Dict]:
        """将 Extraction Tool 的输出格式转换为 Topic Tool 期望的格式"""
        converted = []
        for paper in papers:
            converted_paper = {
                "id": paper.get("paper_id", ""),
                "title": paper.get("title", ""),
                "author": ", ".join(paper.get("authors", [])) if isinstance(paper.get("authors"), list) else paper.get("authors", ""),
                "year": paper.get("year", 0),
                "keywords": paper.get("extraction", {}).get("keywords", []),
                "problem": paper.get("extraction", {}).get("research_question", ""),
                "method": paper.get("extraction", {}).get("methodology", ""),
                "findings": paper.get("extraction", {}).get("key_findings", []),
                "limitations": paper.get("extraction", {}).get("limitations", ""),
                # 保留原始格式以供后续使用
                "_original": paper
            }
            converted.append(converted_paper)
        return converted

    def _step_organize_topics(self, papers: List[Dict]) -> Optional[Dict]:
        """第三步：主题组织"""
        try:
            print(f"  └─ 发现研究主题...")
            print(f"  └─ 论文主题分类...")
            print(f"  └─ 分析论文之间的关系...")

            # 调用主题工具 - topic_discovery 返回字典
            topics = topic_discovery(papers)

            if topics and "topics" in topics:
                topic_count = len(topics["topics"])

                # ✅ 验证主题数是否在 3-6 之间
                if topic_count < 3 or topic_count > 6:
                    print(f"  ✗ 主题数为 {topic_count}，不在 3-6 范围内")
                    return None

                # 每篇筛选论文必须且只能归入一个主题，并给出可复核的归类理由。
                expected_ids = [paper.get("id") for paper in papers]
                assignments = [
                    assignment
                    for topic in topics["topics"]
                    for assignment in topic.get("papers", [])
                ]
                assigned_ids = [
                    assignment.get("paper_id") or assignment.get("id")
                    for assignment in assignments
                ]
                if (
                    not all(expected_ids)
                    or len(assigned_ids) != len(expected_ids)
                    or set(assigned_ids) != set(expected_ids)
                ):
                    print("  ✗ 主题归类未做到每篇筛选论文完整且唯一覆盖")
                    return None
                if any(not str(assignment.get("reason", "")).strip() for assignment in assignments):
                    print("  ✗ 存在缺少归类理由的论文")
                    return None

                print(f"  └─ ✓ 主题组织成功！发现 {topic_count} 个研究主题")

                # ✅ 为每个主题分析论文关系
                print(f"  └─ ✓ 分析主题内论文的逻辑关系...")
                for topic in topics["topics"]:
                    topic_name = topic.get("topic_name", "Unknown")
                    papers_in_topic = topic.get("papers", [])

                    if len(papers_in_topic) >= 2:
                        # 获取该主题的论文数据
                        assigned_ids = {
                            pap.get("paper_id") or pap.get("id")
                            for pap in papers_in_topic
                        }
                        topic_papers = [p for p in papers if p.get("id") in assigned_ids]

                        # 调用关系分析
                        try:
                            relations = paper_relation_analysis(topic_name, topic_papers)
                            if relations and "paper_relations" in relations:
                                topic["paper_relations"] = relations.get("paper_relations", [])
                                print(f"     └─ {topic_name}: 发现 {len(relations.get('paper_relations', []))} 个论文关系")
                        except Exception as e:
                            print(f"     ⚠️  关系分析异常 ({topic_name}): {e}")

                self.state["topics_structure"] = topics
                return topics
            else:
                print(f"  └─ ✗ 主题组织失败或无法识别主题")
                # 返回空主题结构
                return {"topics": []}
        except Exception as e:
            print(f"  └─ ✗ 主题组织异常：{e}")
            import traceback
            traceback.print_exc()
            return None

    def _step_generate_review(
        self, research_topic: str, papers: List[Dict], topics: Dict
    ) -> Optional[Dict]:
        """第四步：综述生成"""
        try:
            print(f"  └─ 生成引言段...")
            print(f"  └─ 生成主题论述段...")
            print(f"  └─ 生成总结与展望段...")

            # 调用综述工具
            review_result = generate_review(research_topic, papers, topics)

            if review_result and "review_text" in review_result:
                print(f"  └─ ✓ 综述生成成功！")
                self.state["review_result"] = review_result
                return review_result
            else:
                print(f"  └─ ✗ 综述生成失败")
                return None
        except Exception as e:
            print(f"  └─ ✗ 综述生成异常：{e}")
            return None

    def _step_reflection_and_supplement(
        self,
        research_topic: str,
        papers: List[Dict],
        topics: Dict,
        review_result: Dict
    ) -> Dict[str, Any]:
        """第五步：反思与补充检查（可能重复多轮）"""

        max_rounds = self.state["max_supplementary_rounds"]

        for round_num in range(1, max_rounds + 1):
            try:
                reflection = review_result.get("reflection", {})
                supplementary_needed = reflection.get("supplementary_needed", False)

                if supplementary_needed and round_num <= max_rounds:
                    print(f"\n  └─ 第 {round_num} 轮补充：主题覆盖不足，执行补充检索...")

                    supplementary_keywords = reflection.get("supplementary_keywords", [])
                    if supplementary_keywords:
                        # 使用补充关键词重新检索
                        print(f"    └─ 补充检索关键词：{supplementary_keywords}")

                        # 仅使用反思模块给出的缺口关键词进行定向补充检索。
                        supplementary_retrieval = retrieve_papers(
                            research_topic,
                            output_file=None,
                            additional_queries=supplementary_keywords,
                            supplement_only=True,
                        )

                        if supplementary_retrieval and "papers" in supplementary_retrieval:
                            # 获取补充论文
                            additional_papers = supplementary_retrieval.get("papers", [])
                            print(f"    └─ 获得 {len(additional_papers)} 篇补充论文")

                            # 将补充论文与原始检索结果合并
                            original_retrieval = self.state["retrieval_results"]
                            merged_retrieval = original_retrieval.copy()

                            # 合并论文列表（去重）
                            existing_ids = set(p.get("paper_id") for p in original_retrieval.get("papers", []))
                            new_papers = [p for p in additional_papers if p.get("paper_id") not in existing_ids]
                            merged_retrieval["papers"] = original_retrieval.get("papers", []) + new_papers

                            statistics = merged_retrieval.setdefault("statistics", {})
                            statistics["after_deduplication"] = len(merged_retrieval["papers"])
                            statistics["final_candidates"] = len(merged_retrieval["papers"])
                            self.state["retrieval_results"] = merged_retrieval

                            print(f"    └─ 合并后共有 {len(merged_retrieval['papers'])} 篇论文（新增{len(new_papers)}篇）")

                            self.state["supplementary_history"].append({
                                "round": round_num,
                                "keywords": supplementary_keywords,
                                "retrieved": len(additional_papers),
                                "new_unique_papers": len(new_papers),
                                "included_paper_ids": [paper.get("paper_id") for paper in new_papers],
                            })

                            if not new_papers:
                                print("    └─ 没有新增唯一论文，停止补充循环")
                                break

                            # 重新分析所有论文
                            print(f"    └─ 重新分析论文...")
                            extraction_tool = ExtractionTool()
                            result_json_str = extraction_tool._run(merged_retrieval)
                            analysis_results_new = json.loads(result_json_str)
                            papers_new = analysis_results_new.get("papers", []) if isinstance(analysis_results_new, dict) else analysis_results_new

                            # 转换数据格式
                            candidate_papers = self._convert_paper_format(papers_new)
                            if len(candidate_papers) < 30:
                                print("    └─ 补充后的高相关论文不足30篇，保留上一轮合格综述")
                                break

                            # 重新组织主题
                            print(f"    └─ 重新组织主题...")
                            candidate_topics = self._step_organize_topics(candidate_papers)
                            if not candidate_topics:
                                print("    └─ 补充后的主题组织未通过3-6个主题约束")
                                break

                            # 重新生成综述
                            print(f"    └─ 重新生成综述...")
                            candidate_review = generate_review(
                                research_topic, candidate_papers, candidate_topics
                            )
                            if not candidate_review:
                                print("    └─ 补充后的综述生成失败，保留上一轮合格综述")
                                break

                            papers = candidate_papers
                            topics = candidate_topics
                            review_result = candidate_review
                            self.state["analysis_results"] = papers
                            self.state["topics_structure"] = topics
                            self.state["review_result"] = review_result

                            self.state["supplementary_rounds"] = round_num
                        else:
                            print(f"    └─ 补充检索失败，使用当前结果")
                            break
                    else:
                        break
                else:
                    print(f"\n  └─ ✓ 综述覆盖评估完成！主题覆盖充分。")
                    break

            except Exception as e:
                print(f"  └─ ✗ 反思步骤异常：{e}")
                break

        # 最终输出
        final_output = {
            "research_topic": research_topic,
            "retrieval": self.state.get("retrieval_results"),
            "selected_papers": papers,
            "review": review_result,
            "papers_count": len(papers),
            "topics": topics,
            "supplementary_rounds": self.state["supplementary_rounds"],
            "supplementary_history": self.state["supplementary_history"],
            "timestamp": datetime.now().isoformat()
        }

        return final_output


def run_literature_review_agent(research_topic: str) -> Dict[str, Any]:
    """
    快捷函数：运行文献综述智能体

    Args:
        research_topic: 研究主题

    Returns:
        完整的综述结果
    """
    agent = LiteratureReviewAgent()
    return agent.run(research_topic)


if __name__ == "__main__":
    # 测试
    print("Master Agent 模块加载成功")
