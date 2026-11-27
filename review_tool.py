"""
综述生成与反思模块 (Review & Reflection Tool) — 成员4
基于LangChain封装，可被LangChain Agent调用

功能：
1. 根据主题组织结果生成文献综述
2. 检查综述中是否存在主题覆盖不足
3. 自动生成补充检索关键词（如需要）
4. 返回最终的综述文本

输出格式：
{
    "review_text": "完整综述文本（包含引用标记）",
    "references": [
        {
            "id": "ref_id",
            "title": str,
            "authors": str,
            "year": int,
            "venue": str,
            "url": str,
            "doi": str
        }
    ],
    "reflection": {
        "coverage_check": "主题覆盖评估",
        "gap_analysis": "覆盖不足的主题",
        "supplementary_needed": bool,
        "supplementary_keywords": ["keyword1", "keyword2"]
    },
    "quality_score": float  # 0-1, 综述质量评分
}
"""

import json
import re
import os
from typing import List, Dict, Optional, Any
from datetime import datetime
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# ==================== 配置 ====================
CONFIG = {
    "deepseek_model": "deepseek-chat",
    "temperature": 0.3,
    "max_references": 100,
}

load_dotenv()

# ==================== LLM 客户端 ====================

def _get_llm():
    """获取LangChain兼容的LLM客户端（DeepSeek）"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请在 .env 文件中配置 DEEPSEEK_API_KEY")

    return ChatOpenAI(
        model=CONFIG["deepseek_model"],
        temperature=CONFIG["temperature"],
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )


# ==================== Prompt 模板 ====================

REVIEW_GENERATION_PROMPT = """
你是一位资深的文献综述撰写专家。

根据以下已组织的研究主题和论文信息，撰写一篇专业的文献综述。

=== 研究主题 ===
{research_topic}

=== 主题体系与论文分布 ===
{topics_info}

=== 论文详细信息 ===
{papers_info}

=== 综述写作要求 ===
1. **引言段**（约200-300字）：
   - 简要阐述研究主题的重要性和现实意义
   - 点明综述的主要关注点

2. **主题论述段**（每个主题500-800字）：
   - 按主题逐一论述
   - 综合讨论同一主题下的多篇论文，而非逐篇罗列
   - 凸显论文之间的关系（演进、对比、互补等）
   - 在论文引用处使用 [ref_id] 格式标记，如 [ref_001] 表示第001篇论文

3. **总结与展望段**（约200-300字）：
   - 总结各主题的核心发现和主要趋势
   - 指出现有研究的主要不足或未来研究方向

=== 引用标记约定 ===
在相关文献引用处使用 [ref_id] 标记，例如 [ref_001], [ref_002] 等。
引用ID与“论文详细信息”块中的 [ref_001]、[ref_002] 等标签一一对应。

=== 写作风格 ===
- 学术、严谨、专业
- 避免过度的修辞和装饰
- 重点突出，逻辑清晰
- 中文撰写

请输出完整的综述文本（只输出综述本体，不输出引用列表）。
"""

REFLECTION_PROMPT = """
你是一位文献综述的质量评审专家。

请对以下文献综述进行反思和评估。

=== 研究主题 ===
{research_topic}

=== 主题体系 ===
{topics_info}

=== 已生成的综述 ===
{review_text}

请进行以下评估：

1. **主题覆盖评估**：
   - 综述是否充分覆盖了各个研究主题？
   - 是否存在重点遗漏的论文或研究方向？

2. **覆盖充分性判断**：
   - 对于"论文数少于2篇"的主题是否需要补充？
   - 是否存在明显的知识空白需要补充论文？

3. **补充需求分析**：
   - 是否需要补充检索获取更多论文？
   - 如果需要，请列出 3-5 个新的检索关键词（英文）

请严格输出 JSON 格式（仅输出 JSON，无其他内容）：

{{
    "coverage_assessment": "覆盖评估的详细说明",
    "gap_analysis": "覆盖不足的主题及具体原因",
    "supplementary_needed": true/false,
    "supplementary_keywords": ["keyword1", "keyword2", "keyword3"],
    "quality_score": 0.85
}}
"""

# ==================== 主要函数 ====================

def generate_review(
    research_topic: str,
    papers: List[Dict[str, Any]],
    topics_structure: Dict[str, Any]
) -> Dict[str, Any]:
    """
    生成文献综述的主函数

    Args:
        research_topic: 研究主题
        papers: 论文列表（来自extraction_tool的输出）
        topics_structure: 主题结构（来自topic_tool的输出）

    Returns:
        综述和反思结果的字典
    """

    print(f"\n[综述生成] 开始为 '{research_topic}' 生成综述...")

    # 1. 准备数据
    papers_info = _prepare_papers_info(papers)
    topics_info = _prepare_topics_info(topics_structure, papers)

    # 2. 生成综述
    llm = _get_llm()

    review_prompt = REVIEW_GENERATION_PROMPT.format(
        research_topic=research_topic,
        topics_info=topics_info,
        papers_info=papers_info
    )

    print("[综述生成] 调用LLM生成综述...")
    review_response = llm.invoke(review_prompt)
    review_text = review_response.content.strip()

    # 3. 反思与补充检查
    print("[反思检查] 进行综述质量评估和覆盖分析...")
    reflection_result = _perform_reflection(
        research_topic,
        review_text,
        topics_info,
        llm
    )

    # 4. 整理参考文献
    references = _extract_references(papers)

    # 5. 组装输出
    result = {
        "review_text": review_text,
        "references": references,
        "reflection": reflection_result,
        "timestamp": datetime.now().isoformat(),
        "paper_count": len(papers),
        "topic_count": len(topics_structure.get('topics', []))
    }

    print(f"[综述生成] 完成！覆盖论文数：{len(papers)}，主题数：{result['topic_count']}")
    if reflection_result.get('supplementary_needed'):
        print(f"[反思结果] 建议补充检索：{reflection_result.get('supplementary_keywords')}")

    return result


def _prepare_papers_info(papers: List[Dict[str, Any]]) -> str:
    """准备论文信息的文本格式"""

    papers_text = []
    for i, paper in enumerate(papers, 1):
        ref_id = f"ref_{i:03d}"

        # 获取原始数据（如果存在）以获取更完整的信息
        original = paper.get("_original", paper)

        # 构建论文条目
        keywords = paper.get('keywords', [])
        if isinstance(keywords, list):
            keywords_str = ', '.join(keywords)
        else:
            keywords_str = str(keywords)

        findings = paper.get('findings', 'N/A')
        if isinstance(findings, list):
            findings_str = '\n'.join([f"  - {f}" for f in findings]) if findings else 'N/A'
        else:
            findings_str = str(findings)

        entry = f"""
[{ref_id}]
标题：{paper.get('title', 'N/A')}
作者：{paper.get('author', 'N/A')}
年份：{paper.get('year', 'N/A')}
来源：{original.get('venue', 'N/A')}
DOI：{original.get('doi', 'N/A')}

关键词：{keywords_str}

研究问题：{paper.get('problem', 'N/A')}

研究方法：{paper.get('method', 'N/A')}

主要发现：{findings_str}

局限性：{paper.get('limitations', 'N/A')}
"""
        papers_text.append(entry)

    return "\n".join(papers_text)


def _prepare_topics_info(topics_structure: Dict[str, Any], papers: List[Dict]) -> str:
    """准备主题信息的文本格式"""

    topics = topics_structure.get('topics', [])
    topics_text = []

    # 建立 paper_id 或 id 到 ref_id 的映射
    # 支持两种格式：paper_id 和 id
    paper_id_to_ref = {}
    for i, paper in enumerate(papers, 1):
        pid = paper.get('id') or paper.get('paper_id')
        if pid:
            paper_id_to_ref[pid] = f"ref_{i:03d}"

    for topic in topics:
        topic_name = topic.get('topic_name', 'Unknown')
        description = topic.get('description', '')
        papers_in_topic = topic.get('papers', [])

        paper_refs = []
        for p in papers_in_topic:
            # 支持 paper_id 和 id 两种字段名
            paper_id = p.get('paper_id') or p.get('id')
            if paper_id and paper_id in paper_id_to_ref:
                paper_refs.append(paper_id_to_ref[paper_id])

        entry = f"""
【{topic_name}】
描述：{description}
相关论文：{', '.join(paper_refs) if paper_refs else 'N/A'}
论文数：{len(papers_in_topic)}
"""
        topics_text.append(entry)

    return "\n".join(topics_text)


def _perform_reflection(
    research_topic: str,
    review_text: str,
    topics_info: str,
    llm
) -> Dict[str, Any]:
    """进行综述反思和补充需求分析"""

    reflection_prompt = REFLECTION_PROMPT.format(
        research_topic=research_topic,
        topics_info=topics_info,
        review_text=review_text[:3000]  # 截断以避免超长输入
    )

    try:
        response = llm.invoke(reflection_prompt)
        result_text = response.content.strip()

        # 提取JSON
        result_text = result_text.replace("```json", "").replace("```", "").strip()
        reflection_data = json.loads(result_text)

        return reflection_data
    except Exception as e:
        print(f"[反思] 错误：{e}")
        return {
            "coverage_assessment": "无法进行评估",
            "gap_analysis": "",
            "supplementary_needed": False,
            "supplementary_keywords": [],
            "quality_score": 0.5
        }


def _extract_references(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """从论文列表提取参考文献"""

    references = []
    for i, paper in enumerate(papers, 1):
        # 获取原始数据以获得完整信息
        original = paper.get("_original", paper)

        # 处理作者列表
        authors = original.get("authors", [])
        if isinstance(authors, str):
            authors = [authors]

        ref = {
            "id": f"ref_{i:03d}",
            "title": original.get("title", ""),
            "authors": authors,
            "year": original.get("year"),
            "venue": original.get("venue", ""),
            "url": original.get("url"),
            "doi": original.get("doi"),
            "citation_count": original.get("citation_count", 0),
            "abstract": original.get("abstract", "")[:200] if original.get("abstract") else ""
        }
        references.append(ref)

    return references


def format_review_with_references(review_data: Dict[str, Any]) -> str:
    """将综述和参考文献格式化为完整的文本"""

    output = []
    output.append("=" * 80)
    output.append("文献综述")
    output.append("=" * 80)
    output.append("")

    output.append(review_data['review_text'])

    output.append("")
    output.append("=" * 80)
    output.append("参考文献")
    output.append("=" * 80)
    output.append("")

    for ref in review_data['references']:
        ref_line = f"[{ref['id']}] {', '.join(ref['authors']) if ref['authors'] else 'Unknown'}. "
        ref_line += f"{ref['title']}. {ref['venue']}. "
        if ref['year']:
            ref_line += f"{ref['year']}. "
        if ref['doi']:
            ref_line += f"DOI: {ref['doi']}"
        output.append(ref_line)

    output.append("")
    output.append("=" * 80)
    output.append("综述质量评估")
    output.append("=" * 80)
    reflection = review_data.get('reflection', {})
    output.append(f"覆盖评估：{reflection.get('coverage_assessment', 'N/A')}")
    output.append(f"质量评分：{reflection.get('quality_score', 'N/A')}")
    if reflection.get('supplementary_needed'):
        output.append(f"建议补充检索关键词：{', '.join(reflection.get('supplementary_keywords', []))}")

    return "\n".join(output)


if __name__ == "__main__":
    # 测试
    print("Review Tool 模块加载成功")
