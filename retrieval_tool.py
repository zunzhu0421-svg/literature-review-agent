"""
论文检索工具 (Retrieval Tool)
===============================
负责：生成检索关键词 -> 调用 arXiv API -> 去重 -> 排序 -> 输出候选论文列表

输出 JSON 接口（给成员2的 Extraction Tool）：
{
    "retrieval_metadata": {
        "research_topic": str,
        "timestamp": str (ISO 8601),
        "tool_version": str
    },
    "search_keywords": {
        "concepts": {...},
        "queries": [{language, query}, ...]
    },
    "papers": [
        {
            "paper_id": str,
            "title": str,
            "authors": [str, ...],
            "year": int | null,
            "abstract": str,
            "venue": str,
            "citation_count": int,
            "doi": str | null,
            "url": str | null,
            "source": "arXiv",
            "retrieved_by_query": str
        },
        ...
    ],
    "statistics": {
        "total_queries": int,
        "raw_results": int,
        "after_deduplication": int,
        "final_candidates": int,
        "year_range": [min_year, max_year],
        "papers_with_abstract": int,
        "papers_with_doi": int
    },
    "status": "success" | "insufficient_results"
}
"""

import os
import json
import time
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# 0. 常量配置
# ============================================================

TOOL_VERSION = "2.0.0"

MIN_PAPERS = 40            # 为筛选30篇高相关论文保留至少10篇淘汰余量
TARGET_PAPERS = 50         # 实际目标50篇，显著高于作业要求的30篇候选
PAPERS_PER_QUERY = 10      # 每组检索10篇，便于去重后稳定达到40篇以上
MAX_RETRY = 3              # API 请求最大重试次数
RETRY_BACKOFF = 1.5        # 重试退避倍数
QUERY_INTERVAL = 1.0       # 请求间隔（秒），arXiv 建议至少 1 秒

# arXiv API（免费、无需 API Key、不限流）
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_SORT_BY = "relevance"         # relevance / lastUpdatedDate / submittedDate
ARXIV_SORT_ORDER = "descending"     # descending / ascending

# arXiv XML 命名空间
ARXIV_NAMESPACE = "http://arxiv.org/schemas/atom"

DEFAULT_KEYWORD_SYSTEM_PROMPT = (
    "You are an expert in academic literature retrieval. "
    "You excel at breaking down research topics into precise, "
    "searchable keyword combinations that cover all important "
    "dimensions of a topic."
)


# ============================================================
# 1. DeepSeek 客户端初始化
# ============================================================

def _init_deepseek_client() -> OpenAI:
    """初始化 DeepSeek 客户端（兼容 OpenAI SDK）。"""
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    if not api_key:
        raise ValueError("请在 .env 文件中配置 DEEPSEEK_API_KEY")

    return OpenAI(api_key=api_key, base_url=base_url), model


# ============================================================
# 2. LLM JSON 提取工具
# ============================================================

def extract_json_from_text(text: str) -> str:
    """
    从 LLM 返回的文本中稳健地提取 JSON 内容。
    支持 ```json ... ``` 包裹、纯文本中嵌入的 {} 对象等。
    """
    text = text.strip()

    # 去除 Markdown 代码块包裹
    code_block_patterns = [
        (r"```json\s*([\s\S]*?)\s*```", 1),
        (r"```\s*([\s\S]*?)\s*```", 1),
    ]
    for pattern, group in code_block_patterns:
        m = re.match(pattern, text)
        if m:
            text = m.group(group)
            break

    text = text.strip()

    # 直接尝试解析
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # 尝试匹配最外层大括号
    # 找到第一个 { 和最后一个 }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text


# ============================================================
# 3. 关键词生成 Prompt 模板
# ============================================================

def build_keyword_prompt(research_topic: str) -> str:
    """
    构造关键词生成的 prompt。
    重点：覆盖主题的多个侧面，确保每组关键词都有检索价值。
    """
    return f"""你是一名专业的学术文献检索专家。用户的研究主题是：

"{research_topic}"

请先把主题拆解为中英文概念词，再生成用于学术数据库检索的英文检索式（目标数据库为 arXiv，仅支持英文检索）。

你需要覆盖以下维度：
1. **核心概念** — 研究对象本身、它的核心定义
2. **技术/方法** — 涉及的关键技术、算法、理论框架
3. **作用机制** — 因果关系、影响路径、中介/调节变量
4. **结果变量** — 关注的效果、产出、影响
5. **应用场景/领域** — 具体行业、场景、人群
6. **研究方法** — 常用的研究设计、数据来源
7. **同义/近义表达** — 学术中常用的同义术语、缩写

要求：
- 生成 **8~10 组**英文检索式（不要超过 10 组）
- 每组 query 由 2~4 个关键词组成，使用空格连接
- 使用英文学术论文中常见的术语和表达
- 各组之间应该聚焦主题的不同侧面，避免高度重复
- 包含不同粒度的关键词组合（宽泛的 survey/review 类 + 具体的技术/应用类）
- **不要**添加解释性文字

严格按照以下 JSON 格式返回（只返回 JSON，不要其他内容）：

{{
    "concepts_zh": {{
        "core_concept": ["中文核心概念"],
        "method_technique": ["中文方法或技术"],
        "mechanism": ["中文机制或路径"],
        "outcome": ["中文结果变量"],
        "context": ["中文应用场景"],
        "synonyms": ["中文同义表达"]
    }},
    "concepts_en": {{
        "core_concept": ["core concept terms in English"],
        "method_technique": ["method/technique terms"],
        "mechanism": ["mechanism/pathway terms"],
        "outcome": ["outcome/effect terms"],
        "context": ["application/domain terms"],
        "synonyms": ["synonyms/abbreviations"]
    }},
    "queries": [
        {{"language": "English", "query": "keyword1 keyword2 keyword3"}},
        {{"language": "English", "query": "another keyword combination"}}
    ]
}}"""


# ============================================================
# 4. 检索增强的后备查询生成
# ============================================================

def build_remedial_keywords(
    research_topic: str,
    failed_queries: List[str]
) -> List[Dict[str, str]]:
    """
    如果前一轮检索结果不足，基于已失败的关键词方向，
    生成新的后备查询，确保覆盖未触及的维度。
    """
    # 从原主题中提取核心词（简单分词降级策略）
    words = research_topic.replace("，", ",").replace("、", ",").split(",")
    words = [w.strip() for w in words if len(w.strip()) >= 2]

    remedial = []
    for word in words:
        if word not in " ".join(failed_queries * 2):
            remedial.append({"language": "Chinese", "query": word})
        else:
            # 扩大范围
            remedial.append({"language": "English", "query": word + " survey review"})

    return remedial[:6]  # 最多 6 组后备查询


# ============================================================
# 5. RetrievalTool 主类
# ============================================================

class RetrievalTool:
    """
    论文检索工具。

    用法：
        tool = RetrievalTool()
        result = tool.run("大语言模型在心理健康中的应用")
        # result 是标准的 JSON 可序列化字典，可直接传给成员2
    """

    def __init__(
        self,
        target_papers: int = TARGET_PAPERS,
        papers_per_query: int = PAPERS_PER_QUERY,
        min_papers: int = MIN_PAPERS,
    ):
        self.target_papers = target_papers
        self.papers_per_query = papers_per_query
        self.min_papers = min_papers

        self.client, self.model = _init_deepseek_client()
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "LiteratureReviewAgent/2.0 (mailto:student@example.com)"
        })

    # --------------------------------------------------------
    # 5a. 生成检索关键词
    # --------------------------------------------------------

    def generate_keywords(self, topic: str) -> Dict[str, Any]:
        """使用 DeepSeek 生成多组中英文检索关键词。"""
        prompt = build_keyword_prompt(topic)

        print("  -> 正在调用 DeepSeek 生成关键词...")

        for attempt in range(MAX_RETRY):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": DEFAULT_KEYWORD_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                    max_tokens=2000,
                )
                content = response.choices[0].message.content
                break
            except Exception as e:
                print(f"  [WARN] DeepSeek API 调用失败 (尝试 {attempt+1}/{MAX_RETRY}): {e}")
                if attempt < MAX_RETRY - 1:
                    time.sleep(RETRY_BACKOFF ** attempt)
                else:
                    raise RuntimeError(f"DeepSeek API 在 {MAX_RETRY} 次尝试后仍然失败") from e

        # 提取并解析 JSON
        try:
            cleaned = extract_json_from_text(content)
            result = json.loads(cleaned)
        except json.JSONDecodeError:
            print("  [ERROR] DeepSeek 未返回有效 JSON，原始内容：")
            print(f"  {content[:500]}...")
            raise ValueError("DeepSeek 返回的内容无法解析为 JSON，请检查 API 或 prompt 配置")

        # 校验必要字段
        if "queries" not in result or not result["queries"]:
            raise ValueError("DeepSeek 返回的 JSON 缺少 queries 字段或为空")

        return result

    # --------------------------------------------------------
    # 5b. arXiv API 检索（带重试）
    # --------------------------------------------------------

    def search(self, query: str, limit: int | None = None) -> List[Dict[str, Any]]:
        """
        调用 arXiv API 检索论文（返回 Atom XML，解析为标准化字典列表）。
        内置：自动重试、超时控制。
        arXiv API 免费且通常不限流，但建议请求间隔 >= 1 秒。
        """
        if limit is None:
            limit = self.papers_per_query

        # 构造 arXiv 查询：将空格分隔的关键词转为 AND 查询
        terms = [t.strip() for t in query.split() if t.strip()]
        arxiv_query = " AND ".join(f"all:{t}" for t in terms)

        params = {
            "search_query": arxiv_query,
            "start": 0,
            "max_results": limit,
            "sortBy": ARXIV_SORT_BY,
            "sortOrder": ARXIV_SORT_ORDER,
        }

        for attempt in range(MAX_RETRY):
            try:
                response = self.session.get(
                    ARXIV_API_URL,
                    params=params,
                    timeout=30,
                )

                if response.status_code == 429:
                    wait = 10 * (attempt + 1)
                    print(f"  [WARN] arXiv 限流 (429)，等待 {wait} 秒...")
                    time.sleep(wait)
                    continue

                response.raise_for_status()
                return self._parse_arxiv_response(response.text, query)

            except requests.exceptions.Timeout:
                print(f"  [WARN] arXiv API 请求超时 (尝试 {attempt+1}/{MAX_RETRY})")
                if attempt < MAX_RETRY - 1:
                    time.sleep(RETRY_BACKOFF ** attempt)
            except requests.exceptions.RequestException as e:
                print(f"  [WARN] arXiv API 请求失败 (尝试 {attempt+1}/{MAX_RETRY}): {e}")
                if attempt < MAX_RETRY - 1:
                    time.sleep(RETRY_BACKOFF ** attempt)

        print(f"  [FAIL] 查询 '{query}' 在 {MAX_RETRY} 次尝试后仍失败，跳过")
        return []

    # --------------------------------------------------------
    # 5b-2. 解析 arXiv Atom XML 响应
    # --------------------------------------------------------

    @staticmethod
    def _parse_arxiv_response(xml_text: str, query: str) -> List[Dict[str, Any]]:
        """
        将 arXiv API 返回的 Atom XML 解析为标准化论文字典列表。

        arXiv XML 结构（简化）：
        <feed xmlns="http://www.w3.org/2005/Atom"
              xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2301.12345</id>
            <title>Paper Title</title>
            <author><name>Author Name</name></author>
            <summary>Abstract text...</summary>
            <published>2023-01-15T18:00:00Z</published>
            <arxiv:primary_category term="cs.AI"/>
            <link href="http://arxiv.org/abs/2301.12345" rel="alternate"/>
            <arxiv:doi>10.1234/example</arxiv:doi>
          </entry>
        </feed>
        """
        results = []
        root = ET.fromstring(xml_text)

        # 带命名空间的标签
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": ARXIV_NAMESPACE,
        }

        for entry in root.findall("atom:entry", ns):
            try:
                # --- paper_id ---
                id_url = entry.find("atom:id", ns)
                paper_id = id_url.text.strip() if id_url is not None else ""
                # 提取纯 arXiv ID（如 "2301.12345v2" -> "2301.12345"）
                if "/abs/" in paper_id:
                    paper_id = paper_id.split("/abs/")[-1]
                if paper_id.endswith("/"):
                    paper_id = paper_id[:-1]

                # --- title ---
                title_elem = entry.find("atom:title", ns)
                title = title_elem.text.strip() if title_elem is not None else ""

                # --- authors ---
                authors = []
                for author in entry.findall("atom:author", ns):
                    name_elem = author.find("atom:name", ns)
                    if name_elem is not None and name_elem.text:
                        authors.append(name_elem.text.strip())

                # --- year ---
                published = entry.find("atom:published", ns)
                year = None
                if published is not None and published.text:
                    # 格式: "2023-01-15T18:00:00Z"
                    try:
                        year = int(published.text[:4])
                    except (ValueError, IndexError):
                        pass

                # --- abstract ---
                summary = entry.find("atom:summary", ns)
                abstract = summary.text.strip() if summary is not None else ""
                # arXiv 摘要开头常有 "Abstract: " 或换行符，清理一下
                abstract = re.sub(r"\s+", " ", abstract).strip()

                # --- venue (用主分类代替) ---
                primary_cat = entry.find("arxiv:primary_category", ns)
                if primary_cat is not None:
                    venue = primary_cat.get("term", "")
                else:
                    venue = ""

                # --- doi ---
                doi_elem = entry.find("arxiv:doi", ns)
                doi = doi_elem.text.strip() if doi_elem is not None else None

                # --- url ---
                url = None
                for link in entry.findall("atom:link", ns):
                    if link.get("rel") == "alternate":
                        url = link.get("href")
                        break
                # 如果没有 alternate link，用 id 构造 URL
                if not url and paper_id:
                    url = f"https://arxiv.org/abs/{paper_id}"

                # --- citation_count (arXiv 不提供) ---
                citation_count = 0

                results.append({
                    "paper_id": paper_id,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "abstract": abstract,
                    "venue": venue,
                    "citation_count": citation_count,
                    "doi": doi,
                    "url": url,
                    "source": "arXiv",
                    "retrieved_by_query": query,
                })
            except Exception as e:
                print(f"  [WARN] 解析 arXiv entry 失败: {e}")
                continue

        return results

    # --------------------------------------------------------
    # 5c. 标题归一化（用于去重比较）
    # --------------------------------------------------------

    @staticmethod
    def _normalize_title(title: str) -> str:
        """去除标题中的标点、空格差异，用于精确去重比较。"""
        title = title.lower().strip()
        # 移除特殊字符，保留字母、数字、中文
        title = re.sub(r"[^a-z0-9一-鿿]+", " ", title)
        title = re.sub(r"\s+", " ", title)
        return title.strip()

    # --------------------------------------------------------
    # 5e. 去重
    # --------------------------------------------------------

    def deduplicate(self, papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        基于 paper_id -> DOI -> 归一化标题 三级去重。
        优先级递减：paper_id 匹配 > DOI 匹配 > 标题匹配。
        """
        seen_ids: set = set()
        seen_dois: set = set()
        seen_titles: set = set()

        unique = []
        duplicates = 0

        for paper in papers:
            paper_id = paper.get("paper_id")
            doi = (paper.get("doi") or "").lower().strip()
            title = self._normalize_title(paper.get("title", ""))

            # 三级检查
            if paper_id and paper_id in seen_ids:
                duplicates += 1
                continue
            if doi and doi in seen_dois:
                duplicates += 1
                continue
            if title and title in seen_titles:
                duplicates += 1
                continue

            # 记录唯一标识
            if paper_id:
                seen_ids.add(paper_id)
            if doi:
                seen_dois.add(doi)
            if title:
                seen_titles.add(title)

            unique.append(paper)

        if duplicates:
            print(f"  -> 去重：移除 {duplicates} 篇重复论文")

        return unique

    # --------------------------------------------------------
    # 5e. 排序
    # --------------------------------------------------------

    @staticmethod
    def rank(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        综合排序：时间新近度(50%) + 信息完整性(50%)。
        近五年内的论文在时效维度上差距很小，避免过度偏向最新文献。
        """
        current_year = datetime.now().year

        def score(paper: Dict[str, Any]) -> float:
            year = paper.get("year") or 0
            has_abstract = 1.0 if paper.get("abstract") else 0.0
            has_doi = 0.3 if paper.get("doi") else 0.0

            # 时间新近度（权重 50%）：五年内拉平差距
            age = current_year - year
            if age <= 0:
                recency = 1.0
            elif age <= 1:
                recency = 0.95
            elif age <= 3:
                recency = 0.90
            elif age <= 5:
                recency = 0.80
            elif age <= 10:
                recency = 0.55
            else:
                recency = 0.35

            # 信息完整性（权重 50%）：有摘要更关键
            completeness = has_abstract * 0.8 + has_doi

            return 0.5 * recency + 0.5 * completeness

        papers.sort(key=score, reverse=True)
        return papers

    # --------------------------------------------------------
    # 5g. 统计信息
    # --------------------------------------------------------

    @staticmethod
    def _compute_statistics(
        papers: List[Dict[str, Any]],
        raw_count: int,
        query_count: int,
        unique_count: int,
    ) -> Dict[str, Any]:
        """生成检索结果的统计摘要。"""
        years = [p["year"] for p in papers if p.get("year") is not None]
        abstracts_ok = sum(1 for p in papers if p.get("abstract"))
        dois_ok = sum(1 for p in papers if p.get("doi"))

        return {
            "total_queries": query_count,
            "raw_results": raw_count,
            "after_deduplication": unique_count,
            "final_candidates": len(papers),
            "year_range": [min(years), max(years)] if years else [None, None],
            "papers_with_abstract": abstracts_ok,
            "papers_with_doi": dois_ok,
        }

    # --------------------------------------------------------
    # 5h. 主入口：run()
    # --------------------------------------------------------

    def run(
        self,
        research_topic: str,
        additional_queries: Optional[List[str]] = None,
        supplement_only: bool = False,
    ) -> Dict[str, Any]:
        """
        执行完整的论文检索流程。

        参数：
            research_topic: 用户输入的研究主题（自然语言）

        返回：
            Dict: 标准化的 JSON 输出，可直接传给成员2的 Extraction Tool
        """
        timestamp = datetime.now(timezone.utc).isoformat()

        print("=" * 60)
        print("  Literature Review Agent — Retrieval Tool")
        print(f"  Version: {TOOL_VERSION}")
        print("=" * 60)
        print(f"\n  研究主题：{research_topic}")

        # --------------------------------------------------------
        # Step 1: 生成关键词
        # --------------------------------------------------------
        print("\n[Step 1/5] 生成检索关键词...")
        if supplement_only:
            if not additional_queries:
                raise ValueError("supplement_only=True 时必须提供 additional_queries")
            keyword_result = {
                "concepts_zh": {"supplementary_gap": [research_topic]},
                "concepts_en": {"supplementary_gap": list(additional_queries)},
                "queries": [
                    {"language": "English", "query": query, "source": "reflection"}
                    for query in additional_queries
                    if query and query.strip()
                ],
            }
        else:
            keyword_result = self.generate_keywords(research_topic)
            existing = {
                item.get("query", "").strip().lower()
                for item in keyword_result.get("queries", [])
            }
            for query in additional_queries or []:
                normalized = query.strip().lower()
                if normalized and normalized not in existing:
                    keyword_result.setdefault("queries", []).append(
                        {"language": "English", "query": query.strip(), "source": "reflection"}
                    )
                    existing.add(normalized)
        queries = keyword_result.get("queries", [])

        print(f"  [OK] 生成 {len(queries)} 组检索式：")
        for i, item in enumerate(queries, 1):
            lang = item.get("language", "?")
            q = item.get("query", "")
            print(f"    {i:>2}. [{lang}] {q}")

        # --------------------------------------------------------
        # Step 2: 批量检索
        # --------------------------------------------------------
        print(f"\n[Step 2/5] 调用 arXiv API 检索...")
        raw_papers: List[Dict[str, Any]] = []

        for i, item in enumerate(queries, 1):
            query = item.get("query")
            if not query:
                continue

            print(f"  [{i}/{len(queries)}] 检索: {query}")
            results = self.search(query)
            print(f"       -> 获取 {len(results)} 篇")

            raw_papers.extend(results)

            # 避免请求过快
            time.sleep(QUERY_INTERVAL)

        raw_count = len(raw_papers)
        print(f"\n  总共获取 {raw_count} 篇原始结果")

        # --------------------------------------------------------
        # Step 3: 去重
        # --------------------------------------------------------
        print(f"\n[Step 3/5] 去重...")
        unique_papers = self.deduplicate(raw_papers)
        unique_count = len(unique_papers)
        print(f"  -> 去重前: {raw_count} | 去重后: {unique_count}")

        # --------------------------------------------------------
        # Step 4: 不足时扩大检索
        # --------------------------------------------------------
        if unique_count < self.min_papers:
            print(f"\n  [WARN] 当前仅 {unique_count} 篇，不足最低要求 {self.min_papers} 篇")
            print("  -> 启动扩大检索...")

            # 方案 A：用原有关键词但增加每组的检索量
            for i, item in enumerate(queries, 1):
                if len(unique_papers) >= self.target_papers:
                    break

                query = item.get("query")
                if not query:
                    continue

                print(f"  [扩大] 检索: {query} (limit=20)")
                results = self.search(query, limit=20)
                print(f"         -> 获取 {len(results)} 篇")

                raw_papers.extend(results)

                time.sleep(QUERY_INTERVAL)
                unique_papers = self.deduplicate(raw_papers)

            # 方案 B：如果仍不足，直接用主题核心词作为后备查询
            if len(unique_papers) < self.min_papers:
                print(f"\n  [WARN] 仍不足（{len(unique_papers)} 篇），启用后备查询...")
                failed = [q.get("query", "") for q in queries]
                remedial_queries = build_remedial_keywords(research_topic, failed)

                for item in remedial_queries:
                    if len(unique_papers) >= self.target_papers:
                        break
                    q = item.get("query", "")
                    print(f"  [后备] 检索: {q}")
                    results = self.search(q, limit=15)
                    print(f"         -> 获取 {len(results)} 篇")
                    raw_papers.extend(results)
                    time.sleep(QUERY_INTERVAL)
                    unique_papers = self.deduplicate(raw_papers)

        # --------------------------------------------------------
        # Step 5: 排序 & 截断
        # --------------------------------------------------------
        print(f"\n[Step 4/5] 排序与截断...")
        unique_papers = self.rank(unique_papers)
        final_papers = unique_papers[: self.target_papers]

        # --------------------------------------------------------
        # Step 6: 组装输出
        # --------------------------------------------------------
        print(f"\n[Step 5/5] 组装输出...")
        statistics = self._compute_statistics(
            final_papers,
            raw_count=len(raw_papers),
            query_count=len(queries),
            unique_count=unique_count,
        )

        status = "success" if len(final_papers) >= self.min_papers else "insufficient_results"

        result = {
            "retrieval_metadata": {
                "research_topic": research_topic,
                "timestamp": timestamp,
                "tool_version": TOOL_VERSION,
            },
            "search_keywords": keyword_result,
            "papers": final_papers,
            "statistics": statistics,
            "status": status,
        }

        # ---- 摘要 ----
        print("\n" + "=" * 60)
        print("  检索摘要")
        print("=" * 60)
        print(f"  检索关键词组数：{statistics['total_queries']}")
        print(f"  原始结果数：    {statistics['raw_results']}")
        print(f"  去重后：        {statistics['after_deduplication']}")
        print(f"  最终候选：      {statistics['final_candidates']}")
        print(f"  有摘要的论文：  {statistics['papers_with_abstract']}")
        print(f"  有 DOI 的论文： {statistics['papers_with_doi']}")
        if statistics["year_range"][0]:
            print(f"  年份范围：      {statistics['year_range'][0]} – {statistics['year_range'][1]}")
        print(f"  状态：          {status}")
        print("=" * 60)

        return result

    # --------------------------------------------------------
    # 5i. 保存结果到文件
    # --------------------------------------------------------

    @staticmethod
    def save(result: Dict[str, Any], filepath: str = "retrieval_result.json") -> str:
        """
        将检索结果保存为 UTF-8 JSON 文件。

        参数：
            result: run() 返回的结果字典
            filepath: 保存路径

        返回：
            str: 实际保存的文件绝对路径
        """
        abs_path = os.path.abspath(filepath)
        with open(abs_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n  [OK] 结果已保存到: {abs_path}")
        return abs_path


# ============================================================
# 6. 便捷函数（供 LangChain Agent 直接调用）
# ============================================================

def retrieve_papers(
    research_topic: str,
    target_papers: int = TARGET_PAPERS,
    output_file: Optional[str] = "retrieval_result.json",
    additional_queries: Optional[List[str]] = None,
    supplement_only: bool = False,
) -> Dict[str, Any]:
    """
    便捷入口函数，供 LangChain Master Agent 或 CLI 调用。

    用法：
        from retrieval_tool import retrieve_papers
        result = retrieve_papers("大语言模型在心理健康中的应用")
        # result["papers"] 即是候选论文列表

    参数：
        research_topic: 研究主题
        target_papers:  目标论文数
        output_file:    输出 JSON 路径，None 则不写文件

    返回：
        标准 JSON 输出的字典
    """
    tool = RetrievalTool(target_papers=target_papers)
    result = tool.run(
        research_topic,
        additional_queries=additional_queries,
        supplement_only=supplement_only,
    )

    if output_file:
        tool.save(result, output_file)

    return result


# ============================================================
# 7. 命令行入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Literature Review Agent — Retrieval Tool"
    )
    parser.add_argument(
        "--topic", "-t",
        type=str,
        default=None,
        help="研究主题（自然语言）。不提供则进入交互式输入。"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="retrieval_result.json",
        help="输出 JSON 文件路径（默认 retrieval_result.json）"
    )
    parser.add_argument(
        "--target", "-n",
        type=int,
        default=TARGET_PAPERS,
        help=f"目标论文数（默认 {TARGET_PAPERS}）"
    )
    args = parser.parse_args()

    topic = args.topic or input("\n请输入你的研究主题：").strip()

    if not topic:
        print("研究主题不能为空！程序退出。")
        exit(1)

    result = retrieve_papers(
        research_topic=topic,
        target_papers=args.target,
        output_file=args.output,
    )

    print(f"\n  最终候选论文: {result['statistics']['final_candidates']} 篇")
    print(f"  运行状态:      {result['status']}")
    print(f"  输出文件:      {os.path.abspath(args.output)}")
