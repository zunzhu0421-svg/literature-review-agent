"""
论文分析模块 (Extraction Tool) — 成员2
基于LangChain封装，可被LangChain Agent调用

功能：
1. 接收成员1的检索结果
2. 使用DeepSeek对候选论文进行相关性评分
3. 按评分从高到低排序，保留前30篇
4. 对每篇论文提取结构化信息（含局限性识别和与主题关系）
5. 支持联网搜索补充论文信息
6. 返回统一JSON格式供成员3使用

输出字段：
- 基础信息：paper_id, title, authors, year, venue, citation_count, url, doi, abstract
- relevance: score, reason
- extraction: 
  - keywords: 关键词
  - research_question: 研究问题
  - methodology: 方法
  - key_findings: 主要发现
  - limitations: 局限性
  - relation_to_topic: 与本主题的关系（新增）

依赖安装：
pip install openai langchain langchain-core langchain-community pydantic
pip install tavily-python  # 可选，用于联网搜索
"""

import json
import re
import time
import os
from typing import List, Dict, Optional, Union, Any, Type
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# LangChain导入
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# ==================== 配置 ====================
CONFIG = {
    "target_count": 30,
    "max_abstract_length": 2000,
    "max_retry": 3,
    "parallel_workers": 3,
    "deepseek_model": "deepseek-chat",
    "temperature": 0.1,
    "enable_web_search": True,
    "search_limit": 2,
}

# ==================== Prompt模板 ====================

RELEVANCE_PROMPT_TEMPLATE = """
你是一个文献综述专家，需要对一篇论文与给定研究主题的相关性进行精确评分（0-1之间的浮点数）。

=== 研究主题 ===
{topic}

=== 论文信息 ===
标题：{title}
摘要：{abstract}
年份：{year}
引用数：{citation}

评分标准：
- 0.90-1.00：核心论文，直接研究该主题的核心问题
- 0.75-0.89：高度相关，研究该主题的重要子问题
- 0.60-0.74：中等相关，可作为背景或补充材料
- 0.40-0.59：边缘相关，仅部分涉及
- 0.00-0.39：不相关

请仅输出JSON：{{"score": 0.85, "reason": "判断理由"}}
"""

EXTRACTION_PROMPT_TEMPLATE = """
你是一个文献分析专家，请从以下论文摘要中提取结构化信息。

=== 研究主题 ===
{topic}

=== 论文信息 ===
标题：{title}
作者：{authors}
年份：{year}
摘要：{abstract}

请仔细阅读摘要，提取以下信息：

1. **keywords**: 3-5个关键词（英文）
2. **research_question**: 该论文试图解决的核心研究问题（中文，一句话）
3. **methodology**: 使用的技术路线/算法/方法（中文，50-100字）
4. **key_findings**: 核心结论，1-3条（中文，列表）
5. **limitations**: 作者提到的局限性或未解决的问题
   - 在摘要中寻找：limitation, challenge, future work, however, but, although, drawback, issue, remain, unsolved, open problem
   - 如果摘要中明确提到了局限性，请提取出来
   - 如果提到"future work"或"remains to be"，也属于局限性
   - 如果确实没有任何局限性信息，填写"未明确说明"
6. **relation_to_topic**: 这篇论文对综述的价值在哪里
   - 该论文为本综述提供了什么独特的贡献？
   - 是提供了核心理论/方法，还是补充了某个方面的证据？
   - 是填补了某个研究空白，还是提供了对比基准？
   - 请用中文简要说明（30-50字）

请输出JSON格式：
{{
    "keywords": ["keyword1", "keyword2", "keyword3"],
    "research_question": "研究问题（中文）",
    "methodology": "方法描述（中文）",
    "key_findings": ["发现1", "发现2"],
    "limitations": "局限性说明（中文，若无则填'未明确说明'）",
    "relation_to_topic": "该论文对综述的价值（中文）"
}}
"""

LIMITATION_EXTRACTION_PROMPT = """
请从以下论文摘要中提取局限性信息。

摘要：{abstract}

请回答：
1. 摘要中是否提到了该论文的局限性、不足、挑战或未来工作方向？
2. 如果提到了，具体是什么？

输出JSON格式：
{{
    "has_limitation": true/false,
    "limitation": "局限性描述"
}}
"""

RELATION_EXTRACTION_PROMPT = """
请根据以下论文信息，分析该论文对研究主题文献综述的价值。

=== 研究主题 ===
{topic}

=== 论文信息 ===
标题：{title}
摘要：{abstract}

请回答：这篇论文对本综述的价值在哪里？
- 提供了核心理论/方法？
- 补充了某个方面的证据？
- 填补了研究空白？
- 提供了对比基准？
- 代表了某一研究方向的代表性工作？

请用中文简要说明（30-50字），只输出价值说明，不要其他内容。
"""


# ==================== Pydantic Input Schema ====================

class ExtractionToolInput(BaseModel):
    """Extraction Tool的输入Schema"""
    retrieval_result: Union[str, Dict] = Field(
        description="成员1输出的检索结果，可以是JSON字符串或字典对象，包含papers列表和research_topic"
    )


# ==================== DeepSeek客户端 ====================

class DeepSeekClient:
    """DeepSeek API客户端"""

    def __init__(self, api_key: Optional[str] = None, model: str = "deepseek-chat", temperature: float = 0.1):
        self.model = model
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "请设置 DeepSeek API Key:\n"
                "  export DEEPSEEK_API_KEY='your-api-key'"
            )
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError("请安装 openai: pip install openai")
            self._client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepseek.com/v1"
            )
        return self._client

    def predict(self, prompt: str) -> str:
        """调用DeepSeek并返回响应文本"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content


# ==================== 联网搜索客户端 ====================

class WebSearchClient:
    """联网搜索客户端"""

    def __init__(self):
        self.search_engine = None
        self.search_type = "none"
        self._init_search_engine()

    def _init_search_engine(self):
        """初始化搜索引擎"""
        tavily_key = os.environ.get("TAVILY_API_KEY", "")
        if tavily_key:
            try:
                from tavily import TavilyClient
                self.search_engine = TavilyClient(api_key=tavily_key)
                self.search_type = "tavily"
                print("[WebSearch] 使用Tavily搜索引擎")
                return
            except ImportError:
                pass

        try:
            from duckduckgo_search import DDGS
            self.search_engine = DDGS()
            self.search_type = "duckduckgo"
            print("[WebSearch] 使用DuckDuckGo搜索引擎")
            return
        except ImportError:
            pass

        print("[WebSearch] ⚠️ 未找到搜索引擎，联网搜索功能不可用")
        self.search_engine = None

    def search_paper_info(self, title: str, limit: int = 2) -> Dict:
        """搜索论文的额外信息"""
        if self.search_engine is None:
            return {"error": "搜索引擎不可用"}

        try:
            query = f"{title} limitations challenges future work"

            if self.search_type == "tavily":
                results = self.search_engine.search(
                    query=query,
                    search_depth="basic",
                    max_results=limit,
                    include_answer=True
                )
                return {"success": True, "source": "tavily", "results": results}
            elif self.search_type == "duckduckgo":
                results = list(self.search_engine.text(query, max_results=limit))
                return {"success": True, "source": "duckduckgo", "results": results}
        except Exception as e:
            return {"error": str(e)}

        return {"error": "搜索失败"}


# ==================== 核心处理器 ====================

class ExtractionProcessor:
    """论文分析核心处理器"""

    def __init__(self, **kwargs):
        self.target_count = kwargs.get("target_count", 30)
        self.max_abstract_length = kwargs.get("max_abstract_length", 2000)
        self.max_retry = kwargs.get("max_retry", 3)
        self.parallel_workers = kwargs.get("parallel_workers", 3)
        self.deepseek_model = kwargs.get("deepseek_model", "deepseek-chat")
        self.temperature = kwargs.get("temperature", 0.1)
        self.enable_web_search = kwargs.get("enable_web_search", True)
        self.search_limit = kwargs.get("search_limit", 2)
        self._llm = None
        self._searcher = None
        self._topic = ""
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    @property
    def llm(self):
        if self._llm is None:
            self._llm = DeepSeekClient(
                model=self.deepseek_model,
                temperature=self.temperature
            )
        return self._llm

    @property
    def searcher(self):
        if self._searcher is None and self.enable_web_search:
            self._searcher = WebSearchClient()
        return self._searcher

    def _count_tokens(self, text: str) -> int:
        """粗略计算token数"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_chars = len(text) - chinese_chars
        return int(chinese_chars / 1.5 + english_chars / 4 + 10)

    def process(self, retrieval_result: Union[str, Dict]) -> Dict:
        """处理检索结果"""
        try:
            data = self._parse_input(retrieval_result)

            if isinstance(data, dict):
                self._topic = data.get("retrieval_metadata", {}).get("research_topic", "未知主题")
                papers = data.get("papers", [])
            else:
                return {"status": "error", "message": "无法解析输入数据", "papers": []}

            if not papers:
                return {"status": "error", "message": "未找到候选论文", "papers": []}

            print(f"[ExtractionTool] 研究主题: {self._topic}")
            print(f"[ExtractionTool] 候选论文: {len(papers)} 篇")
            if self.enable_web_search:
                print(f"[ExtractionTool] 联网搜索: 已启用")

            scored_papers = self._batch_relevance_scoring(papers)
            selected_papers = self._select_top_papers(scored_papers)
            extracted_papers = self._batch_extraction_with_all_fields(selected_papers)
            output = self._build_output(extracted_papers)

            print(f"\n[Token统计] 总共约: {self.token_usage['total_tokens']:,} tokens")

            return output

        except Exception as e:
            return {"status": "error", "message": f"论文分析失败: {str(e)}", "papers": []}

    def _parse_input(self, data):
        """解析各种输入格式"""
        if isinstance(data, str):
            if os.path.isfile(data):
                with open(data, "r", encoding="utf-8") as f:
                    return json.load(f)
            try:
                return json.loads(data)
            except:
                pass
        return data

    def _batch_relevance_scoring(self, papers: List[Dict]) -> List[Dict]:
        """批量相关性评分"""
        results = []
        total = len(papers)

        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            futures = {
                executor.submit(self._score_single_paper, paper, idx, total): paper
                for idx, paper in enumerate(papers, 1)
            }
            for future in as_completed(futures):
                paper, score_result = future.result()
                paper["_relevance"] = score_result
                results.append(paper)
                print(f"  📊 [{len(results)}/{total}] {paper['title'][:35]}... → {score_result['score']:.3f}")

        results.sort(key=lambda x: x["_relevance"]["score"], reverse=True)
        return results

    def _score_single_paper(self, paper: Dict, idx: int, total: int) -> tuple:
        """对单篇论文进行相关性评分"""
        title = paper.get("title", "未知标题")
        abstract = paper.get("abstract", "")[:self.max_abstract_length]
        year = paper.get("year", "未知")
        citation = paper.get("citation_count", 0)

        prompt = RELEVANCE_PROMPT_TEMPLATE.format(
            topic=self._topic,
            title=title,
            abstract=abstract,
            year=year,
            citation=citation
        )

        self.token_usage["prompt_tokens"] += self._count_tokens(prompt)

        for attempt in range(self.max_retry):
            try:
                response = self.llm.predict(prompt)
                self.token_usage["completion_tokens"] += self._count_tokens(response)
                score_data = self._parse_json_response(response)

                if "score" in score_data:
                    score = max(0.0, min(1.0, float(score_data["score"])))
                    return paper, {
                        "score": round(score, 3),
                        "reason": score_data.get("reason", "未提供理由")
                    }
            except Exception as e:
                print(f"  ⚠️ 评分失败 [{idx}/{total}] 尝试 {attempt + 1}: {e}")
                if attempt < self.max_retry - 1:
                    time.sleep(0.5)
                else:
                    raise RuntimeError(f"论文 '{title[:30]}...' 评分失败")

        raise RuntimeError(f"论文 '{title[:30]}...' 评分失败")

    def _select_top_papers(self, scored_papers: List[Dict]) -> List[Dict]:
        """按评分排序，直接取前N篇"""
        if len(scored_papers) < self.target_count:
            print(f"⚠️ 候选论文仅 {len(scored_papers)} 篇，少于目标 {self.target_count} 篇")
            return scored_papers

        selected = scored_papers[:self.target_count]
        scores = [p["_relevance"]["score"] for p in selected]
        print(f"  📊 Top-{self.target_count} 分数范围: {scores[-1]:.3f} ~ {scores[0]:.3f}")
        return selected

    def _batch_extraction_with_all_fields(self, papers: List[Dict]) -> List[Dict]:
        """批量结构化信息抽取（包含所有字段）"""
        results = []
        total = len(papers)

        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            futures = {
                executor.submit(self._extract_single_with_all_fields, paper, idx, total): paper
                for idx, paper in enumerate(papers, 1)
            }
            for future in as_completed(futures):
                extracted = future.result()
                results.append(extracted)
                relation = extracted['extraction']['relation_to_topic'][:30] + "..." if len(
                    extracted['extraction']['relation_to_topic']) > 30 else extracted['extraction']['relation_to_topic']
                print(f"  📝 [{len(results)}/{total}] {extracted['title'][:30]}... → 关系: {relation}")

        results.sort(key=lambda x: x["relevance"]["score"], reverse=True)
        return results

    def _extract_single_with_all_fields(self, paper: Dict, idx: int, total: int) -> Dict:
        """对单篇论文进行结构化信息抽取（包含所有字段）"""
        title = paper.get("title", "未知标题")
        authors = ", ".join(paper.get("authors", []))
        year = paper.get("year", "未知")
        abstract = paper.get("abstract", "")[:self.max_abstract_length]

        # Step 1: 主提取（包含所有字段）
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            topic=self._topic,
            title=title,
            authors=authors,
            year=year,
            abstract=abstract
        )

        self.token_usage["prompt_tokens"] += self._count_tokens(prompt)

        extract_data = None
        for attempt in range(self.max_retry):
            try:
                response = self.llm.predict(prompt)
                self.token_usage["completion_tokens"] += self._count_tokens(response)
                extract_data = self._parse_json_response(response)
                extract_data = self._validate_extraction(extract_data)
                break
            except Exception as e:
                print(f"  ⚠️ 主抽取失败 [{idx}/{total}] 尝试 {attempt + 1}: {e}")
                if attempt < self.max_retry - 1:
                    time.sleep(0.5)

        if extract_data is None:
            raise RuntimeError(f"论文 '{title[:30]}...' 抽取失败")

        # Step 2: 如果局限性是"未明确说明"，尝试精细提取
        limitation = extract_data.get("limitations", "")
        if "未明确说明" in limitation:
            refined_limitation = self._extract_limitation_from_abstract(abstract)
            if refined_limitation and "未明确说明" not in refined_limitation:
                extract_data["limitations"] = refined_limitation

        # Step 3: 如果仍然没有局限性信息且启用联网搜索
        if extract_data.get("limitations") == "未明确说明" and self.enable_web_search:
            searcher = self.searcher
            if searcher and searcher.search_engine is not None:
                search_result = searcher.search_paper_info(title, self.search_limit)
                if search_result.get("success"):
                    web_limitation = self._extract_limitation_from_search(search_result)
                    if web_limitation:
                        extract_data["limitations"] = web_limitation

        # Step 4: 如果关系字段不够详细，尝试补充
        relation = extract_data.get("relation_to_topic", "")
        if len(relation) < 15 or relation == "该论文对综述的价值（中文）":
            refined_relation = self._extract_relation_to_topic(abstract, title)
            if refined_relation and len(refined_relation) > 10:
                extract_data["relation_to_topic"] = refined_relation

        return {
            "paper_id": paper.get("paper_id", ""),
            "title": title,
            "authors": paper.get("authors", []),
            "year": paper.get("year", 0),
            "venue": paper.get("venue", ""),
            "citation_count": paper.get("citation_count", 0),
            "url": paper.get("url", ""),
            "doi": paper.get("doi", ""),
            "abstract": paper.get("abstract", "")[:200] + "...",
            "retrieved_by_query": paper.get("retrieved_by_query", ""),
            "relevance": paper.get("_relevance", {"score": 0.0, "reason": "未知"}),
            "extraction": {
                "keywords": extract_data.get("keywords", []),
                "research_question": extract_data.get("research_question", ""),
                "methodology": extract_data.get("methodology", ""),
                "key_findings": extract_data.get("key_findings", []),
                "limitations": extract_data.get("limitations", "未明确说明"),
                "relation_to_topic": extract_data.get("relation_to_topic", "该论文为本综述提供了相关的研究内容")
            },
            "metadata": {
                "extraction_timestamp": datetime.now().isoformat(),
                "extraction_source": "abstract",
                "web_search_used": self.enable_web_search
            }
        }

    def _extract_limitation_from_abstract(self, abstract: str) -> str:
        """从摘要中精细提取局限性信息"""
        prompt = LIMITATION_EXTRACTION_PROMPT.format(abstract=abstract)
        self.token_usage["prompt_tokens"] += self._count_tokens(prompt)

        try:
            response = self.llm.predict(prompt)
            self.token_usage["completion_tokens"] += self._count_tokens(response)
            data = self._parse_json_response(response)
            if data.get("has_limitation") and data.get("limitation"):
                return data["limitation"]
        except Exception as e:
            print(f"  ⚠️ 局限性提取失败: {e}")

        # 规则匹配兜底
        limitation_patterns = [
            (r'limitation[s]?', 'limitations'),
            (r'challenge[s]?', 'challenges'),
            (r'future work', 'future work'),
            (r'however', 'however'),
            (r'drawback[s]?', 'drawbacks'),
            (r'remain[s]?', 'remains'),
            (r'unsolved', 'unsolved'),
            (r'open problem', 'open problem')
        ]

        for pattern, label in limitation_patterns:
            matches = list(re.finditer(pattern, abstract, re.IGNORECASE))
            for match in matches[:1]:
                start = max(0, match.start() - 30)
                end = min(len(abstract), match.end() + 80)
                context = abstract[start:end].strip()
                return f"{label}: {context}"

        return ""

    def _extract_limitation_from_search(self, search_result: Dict) -> str:
        """从联网搜索结果中提取局限性信息"""
        try:
            results = search_result.get("results", [])
            if not results:
                return ""

            texts = []
            if search_result.get("source") == "tavily":
                for r in results:
                    if isinstance(r, dict):
                        texts.append(r.get("content", ""))
            else:
                for r in results:
                    if isinstance(r, dict):
                        texts.append(r.get("body", ""))

            combined_text = " ".join(texts[:2])
            if len(combined_text) < 50:
                return ""

            prompt = f"""
请从以下关于论文的搜索结果中提取局限性、挑战或未来工作方向：

搜索结果：{combined_text[:1500]}

如果找到了局限性相关信息，请提取出来（中文，不超过100字）。
如果没有找到，请输出"未找到"。

只输出局限性描述，不要其他内容。
"""
            self.token_usage["prompt_tokens"] += self._count_tokens(prompt)
            response = self.llm.predict(prompt)
            self.token_usage["completion_tokens"] += self._count_tokens(response)

            limitation = response.strip().strip('"')
            if limitation and "未找到" not in limitation:
                return limitation[:200]
        except Exception as e:
            print(f"  ⚠️ 从搜索结果提取局限性失败: {e}")

        return ""

    def _extract_relation_to_topic(self, abstract: str, title: str) -> str:
        """提取论文与主题的关系（对综述的价值）"""
        prompt = RELATION_EXTRACTION_PROMPT.format(
            topic=self._topic,
            title=title,
            abstract=abstract
        )
        self.token_usage["prompt_tokens"] += self._count_tokens(prompt)

        try:
            # 不使用JSON格式，直接获取文本
            response = self.llm.client.chat.completions.create(
                model=self.deepseek_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature
            )
            relation = response.choices[0].message.content.strip()
            self.token_usage["completion_tokens"] += self._count_tokens(relation)
            if len(relation) > 10:
                return relation[:100]
        except Exception as e:
            print(f"  ⚠️ 关系提取失败: {e}")

        # 如果提取失败，基于摘要生成简单的关系描述
        return f"该论文研究了{self._topic}中的相关问题，为综述提供了{title[:20]}方面的研究内容"

    def _parse_json_response(self, response: str) -> Dict:
        """解析LLM返回的JSON"""
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            response = json_match.group()
        return json.loads(response)

    def _validate_extraction(self, data: Dict) -> Dict:
        """验证并补全提取字段"""
        defaults = {
            "keywords": ["UAV", "path planning"],
            "research_question": "未明确说明",
            "methodology": "未明确说明",
            "key_findings": ["未明确说明"],
            "limitations": "未明确说明",
            "relation_to_topic": "该论文为本综述提供了相关的研究内容"
        }
        for key, default in defaults.items():
            if key not in data or not data[key]:
                data[key] = default
            elif key == "keywords" and isinstance(data[key], list) and not data[key]:
                data[key] = default
            elif key == "key_findings" and isinstance(data[key], list) and not data[key]:
                data[key] = default
        return data

    def _build_output(self, extracted_papers: List[Dict]) -> Dict:
        """构建最终输出"""
        papers_with_limitations = sum(
            1 for p in extracted_papers
            if p["extraction"]["limitations"] and "未明确说明" not in p["extraction"]["limitations"]
        )
        papers_with_relation = sum(
            1 for p in extracted_papers
            if p["extraction"]["relation_to_topic"] and
            "相关的研究内容" not in p["extraction"]["relation_to_topic"] and
            len(p["extraction"]["relation_to_topic"]) > 10
        )

        return {
            "status": "success",
            "metadata": {
                "research_topic": self._topic,
                "extraction_timestamp": datetime.now().isoformat(),
                "total_papers": len(extracted_papers),
                "extraction_source": "abstract",
                "model": self.deepseek_model,
                "tool_version": "2.0.3",
                "web_search_enabled": self.enable_web_search
            },
            "papers": extracted_papers,
            "statistics": {
                "average_relevance": sum(p["relevance"]["score"] for p in extracted_papers) / len(
                    extracted_papers) if extracted_papers else 0,
                "max_relevance": max((p["relevance"]["score"] for p in extracted_papers), default=0),
                "min_relevance": min((p["relevance"]["score"] for p in extracted_papers), default=0),
                "limitations_extracted": papers_with_limitations,
                "relation_extracted": papers_with_relation,
                "total_papers": len(extracted_papers)
            }
        }


# ==================== LangChain Tool封装 ====================

class ExtractionTool(BaseTool):
    """论文筛选与信息抽取工具（LangChain Tool）"""

    name: str = "ExtractionTool"
    description: str = """
    对候选论文进行相关性筛选和结构化信息抽取。

    输入：成员1输出的检索结果（JSON字符串或字典），包含：
    - papers: 候选论文列表
    - retrieval_metadata.research_topic: 研究主题

    输出：筛选后的30篇高相关论文的结构化信息（JSON字符串），包含：
    - 基础信息：标题、作者、年份、关键词
    - 研究问题
    - 方法
    - 主要发现（1-3条）
    - 局限性（若无则填"未明确说明"）
    - 与本主题的关系：该论文对综述的价值所在（新增）

    工作流程：
    1. 使用DeepSeek对每篇论文进行相关性评分（0-1）
    2. 按评分从高到低排序，保留前30篇，并保存分数与筛选理由
    3. 对每篇论文提取结构化信息，特别关注局限性识别和主题关系
    4. 支持联网搜索补充论文信息
    5. 返回统一JSON格式
    """

    args_schema: Type[BaseModel] = ExtractionToolInput

    # 配置参数
    target_count: int = Field(default=30, description="最终保留的论文数量")
    max_abstract_length: int = Field(default=2000, description="摘要最大长度")
    max_retry: int = Field(default=3, description="LLM调用重试次数")
    parallel_workers: int = Field(default=3, description="并行处理线程数")
    deepseek_model: str = Field(default="deepseek-chat", description="DeepSeek模型名称")
    temperature: float = Field(default=0.1, description="LLM温度参数")
    enable_web_search: bool = Field(default=True, description="是否启用联网搜索")
    search_limit: int = Field(default=2, description="联网搜索返回结果数")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._processor = None

    @property
    def processor(self) -> ExtractionProcessor:
        """延迟初始化处理器"""
        if self._processor is None:
            self._processor = ExtractionProcessor(
                target_count=self.target_count,
                max_abstract_length=self.max_abstract_length,
                max_retry=self.max_retry,
                parallel_workers=self.parallel_workers,
                deepseek_model=self.deepseek_model,
                temperature=self.temperature,
                enable_web_search=self.enable_web_search,
                search_limit=self.search_limit
            )
        return self._processor

    def _run(
            self,
            retrieval_result: Union[str, Dict],
            run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """
        执行论文筛选与信息抽取

        Args:
            retrieval_result: 成员1的检索结果（JSON字符串或字典）
            run_manager: 回调管理器（LangChain内部使用）

        Returns:
            JSON字符串，包含筛选后的30篇结构化论文
        """
        try:
            result = self.processor.process(retrieval_result)
            return json.dumps(result, indent=2, ensure_ascii=False)
        except Exception as e:
            return json.dumps({
                "status": "error",
                "message": f"论文分析失败: {str(e)}",
                "papers": []
            }, indent=2, ensure_ascii=False)

    async def _arun(
            self,
            retrieval_result: Union[str, Dict],
            run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """异步执行（暂不支持）"""
        raise NotImplementedError("ExtractionTool 暂不支持异步调用")


# ==================== 主函数 ====================

def main():
    """独立运行入口"""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("=" * 60)
        print("⚠️  请先设置 DeepSeek API Key")
        print("=" * 60)
        print("\n  export DEEPSEEK_API_KEY='your-api-key'")
        print("  python extraction_tool.py")
        return

    # os.environ["TAVILY_API_KEY"] = "your-tavily-api-key"

    tool = ExtractionTool(
        target_count=30,
        enable_web_search=True,
        search_limit=2
    )

    input_file = "retrieval_result.json"
    if not os.path.exists(input_file):
        print(f"❌ 错误: 未找到输入文件 {input_file}")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        retrieval_data = json.load(f)

    print("=" * 60)
    print("【成员2】ExtractionTool (LangChain Tool)")
    print("=" * 60)

    result_str = tool._run(retrieval_data)
    result = json.loads(result_str)

    if result.get("status") == "error":
        print(f"❌ 处理失败: {result.get('message')}")
        return

    output_file = "extracted_papers.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    papers = result.get("papers", [])
    stats = result.get("statistics", {})

    print("\n" + "=" * 60)
    print("✅ 处理完成！")
    print("=" * 60)
    print(f"📄 输出文件: {output_file}")
    print(f"📊 保留论文: {len(papers)} 篇")
    print(f"📈 平均相关性: {stats.get('average_relevance', 0):.3f}")
    print(f"📋 提取到局限性: {stats.get('limitations_extracted', 0)}/{len(papers)} 篇")
    print(f"📋 提取到主题关系: {stats.get('relation_extracted', 0)}/{len(papers)} 篇")

    print("\n📋 提取示例:")
    for i, p in enumerate(papers[:2], 1):
        print(f"\n  {i}. {p['title'][:50]}...")
        print(f"     研究问题: {p['extraction']['research_question'][:40]}...")
        print(f"     局限性: {p['extraction']['limitations'][:50]}...")
        print(f"     与主题关系: {p['extraction']['relation_to_topic'][:50]}...")


if __name__ == "__main__":
    main()
