from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import json
import os


# 加载环境变量
load_dotenv()


# 延迟初始化LLM（避免导入时就需要API Key）
_llm = None

def _get_llm():
    global _llm
    if _llm is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请在 .env 文件中配置 DEEPSEEK_API_KEY")
        _llm = ChatOpenAI(
            model="deepseek-chat",
            temperature=0,
            base_url="https://api.deepseek.com",
            api_key=api_key
        )
    return _llm



# =====================================================
# 功能1：主题发现
# =====================================================


def topic_discovery(papers):
    """
    输入:
    功能2输出的结构化论文JSON


    输出:
    主题体系JSON

    {
        topics:[
            {
            topic_name:"",
            description:"",
            papers:[
                {
                paper_id:"",
                reason:""
                }
            ]
            }
        ]
    }

    """



    # -------------------------
    # 1. 整理论文信息
    # -------------------------

    paper_text=""


    for paper in papers:


        paper_text += f"""

====================
{paper['id']}
====================


【基础信息】

标题：
{paper['title']}


作者：
{paper['author']}


年份：
{paper['year']}


关键词：
{paper['keywords']}



【研究问题】

{paper['problem']}



【研究方法】

{paper['method']}



【主要发现】

{paper['findings']}



【局限性】

{paper['limitations']}

"""



    # -------------------------
    # 2. Prompt
    # -------------------------


    prompt=f"""

你是一名专业文献综述专家。


请根据论文集合完成主题发现。


要求：

1. 提炼3-6个研究主题

2. 将每篇论文归入对应主题

3. 输出论文归类依据

归类依据必须结合：

-关键词
-研究问题
-研究方法
-主要发现


请严格输出JSON。


格式：


{{
"topics":[

{{
"topic_name":"",
"description":"",

"papers":[

{{
"paper_id":"",
"reason":""
}}

]

}}

]

}}



论文集合：

{paper_text}


"""


    # -------------------------
    # 3. 调用LLM
    # -------------------------


    response=_get_llm().invoke(prompt)



    # -------------------------
    # 4. JSON解析
    # -------------------------


    result_text=response.content


    result_text=result_text.replace(
        "```json",
        ""
    )

    result_text=result_text.replace(
        "```",
        ""
    )


    result_text=result_text.strip()



    try:

        result_json=json.loads(result_text)


    except:


        result_json={
            "error":"LLM返回格式错误",
            "raw_output":result_text
        }


    return result_json





# =====================================================
# 功能2：主题内部论文关系分析
# =====================================================


def paper_relation_analysis(topic,papers):

    """
    输入:

    topic:
    当前主题


    papers:
    当前主题下论文列表


    输出:

    论文关系JSON

    """



    # -------------------------
    # 1. 整理论文
    # -------------------------


    paper_text=""


    for paper in papers:


        paper_text += f"""

====================
{paper['id']}
====================


标题：

{paper['title']}


年份：

{paper['year']}


关键词：

{paper['keywords']}


研究问题：

{paper['problem']}


研究方法：

{paper['method']}


主要发现：

{paper['findings']}


局限性：

{paper['limitations']}


"""



    # -------------------------
    # 2. Prompt
    # -------------------------


    prompt=f"""

你是一名文献综述专家。


当前主题：

{topic}



请分析该主题内部论文之间的关系。


关系类型只能选择：

1. 演进

2. 方法改进

3. 对比

4. 互补

5. 应用扩展



判断规则：


演进：

后续研究在已有研究基础上发展。


方法改进：

研究问题类似，但采用更加先进的方法。


对比：

研究目标类似，但技术路线不同。


互补：

研究关注不同环节，可以组合形成完整方案。


应用扩展：

相同方法迁移到新的应用场景。



如果没有明显关系，不要强行判断。



输出JSON：


{{
"paper_relations":[

{{
"source":"",
"target":"",
"relation_type":"",
"description":""
}}

]

}}



论文：

{paper_text}


"""


    # -------------------------
    # 3. 调用LLM
    # -------------------------


    response=_get_llm().invoke(prompt)



    # -------------------------
    # 4. JSON解析
    # -------------------------


    result_text=response.content


    result_text=result_text.replace(
        "```json",
        ""
    )

    result_text=result_text.replace(
        "```",
        ""
    )


    result_text=result_text.strip()



    try:

        result_json=json.loads(result_text)


    except:


        result_json={
            "error":"LLM返回格式错误",
            "raw_output":result_text
        }



    return result_json