# 文献综述智能体（最终提交版）

本项目接收一个研究主题，依次完成关键词生成、arXiv论文检索、相关性筛选、结构化信息抽取、主题组织、论文关系分析、综述生成以及覆盖反思。项目提供两种运行方式：

- **实时模式**：面向任意新主题，使用 arXiv 和 DeepSeek API。
- **离线验收模式**：无需 API Key，生成两套可重复的完整示例，用于核验数据接口和作业硬性指标。

## 一、目录结构

```text
project/
├── main.py                  # 实时模式入口
├── master_agent.py          # 五阶段工作流和补充检索闭环
├── retrieval_tool.py        # 关键词生成、arXiv检索、去重
├── extraction_tool.py       # 相关性评分和结构化抽取
├── topic_tool.py            # 3-6个主题、归类理由、论文关系
├── review_tool.py           # 综述、引用、反思
├── offline_demo.py          # 无密钥双主题演示生成器
├── acceptance_check.py      # 提交包硬性验收
├── demo_data/               # 演示检索数据
├── results/                 # 两个主题的完整输出
├── requirements.txt
└── .env.example
```

## 二、快速验收（无需API Key）

项目已附带生成好的 `results/`。教师或助教可重新生成并验收：

```bash
python offline_demo.py --topic all
python acceptance_check.py
```

通过时输出：

```text
PASS: source, two complete runs, hard constraints, closed loop, references, and secret scan
```

离线模式使用真实论文元数据构成的演示目录：无人机主题使用项目已有的真实 arXiv 检索结果；医学影像主题使用真实代表性论文的整理目录。医学影像演示中的短摘要为便于复现而写的概括，不冒充论文原摘要。离线模式用于验证工作流、接口和输出结构，任意新主题应使用实时模式。

## 三、实时运行任意新主题

建议 Python 3.10 或更高版本。

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

复制配置模板并填写自己的 DeepSeek Key：

```bash
cp .env.example .env
```

运行：

```bash
python main.py "你的研究主题"
```

结果写入 `results/`。实时流程会把候选论文、筛选论文、主题结构、引用、反思结果和补充检索历史一并写入 JSON。

## 四、五项核心能力与约束

1. **论文检索**：LLM先生成多个中英文概念词，再生成8-10组英文arXiv检索式；候选论文不足40篇时流程失败，以便为30篇入选文献保留筛选余量。
2. **筛选与抽取**：对全部候选论文进行连续相关性评分并保存理由，固定保留前30篇；抽取研究问题、方法、发现、局限性和主题价值。
3. **主题组织**：必须返回3-6个主题；每篇论文包含归类理由，并分析演进、方法改进、对比、互补或应用扩展关系。
4. **综述生成**：按主题综合讨论，使用 `[ref_001]` 等引用标记并生成完整参考文献列表。
5. **反思与补充**：若发现覆盖缺口，反思模块生成英文补充关键词；检索模块仅使用这些关键词定向检索，去重后重新完成分析、主题组织、关系分析和综述生成，最多两轮。

## 五、附带运行结果

| 主题 | 候选论文 | 筛选论文 | 主题数 | 关系数 | 补充轮次 |
|---|---:|---:|---:|---:|---:|
| 无人机路径规划 | 40 | 30 | 5 | 25 | 0 |
| 深度学习在医学影像中的应用 | 45 | 30 | 5 | 25 | 1 |

医学影像示例在初始主题组织后发现“学习式医学影像配准”的Transformer与跨模态证据不足，使用两组定向关键词完成一轮补充检索，并新增三篇唯一论文后重新生成综述。完整过程记录在 `supplementary_history`。

## 六、主要输出文件

每个演示主题包含：

- `*_complete.json`：候选论文、筛选论文、结构化抽取、主题归类、论文关系、综述、参考文献和补充历史；
- `*_review.md`：便于阅读的完整综述与参考文献；
- `*_stats.json`：报告使用的验收统计。

## 七、配置说明

- `DEEPSEEK_API_KEY`：必填，仅用于实时模式；
- `DEEPSEEK_BASE_URL`：默认 `https://api.deepseek.com`；
- `DEEPSEEK_MODEL`：默认 `deepseek-chat`；
- `TAVILY_API_KEY`：可选，仅用于补充论文局限性信息。

项目中不包含真实 API Key，不提交 `.env`，也不包含虚拟环境或缓存目录。

## 八、已知限制

- arXiv 不提供引用次数，`citation_count` 在仅使用 arXiv 时为0；报告和输出中明确保留这一限制。
- 基于摘要的信息抽取不能替代全文精读，尤其是作者未在摘要中报告的局限性。
- LLM 输出具有随机性，因此实时模式对数量和结构设置了硬性验收，并保留完整中间结果便于复核。
- 系统输出是文献综述初稿，正式学术使用前仍需人工核验论文内容与引用。
