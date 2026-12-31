# 研报对读 · 多文档问答 Agent

**松屿科技和青原电子，2025 年第二季度谁的营业收入更高？** 前者写的是“营收 28,500 万元”，后者写的是“营业收入为 2.60 亿元”。松屿的同一份报告还有目标值、预测值和同比增幅。系统需要找齐两份原文，确认口径，再算出差额 **2,500 万元**。

[运行示例](#本机运行) · [7 份虚构材料](examples/reports.md) · [32 道回归题与实测结果](benchmark/README.md) · [股票 Agent 与 MCP 接入](docs/integration.md)

![研报对读工作台，左侧对比结论与数值，右侧逐项展示原文](docs/workbench.png)

## 本机运行

Python 3.10 及以上即可运行轻量版。无需模型、账号或 API Key。

```bash
python3 -m evidence
python3 -m evidence ask "青原电子和海岳制造 2025Q2 毛利率相差多少？"
python3 -m evidence ask "白榕软件 2025Q2 营收" --json
python3 -m evidence serve --open
```

网页只监听本机。点段号定位原文，展开检索过程查看每一步的查询和分数。“查看与编辑材料”可以临时替换文档，刷新后恢复。试着把青原电子的 2.60 亿元改成 3 亿元，再查询一次。终端按 Ctrl+C 停止。macOS 可双击 `start.command`。

### 启用 BGE 向量和 LangGraph

在 Python 3.12 下验证。安装依赖和下载模型需要联网，问答和评测均可离线运行。下载器只请求固定版本的两个文件并比对 SHA-256。模型保存在忽略目录，约 24 MB。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m evidence download
python -m evidence serve --graph --model local/bge --open
```

## 每个数字如何找到原文

1. [拆问题](evidence/records.py)　按文档主体、期间和指标生成任务。每次最多 5 项。支持季度、上半年和全年，区分营收、归母净利润、毛利率、经营现金流净额和研发费用。
2. [逐篇检索](evidence/search.py)　按文档分别排序 BM25 和向量余弦分数，用 RRF 融合。轻量版用归一化字符向量，模型版用中文 BGE。每篇先取两段，避免一份长报告占满候选。
3. [跨文档重排](evidence/pairs.json)　用独立构造的正负段落对训练小型线性排序器。主体、期间、指标、预测措辞、增长措辞和单位构成六个特征。排序分数另加向量和 RRF 信号。这里的重排器不调用大模型。
4. [按需补检](evidence/agent.py)　只给前五条中没有合规事实的子问题追加一次查询。将季度和指标改写为中文别名，同时保留原查询，按期间筛选后每篇最多取六段。各子任务轮流提交候选，去重后共同使用五段上下文。
5. [核验与作答](evidence/agent.py)　逐段重读主体、时间、指标、数值和单位。用 Decimal 换算人民币，毛利率的差额按百分点输出。遇到可解析的冲突，额外列出冲突来源并停止计算。全库冲突索引只能否决，不会替检索补答案。结论由确定性模板生成，可通过 MCP 交给外部智能体使用。

## 换成自己的材料

按下方格式写一份 UTF-8 Markdown 文件。标题首列是唯一文档 ID。正文每行一段，表格每个数据行一段，表头与数据行一起展示。段号从 1 开始，按当前文件顺序计算。

```markdown
# AA | 岚山实业 | 经营季报
2025Q2 营业收入为 1.2 亿元，归母净利润为 560 万元。

# BB | 远林科技 | 披露数据
| 报告期 | 营收（万元） | 归母净利润（万元） |
| --- | ---: | ---: |
| 2025Q2 | 9,000 | 480 |
```

```bash
python3 -m evidence ask "岚山实业和远林科技 2025Q2 营业收入" --docs local/reports.md
python3 -m evidence eval
python3 -m unittest -v
```

## 适用范围

这是独立实现的公开练习项目，收录的公司、研报、问题和训练样本均为虚构。仅支持明确标注主体、期间、指标和单位的受限句式。一个文档对应一个主体。请先将 PDF 或扫描件整理成示例格式，金额用元、万元或亿元。系统不会自动识别重述版本、审计口径和币种汇率。无法对齐时应回查原件。检索与引用分数只反映当前回归集，不能用于推算真实业务效果。

开源依赖包括 [LangGraph](https://github.com/langchain-ai/langgraph)、[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)、[ONNX Runtime](https://github.com/microsoft/onnxruntime) 和 [Tokenizers](https://github.com/huggingface/tokenizers)。向量模型来自 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)，使用 [Xenova 的固定版本 ONNX 转换](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)。

原有[书屋简报示例](reports.md)与[测试](test_rag.py)仍可用 `python3 rag.py` 和 `python3 -m unittest test_rag` 运行。
