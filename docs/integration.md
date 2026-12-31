# 让外部 Agent 读取研报依据

## 接入 LangGraph 股票分析流程

父图使用 `data` 和 `metadata` 两个带字典合并器的字段。节点只返回增量。可以和基本面分析并行，汇总节点等待所有需要的分支结束。若原问题同时包含估值、走势等任务，请把具体财务问题单独放在 `data.evidence_query`。未指定时读取 `data.query`。

```python
from evidence.agent import Agent
from evidence.graph import stock_node
from evidence.records import DEFAULT

reader = stock_node(Agent(DEFAULT.read_text(encoding="utf8")))
state = {"data":{"query":"青原电子和海岳制造 2025Q2 毛利率相差多少？"}}
patch = reader(state)
assert patch["metadata"]["evidence_ready"]
print(patch["data"]["report_evidence"]["answer"])
```

在父图中注册 `workflow.add_node("report_reader", reader)`。将入口连接到该节点，再把它加入原有汇总节点的等待分支列表。父图如果使用字段覆盖语义，应先实现浅合并以保留其他分支的输出。合并前核对字段名，避免不同节点回写相同键。

- `report_evidence.items` 保存核对后的单位、十进制字符串和段落引用。不同报告的同名指标不应直接相加。
- `sources` 保存原文与表头，`context` 给出最终召回的段号，`trace` 记录初检与补检。
- `evidence_ready` 为假时仅展示缺失或冲突原因，禁止汇总模型自行填数。单条引用成立不代表全库没有冲突。

这个适配器可独立运行，不依赖行情接口、投资建议模型或第三方股票项目源码。

## 通过 MCP stdio 调用

激活环境，在仓库根目录运行 `python -m evidence mcp --graph --model local/bge`。可选 `--docs local/reports.md`。客户端需将工作目录设置为仓库根目录，或使用安装过依赖的 Python 解释器并将本仓库加入模块搜索路径。工具没有任意路径参数，读取范围由服务启动时选择的文档决定。

| 工具 | 示例输入 | 返回 |
|---|---|---|
| `ask_reports` | `{"question":"松屿科技 2025Q2 营收"}` | 结构化结论、逐项出处和候选分数 |
| `read_paragraph` | `{"ref":"SY1§11"}` | 标题、原文、可选表头 |
| `verify_number` | `{"subject":"松屿科技","period":"2025Q2","metric":"营业收入","amount":"285000000","unit":"元","ref":"SY1§11"}` | 原文是否支持这个数值、其他来源是否冲突 |

用 `python -m unittest -v test_integrations` 跑客户端握手、工具发现、真实 stdio 调用、篡改数值反例、图与同步执行器的等价检查。外部客户端可见工具返回的原文，请仅选择允许分享的材料。
