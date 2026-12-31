"""Tools are scoped to the corpus selected at process startup."""

from decimal import Decimal, InvalidOperation

from .records import Slot, Value


def make_server(agent, ask):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("report-evidence")

    @server.tool()
    def ask_reports(question: str) -> dict:
        """按主体、期间、指标对比中文研报，返回带出处的数值、拒答原因和检索轨迹。"""
        return ask(question)

    @server.tool()
    def read_paragraph(ref: str) -> dict:
        """通过文档 ID 和段号取原文，如 SY1§11。"""
        if ref not in agent.docs:
            raise ValueError("未收录该段。")
        return agent.docs[ref].source()

    @server.tool()
    def verify_number(
        subject: str, period: str, metric: str, amount: str, unit: str, ref: str
    ) -> dict:
        """逐项核对引用。使用规范指标、期间和元或 %，百分数 35% 输入 35。"""
        try:
            n = Decimal(amount)
            if not n.is_finite():
                raise ValueError("数值不合法。")
        except InvalidOperation as exc:
            raise ValueError("请输入十进制数字。") from exc
        slot = Slot(subject, period, metric)
        supported = agent.verify(slot, ref, Value(n, unit))
        return {"supported": supported, "conflict": len(agent.veto.get(slot, {})) > 1}

    return server
