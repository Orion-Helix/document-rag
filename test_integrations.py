import asyncio
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

from evidence.agent import Agent
from evidence.bench import CASES
from evidence.records import DEFAULT

QUERY = "松屿科技和青原电子 2025Q2 营业收入谁更高"


class IntegrationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("langgraph"), "install optional LangGraph")
    def test_graph_is_equivalent(self):
        from evidence.graph import compile_graph, stock_node

        agent = Agent(DEFAULT.read_text(encoding="utf8"))
        graph = compile_graph(agent)
        for _, q, _ in json.loads(CASES.read_text(encoding="utf8")):
            self.assertEqual(graph.invoke({"question": q})["answer"], agent.ask(q))
        patch = stock_node(agent)({"data": {"query": QUERY, "untouched": 1}})
        self.assertTrue(patch["metadata"]["evidence_ready"])
        self.assertEqual(list(patch["data"]), ["report_evidence"])

    @unittest.skipUnless(find_spec("mcp"), "install optional MCP SDK")
    def test_mcp_stdio(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def run():
            opts = StdioServerParameters(
                command=sys.executable,
                args=["-m", "evidence", "mcp"],
                cwd=str(Path(__file__).resolve().parent),
            )
            async with (
                stdio_client(opts) as (read, write),
                ClientSession(read, write) as client,
            ):
                await client.initialize()
                names = {t.name for t in (await client.list_tools()).tools}
                self.assertEqual(
                    names, {"ask_reports", "read_paragraph", "verify_number"}
                )

                async def invoke(name, **params):
                    resp = await client.call_tool(name, params)
                    self.assertFalse(resp.isError, resp.content)
                    return json.loads(resp.content[0].text)

                result = await invoke("ask_reports", question=QUERY)
                self.assertTrue(result["complete"])
                ref = result["items"][0]["citations"][0]
                self.assertIn(
                    "28,500", (await invoke("read_paragraph", ref=ref))["text"]
                )
                for number, ok in [("285000000", True), ("5", False)]:
                    verified = await invoke(
                        "verify_number",
                        subject="松屿科技",
                        period="2025Q2",
                        metric="营业收入",
                        amount=number,
                        unit="元",
                        ref=ref,
                    )
                    self.assertEqual(verified["supported"], ok)

        asyncio.run(asyncio.wait_for(run(), timeout=30))
