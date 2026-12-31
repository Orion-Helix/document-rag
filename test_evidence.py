import json
import unittest
from decimal import Decimal

from evidence.agent import Agent
from evidence.bench import CASES, evaluate
from evidence.records import DEFAULT, Slot, Value, claims, parse, plan
from evidence.search import weights


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = Agent(DEFAULT.read_text(encoding="utf8"))

    def test_paragraph_identity(self):
        self.assertEqual(len(self.bot.docs), 51)
        self.assertEqual(len(self.bot.index.by_doc), 7)
        for p in self.bot.docs.values():
            for s, v in claims(p):
                self.assertTrue(self.bot.verify(s, p.ref, v))

    def test_query_decomposition(self):
        parts = plan("青原电子和松屿科技 2025Q1 的营收和毛利率", self.bot.subjects)
        self.assertEqual(len(parts), 4)
        self.assertEqual(parts[2].label, "松屿科技 2025Q1 营业收入")

    def test_clarification(self):
        for q in [
            "松屿科技 2025年",
            "2025Q1 营收",
            "松屿科技 营收",
            "未知和松屿科技 2025Q2 营业收入",
            "青原电子和松屿科技 2025Q1 毛利率合计",
            "松屿科技 2025Q2 营收同比",
            "松屿科技 2025Q2 归母净利润和市盈率",
            "松屿科技、青原电子、海岳制造2025Q2 营收和毛利率",
        ]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.bot.ask(q)

    def test_alias_and_money_conversion(self):
        r = self.bot.ask("松屿科技和青原电子 2025Q2 营收谁高")
        self.assertIn("2,500 万元", r["answer"])
        self.assertEqual([p["ref"] for p in r["sources"]], ["SY1§11", "QY1§4"])

    def test_table_and_percentage_points(self):
        r = self.bot.ask("青原电子和海岳制造 2025Q2 毛利率")
        self.assertIn("3.7 个百分点", r["answer"])
        self.assertIn("毛利率", r["sources"][1]["header"])

    def test_multiple_time_ranges(self):
        r = self.bot.ask("松屿科技 2025年第一季度与2025年第二季度的毛利率")
        self.assertIn("1.7 个百分点", r["answer"])

    def test_signed_cashflows(self):
        self.assertIn(
            "275 万元",
            self.bot.ask("松屿科技、海岳制造、澄旭物流 2025Q2 经营现金流净额合计")[
                "answer"
            ],
        )

    def test_tie(self):
        self.assertIn(
            "均为", self.bot.ask("松屿科技、澄旭物流 2025Q2 营业收入")["answer"]
        )

    def test_numeric_collision(self):
        r = self.bot.ask("白榕软件 2025Q2 营收")
        self.assertFalse(r["complete"])
        self.assertEqual(set(r["items"][0]["citations"]), {"BR1§2", "BR2§1"})
        self.assertTrue(self.bot.ask("白榕软件 2025Q2 归母净利润")["complete"])

    def test_veto_cannot_fill_a_miss(self):
        self.assertEqual(
            self.bot.check(Slot("青原电子", "2025Q1", "营业收入"), [])["status"],
            "missing",
        )
        self.assertEqual(
            self.bot.check(Slot("白榕软件", "2025Q2", "营业收入"), ["BR1§2"])["status"],
            "conflict",
        )

    def test_targeted_rewrite(self):
        r = self.bot.ask("松屿科技和海岳制造 2025Q2 研发费用合计")
        self.assertFalse(r["complete"])
        self.assertEqual(
            [s["slot"] for s in r["trace"] if s["retry"]], ["海岳制造 2025Q2 研发费用"]
        )
        self.assertNotIn("合计 ", r["answer"])

    def test_spoofed_reference(self):
        slot = Slot("松屿科技", "2025Q2", "营业收入")
        value = Value(Decimal(285000000), "元")
        for ref in ["SY1§1", "CX1§3", "bad", "SY1§9"]:
            self.assertFalse(self.bot.verify(slot, ref, value))
        for bad in [Value(Decimal(28500), "元"), Value(value.amount, "%")]:
            self.assertFalse(self.bot.verify(slot, "SY1§11", bad))

    def test_conflicting_table_units(self):
        a = Agent(
            "# T | 星云 | 表\n|期间|营业收入（万元）|\n|---|---|\n|2024Q1|520亿元|"
        )
        self.assertFalse(a.ask("星云 2024Q1 营收")["complete"])

    def test_non_facts(self):
        for line in [
            "2025Q1 营业收入同比增长 30%。",
            "2025Q1 营业收入目标 500 万元。",
            "2025Q1 营业收入为 31 万美元。",
            "2025Q1 营业收入为 10%。",
            "2025Q1 营业收入。其它收入 5 万元。",
            "预计2025Q1 营业收入为 21 万元。",
            "2025Q1 营业收入为 9 万元至12万元。",
            "2025Q1 营业收入为 3.2 万元/日。",
        ]:
            with self.subTest(line=line):
                self.assertFalse(
                    Agent("# X | 星云 | 季报\n" + line).ask("星云 2025Q1 营收")[
                        "complete"
                    ]
                )

    def test_precision_and_commas(self):
        a = Agent(
            "# A | 岚山 | 甲\n2023Q4 营收 1,025.01 万元。\n# B | 远林 | 乙\n2023Q4 营收为 10250099.99 元。"
        )
        self.assertIn("0.01 元", a.ask("岚山与远林 2023Q4 营业收入")["answer"])

    def test_malformed_input(self):
        for text in [
            "",
            "无标题",
            "# A | 岚山 | 甲\n# A | 岚山 | 乙",
            "# A | 岚山 | 甲\n| 1 | 2 |",
        ]:
            with self.assertRaises(ValueError):
                parse(text)

    def test_no_example_lookup(self):
        text = "# M | 隽宇实业 | 报告\n2022Q3 营业收入 7.083 亿元。"
        self.assertEqual(
            Agent(text).ask("隽宇实业 2022Q3 营收")["items"][0]["display"],
            "70,830 万元",
        )

    def test_top5_and_retries(self):
        for _, query, _ in json.loads(CASES.read_text(encoding="utf8")):
            r = self.bot.ask(query)
            self.assertLessEqual(len(r["context"]), 5)
            self.assertEqual(len(set(r["context"])), len(r["context"]))
            self.assertLessEqual(len(r["trace"]), 2 * len(r["items"]))
            for x in r["items"]:
                if x["status"] == "ok":
                    self.assertIn(x["citations"][0], r["context"])

    def test_regression(self):
        self.assertLess(weights()[3], 0)
        stats = evaluate(self.bot, "agent")["totals"]
        self.assertEqual((stats["positive_ok"], stats["negative_ok"]), (24, 8))
        self.assertEqual(stats["cited"], stats["supported"])
