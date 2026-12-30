import unittest
from pathlib import Path

from rag import compare, parse, retrieve


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).with_name("reports.md").read_text(encoding="utf-8")

    def test_alias_unit_conversion_and_citations(self):
        answer = compare(parse(self.source), "2026Q2", "纸书外借")
        self.assertIn("1,500", answer)
        self.assertEqual(answer.count("§2]"), 2)
        self.assertNotIn("2026Q1", answer)

    def test_wrong_period_cannot_fill_gap(self):
        self.assertIn("缺少证据", compare(parse(self.source), "2025Q4"))

    def test_incompatible_units(self):
        source = self.source.replace("13500 册", "13500 次")
        self.assertIn("单位不一致", compare(parse(source)))

    def test_conflicting_facts(self):
        source = self.source + "\n2026Q2 纸质借阅量 7200 册。"
        self.assertIn("存在冲突", compare(parse(source)))

    def test_ties_and_duplicate_passages(self):
        source = self.source.replace("13500", "12000") + "\n2026Q2 图书外借 1.2 万册。"
        self.assertIn("数据相同", compare(parse(source)))

    def test_ranking(self):
        doc = next(iter(parse(self.source).values()))
        self.assertEqual(retrieve(doc, "2026Q2 纸质借阅量")[0].number, 2)


if __name__ == "__main__":
    unittest.main()
