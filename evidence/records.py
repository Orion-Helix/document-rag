"""Strict evidence contract for line-oriented reports and Markdown tables."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "examples" / "reports.md"
ALIASES = {
    "营业收入": ("营业收入", "营收"),
    "归母净利润": (
        "归母净利润",
        "归属于上市公司股东的净利润",
        "归属于母公司股东的净利润",
    ),
    "毛利率": ("毛利率", "销售毛利率"),
    "经营现金流净额": (
        "经营现金流净额",
        "经营活动现金流量净额",
        "经营活动产生的现金流量净额",
    ),
    "研发费用": ("研发费用",),
}
NAMES = {alias: key for key, group in ALIASES.items() for alias in group}
NAME = "|".join(sorted(NAMES, key=len, reverse=True))
SCALE = {"亿元": 100000000, "万元": 10000, "元": 1, "%": 1}
NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
UNIT = r"亿元|万元|元|%"
PERIOD = re.compile(
    r"(?<!\d)(20\d\d)\s*(?:年?\s*(Q[1-4]|H1|第?[一二三四1234]季度|上半年)|年度|年(?![第上下前一二三四\d]))(?![\d月])",
    re.IGNORECASE,
)
PAIR = re.compile(
    rf"({NAME})\s*(?:为|达到|录得|[:=]|实现)?\s*(?:人民币)?\s*({NUM})\s*({UNIT})(?![\w/])",
    re.ASCII,
)
NONFACT = re.compile(
    r"预计|预期|目标|展望|预算|预测|指引|假设|可能|力争|计划|拟|尚未|未经确认|预计值|若|约为|不低于|不超过"
)


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("−", "-").strip()


def when(m):
    yr, q = m.groups()
    if not q:
        return yr + "年"
    q = q.upper()
    if q in ("上半年", "H1"):
        return yr + "H1"
    if q.startswith("Q"):
        return yr + q
    return yr + "Q" + q[-3].translate(str.maketrans("一二三四", "1234"))


@dataclass(frozen=True)
class Slot:
    subject: str
    period: str
    metric: str

    @property
    def label(self):
        return f"{self.subject} {self.period} {self.metric}"


@dataclass(frozen=True)
class Value:
    amount: Decimal
    unit: str

    @property
    def display(self):
        if self.unit == "元" and abs(self.amount) >= 10000:
            return pretty(self.amount / 10000) + " 万元"
        return pretty(self.amount) + ("%" if self.unit == "%" else " 元")


def pretty(number):
    s = format(number, ",f")
    return s.rstrip("0").rstrip(".") if "." in s else s


@dataclass(frozen=True)
class Paragraph:
    doc: str
    subject: str
    title: str
    index: int
    raw: str
    header: str = ""

    @property
    def ref(self):
        return f"{self.doc}§{self.index}"

    @property
    def text(self):
        return f"{self.subject} {self.header} {self.raw}".strip()

    def source(self):
        return {
            "ref": self.ref,
            "subject": self.subject,
            "title": self.title,
            "text": self.raw,
            "header": self.header,
        }


def cells(row):
    return [x.strip() for x in row.strip("|").split("|")]


def parse(text):
    if len(text) > 150000:
        raise ValueError("请控制在 15 万字内。")
    docs, rows, header = set(), [], ""
    number = 0
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if len(line) > 1500:
            raise ValueError(f"第 {n} 行过长，请逐段拆分。")
        if line.startswith("# "):
            parts = [p.strip() for p in line[2:].split("|")]
            if (
                len(parts) != 3
                or not all(parts)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", parts[0])
            ):
                raise ValueError(
                    f"第 {n} 行标题应为 # 文档ID | 主体 | 标题，ID 请用英文或数字。"
                )
            doc, subject, title = parts
            if doc in docs or len(subject) > 32:
                raise ValueError("文档 ID 不可重复，主体最长 32 字。")
            docs.add(doc)
            number, header = 0, ""
            continue
        if not docs:
            raise ValueError("请先提供文档标题。")
        if line.startswith("|"):
            fields = cells(line)
            if fields[0] in ("报告期", "季度", "期间"):
                header = line
                continue
            if all(re.fullmatch(r":?-{3,}:?", x) for x in fields):
                continue
            if not header or len(fields) != len(cells(header)):
                raise ValueError(f"第 {n} 行的表头或列数有误。")
        else:
            header = ""
        number += 1
        rows.append(Paragraph(doc, subject, title, number, line, header))
    if not rows or len(rows) > 1000 or len(docs) > 50:
        raise ValueError("请提供 1–1000 段、最多 50 篇文档。")
    return rows


def claims(p):
    """Read independent facts. Never attach a number from another row or sentence."""

    def make(period, name, digits, unit):
        metric = NAMES[name]
        if (metric == "毛利率") != (unit == "%") or len(digits) > 20:
            return None
        amount = Decimal(digits.replace(",", "")) * SCALE[unit]
        return Slot(p.subject, period, metric), Value(
            amount, "%" if unit == "%" else "元"
        )

    raw = clean(p.raw)
    if p.header:
        items = cells(raw)
        m = PERIOD.fullmatch(items[0])
        if not m:
            return
        for label, val in zip(cells(clean(p.header))[1:], items[1:]):
            col = re.fullmatch(rf"({NAME})\s*(?:\(({UNIT})\))?", label)
            num = re.fullmatch(rf"({NUM})\s*({UNIT})?", val)
            if not col or not num or (col[2] and num[2] and col[2] != num[2]):
                continue
            unit = col[2] or num[2]
            if unit and (fact := make(when(m), col[1], num[1], unit)):
                yield fact
        return
    for sentence in re.split(r"[。；;！？!?]", raw):
        period = None
        for part in re.split(r"(?<!\d),|,(?!\d)", sentence):
            times = list(PERIOD.finditer(part))
            if times:
                prefix = part[: times[0].start()].strip()
                period = (
                    when(times[0])
                    if len(times) == 1 and prefix in ("", "在", p.subject)
                    else None
                )
            if NONFACT.search(part):
                period = None
            if not period:
                continue
            clause = part[times[-1].end() :] if times else part
            m = PAIR.fullmatch(
                re.sub(r"^\s*(?:本?公司)?(?:实现|披露|录得)?\s*", "", clause).strip()
            )
            if m and (fact := make(period, *m.groups())):
                yield fact


def plan(question, subjects):
    q = clean(question)
    if len(q) > 300 or re.search(
        r"同比|环比|增速|增长率|预测|预计|买入|卖出|股价|估值|净利率|扣非|净利润(?!率)",
        re.sub(NAME, "", q),
    ):
        raise ValueError(
            "仅支持已披露指标的取值、对比和同口径合计，请明确主体、期间和指标。"
        )
    # Longest match prevents a short issuer nested in another issuer from becoming a second task.
    names = "|".join(re.escape(s) for s in sorted(subjects, key=len, reverse=True))
    who = list(dict.fromkeys(re.findall(names, q))) if names else []
    residue = re.sub(names, "", q) if names else q
    residue = PERIOD.sub("", re.sub(NAME, "", residue))
    residue = re.sub(
        r"请问|请帮我|请|帮我|查看|核对|查询|计算|对比|比较|给出|查一下|分析|报告|数据|分别|各自|各为|合计|总和|加总|一共|哪一家|哪家|谁|更高|更低|最高|最低|相差|差额|差距|较高|较低|多了|少了|多少|几个百分点|是多少|哪个|的|是|为|有|和|及|与|比|差|高|低|各|在|了|为|中",
        "",
        residue,
    )
    if re.search(r"[一-鿿A-Za-z0-9]", residue):
        raise ValueError("问题含未识别的主体、期间或指标，请用文档全名和示例句式。")
    dates = list(dict.fromkeys(when(m) for m in PERIOD.finditer(q)))
    metrics = list(dict.fromkeys(NAMES[m] for m in re.findall(NAME, q)))
    if not (who and dates and metrics):
        raise ValueError(
            "请用材料中的主体全名，并写明期间和指标，例如“松屿科技 2025Q2 营收”。"
        )
    if len(who) == 1 and re.search(r"谁|哪家|相差|差多少|哪间", q) and len(dates) == 1:
        raise ValueError("横向对比需要至少两个已收录的主体。")
    if len(who) * len(dates) * len(metrics) > 5:
        raise ValueError("一次最多核查 5 个主体、期间与指标的组合，请拆分问题。")
    if re.search("合计|总和|加总|一共", q) and (
        "毛利率" in metrics or len(dates) != 1 or len(metrics) != 1 or len(who) < 2
    ):
        raise ValueError("只支持同一期、同一金额指标的合计。")
    return [Slot(*args) for args in product(who, dates, metrics)]
