"""Compare a metric across Markdown reports with extractive citations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from math import log, sqrt
from pathlib import Path
import re
import sys

ALIASES = {"图书外借": "纸质借阅量", "纸书外借": "纸质借阅量"}
SCALE = {"册": ("册", 1), "万册": ("册", 10000), "次": ("次", 1), "人": ("人", 1)}
FACT = re.compile(r"(\d{4}Q[1-4])\s+(\S+)\s+(\d+(?:\.\d+)?)\s*(万册|册|次|人)(?=[。，\s]|$)")


@dataclass(frozen=True)
class Passage:
    source: str
    number: int
    text: str

    @property
    def cite(self):
        return f"[{self.source} §{self.number}]"


def parse(markdown):
    docs = {}
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("# "):
            name = line[2:].strip()
            if name in docs:
                raise ValueError("文档标题重复")
            docs[name] = []
        elif line:
            if not docs:
                raise ValueError("正文缺少一级标题")
            docs[name].append(Passage(name, len(docs[name]) + 1, line))
    return docs


def canonical(text):
    for alias, term in ALIASES.items():
        text = text.replace(alias, term)
    return text


def grams(text, width):
    words = re.findall(r"\d{4}Q[1-4]|[\u4e00-\u9fff]+", text)
    return Counter(w[i:i + width] for w in words for i in range(max(1, len(w) - width + 1)))


def cosine(a, b):
    dot = sum(v * b[k] for k, v in a.items())
    norm = sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return dot / norm if norm else 0.0


def retrieve(passages, query):
    """Fuse BM25 over raw bigrams and cosine over normalized character counts."""
    if not passages:
        return []
    counts = [grams(p.text, 2) for p in passages]
    avg = sum(map(Counter.total, counts)) / len(counts) or 1
    df = Counter(k for row in counts for k in row)
    terms = grams(query, 2)
    vector = grams(canonical(query), 1)
    bm25, similarity = {}, {}
    for p, bag in zip(passages, counts):
        length_penalty = 1.2 * (0.25 + 0.75 * bag.total() / avg)
        bm25[p] = sum(
            log(1 + (len(counts) - df[t] + 0.5) / (df[t] + 0.5))
            * bag[t] * 2.2 / (bag[t] + length_penalty) for t in terms
        )
        similarity[p] = cosine(vector, grams(canonical(p.text), 1))
    fused = defaultdict(float)
    for scores in (bm25, similarity):
        for rank, p in enumerate(sorted(scores, key=scores.get, reverse=True), 1):
            if scores[p] > 0:
                fused[p] += 1 / (60 + rank)
    return sorted(fused, key=fused.get, reverse=True)


def evidence(passages, period, metric):
    """Require the period, metric, number and unit in the same fact."""
    found = {}
    for p in retrieve(passages, f"{period} {metric}"):
        for when, label, amount, unit in FACT.findall(p.text):
            if when == period and canonical(label) == canonical(metric):
                base, scale = SCALE[unit]
                value = Decimal(amount) * scale
                found.setdefault((value, base), p)
    return found


def compare(docs, period="2026Q2", metric="纸质借阅量"):
    if len(docs) != 2:
        raise ValueError("示例要求两份简报")
    rows, lines = [], []
    for name, passages in docs.items():
        matches = evidence(passages, period, metric)
        if len(matches) != 1:
            reason = "缺少证据" if not matches else "存在冲突"
            return f"{name} {reason}，暂不比较。"
        (value, unit), p = next(iter(matches.items()))
        rows.append((value, unit, name))
        lines.append(f"{p.cite} {p.text}")
    (low, a, _), (high, b, leader) = sorted(rows)
    if a != b:
        return "计量单位不一致，暂不比较。"
    delta = format(high - low, ",f")
    if "." in delta:
        delta = delta.rstrip("0").rstrip(".")
    result = "两份数据相同" if high == low else f"{leader.split(' · ')[0]}多 {delta} {a}"
    return "\n".join([f"{period} {metric}，{result}。", *lines])


if __name__ == "__main__":
    reports = Path(__file__).with_name("reports.md").read_text(encoding="utf-8")
    print(compare(parse(reports), *sys.argv[1:]))
