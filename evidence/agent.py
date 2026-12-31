"""Read-only planning, targeted search, second-pass evidence checks and arithmetic."""

import re
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal

from .records import ALIASES, Value, claims, parse, plan, pretty
from .search import Search, rerank

MODES = ("global", "split", "ranked", "agent")


def expand(slot):
    date = slot.period
    if "Q" in date:
        date = date[:4] + "年第" + "一二三四"[int(date[-1]) - 1] + "季度"
    elif "H1" in date:
        date = date[:4] + "年上半年"
    return " ".join([slot.subject, date, *ALIASES[slot.metric], "实际披露"])


def rank_trace(slot, hit, ranked):
    p, rrf, bm, cos = hit
    return {
        "ref": p.ref,
        "bm25": round(bm, 3),
        "cosine": round(cos, 4),
        "rrf": round(rrf, 6),
        "rerank": round(rerank(slot, hit)[0], 4) if ranked else None,
    }


def weave(lists):
    """Equal opportunity to each subtask under a single five-paragraph budget."""
    out = []
    for i in range(5):
        for refs in lists:
            if i < len(refs) and refs[i] not in out:
                out.append(refs[i])
                if len(out) == 5:
                    return out
    return out


class Agent:
    def __init__(self, text, encoder=None):
        paragraphs = parse(text)
        self.index = Search(paragraphs, encoder)
        self.docs = {p.ref: p for p in paragraphs}
        self.subjects = list(dict.fromkeys(p.subject for p in paragraphs))
        # An exhaustive veto index can block a comparison. It cannot supply a missed answer.
        self.veto = defaultdict(lambda: defaultdict(list))
        for p in paragraphs:
            for slot, value in claims(p):
                self.veto[slot][value].append(p.ref)

    def verify(self, slot, ref, value):
        p = self.docs.get(ref)
        return p is not None and (slot, value) in claims(p)

    def lookup(self, slot, mode, retry=False):
        query = expand(slot) if retry else slot.label
        hits = self.index.rank(
            query, True, 6 if retry else 2, slot.period if retry else None
        )
        if retry:
            # Keep exact identifiers such as Q1 when expanding to Chinese phrases.
            best = {h[0].ref: h for h in hits}
            for hit in self.index.rank(slot.label, True, 6, slot.period):
                prev = best.get(hit[0].ref)
                if prev is None or hit[1:] > prev[1:]:
                    best[hit[0].ref] = hit
            hits = list(best.values())
        ranked = mode != "split"
        if ranked:
            hits.sort(key=lambda h: rerank(slot, h), reverse=True)
        else:
            hits.sort(key=lambda h: (h[1], h[3]), reverse=True)
        candidates = hits[:5]
        return {
            "slot": slot.label,
            "query": query,
            "retry": retry,
            "candidates": len(hits),
            "top": [rank_trace(slot, h, ranked) for h in candidates],
        }

    def missing(self, slot, step):
        return not any(
            s == slot for item in step["top"] for s, _ in claims(self.docs[item["ref"]])
        )

    def resolve(self, slot, mode):
        first = self.lookup(slot, mode)
        steps = [first]
        if mode == "agent" and self.missing(slot, first):
            steps.append(self.lookup(slot, mode, True))
        return steps

    def check(self, slot, refs):
        out = dict(**asdict(slot), label=slot.label, status="missing", citations=[])
        conflict = self.veto.get(slot, {})
        if len(conflict) > 1:
            out.update(
                status="conflict",
                citations=[ids[0] for ids in conflict.values()],
                alternatives=[v.display for v in conflict],
            )
            return out
        for ref in refs:
            for key, v in claims(self.docs[ref]):
                if key == slot and self.verify(slot, ref, v):
                    out.update(
                        status="ok",
                        citations=[ref],
                        amount=format(v.amount, "f"),
                        unit=v.unit,
                        display=v.display,
                    )
                    return out
        return out

    def finalize(self, question, slots, steps, mode):
        refs = weave([[h["ref"] for h in group[-1]["top"]] for group in steps])
        items = [self.check(s, refs) for s in slots]
        cited = list(dict.fromkeys(r for item in items for r in item["citations"]))
        summary, complete = compose(question, items)
        return {
            "question": question,
            "answer": summary,
            "complete": complete,
            "items": items,
            "sources": [self.docs[ref].source() for ref in cited],
            "context": refs,
            "trace": [step for group in steps for step in group],
            "backend": self.index.backend,
            "mode": mode,
        }

    def ask(self, question, mode="agent"):
        if mode not in MODES:
            raise ValueError("未知检索模式。")
        slots = plan(question, self.subjects)
        if mode == "global":
            hits = self.index.rank(question, False, 5)
            steps = [
                [
                    {
                        "slot": "全库",
                        "query": question,
                        "retry": False,
                        "candidates": len(self.docs),
                        "top": [rank_trace(None, h, False) for h in hits],
                    }
                ]
            ]
        else:
            steps = [self.resolve(s, mode) for s in slots]
        return self.finalize(question, slots, steps, mode)


def compose(question, items):
    bad = [
        x["label"] + (" 数值冲突" if x["status"] == "conflict" else " 缺少可核验证据")
        for x in items
        if x["status"] != "ok"
    ]
    if bad:
        return "、".join(bad) + "。暂不计算差额或合计。", False
    if len(items) == 1:
        x = items[0]
        return f"{x['label']}为 {x['display']}。", True
    groups = defaultdict(list)
    across_time = len({x["subject"] for x in items}) == 1
    group_key = "subject" if across_time else "period"
    label = "period" if across_time else "subject"
    for x in items:
        groups[x[group_key], x["metric"]].append(x)
    lines = []
    for (scope, metric), rows in groups.items():
        values = [Decimal(x["amount"]) for x in rows]
        unit = rows[0]["unit"]
        if re.search("合计|总和|加总|一共", question):
            msg = "合计 " + Value(sum(values), unit).display
        elif len(rows) == 1:
            msg = rows[0][label] + " 为 " + rows[0]["display"]
        elif max(values) == min(values):
            msg = "均为 " + rows[0]["display"]
        else:
            hi = "、".join(x[label] for x, v in zip(rows, values) if v == max(values))
            lo = "、".join(x[label] for x, v in zip(rows, values) if v == min(values))
            delta = max(values) - min(values)
            gap = (
                pretty(delta) + " 个百分点"
                if unit == "%"
                else Value(delta, unit).display
            )
            msg = (
                f"{hi}比{lo}高 {gap}" if len(rows) == 2 else f"{hi}最高，较{lo}高 {gap}"
            )
        lines.append(f"{scope} {metric}，{msg}。")
    return " ".join(lines), True
