"""Manual gold labels never enter the search index or the fitted ranker."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .agent import MODES

CASES = Path(__file__).resolve().parents[1] / "benchmark/cases.json"


def evaluate(agent, mode):
    totals = Counter()
    details = []
    for kind, question, expected in json.loads(CASES.read_text(encoding="utf8")):
        r = agent.ask(question, mode)
        gold = {}
        for entry in expected:
            label, value, refs = entry.split("|")
            gold[label] = (value, set(refs.split(",")) if refs else set())
        valid = kind != "拒答"
        ok = set(gold) == {x["label"] for x in r["items"]} and r["complete"] == valid
        got = set(r["context"])
        if valid:
            # Multiple fields in one paragraph consume one evidence position.
            groups = {frozenset(refs) for _, refs in gold.values()}
            docs = {frozenset(ref.split("§")[0] for ref in group) for group in groups}
            totals["needed"] += len(groups)
            totals["retrieved"] += sum(bool(got & g) for g in groups)
            totals["docs"] += len(docs)
            totals["covered"] += sum(
                bool(g & {s.split("§")[0] for s in got}) for g in docs
            )
        for item in r["items"]:
            expected_value, refs = gold.get(item["label"], ("unknown", set()))
            if item["status"] == "ok":
                unit = "%" if item["metric"] == "毛利率" else "元"
                correct = (
                    expected_value not in ("conflict", "missing", "unknown")
                    and item["unit"] == unit
                    and Decimal(item["amount"]) == Decimal(expected_value)
                    and len(item["citations"]) == 1
                    and item["citations"][0] in refs
                )
                totals["cited"] += 1
                totals["supported"] += int(correct)
                ok &= correct
            else:
                ok &= (
                    item["status"] == expected_value and set(item["citations"]) == refs
                )
        bucket = "positive" if valid else "negative"
        totals[bucket] += 1
        totals[bucket + "_ok"] += int(ok)
        retries = [t["slot"] for t in r["trace"] if t["retry"]]
        totals["retries"] += len(retries)
        details.append(
            {
                "question": question,
                "kind": kind,
                "passed": ok,
                "top5": r["context"],
                "retries": retries,
                "items": r["items"],
                "answer": r["answer"],
            }
        )
    return {
        "mode": mode,
        "backend": agent.index.backend,
        "totals": dict(totals),
        "details": details,
    }


def summary(agent):
    lines = [
        "| 路径 | 证据 Recall@5 | 来源覆盖@5 | 正确数值引用 | 可答题全部字段正确 | 拒答题正确 | 补检次数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        t = evaluate(agent, mode)["totals"]

        def rate(a, b, t=t):
            return f"{t[a]}/{t[b]} ({t[a] / t[b]:.1%})" if t[b] else "—"

        row = [
            mode,
            rate("retrieved", "needed"),
            rate("covered", "docs"),
            rate("supported", "cited"),
            rate("positive_ok", "positive"),
            rate("negative_ok", "negative"),
            str(t["retries"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
