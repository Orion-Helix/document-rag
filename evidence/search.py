"""Retrieve raw paragraphs first. No gold labels or extracted answers in ranking."""

import re
from collections import Counter, defaultdict
from functools import lru_cache
from math import log, sqrt

from .records import ALIASES, NAMES, NONFACT, PERIOD, clean, when


def terms(text):
    out = []
    for piece in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", clean(text).lower()):
        out.extend(piece[i : i + 2] for i in range(max(1, len(piece) - 1)))
    return Counter(out)


def normalize(text):
    text = PERIOD.sub(lambda m: " " + when(m) + " ", clean(text))
    for alias in sorted(NAMES, key=len, reverse=True):
        text = text.replace(alias, NAMES[alias])
    return text


def vector(text):
    counts = Counter(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", normalize(text).lower()))
    length = sqrt(sum(n * n for n in counts.values())) or 1
    return {k: v / length for k, v in counts.items()}


def cosine(a, b):
    return sum(v * b.get(k, 0) for k, v in a.items())


class Search:
    def __init__(self, rows, encoder=None):
        self.rows, self.encoder = rows, encoder
        self.bags = [terms(p.text) for p in rows]
        self.avg = sum(b.total() for b in self.bags) / len(rows) or 1
        df = Counter(t for b in self.bags for t in b)
        self.idf = {
            t: log(1 + (len(rows) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }
        self.vectors = (
            encoder.encode([p.text for p in rows])
            if encoder
            else [vector(p.text) for p in rows]
        )
        self.backend = "BGE-small-zh-v1.5 · int8" if encoder else "归一化字符向量"
        self.periods = [{when(m) for m in PERIOD.finditer(clean(p.raw))} for p in rows]
        self.by_doc = defaultdict(list)
        for i, p in enumerate(rows):
            self.by_doc[p.doc].append(i)
        # Scope cache to this corpus. Importing a new corpus cannot leak earlier hits.
        self.score = lru_cache(128)(self._score)

    def _score(self, query):
        q = terms(query)
        bm = []
        for b in self.bags:
            penalty = 1.2 * (0.25 + 0.75 * b.total() / self.avg)
            bm.append(
                sum(self.idf[t] * b[t] * 2.2 / (b[t] + penalty) for t in q if t in b)
            )
        if self.encoder:
            cos = (self.vectors @ self.encoder.query(query)).tolist()
        else:
            v = vector(query)
            cos = [cosine(v, d) for d in self.vectors]
        return bm, cos

    def rank(self, query, each_doc, depth, period=None):
        bm, cos = self.score(query)
        groups = self.by_doc.values() if each_doc else [range(len(self.rows))]
        hits = []
        for ids in groups:
            if period:
                ids = [i for i in ids if period in self.periods[i]]
            rrf = Counter()
            for scores in (bm, cos):
                for rank, i in enumerate(
                    sorted(ids, key=scores.__getitem__, reverse=True), 1
                ):
                    if scores[i] > 0:
                        rrf[i] += 1 / (60 + rank)
            for i, total in rrf.most_common(depth):
                hits.append((self.rows[i], total, bm[i], cos[i]))
        return hits


def features(slot, p):
    text = clean(p.header + " " + p.raw)
    return (
        int(slot.subject == p.subject),
        int(any(when(m) == slot.period for m in PERIOD.finditer(text))),
        int(any(name in text for name in ALIASES[slot.metric])),
        int(bool(NONFACT.search(text))),
        int(bool(re.search(r"同比|环比|增速|增长率", text))),
        int(bool(re.search(r"\d\s*(?:亿元|万元|元|%)|\((?:%|元|万元|亿元)\)", text))),
    )


def fit():
    """Pairwise logistic loss. Hard negatives are in a separate training file."""
    import json
    import math
    from pathlib import Path

    from .records import Paragraph, Slot

    pairs = json.loads(
        Path(__file__).with_name("pairs.json").read_text(encoding="utf8")
    )
    diffs = []
    for subject, period, metric, pos, negs in pairs:
        slot = Slot(subject, period, metric)

        def phi(example, slot=slot):
            who, text = example
            return features(slot, Paragraph("train", who, "", 1, text))

        for neg in negs:
            diffs.append([x - y for x, y in zip(phi(pos), phi(neg))])
    weights = [0.0] * len(diffs[0])
    for _ in range(160):
        grad = [0.0] * len(weights)
        for diff in diffs:
            factor = 1 / (1 + math.exp(sum(w * x for w, x in zip(weights, diff))))
            for j, x in enumerate(diff):
                grad[j] += factor * x
        weights = [
            w + 0.6 * (g / len(diffs) - 0.012 * w) for w, g in zip(weights, grad)
        ]
    return tuple(weights)


@lru_cache(1)
def weights():
    return fit()


def rerank(slot, hit):
    p, rrf, bm, cos = hit
    score = (
        sum(w * x for w, x in zip(weights(), features(slot, p))) + 0.18 * cos + rrf * 5
    )
    return score, rrf, bm
