"""Add logarithms instead of multiplying probabilities, then normalize with the softmax trick."""
from __future__ import annotations

import math

from collections import Counter


class NaiveBayes:
    def fit(self, messages: list[list[str]], labels: list[str]) -> NaiveBayes:
        self.prior = Counter(labels)
        self.counts = {c: Counter() for c in self.prior}
        for words, c in zip(messages, labels):
            self.counts[c].update(words)
        self.vocab = set().union(*self.counts.values())
        self.totals = {c: n.total() + len(self.vocab) for c, n in self.counts.items()}
        return self

    def predict_proba(self, message: list[str]) -> dict[str, float]:
        score = {c: math.log(n) for c, n in self.prior.items()}
        for word in message:
            if word in self.vocab:
                for c in score:
                    score[c] += math.log((self.counts[c][word] + 1) / self.totals[c])
        top = max(score.values())
        weight = {c: math.exp(s - top) for c, s in score.items()}
        total = sum(weight.values())
        return {c: w / total for c, w in weight.items()}
