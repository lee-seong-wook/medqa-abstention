"""BM25: score documents by shared words, giving rare words more weight."""
import copy
import math
import re
from collections import Counter

STOPWORDS = set("a an and are as at be been by can could did do does for from had has have how in into is it its "
                "may more not of on or should than that the their there these this those to was were what when "
                "which who will with would".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.counts = {doc_id: Counter(tokenize(text)) for doc_id, text in corpus.items()}
        self.lengths = {doc_id: sum(c.values()) for doc_id, c in self.counts.items()}
        self.avg_len = sum(self.lengths.values()) / len(self.lengths)
        doc_freq = Counter(word for c in self.counts.values() for word in c)
        n = len(corpus)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def with_document(self, doc_id, text):
        """The same index with one document's text replaced (word rarity is left as it was)."""
        other = copy.copy(self)
        counts = Counter(tokenize(text))
        other.counts = {**self.counts, doc_id: counts}
        other.lengths = {**self.lengths, doc_id: sum(counts.values())}
        return other

    def score(self, words, doc_id):
        counts = self.counts[doc_id]
        norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / self.avg_len)
        return sum(self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + norm) for w in words if w in counts)

    def search(self, query, k=5, exclude=()):
        """Top-k document ids. `exclude` keeps a second search from returning the same abstracts."""
        words = set(tokenize(query))
        scored = [(self.score(words, d), d) for d in self.counts if d not in exclude]
        return [d for s, d in sorted(scored, key=lambda x: (-x[0], x[1]))[:k] if s > 0]
