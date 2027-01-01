"""The credit policy as numbered clauses, and a retriever that finds the clauses relevant to a case."""

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

CLAUSE = re.compile(r"^\[(CP-\d+\.\d+)\]\s+(.*)$", re.M)


def load(path=config.POLICY) -> dict:
    return dict(CLAUSE.findall(path.read_text()))


@dataclass
class Retriever:
    clauses: dict

    def __post_init__(self):
        self.ids = list(self.clauses)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(self.clauses.values())

    def search(self, query: str, k: int = 4) -> list:
        scores = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        return [self.ids[i] for i in np.argsort(-scores)[:k] if scores[i] > 0]
