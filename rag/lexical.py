"""rag/lexical.py - a real local vector space, with no model and no download.

The project normally embeds with a provider (Gemini or Ollama). When neither is
available, retrieval cannot stop: this module builds the vectors itself.

It is TF-IDF over two kinds of feature, hashed into a fixed number of dimensions
and L2-normalised, so cosine similarity and MMR work exactly as they do with a
neural embedding:

  * word unigrams        "chunking", "overlap"       weight 1.0
  * character n-grams    "<chunk>", "chun", "hunk"   weight 0.5

Word features carry the meaning a word has; character n-grams carry morphology,
so "chunk", "chunks" and "chunking" stay close to each other, and a typo still
lands near its word. IDF is fitted on the corpus, so a word that appears in every
chunk (like "document" in a document about documents) counts for less than a word
that appears once.

What this is: a genuine vector space. What it is not: a semantic model. It matches
words and word shapes, not synonyms, so "money back" will not find "refund". The
README says so, and the UI says which path is active.

Pure standard library: no numpy, no downloads.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
WORD_WEIGHT = 1.0
NGRAM_WEIGHT = 0.5
NGRAM_RANGE = (3, 5)

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does", "doing",
    "done", "down", "during", "each", "either", "else", "even", "ever", "every", "few",
    "for", "from", "further", "get", "gets", "got", "had", "has", "have", "having", "he",
    "her", "here", "hers", "him", "his", "how", "however", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "let", "like", "made", "make", "makes", "many", "may",
    "me", "might", "more", "most", "much", "must", "my", "need", "needs", "no", "nor",
    "not", "now", "of", "off", "on", "once", "one", "only", "or", "other", "our", "ours",
    "out", "over", "own", "per", "put", "rather", "really", "same", "say", "says", "see",
    "set", "she", "should", "since", "so", "some", "still", "such", "take", "takes", "than",
    "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "thing",
    "things", "think", "this", "those", "though", "through", "to", "too", "two", "under",
    "until", "up", "upon", "us", "use", "used", "uses", "using", "very", "via", "want",
    "wants", "was", "way", "we", "well", "were", "what", "when", "where", "whether",
    "which", "while", "who", "whom", "why", "will", "with", "within", "without", "would",
    "yes", "yet", "you", "your", "yours",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, minus stopwords and one-letter noise."""
    return [
        token
        for token in TOKEN_RE.findall((text or "").lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def features(text: str) -> Counter:
    """The weighted feature counts of one text: words plus character n-grams."""
    words = tokenize(text)
    counts: Counter = Counter()

    for word in words:
        counts["w:" + word] += WORD_WEIGHT
        padded = f"<{word}>"
        for size in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
            for start in range(0, max(len(padded) - size + 1, 0)):
                counts["c:" + padded[start : start + size]] += NGRAM_WEIGHT

    return counts


class LocalEmbedder:
    """TF-IDF over hashed word and character features. Fit it once, then embed."""

    name = "local-tfidf"
    needs_fit = True

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions
        self.idf: dict[str, float] = {}
        self.documents = 0
        self._default_idf = 1.0

    # — fitting ————————————————————————————————————————————
    def fit(self, texts: list[str]) -> "LocalEmbedder":
        """Learn IDF weights from the corpus. Call before embedding chunks."""
        texts = list(texts)
        self.documents = len(texts)
        document_frequency: Counter = Counter()
        for text in texts:
            for feature in features(text):
                document_frequency[feature] += 1

        total = max(self.documents, 1)
        self.idf = {
            feature: math.log((1 + total) / (1 + count)) + 1.0
            for feature, count in document_frequency.items()
        }
        return self

    @property
    def is_fitted(self) -> bool:
        return bool(self.idf)

    # — embedding ——————————————————————————————————————————
    def vector(self, text: str) -> list[float]:
        counts = features(text)
        vector = [0.0] * self.dimensions

        for feature, count in counts.items():
            weight = 1.0 + math.log(count)                       # sublinear term frequency
            weight *= self.idf.get(feature, self._default_idf)   # rare features count more
            index = zlib.crc32(feature.encode("utf-8")) % self.dimensions
            vector[index] += weight

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vector(text)

    # — persistence (the query must be embedded with the same IDF table) —
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"dimensions": self.dimensions, "documents": self.documents, "idf": self.idf},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self, path: Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False
        if data.get("dimensions") != self.dimensions or not data.get("idf"):
            return False
        self.idf = {str(key): float(value) for key, value in data["idf"].items()}
        self.documents = int(data.get("documents", 0))
        return True

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted else "not fitted"
        return f"LocalEmbedder(dimensions={self.dimensions}, {state}, docs={self.documents})"


# The name the earlier version of this module used.
LexicalEmbedder = LocalEmbedder
