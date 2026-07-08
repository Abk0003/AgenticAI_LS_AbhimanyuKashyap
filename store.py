"""
Dead simple retrieval store. Using TF-IDF instead of a neural embedding
model on purpose - no API cost, no download, and it's plenty good for
grounding/citation lookups where exact terms tend to matter anyway
(policy numbers, names, dates - the stuff embeddings sometimes blur).
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ChunkStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        texts = [c["text"] for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query, k=5):
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked[:k]:
            if scores[idx] <= 0:
                continue
            results.append({**self.chunks[idx], "score": float(scores[idx])})
        return results

    def get_by_source(self, source):
        return [c for c in self.chunks if c["source"] == source]

    def all_sources(self):
        return sorted(set(c["source"] for c in self.chunks))
