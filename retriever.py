"""Turn chunks into embeddings and find the chunks most similar to a question."""
import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Retriever:
    """Holds the chunk embeddings and searches them with cosine similarity."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.model = TextEmbedding(MODEL_NAME)
        vectors = np.array(list(self.model.passage_embed([c["text"] for c in chunks])))
        # Normalize each vector to length 1, so a dot product equals cosine similarity
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, question, k=4):
        """Return the k chunks most similar to the question, best first."""
        query = np.array(list(self.model.query_embed(question)))[0]
        query = query / np.linalg.norm(query)
        scores = self.vectors @ query
        top = np.argsort(scores)[::-1][:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    from ingest import chunk_pages, read_pages

    chunks = chunk_pages(read_pages("docs/nist-ai-rmf.pdf"))
    retriever = Retriever(chunks)
    questions = [
        "What are the four functions of the AI RMF?",
        "What makes an AI system trustworthy?",
    ]
    for question in questions:
        print(f"\nQ: {question}")
        for hit in retriever.search(question, k=3):
            print(f"  page {hit['page']} (score {hit['score']:.2f}): {hit['text'][:120]}...")