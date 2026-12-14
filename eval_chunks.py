"""Experiment: compare chunk sizes using retrieval metrics only (no LLM calls).
Questions are matched by page number, so any chunk size can be scored."""
import pandas as pd

from ingest import chunk_pages, read_pages
from retriever import Retriever

K = 4
SETTINGS = [(100, 20), (200, 40), (300, 60), (400, 80)]  # (chunk words, overlap words)


def evaluate(retriever, questions):
    """Hit@1, Hit@K and MRR for one retriever."""
    ranks = []
    for item in questions.itertuples():
        pages = [hit["page"] for hit in retriever.search(item.question, k=K)]
        ranks.append(pages.index(item.page) + 1 if item.page in pages else None)
    ranks = pd.Series(ranks, dtype="float")
    return {
        "hit@1": (ranks == 1).mean(),
        f"hit@{K}": ranks.notna().mean(),
        "mrr": (1 / ranks).fillna(0).mean(),
    }


def main():
    questions = pd.read_csv("eval/questions.csv")
    pages = read_pages("docs/nist-ai-rmf.pdf")
    rows = []
    for size, overlap in SETTINGS:
        chunks = chunk_pages(pages, chunk_words=size, overlap_words=overlap)
        scores = evaluate(Retriever(chunks), questions)
        rows.append({"chunk_words": size, "overlap": overlap, "chunks": len(chunks), **scores})
        print(f"Done: {size}-word chunks")

    table = pd.DataFrame(rows)
    table.to_csv("eval/chunk_experiment.csv", index=False)
    print("\n" + table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()