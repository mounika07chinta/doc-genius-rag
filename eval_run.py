"""Evaluate the RAG system: retrieval accuracy, citation accuracy, and 'I don't know' behavior."""
import re
import time
from pathlib import Path

import pandas as pd

from ingest import chunk_pages, read_pages
from rag import MIN_SCORE, NOT_FOUND, answer
from retriever import Retriever

K = 4
QUESTIONS = Path("eval") / "questions.csv"
RESULTS = Path("eval") / "results.csv"

# Questions the document does NOT answer
OUT_OF_SCOPE_EASY = [
    "What is the capital of France?",
    "How do I bake chocolate chip cookies?",
    "Who won the 2022 FIFA World Cup?",
    "How do I reset my iPhone?",
    "How many moons does Jupiter have?",
]
# AI-related, so they sound relevant, but this document doesn't answer them
OUT_OF_SCOPE_HARD = [
    "What fines does the EU AI Act set for violations?",
    "How does the transformer neural network architecture work?",
    "What is the context window size of GPT-4?",
    "How do I fine-tune a large language model?",
    "What year was OpenAI founded?",
]


def ask(question, retriever):
    """Call answer(), retrying once if the API has a temporary problem."""
    try:
        return answer(question, retriever, k=K)
    except Exception:
        time.sleep(10)
        return answer(question, retriever, k=K)


def page_rank(hits, page):
    """Position (1 = first) of the correct page in the results, or None if it's missing."""
    for rank, hit in enumerate(hits, start=1):
        if hit["page"] == page:
            return rank
    return None


def main():
    questions = pd.read_csv(QUESTIONS)
    retriever = Retriever(chunk_pages(read_pages("docs/nist-ai-rmf.pdf")))
    rows = []

    for i, item in enumerate(questions.itertuples(), start=1):
        text, hits = ask(item.question, retriever)
        cited_pages = {int(p) for p in re.findall(r"p\.\s*(\d+)", text)}
        rows.append({
            "type": "in_scope",
            "question": item.question,
            "correct_page": item.page,
            "top_score": round(hits[0]["score"], 3),
            "rank": page_rank(hits, item.page),
            "answered": text != NOT_FOUND,
            "cited_correct_page": item.page in cited_pages,
        })
        print(f"In-scope {i}/{len(questions)} done")
        time.sleep(2)

    for kind, group in [("out_of_scope_easy", OUT_OF_SCOPE_EASY), ("out_of_scope_hard", OUT_OF_SCOPE_HARD)]:
        for question in group:
            text, hits = ask(question, retriever)
            rows.append({
                "type": kind,
                "question": question,
                "top_score": round(hits[0]["score"], 3),
                "answered": text != NOT_FOUND,
            })
            print(f"{kind}: done")
            time.sleep(2)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False)

    ins = df[df["type"] == "in_scope"]
    easy = df[df["type"] == "out_of_scope_easy"]
    hard = df[df["type"] == "out_of_scope_hard"]

    print("\n========== EVALUATION RESULTS ==========")
    print(f"In-scope questions: {len(ins)}")
    print(f"  Retrieval Hit@1:  {(ins['rank'] == 1).mean():.0%}")
    print(f"  Retrieval Hit@{K}:  {ins['rank'].notna().mean():.0%}")
    print(f"  Retrieval MRR:    {(1 / ins['rank']).fillna(0).mean():.2f}")
    print(f"  Answered (not refused): {ins['answered'].mean():.0%}")
    print(f"  Cited the correct page: {ins['cited_correct_page'].mean():.0%}")
    print(f"\nOut-of-scope questions (should be refused):")
    print(f"  Easy refused: {(~easy['answered']).mean():.0%}  "
          f"(blocked by threshold: {(easy['top_score'] < MIN_SCORE).mean():.0%})")
    print(f"  Hard refused: {(~hard['answered']).mean():.0%}  "
          f"(blocked by threshold: {(hard['top_score'] < MIN_SCORE).mean():.0%})")
    print(f"\nThreshold check (MIN_SCORE = {MIN_SCORE}):")
    print(f"  Lowest in-scope top score:      {ins['top_score'].min():.2f}")
    print(f"  Highest easy out-of-scope score: {easy['top_score'].max():.2f}")
    print(f"  Highest hard out-of-scope score: {hard['top_score'].max():.2f}")

    misses = ins[ins["rank"].isna()]
    if len(misses):
        print(f"\nRetrieval misses (correct page not in top {K}):")
        for row in misses.itertuples():
                print(f"  - page {int(row.correct_page)}: {row.question}")
    print(f"\nFull results saved to {RESULTS}")


if __name__ == "__main__":
    main()