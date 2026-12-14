"""Answer questions about a PDF: retrieve the best chunks, then the LLM answers with page citations."""
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MIN_SCORE = 0.65  # below this, the question is probably not about the document
NOT_FOUND = "I couldn't find this in the document."

RULES = f"""You answer questions about a document using ONLY the numbered excerpts provided.
Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge.
- After each sentence, cite the page it came from, like (p. 12).
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"
- Keep answers short and clear: 2 to 5 sentences, or a short list if the question asks for several items."""


def build_context(hits):
    """Format the retrieved chunks as numbered excerpts with their page numbers."""
    return "\n\n".join(
        f"[Excerpt {i} | page {hit['page']}]\n{hit['text']}"
        for i, hit in enumerate(hits, start=1)
    )


def answer(question, retriever, k=4):
    """Return (answer_text, hits). Skips the LLM if no chunk is similar enough."""
    hits = retriever.search(question, k=k)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return NOT_FOUND, hits

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_completion_tokens=2048,
        messages=[
            {"role": "system", "content": RULES},
            {"role": "user", "content": f"EXCERPTS:\n{build_context(hits)}\n\nQUESTION: {question}"},
        ],
    )
    choice = response.choices[0]
    if choice.finish_reason == "length":
        return "⚠️ The answer was cut off. Please try again.", hits
    return choice.message.content.strip(), hits


if __name__ == "__main__":
    from ingest import chunk_pages, read_pages
    from retriever import Retriever

    retriever = Retriever(chunk_pages(read_pages("docs/nist-ai-rmf.pdf")))
    questions = [
        "What are the four functions of the AI RMF?",
        "What makes an AI system trustworthy?",
        "What is the capital of France?",
    ]
    for question in questions:
        text, hits = answer(question, retriever)
        print(f"\nQ: {question}")
        print(f"Top similarity score: {hits[0]['score']:.2f}")
        print(f"A: {text}")