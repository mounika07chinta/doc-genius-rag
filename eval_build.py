"""Build an evaluation set: for random chunks, the LLM writes a question that chunk answers.
The chunk's page becomes the correct answer for retrieval. Review the CSV by hand afterwards."""
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from ingest import chunk_pages, read_pages

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
NUM_QUESTIONS = 30
OUTPUT = Path("eval") / "questions.csv"

PROMPT = """Write ONE specific question that can be answered using only the excerpt below.
It should sound like a question a real reader would ask, and must not mention
"the excerpt", "the text" or "the passage". Return JSON: {"question": "..."}

EXCERPT:
"""


def main():
    chunks = chunk_pages(read_pages("docs/nist-ai-rmf.pdf"))
    chunks = [c for c in chunks if len(c["text"].split()) >= 80]  # skip tiny chunks
    random.seed(42)  # same sample every run, so results are reproducible
    sample = random.sample(chunks, NUM_QUESTIONS)

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    rows = []
    for i, chunk in enumerate(sample, start=1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_completion_tokens=1024,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": PROMPT + chunk["text"]}],
            )
            question = json.loads(response.choices[0].message.content)["question"]
        except Exception as error:
            print(f"{i}/{NUM_QUESTIONS}: skipped ({error})")
            continue
        rows.append({"question": question, "page": chunk["page"], "source_text": chunk["text"]})
        print(f"{i}/{NUM_QUESTIONS} (page {chunk['page']}): {question}")
        time.sleep(2)  # stay under the free API rate limit

    OUTPUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(rows)} questions to {OUTPUT}")


if __name__ == "__main__":
    main()