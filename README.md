# 📄 DocGenius RAG — Chat with Your PDFs, with Citations and Evaluation

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![RAG](https://img.shields.io/badge/RAG-retrieval--augmented-purple)
![License](https://img.shields.io/badge/License-MIT-green)

**🌐 Live demo:** [mounika-doc-genius.streamlit.app](https://mounika-doc-genius.streamlit.app)

A **Retrieval-Augmented Generation (RAG)** app that answers questions about any PDF using **only the document's content**. Every answer cites its **page numbers**, shows the source text, and says **"I couldn't find this in the document"** when the answer isn't there. The system is **evaluated with real metrics**, not just demos.

![Answer with sources](images/answer.jpeg)

---

## ✨ Features

- 📑 **Page-cited answers**: every sentence cites the PDF page it came from
- 🔍 **Transparent sources**: see the exact text chunks and similarity scores behind each answer
- 🚫 **Two-layer "I don't know"**: a similarity threshold blocks off-topic questions, and the LLM refuses when the excerpts don't contain the answer
- 💸 **Free to run**: local embeddings (no API needed) + Groq's free LLM API
- 📊 **Measured, not guessed**: retrieval accuracy, citation accuracy, refusal rate and a chunk-size experiment

![Not found](images/not-found.jpeg)

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A[PDF] --> B[Read pages<br/>+ clean text]
    B --> C[Chunk<br/>200 words, page-aware]
    C --> D[Embeddings<br/>bge-small, local]
    Q[Question] --> E[Cosine similarity<br/>search with NumPy]
    D --> E
    E --> F{Top score<br/>≥ 0.65?}
    F -- No --> G[I couldn't find this]
    F -- Yes --> H[Groq LLM<br/>answer only from excerpts]
    H --> I[Answer + page citations<br/>+ sources]
```

1. **Ingest:** `pypdf` reads each page; text cleaning rejoins words split across lines (e.g., "orga- nizations").
2. **Chunk:** each page is split into 200-word chunks with 40-word overlap. Chunks never cross pages, so citations are exact.
3. **Embed:** `fastembed` turns chunks into 384-dimension vectors locally (BAAI/bge-small-en-v1.5).
4. **Retrieve:** the question is embedded and compared to every chunk with cosine similarity (written in NumPy).
5. **Answer:** if the best match passes the threshold, the top 4 chunks go to the LLM with strict grounding rules.

---

## 📊 Evaluation

Tested on the **NIST AI Risk Management Framework** (48 pages, 114 chunks).

**Method:** an LLM wrote one question for each of 30 random chunks (a *synthetic evaluation set*). Each chunk's page is the correct answer. I **reviewed the questions by hand** and removed 2 vague ones, leaving **28**. I also wrote **10 questions the document doesn't answer**: 5 easy (off-topic) and 5 hard (AI topics not covered in this document).

### Retrieval and answers (28 in-scope questions)

| Metric | Result | Meaning |
|---|---|---|
| Hit@1 | **46%** | Correct page ranked first |
| Hit@4 | **82%** | Correct page among the 4 chunks sent to the LLM |
| MRR | **0.61** | Correct page appears at position ~1–2 on average |
| Answered | **93%** | Not wrongly refused |
| Cited correct page | **75%** | Answer cited the exact source page |

### "I don't know" behavior (10 out-of-scope questions)

| Type | Correctly refused | Blocked by threshold alone |
|---|---|---|
| Easy (e.g., cookies, sports) | **100%** | 100% |
| Hard (e.g., EU AI Act, GPT-4) | **100%** | 80% |

**Key finding:** the lowest in-scope score was **0.68**, while the highest *hard* out-of-scope score was **0.67**. A threshold alone can't separate them, because they're only 0.01 apart. One hard question passed the threshold and was **caught by the LLM grounding rule**. This shows why **both layers are needed**.

### Chunk-size experiment (retrieval only, no LLM)

| Chunk words | Chunks | Hit@1 | Hit@4 | MRR |
|---|---|---|---|---|
| 100 | 207 | 0.39 | 0.79 | 0.56 |
| **200** ✅ | **114** | **0.46** | **0.82** | **0.61** |
| 300 | 80 | 0.46 | 0.79 | 0.58 |
| 400 | 64 | 0.46 | 0.75 | 0.57 |

200-word chunks gave the best Hit@4 and MRR, so the app uses them. Hit@1 stays flat from 200 to 400 words, which suggests chunk size isn't the main bottleneck. **Hybrid search or a reranker** would be the next lever.

**Honest caveats:**
- With 28 questions, one question ≈ 3.6%, so small differences (e.g., 0.82 vs 0.79) are within one question.
- Some "misses" are likely correct: the same fact can appear on several pages, but the ground truth counts only the page each question came from.
- Questions were generated from 200-word chunks, which may slightly favor that size.

---

## 🧠 Engineering Decisions

| Decision | Why |
|---|---|
| **Page-aware chunking** | Chunks never span two pages, so every citation points to one exact page |
| **Chunk overlap (40 words)** | Text cut at a chunk boundary still appears whole in the next chunk |
| **Vector search in NumPy** | Simple, transparent, and fast enough for documents up to 150 pages; no vector database needed |
| **Local embeddings** | Free, private and no rate limits |
| **Two-layer refusal** | The threshold blocks clearly off-topic questions cheaply (no LLM call); the LLM rule catches related-but-unanswered ones |
| **Temperature 0** | Consistent, factual answers |
| **150-page upload limit** | Keeps the public demo fast and protects the free API quota |

---

## 🛠️ Tech Stack

**Python** · **pypdf** · **fastembed** (BAAI/bge-small-en-v1.5) · **NumPy** · **Groq LLM API** · **pandas** · **Streamlit** · **Streamlit Community Cloud**

---

## 📁 Project Structure

```
doc-genius-rag/
├── app.py              # Streamlit chat app
├── ingest.py           # PDF reading, text cleaning, page-aware chunking
├── retriever.py        # Embeddings + cosine similarity search
├── rag.py              # Threshold check + grounded LLM answer with citations
├── eval_build.py       # Builds the synthetic question set
├── eval_run.py         # Retrieval, citation and refusal metrics
├── eval_chunks.py      # Chunk-size experiment
├── eval/               # Questions, results and experiment CSVs
├── docs/
│   └── nist-ai-rmf.pdf # Sample document (U.S. government, public domain)
├── images/             # README screenshots
├── requirements.txt
└── .env.example
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/mounika07chinta/doc-genius-rag.git
cd doc-genius-rag
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add a free [Groq](https://console.groq.com) API key. Then run:

```bash
streamlit run app.py
```

**Reproduce the evaluation:**
```bash
python eval_run.py       # retrieval, citation and refusal metrics
python eval_chunks.py    # chunk-size experiment (no API calls)
```

---

## ⚠️ Limitations

- **Scanned PDFs** (images of text) aren't supported, because there's no OCR.
- Citations use **PDF page numbers** (position in the file), which can differ from the numbers printed on the pages.
- One document at a time; no memory of earlier questions in the chat.
- The evaluation set is small (28 + 10 questions) and synthetic, so the numbers are estimates.

## 🔮 Future Improvements

- **Hybrid search** (keyword BM25 + embeddings) and a **reranker** to improve Hit@1
- Multi-document search
- OCR for scanned PDFs
- LLM-judged faithfulness scoring for answers

---

## 🙏 Credits

- Inspired by [DocGenius](https://github.com/KalyanM45/DocGenius-Revolutionizing-PDFs-with-AI) from [AI-Project-Gallery](https://github.com/KalyanM45/AI-Project-Gallery). This independent version adds page citations, a two-layer refusal system, free local embeddings and a full evaluation.
- Sample document: [NIST AI 100-1, AI Risk Management Framework](https://doi.org/10.6028/NIST.AI.100-1) (U.S. government work, public domain).

## 📄 License

MIT

---

**Built by Mounika Chinta** · [GitHub](https://github.com/mounika07chinta)