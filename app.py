"""Streamlit app: upload a PDF and ask questions about it, with page-cited answers."""
import hashlib
import io
from pathlib import Path

import streamlit as st

from ingest import chunk_pages, read_pages
from rag import NOT_FOUND, answer
from retriever import Retriever

SAMPLE_PDF = Path(__file__).parent / "docs" / "nist-ai-rmf.pdf"
MAX_PAGES = 150

st.set_page_config(page_title="DocGenius RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Reading and indexing the PDF...")
def build_retriever(pdf_bytes):
    """Read, chunk and embed a PDF once. Streamlit reuses the result for the same file."""
    pages = read_pages(io.BytesIO(pdf_bytes))
    if not pages or len(pages) > MAX_PAGES:
        return None, len(pages)
    return Retriever(chunk_pages(pages)), len(pages)


def show_sources(hits):
    """Show the retrieved chunks under an answer."""
    with st.expander("Sources"):
        for hit in hits:
            st.markdown(f"**PDF page {hit['page']}** · similarity {hit['score']:.2f}")
            st.caption(hit["text"][:300] + "...")


# --- Sidebar: choose the document ---
with st.sidebar:
    st.header("📄 Document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded:
        pdf_bytes, doc_name = uploaded.getvalue(), uploaded.name
    else:
        pdf_bytes, doc_name = SAMPLE_PDF.read_bytes(), "NIST AI Risk Management Framework (sample)"
    st.caption(f"Using: **{doc_name}**")

st.title("📄 DocGenius: Chat with your PDF")
st.caption(
    "Answers come only from the document, with PDF page citations. "
    "If the answer isn't in the document, it says so."
)

retriever, page_count = build_retriever(pdf_bytes)
if page_count == 0:
    st.error("No text found in this PDF. Scanned PDFs (images of text) aren't supported.")
    st.stop()
if retriever is None:
    st.error(f"This PDF has {page_count} pages. The limit is {MAX_PAGES} pages.")
    st.stop()
st.sidebar.success(f"{page_count} pages indexed")

# --- Start a fresh chat when the document changes ---
doc_id = hashlib.md5(pdf_bytes).hexdigest()
if st.session_state.get("doc_id") != doc_id:
    st.session_state.doc_id = doc_id
    st.session_state.messages = []

if not st.session_state.messages:
    st.info("Try: *What are the four functions of the AI RMF?* or *What makes an AI system trustworthy?*")

# --- Chat history ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("hits"):
            show_sources(message["hits"])

# --- New question ---
if question := st.chat_input("Ask a question about the document"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            try:
                text, hits = answer(question, retriever)
            except Exception:
                text, hits = "⚠️ The AI service had a problem. Please try again in a minute.", []
        text = text.replace("$", "\\$")
        shown_hits = hits if text != NOT_FOUND else []
        st.markdown(text)
        if shown_hits:
            show_sources(shown_hits)

    st.session_state.messages.append({"role": "assistant", "content": text, "hits": shown_hits})