"""Read a PDF and split it into overlapping chunks, keeping the page number of each chunk."""
import re

from pypdf import PdfReader

CHUNK_WORDS = 200
OVERLAP_WORDS = 40


def read_pages(pdf_file):
    """Return a list of (page_number, text). pdf_file can be a file path or an uploaded file."""
    reader = PdfReader(pdf_file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        # Rejoin words the PDF split across lines, like "orga- nizations" -> "organizations"
        text = re.sub(r"(\w)- (\w)", r"\1\2", text)
        if text:
            pages.append((number, text))
    return pages


def chunk_pages(pages, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """Split each page into word chunks that overlap, so text at a boundary isn't lost."""
    chunks = []
    step = chunk_words - overlap_words
    for page_number, text in pages:
        words = text.split()
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_words]
            chunks.append({"page": page_number, "text": " ".join(piece)})
            if start + chunk_words >= len(words):
                break
    return chunks


if __name__ == "__main__":
    pages = read_pages("docs/nist-ai-rmf.pdf")
    chunks = chunk_pages(pages)
    print(f"Pages with text: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    example = chunks[10]
    print(f"\nExample chunk (page {example['page']}):\n{example['text'][:400]}...")