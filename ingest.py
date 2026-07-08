"""
Loads raw text/pdf files from a folder and splits them into overlapping
chunks small enough to cite individually. Nothing fancy here - a sliding
window over sentences, roughly ~120 words per chunk with a bit of overlap
so we don't cut a claim in half at a chunk boundary.
"""

import os
import re
import uuid


def _read_file(path):
    if path.lower().endswith(".pdf"):
        try:
            import pypdf
        except ImportError:
            raise RuntimeError("pypdf not installed, can't read PDFs. pip install pypdf")
        reader = pypdf.PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _split_sentences(text):
    # good enough sentence splitter, not trying to handle every abbreviation
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text, source_name, target_words=120, overlap_sentences=1):
    sentences = _split_sentences(text)
    chunks = []
    current = []
    current_words = 0

    i = 0
    while i < len(sentences):
        sent = sentences[i]
        current.append(sent)
        current_words += len(sent.split())
        if current_words >= target_words or i == len(sentences) - 1:
            chunk_id = f"{source_name}::chunk{len(chunks)}"
            chunks.append({
                "id": chunk_id,
                "source": source_name,
                "text": " ".join(current),
            })
            # step back a sentence or two for overlap so context isn't lost
            i -= (overlap_sentences - 1) if overlap_sentences > 1 else 0
            current = []
            current_words = 0
        i += 1

    return chunks


def load_corpus(folder):
    """Returns a flat list of chunk dicts across every file in the folder."""
    all_chunks = []
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue
        if not fname.lower().endswith((".txt", ".md", ".pdf")):
            continue
        text = _read_file(path)
        source_name = os.path.splitext(fname)[0]
        all_chunks.extend(chunk_text(text, source_name))
    return all_chunks


if __name__ == "__main__":
    chunks = load_corpus("sample_docs")
    print(f"loaded {len(chunks)} chunks from sample_docs/")
    for c in chunks[:3]:
        print("---")
        print(c["id"], "->", c["text"][:100])
