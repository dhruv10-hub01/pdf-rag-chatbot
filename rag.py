"""PDF RAG chatbot core: extract -> chunk -> BM25 retrieve -> cited answer.

Design choices (kept deliberately light so it runs anywhere, no GPU/API key needed):
- pypdf for text extraction, keeping page numbers for citations.
- Overlapping word-window chunking so answers don't lose context at boundaries.
- BM25 ranking implemented from scratch (no vector DB dependency).
- Answer generation: uses an LLM if OPENAI_API_KEY or GEMINI_API_KEY is set,
  otherwise falls back to an extractive answer built from the top chunks.
  Either way, every answer carries [file, p.N] citations.
"""
from __future__ import annotations

import io
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

from pypdf import PdfReader

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "what", "which", "who", "when", "where", "why", "how", "does", "do", "did",
    "for", "on", "with", "as", "at", "by", "from", "that", "this", "it", "its",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    tokens: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"[{self.source}, p.{self.page}]"


def extract_pages(pdf_bytes: bytes, source: str) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, re.sub(r"\s+", " ", text)))
    if not pages:
        raise ValueError(f"No extractable text in {source} (scanned PDF? OCR needed).")
    return pages


def chunk_pages(pages: list[tuple[int, str]], source: str,
                chunk_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = max(1, chunk_words - overlap_words)
    for page_no, text in pages:
        words = text.split()
        if len(words) <= chunk_words:
            chunks.append(Chunk(text=text, source=source, page=page_no))
            continue
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + chunk_words])
            if piece:
                chunks.append(Chunk(text=piece, source=source, page=page_no))
            if start + chunk_words >= len(words):
                break
    for c in chunks:
        c.tokens = tokenize(c.text)
    return chunks


class BM25Index:
    """Okapi BM25 over chunks. k1/b are the standard defaults."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.avg_len = sum(len(c.tokens) for c in chunks) / max(1, len(chunks))
        df: Counter[str] = Counter()
        for c in chunks:
            df.update(set(c.tokens))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(c.tokens) for c in chunks]

    def search(self, query: str, top_k: int = 4,
               min_coverage: float = 0.4) -> list[tuple[Chunk, float]]:
        """Top-k chunks by BM25. A chunk must contain at least `min_coverage` of the
        distinct query terms, so one stray shared word is not treated as relevance."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scored = []
        for chunk, tf in zip(self.chunks, self.tf):
            score = 0.0
            if sum(1 for t in q_set if t in tf) / len(q_set) < min_coverage:
                continue
            dl = len(chunk.tokens) or 1
            for t in q_tokens:
                if t not in tf:
                    continue
                denom = tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                score += self.idf.get(t, 0.0) * (tf[t] * (self.k1 + 1)) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def _llm_answer(question: str, hits: list[tuple[Chunk, float]]) -> str | None:
    """Generate a grounded answer with an LLM if a key is configured."""
    context = "\n\n".join(f"{c.citation} {c.text}" for c, _ in hits)
    prompt = (
        "Answer the question using ONLY the context below. Cite sources inline "
        "like [file.pdf, p.3]. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    try:
        import requests
    except ImportError:
        return None

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_key}"},
            json={"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                  "messages": [{"role": "user", "content": prompt}], "temperature": 0},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": gemini_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    return None


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _best_sentences(chunk: Chunk, q_terms: set[str], n: int = 2, max_chars: int = 320) -> str:
    """The n sentences of a chunk sharing the most terms with the question, in original order."""
    sentences = SENTENCE_RE.split(chunk.text)
    scored = [(len(q_terms & set(tokenize(s))), i) for i, s in enumerate(sentences)]
    best = sorted((x for x in scored if x[0] > 0), key=lambda x: (-x[0], x[1]))[:n]
    snippet = " ".join(sentences[i] for _, i in sorted(best, key=lambda x: x[1])) or chunk.text
    return snippet if len(snippet) <= max_chars else snippet[: max_chars - 3].rsplit(" ", 1)[0] + "…"


def _extractive_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    q_terms = set(tokenize(question))
    lines = ["Based on the document:"]
    for chunk, _ in hits[:3]:
        lines.append(f"- {_best_sentences(chunk, q_terms)} {chunk.citation}")
    return "\n".join(lines)


@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    used_llm: bool


class PDFChatbot:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.index: BM25Index | None = None

    def add_pdf(self, pdf_bytes: bytes, source: str) -> int:
        new = chunk_pages(extract_pages(pdf_bytes, source), source)
        self.chunks.extend(new)
        self.index = BM25Index(self.chunks)
        return len(new)

    def ask(self, question: str, top_k: int = 4) -> Answer:
        if not self.index:
            raise ValueError("Upload at least one PDF first.")
        hits = self.index.search(question, top_k=top_k)
        if not hits:
            return Answer("I couldn't find anything relevant in the uploaded PDF(s).", [], False)
        note = ""
        try:
            llm = _llm_answer(question, hits)
        except Exception as e:  # bad key, rate limit, network error, unexpected response shape
            llm, note = None, f"_LLM unavailable ({type(e).__name__}); showing extracted passages instead._\n\n"
        if llm:
            return Answer(llm, [c for c, _ in hits], True)
        return Answer(note + _extractive_answer(question, hits), [c for c, _ in hits], False)
