# PDF RAG Chatbot

Upload PDFs, ask questions, get answers with page-level citations.

Built by Dhruv Rabadiya — final-year B.Tech, MIT-WPU Pune.

## How it works

```
PDF(s) ──► pypdf text extraction (page numbers kept)
       ──► overlapping chunking (180 words, 40-word overlap)
       ──► BM25 index (implemented from scratch, no vector DB needed)
       ──► top-k retrieval for the question
       ──► answer generation
             ├─ LLM (OpenAI or Gemini) if an API key is set — grounded, cited
             └─ extractive fallback from retrieved chunks — no key needed
       ──► answer + [file.pdf, p.N] citations
```

Design choices:
- **Runs anywhere:** no GPU, no vector database, no API key required for the demo.
- **Citations always:** every answer points to the exact source page, so users can verify it.
- **Honest fallback:** a chunk must match enough of the question's terms to count; if nothing does, it says so instead of guessing.
- **Never crashes on the LLM:** bad key, rate limit or network error falls back to extractive answers.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional LLM answers:

```bash
export OPENAI_API_KEY=...   # or GEMINI_API_KEY=...
streamlit run app.py
```

CLI:

```bash
python cli.py your.pdf --ask "What is this document about?"
```

## Deploy (Hugging Face Spaces)

1. Create a new Space with the Streamlit SDK.
2. Push `app.py`, `rag.py`, and `requirements.txt`.
3. Optionally add `OPENAI_API_KEY` / `GEMINI_API_KEY` as Space secrets.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/
```

## Known limitations

- Retrieval is lexical (BM25): synonyms and paraphrases are missed until embeddings are added.
- Scanned PDFs need OCR (not included).
- No quantitative evaluation yet; see roadmap.

## Roadmap

- Semantic embeddings (sentence-transformers) + hybrid BM25/vector retrieval
- Reranking of retrieved chunks
- Answer-quality evaluation set (faithfulness / citation accuracy)
