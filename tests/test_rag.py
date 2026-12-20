import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag
from rag import BM25Index, PDFChatbot, _extractive_answer, chunk_pages, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("What is the RAG pipeline?") == ["rag", "pipeline"]


def test_chunking_overlaps_and_keeps_page():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_pages([(3, text)], "doc.pdf", chunk_words=180, overlap_words=40)
    assert len(chunks) > 2
    assert all(c.page == 3 and c.source == "doc.pdf" for c in chunks)
    assert chunks[0].citation == "[doc.pdf, p.3]"


def test_bm25_ranks_relevant_chunk_first():
    chunks = chunk_pages(
        [(1, "The EV charging station uses RFID authorisation and current sensors."),
         (2, "Bayesian inference guesses a character from player answers.")],
        "doc.pdf",
    )
    hits = BM25Index(chunks).search("How does RFID authorisation work?")
    assert hits and hits[0][0].page == 1


def test_off_topic_question_is_not_answered():
    chunks = chunk_pages([(1, "The charging system logs energy and computes the bill.")], "doc.pdf")
    assert BM25Index(chunks).search("What is the capital of France system?") == []


def test_extractive_answer_surfaces_the_relevant_sentence():
    filler = "The committee reviewed general background material about the scope. " * 8
    page = filler + "The warranty period for the battery pack is 8 years. " + filler
    chunks = chunk_pages([(7, page)], "report.pdf")
    q = "What is the warranty period for the battery?"
    answer = _extractive_answer(q, BM25Index(chunks).search(q))
    assert "8 years" in answer and "[report.pdf, p.7]" in answer


def test_llm_failure_falls_back_to_extractive(monkeypatch):
    def boom(question, hits):
        raise ConnectionError("network down")
    monkeypatch.setattr(rag, "_llm_answer", boom)
    bot = PDFChatbot()
    bot.chunks = chunk_pages([(2, "RFID authorisation checks the user card before charging.")], "doc.pdf")
    bot.index = BM25Index(bot.chunks)
    ans = bot.ask("How does RFID authorisation work?")
    assert not ans.used_llm and "RFID" in ans.text and "ConnectionError" in ans.text
    assert ans.sources[0].citation == "[doc.pdf, p.2]"
