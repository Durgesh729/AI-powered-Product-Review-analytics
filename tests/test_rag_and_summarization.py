"""Tests for embeddings, vector store, RAG chatbot grounding, and 8-section AI Insights Executive Report."""

import pandas as pd

from src.aspect_analysis import AspectSentimentAnalyzer
from src.complaint_extraction import extract_complaints_from_dataframe
from src.embeddings import EmbeddingEngine
from src.genai_evaluation import evaluate_genai_heuristic
from src.rag_pipeline import ReviewRAGPipeline, chunk_review_text
from src.sentiment_engine import build_sentiment_summary
from src.summarization import EXECUTIVE_REPORT_HEADINGS, generate_ai_summary
from src.vector_store import VectorStore


def test_chunk_review_text_splits_long_reviews():
    short = "Works great and arrived on time."
    assert chunk_review_text(short, chunk_words=50) == [short]

    long_txt = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_review_text(long_txt, chunk_words=100, overlap_words=20)
    assert len(chunks) >= 3


def test_rag_retrieves_relevant_gives_simple_answer_and_refuses_unrelated():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002", "REV-00003", "REV-00004", "REV-00005"],
        "full_text": [
            "Battery drains quickly and dies before afternoon.",
            "The battery lasts only two hours, terrible battery life.",
            "SanDisk memory card works great and best price anywhere!",
            "SanDisk microSD card is dependable and fast for my camera.",
            "Screen display is bright and crisp for watching movies.",
        ],
        "predicted_sentiment": ["Negative", "Negative", "Positive", "Positive", "Positive"],
        "rating": [1.0, 1.0, 5.0, 5.0, 5.0],
    })

    embedder = EmbeddingEngine()
    rag = ReviewRAGPipeline(embedder=embedder, vector_store=VectorStore())
    stats = rag.index_dataframe(df)
    assert stats["indexed_reviews"] == 5

    ans_batt = rag.answer_question("Is battery life a major issue?")
    assert ans_batt["has_sufficient_evidence"] is True
    top_ids = [ev["review_id"] for ev in ans_batt["retrieved_evidence"][:2]]
    assert "REV-00001" in top_ids or "REV-00002" in top_ids

    ans_best = rag.answer_question("Which product is the best and most dependable?")
    assert ans_best["has_sufficient_evidence"] is True
    assert "sandisk" in ans_best["answer"].lower()
    assert "sim=" not in ans_best["answer"].lower()
    assert "[local extractive rag fallback" not in ans_best["answer"].lower()

    ans_worst = rag.answer_question("which is worst among all")
    assert ans_worst["has_sufficient_evidence"] is True
    assert "REV-00001" in ans_worst["answer"] or "REV-00002" in ans_worst["answer"]

    ans_hi = rag.answer_question("hi")
    assert ans_hi["has_sufficient_evidence"] is True
    assert "reviews" in ans_hi["answer"].lower()

    ans_ood = rag.answer_question("What is the capital of France and GDP of Japan?")
    assert ans_ood["has_sufficient_evidence"] is False
    assert "insufficient evidence" in ans_ood["answer"].lower()


def test_grounded_summary_contains_required_8_sections_and_low_data_notice():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002", "REV-00003"],
        "full_text": [
            "Battery drains quickly and product heats up.",
            "Great camera quality and fast delivery!",
            "Packaging was torn on arrival.",
        ],
        "review_text": [
            "Battery drains quickly and product heats up.",
            "Great camera quality and fast delivery!",
            "Packaging was torn on arrival.",
        ],
        "predicted_sentiment": ["Negative", "Positive", "Negative"],
        "rating": [1.0, 5.0, 2.0],
    })
    summary = build_sentiment_summary(df)
    absa = AspectSentimentAnalyzer().analyze_dataframe(df)
    cmps = extract_complaints_from_dataframe(df)

    res = generate_ai_summary(df, summary, absa, cmps)
    md = res["summary_markdown"]
    assert res["is_fallback"] is True
    assert "local template-based executive report" in res["mode"].lower()
    assert "generated deterministically" not in md.lower()
    for heading in EXECUTIVE_REPORT_HEADINGS:
        assert heading in md
    assert "Insufficient Sample Size Notice" in md


def test_executive_report_fallback_and_external_llm_modes():
    df = pd.DataFrame({
        "review_id": [f"REV-{i:05d}" for i in range(1, 9)],
        "full_text": [
            "Great SanDisk memory card performance and fast speed.",
            "SanDisk card works reliably and great value for money.",
            "Excellent storage performance and reliable build quality.",
            "Great value and fast read speed on my camera.",
            "Stopped working after two days and lost my files.",
            "Card stopped working after one week, completely defective.",
            "Works as expected, average transfer speed.",
            "Great price and works fine.",
        ],
        "review_text": [
            "Great SanDisk memory card performance and fast speed.",
            "SanDisk card works reliably and great value for money.",
            "Excellent storage performance and reliable build quality.",
            "Great value and fast read speed on my camera.",
            "Stopped working after two days and lost my files.",
            "Card stopped working after one week, completely defective.",
            "Works as expected, average transfer speed.",
            "Great price and works fine.",
        ],
        "predicted_sentiment": ["Positive", "Positive", "Positive", "Positive", "Negative", "Negative", "Neutral", "Positive"],
        "rating": [5.0, 5.0, 5.0, 4.0, 1.0, 1.0, 3.0, 5.0],
    })
    summary = build_sentiment_summary(df)
    absa = AspectSentimentAnalyzer().analyze_dataframe(df)
    cmps = extract_complaints_from_dataframe(df)

    # 1. Local fallback mode checks
    fallback_res = generate_ai_summary(df, summary, absa, cmps)
    md = fallback_res["summary_markdown"]
    assert fallback_res["is_fallback"] is True
    for heading in EXECUTIVE_REPORT_HEADINGS:
        assert heading in md
    assert "Problem Identified:" in md
    assert "Why It Matters:" in md
    assert "Suggested Action:" in md
    # Aspect coverage limitation transparently reports unmentioned aspects like Battery
    assert "Battery" in md
    assert "Coverage Limitation" in md

    eval_fb = evaluate_genai_heuristic(md, fallback_res["source_context"], task_type="summary")
    assert eval_fb["completeness"] == 5
    assert eval_fb["overall_score"] >= 4.0

    # 2. External LLM mode check (mocked client)
    class MockExternalLLM:
        def is_external_available(self):
            return True

        def generate(self, prompt, temperature=0.2, max_tokens=1800):
            assert "Verified Dataset Metrics" in prompt or "Total Analyzed Reviews: 8" in prompt
            fake_report = "\n\n".join(
                f"{h}\nCustomer review evidence shows 62.5% positive feedback across 8 reviews ([REV-00001], [REV-00005])."
                for h in EXECUTIVE_REPORT_HEADINGS
            )
            return {
                "ok": True,
                "text": fake_report,
                "provider": "mock-gemini",
                "model": "mock-flash",
                "latency_sec": 0.12,
            }

    llm_res = generate_ai_summary(df, summary, absa, cmps, llm_client=MockExternalLLM())
    assert llm_res["is_fallback"] is False
    assert llm_res["mode"] == "External LLM (mock-gemini)"
    assert llm_res["model_used"] == "mock-flash"
    for heading in EXECUTIVE_REPORT_HEADINGS:
        assert heading in llm_res["summary_markdown"]
