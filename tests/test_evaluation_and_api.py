"""Tests for model evaluation honesty, GenAI rubric, prompt experiments, FastAPI, and Streamlit app."""

import io
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.data_ingestion import preprocess_dataset
from src.evaluation import evaluate_sentiment_models
from src.genai_evaluation import evaluate_genai_heuristic
from src.prompt_experiments import run_prompt_experiment
from src.sentiment_engine import build_sentiment_summary


def test_evaluation_refuses_when_no_ground_truth():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002"],
        "review_text": ["Good product", "Bad product"],
        "full_text": ["Good product", "Bad product"],
    })
    out = evaluate_sentiment_models(df)
    assert out["can_evaluate"] is False
    assert "No ground-truth sentiment column" in out["reason"]


def test_evaluation_runs_on_unseen_benchmark():
    raw = pd.read_csv("data/unseen_multidomain_test.csv").head(45)
    clean_df, _ = preprocess_dataset(raw)
    out = evaluate_sentiment_models(clean_df, include_transformer=True)
    assert out["can_evaluate"] is True
    assert not out["comparison_df"].empty
    assert len(out["models"]) >= 3


def test_genai_evaluation_and_prompt_experiments():
    df = pd.DataFrame({
        "review_id": ["REV-00001", "REV-00002", "REV-00003", "REV-00004", "REV-00005", "REV-00006"],
        "full_text": [
            "Battery drains quickly after 1 hour.",
            "Great camera and crisp screen.",
            "Overheats during charging.",
            "Fast delivery and good value.",
            "Stopped working after two days.",
            "Love this product, super reliable.",
        ],
        "review_text": [
            "Battery drains quickly after 1 hour.",
            "Great camera and crisp screen.",
            "Overheats during charging.",
            "Fast delivery and good value.",
            "Stopped working after two days.",
            "Love this product, super reliable.",
        ],
        "predicted_sentiment": ["Negative", "Positive", "Negative", "Positive", "Negative", "Positive"],
        "rating": [1.0, 5.0, 2.0, 5.0, 1.0, 5.0],
    })
    summary = build_sentiment_summary(df)
    runs = run_prompt_experiment(
        df=df,
        sentiment_summary=summary,
        prompt_keys=["v1_basic", "v3_evidence (Recommended)"],
    )
    assert len(runs) == 2
    assert runs[1]["overall_score"] >= runs[0]["overall_score"]

    heur = evaluate_genai_heuristic("Battery issue [REV-00001].", "[REV-00001] Battery drains", task_type="qa")
    assert 1 <= heur["overall_score"] <= 5


def test_fastapi_endpoints_and_security():
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    single = client.post("/api/predict/single", json={"text": "Excellent battery life and fast delivery!"})
    assert single.status_code == 200
    assert single.json()["sentiment"] == "Positive"
    assert single.json().get("transformer") is not None

    # Empty CSV should return 400, not 500
    empty_csv = io.BytesIO(b"reviewText\n")
    bad_batch = client.post("/api/predict/batch", files={"file": ("empty.csv", empty_csv, "text/csv")})
    assert bad_batch.status_code == 400

    # Valid batch with NaN row should succeed cleanly
    valid_csv = io.BytesIO(b"reviewText,rating\nGreat product!,5\n,1\nTerrible broken device.,1\n")
    ok_batch = client.post("/api/predict/batch", files={"file": ("_pytest_sample_test.csv", valid_csv, "text/csv")})
    assert ok_batch.status_code == 200
    body = ok_batch.json()
    import os
    out_file = os.path.join("outputs", body["download_filename"])
    try:
        assert body["summary"]["total_reviews"] == 3
        assert len(body["results"]) == 3
    finally:
        if os.path.exists(out_file):
            os.remove(out_file)

    # Path traversal blocked
    trav = client.get("/api/download/..secret.csv")
    assert trav.status_code == 400


def test_fastapi_dashboard_and_analytics_workflow():
    import os
    client = TestClient(app)

    # 1. HTML5 / CSS3 / JS frontend routes & removed features check
    home = client.get("/")
    assert home.status_code == 200
    assert "AI-Powered Product Review Analytics" in home.text
    for active_tab in [
        "1. Overview",
        "2. Sentiment Analysis",
        "3. Aspect Analysis",
        "4. Customer Complaints",
        "5. AI Insights",
        "6. Ask Your Reviews",
    ]:
        assert active_tab in home.text

    for removed_label in [
        "Column Mapping & Options",
        "Pre-Computed Held-Out Multi-Domain Reports",
        "Optional LLM Structured Complaint Extraction",
        "7. Model Evaluation",
        "8. Prompt Experiments",
        "Submit Manual Human Review Score",
        "Inspect Grounded Prompt Sent to Model",
        "FastAPI • NLP • ABSA • RAG • Insights",
        "llm-status-pill",
        "GenAI / LLM Settings",
        "Cleaned Dataset Preview",
        "Model Probability Transparency",
        "Granular Sub-Aspects",
        "Top Critical Phrases (N-grams)",
        "Discovered NMF Complaint Topics",
        "insights-prompt-select",
        "GenAI Grounding Evaluation",
        "Run Automated LLM-as-a-Judge",
        "all-MiniLM-L6-v2",
        "rag-stats-bar",
        "Use LLM ABSA",
        "absa-use-llm",
        "copy-insights-btn",
        "Copy Report",
        "Include MiniLM Neural Model",
        "single-include-tr",
    ]:
        assert removed_label not in home.text
    assert "download-insights-btn" in home.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    js = client.get("/static/app.js")
    assert js.status_code == 200

    samples = client.get("/api/datasets/samples")
    assert samples.status_code == 200
    assert len(samples.json()["samples"]) >= 1
    templates = samples.json()["prompt_templates"]
    assert len(templates) == 1
    assert templates[0]["key"] == "v3_evidence (Recommended)"

    # 2. Inspect & analyze labeled benchmark dataset via API
    sid = "pytest_sess"
    out_analyzed = os.path.join("outputs", f"analyzed_{sid}.csv")
    try:
        inspect_resp = client.post(
            "/api/dataset/inspect",
            data={"sample_key": "Unseen Multi-Domain Benchmark (136 labeled rows)", "max_rows": "45"},
        )
        assert inspect_resp.status_code == 200
        assert "review_text" in inspect_resp.json()["columns"]

        analyze_resp = client.post(
            "/api/dataset/analyze",
            data={
                "sample_key": "Unseen Multi-Domain Benchmark (136 labeled rows)",
                "session_id": sid,
                "max_rows": "45",
                "drop_duplicates": "true",
                "include_transformer": "false",
            },
        )
        assert analyze_resp.status_code == 200
        payload = analyze_resp.json()
        assert payload["ingestion"]["clean_rows"] == 45
        assert payload["sentiment"]["summary"]["total_reviews"] == 45
        assert len(payload["reviews_preview"]) == 45

        # 3. Single ABSA
        absa_resp = client.post(
            "/api/absa/single",
            json={"text": "The camera is excellent, but the battery is terrible and the phone heats up."},
        )
        assert absa_resp.status_code == 200
        sub_map = {a["sub_aspect"]: a["sentiment"] for a in absa_resp.json()["aspects"]}
        assert sub_map.get("Camera") == "Positive"
        assert sub_map.get("Battery") == "Negative"

        # 4. AI Insights 8-Section Executive Report (strictly single Evidence-Grounded mode)
        sum_resp = client.post("/api/insights/summarize", json={"session_id": sid, "prompt_key": "v1_basic"})
        assert sum_resp.status_code == 200
        assert sum_resp.json()["summary"]["prompt_key"] == "v3_evidence (Recommended)"
        md = sum_resp.json()["summary"]["summary_markdown"]
        assert "### 1. Executive Summary" in md
        assert "### 8. Final Conclusion" in md
        assert sum_resp.json()["evaluation"]["completeness"] == 5

        # 5. RAG Chatbot (warmup, grounded answer + OOD refusal)
        warm_resp = client.post("/api/rag/warmup", json={"session_id": sid})
        assert warm_resp.status_code == 200
        assert warm_resp.json()["ready"] is True

        rag_ok = client.post(
            "/api/rag/ask",
            json={"session_id": sid, "question": "What battery or overheating problems are mentioned?"},
        )
        assert rag_ok.status_code == 200
        assert rag_ok.json()["has_sufficient_evidence"] is True

        rag_ood = client.post(
            "/api/rag/ask",
            json={"session_id": sid, "question": "What is the capital of France and GDP of Japan?"},
        )
        assert rag_ood.status_code == 200
        assert rag_ood.json()["has_sufficient_evidence"] is False

        # 6. Removed feature endpoints return 404
        assert client.post("/api/evaluate/models", json={"session_id": sid}).status_code == 404
        assert client.post("/api/experiments/prompts", json={"session_id": sid}).status_code == 404
        assert client.post("/api/complaints/llm", json={"session_id": sid}).status_code == 404
        assert client.post("/api/insights/manual-eval", json={"session_id": sid}).status_code == 404
    finally:
        if os.path.exists(out_analyzed):
            os.remove(out_analyzed)
