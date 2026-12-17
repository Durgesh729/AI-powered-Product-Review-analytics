"""Tests for multi-model sentiment engine, ABSA, and complaint extraction."""

import pandas as pd

from src.aspect_analysis import AspectSentimentAnalyzer
from src.complaint_extraction import extract_complaints_from_dataframe
from src.prediction import SentimentPredictor
from src.sentiment_engine import (
    LexiconSentimentAnalyzer,
    analyze_dataframe_sentiment,
    classify_hybrid_sentiment,
)


def test_predictor_matches_multi_domain_raw_mode():
    pred = SentimentPredictor()
    assert pred.uses_raw_text_features is True

    neg = pred.predict_single("Complete waste of money, stopped working within an hour.")
    assert neg["is_valid_domain"] is True
    assert neg["sentiment"] == "Negative"
    assert sum(neg["probabilities"].values()) > 99.0


def test_lexicon_negation_and_contrast():
    lex = LexiconSentimentAnalyzer()
    pos = lex.score_text("The product quality is excellent and reliable!")
    neg = lex.score_text("The product is not good and battery is terrible.")
    assert pos["sentiment"] == "Positive"
    assert neg["sentiment"] == "Negative"
    assert -1.0 <= neg["compound_score"] <= 1.0


def test_absa_multi_aspect_contrastive_sentence():
    absa = AspectSentimentAnalyzer()
    text = "The camera is excellent, but the battery is terrible and the phone heats up."
    items = absa.analyze_review(text)
    by_sub = {item["sub_aspect"]: item["sentiment"] for item in items}

    assert by_sub.get("Camera") == "Positive"
    assert by_sub.get("Battery") == "Negative"
    assert by_sub.get("Heating") == "Negative"


def test_complaint_extraction_and_dataframe_pipeline():
    df = pd.DataFrame({
        "review_id": [f"REV-{i:05d}" for i in range(1, 9)],
        "full_text": [
            "Battery drains quickly after two hours of light use.",
            "Battery drains quickly and won't charge properly.",
            "Phone overheats during charging and shuts down.",
            "Package arrived crushed with torn packaging.",
            "Stopped working after three days, completely defective.",
            "Stopped working on day one, terrible quality.",
            "Great battery life and solid build quality!",
            "Fast delivery and crisp screen, love this phone!",
        ],
        "review_text": [
            "Battery drains quickly after two hours of light use.",
            "Battery drains quickly and won't charge properly.",
            "Phone overheats during charging and shuts down.",
            "Package arrived crushed with torn packaging.",
            "Stopped working after three days, completely defective.",
            "Stopped working on day one, terrible quality.",
            "Great battery life and solid build quality!",
            "Fast delivery and crisp screen, love this phone!",
        ],
    })
    analyzed_df, summary = analyze_dataframe_sentiment(df, include_lexicon=True)
    assert summary["total_reviews"] == 8
    assert "vader_compound_score" in analyzed_df.columns

    cmp_res = extract_complaints_from_dataframe(analyzed_df)
    cmp_df = cmp_res["complaint_summary_df"]
    assert not cmp_df.empty
    complaints = set(cmp_df["complaint"])
    assert "Battery Drains / Charging Failure" in complaints
    assert "Defective / Stopped Working" in complaints


def test_hybrid_calibration_handles_neutral_and_idiomatic_positive():
    pred = SentimentPredictor()
    lex = LexiconSentimentAnalyzer()

    neu_txt = "The package arrived yesterday in standard packaging."
    ml_neu = pred.predict_single(neu_txt)
    lx_neu = lex.score_text(neu_txt)
    h_neu, _ = classify_hybrid_sentiment(
        neu_txt,
        ml_neu["probabilities"]["Positive"],
        ml_neu["probabilities"]["Negative"],
        ml_neu["probabilities"]["Neutral"],
        lx_neu["compound_score"],
    )
    assert h_neu == "Neutral"

    pos_txt = "A RENOUND NAME BRAND - THE NAME OF ITSELF SPEAKS OUT. GO SANDISK GO!"
    ml_pos = pred.predict_single(pos_txt)
    lx_pos = lex.score_text(pos_txt)
    h_pos, _ = classify_hybrid_sentiment(
        pos_txt,
        ml_pos["probabilities"]["Positive"],
        ml_pos["probabilities"]["Negative"],
        ml_pos["probabilities"]["Neutral"],
        lx_pos["compound_score"],
    )
    assert h_pos == "Positive"

