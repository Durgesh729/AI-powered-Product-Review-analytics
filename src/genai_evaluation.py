"""
Feature 8: Generative AI Evaluation Framework

Evaluates AI-generated summaries and RAG chatbot answers across 6 rubric dimensions:
- Relevance
- Factual Consistency
- Evidence Coverage
- Hallucination Risk (5 = lowest risk / completely grounded)
- Completeness
- Answer Quality

Supports deterministic grounded verification, optional automated LLM-as-a-Judge
(explicitly labeled as Automated Evaluation — NOT ground truth), manual human scoring,
and persistent evaluation logging.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

from src.llm_client import LLMClient
from utils.config import EXPERIMENTS_DIR, PROMPTS_DIR
from utils.helpers import get_logger, load_json_safe, save_json_safe

logger = get_logger(__name__)

GENAI_EVAL_LOG_PATH = EXPERIMENTS_DIR / "genai_eval_history.json"


EVALUATION_RUBRIC: list[dict[str, str]] = [
    {
        "criterion": "Relevance",
        "key": "relevance",
        "scale": "1 - 5",
        "definition": "Addresses the exact analytical goal or user question using the uploaded review scope.",
    },
    {
        "criterion": "Factual Consistency",
        "key": "factual_consistency",
        "scale": "1 - 5",
        "definition": "Cited percentages, counts, and sentiment claims match the verified source context.",
    },
    {
        "criterion": "Evidence Coverage",
        "key": "evidence_coverage",
        "scale": "1 - 5",
        "definition": "Cites verbatim review IDs ([REV-xxxxx]) and supports generalizations with concrete evidence.",
    },
    {
        "criterion": "Hallucination Risk (5 = Safest)",
        "key": "hallucination_risk",
        "scale": "1 - 5",
        "definition": "5 = zero ungrounded numbers or fabricated features; 1 = significant unsupported assertions.",
    },
    {
        "criterion": "Completeness",
        "key": "completeness",
        "scale": "1 - 5",
        "definition": "Includes all required structured sections (for summaries) or balanced pros/cons/verdict (for Q&A).",
    },
    {
        "criterion": "Answer Quality",
        "key": "answer_quality",
        "scale": "1 - 5",
        "definition": "Clear hierarchy, concise wording, actionable suggestions, and separation of evidence vs interpretation.",
    },
]

EXPECTED_SUMMARY_HEADINGS = [
    "executive summary",
    "overall customer sentiment",
    "customer appreciation and product strengths",
    "customer dissatisfaction and product weaknesses",
    "recurring customer complaints",
    "aspect-based analysis",
    "business recommendations",
    "final conclusion",
]


def evaluate_genai_heuristic(
    response_text: str,
    source_context: str,
    task_type: str = "summary",
    question: str | None = None,
) -> dict[str, Any]:
    """
    Deterministic, reproducible grounded evaluation checking citation presence,
    numerical consistency against source_context, structural completeness, and overlap.
    """
    resp = str(response_text or "").strip()
    ctx = str(source_context or "").strip()
    if not resp:
        return {
            "relevance": 1,
            "factual_consistency": 1,
            "evidence_coverage": 1,
            "hallucination_risk": 1,
            "completeness": 1,
            "answer_quality": 1,
            "overall_score": 1.0,
            "details": {"error": "Empty response"},
        }

    resp_lower = resp.lower()
    ctx_lower = ctx.lower()

    # 1. Evidence coverage: check [REV-xxxxx] citations
    cited_ids = set(re.findall(r"REV-\d+", resp, flags=re.IGNORECASE))
    ctx_ids = set(re.findall(r"REV-\d+", ctx, flags=re.IGNORECASE))
    valid_citations = cited_ids.intersection(ctx_ids)
    invalid_citations = cited_ids - ctx_ids

    if len(valid_citations) >= 3:
        evidence_score = 5
    elif len(valid_citations) == 2:
        evidence_score = 4
    elif len(valid_citations) == 1:
        evidence_score = 3
    elif "insufficient evidence" in resp_lower or "insufficient sample" in resp_lower:
        evidence_score = 4
    else:
        evidence_score = 2

    # 2. Factual consistency & Hallucination risk: verify numeric tokens (%) against context
    resp_pcts = set(re.findall(r"\b\d+(?:\.\d+)?%", resp))
    ctx_pcts = set(re.findall(r"\b\d+(?:\.\d+)?%", ctx))
    unverified_pcts = [p for p in resp_pcts if p not in ctx_pcts]

    if invalid_citations:
        factual_score = 2
        hallucination_score = 2
    elif len(unverified_pcts) == 0:
        factual_score = 5
        hallucination_score = 5
    elif len(unverified_pcts) <= 2:
        factual_score = 3
        hallucination_score = 3
    else:
        factual_score = 2
        hallucination_score = 2

    # 3. Completeness
    if task_type == "summary":
        matched_headings = sum(1 for h in EXPECTED_SUMMARY_HEADINGS if h in resp_lower)
        if matched_headings >= 8:
            completeness_score = 5
        elif matched_headings >= 6:
            completeness_score = 4
        elif matched_headings >= 4:
            completeness_score = 3
        else:
            completeness_score = 2
    else:
        word_cnt = len(resp.split())
        if "insufficient evidence" in resp_lower:
            completeness_score = 4
        elif word_cnt >= 60 and (valid_citations or len(resp_pcts) > 0):
            completeness_score = 5
        elif word_cnt >= 30:
            completeness_score = 4
        else:
            completeness_score = 2

    # 4. Relevance (keyword overlap with question or top context domain tokens)
    if question:
        q_tokens = {w for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in {"what", "are", "the", "about", "most", "customers", "reviews"}}
        overlap = sum(1 for t in q_tokens if t in resp_lower)
        ratio = overlap / max(1, len(q_tokens))
        relevance_score = 5 if (ratio >= 0.5 or "insufficient evidence" in resp_lower) else (4 if ratio >= 0.25 else 2)
    else:
        ctx_words = set(re.findall(r"[a-z]{4,}", ctx_lower))
        resp_words = set(re.findall(r"[a-z]{4,}", resp_lower))
        overlap_ratio = len(ctx_words.intersection(resp_words)) / max(1, min(len(resp_words), 40))
        relevance_score = 5 if overlap_ratio >= 0.35 else (4 if overlap_ratio >= 0.2 else 3)

    # 5. Answer Quality
    has_bullets_or_headers = ("###" in resp) or ("\n-" in resp) or ("\n*" in resp)
    quality_score = round(
        (relevance_score + factual_score + evidence_score + completeness_score + (1 if has_bullets_or_headers else 0))
        / 4.2
    )
    quality_score = int(max(1, min(5, quality_score)))

    overall = round(
        (relevance_score + factual_score + evidence_score + hallucination_score + completeness_score + quality_score) / 6.0,
        2,
    )

    return {
        "relevance": int(relevance_score),
        "factual_consistency": int(factual_score),
        "evidence_coverage": int(evidence_score),
        "hallucination_risk": int(hallucination_score),
        "completeness": int(completeness_score),
        "answer_quality": int(quality_score),
        "overall_score": overall,
        "evaluation_type": "Deterministic Heuristic Grounded Check",
        "details": {
            "valid_citations_found": sorted(valid_citations),
            "invalid_citations_found": sorted(invalid_citations),
            "unverified_percentages": unverified_pcts,
            "word_count": len(resp.split()),
        },
    }


def evaluate_with_llm_judge(
    response_text: str,
    source_context: str,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """
    Optional automated LLM-as-a-Judge evaluation.
    Explicitly labeled as Automated Evaluation and NOT treated as ground truth.
    """
    client = llm_client or LLMClient()
    if not client.is_external_available():
        return {
            "available": False,
            "evaluation_type": "Automated LLM-as-a-Judge (Unavailable — No External LLM Key)",
            "scores": None,
            "rationale": "Configure an external LLM key or local Ollama to run automated LLM-as-a-Judge scoring.",
        }

    prompt_path = Path(PROMPTS_DIR) / "judge_prompt.txt"
    template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else (
        "Score 1-5 JSON (relevance, factual_consistency, evidence_coverage, hallucination_risk, "
        "completeness, answer_quality, rationale) for:\n{source_context}\n---\n{candidate_response}"
    )
    prompt = (
        template.replace("{source_context}", source_context[:4500])
        .replace("{candidate_response}", response_text[:3000])
    )
    resp = client.generate(prompt, temperature=0.0, max_tokens=450)
    if not resp.get("ok"):
        return {
            "available": False,
            "evaluation_type": f"Automated LLM-as-a-Judge Failed ({resp.get('error')})",
            "scores": None,
            "rationale": resp.get("error", ""),
        }

    raw = resp["text"].strip()
    try:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        parsed = json.loads(match.group(0)) if match else json.loads(raw)
        keys = ["relevance", "factual_consistency", "evidence_coverage", "hallucination_risk", "completeness", "answer_quality"]
        scores = {k: int(max(1, min(5, int(parsed.get(k, 3))))) for k in keys}
        scores["overall_score"] = round(sum(scores.values()) / len(keys), 2)
        return {
            "available": True,
            "evaluation_type": f"Automated LLM-as-a-Judge ({resp['provider']}:{resp['model']}) — NOT Ground Truth",
            "scores": scores,
            "rationale": str(parsed.get("rationale", "")),
        }
    except Exception as exc:
        return {
            "available": False,
            "evaluation_type": f"Automated LLM-as-a-Judge Parse Error ({exc})",
            "scores": None,
            "rationale": raw[:400],
        }


def log_genai_evaluation(record: dict[str, Any], path: Path = GENAI_EVAL_LOG_PATH) -> list[dict[str, Any]]:
    """Append an evaluation record (automated + optional manual scores) to persistent history."""
    history = load_json_safe(path, default=[])
    if not isinstance(history, list):
        history = []

    entry = {
        "eval_id": f"EVAL-{len(history) + 1:04d}",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **record,
    }
    history.append(entry)
    save_json_safe(path, history)
    return history


def load_genai_evaluation_history(path: Path = GENAI_EVAL_LOG_PATH) -> list[dict[str, Any]]:
    """Load persisted GenAI evaluation records."""
    history = load_json_safe(path, default=[])
    return history if isinstance(history, list) else []

