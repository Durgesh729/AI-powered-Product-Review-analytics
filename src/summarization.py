"""
Feature 5: Generative AI Executive Review Summarization Module

Generates a readable, natural-language 8-section Executive Report strictly grounded
in verified dataset statistics, aspect-based sentiment signals, recurring complaint
analytics, and real verbatim customer review excerpts (`[REV-xxxxx]`).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.llm_client import LLMClient
from utils.config import PROMPTS_DIR
from utils.helpers import get_logger, truncate_text

logger = get_logger(__name__)


CANONICAL_ASPECT_ORDER = [
    "Performance",
    "Battery",
    "Product quality",
    "Price/value",
    "Design",
    "Delivery",
    "Customer service",
    "Durability",
    "Connectivity",
    "Packaging",
]

ASPECT_DISPLAY_LABELS = {
    "Performance": "Performance & Speed",
    "Battery": "Battery & Charging",
    "Product quality": "Product Quality",
    "Price/value": "Price & Value",
    "Design": "Design & Ergonomics",
    "Delivery": "Delivery & Shipping",
    "Customer service": "Customer Service & Support",
    "Durability": "Durability & Longevity",
    "Connectivity": "Connectivity & Compatibility",
    "Packaging": "Packaging & Arrival Condition",
}

EXECUTIVE_REPORT_HEADINGS = [
    "### 1. Executive Summary",
    "### 2. Overall Customer Sentiment",
    "### 3. Customer Appreciation and Product Strengths",
    "### 4. Customer Dissatisfaction and Product Weaknesses",
    "### 5. Recurring Customer Complaints",
    "### 6. Aspect-Based Analysis",
    "### 7. Business Recommendations",
    "### 8. Final Conclusion",
]


SUMMARY_PROMPT_REGISTRY: dict[str, dict[str, str]] = {
    "v3_evidence (Recommended)": {
        "file": "summary_prompt_v3_evidence.txt",
        "strategy": "Evidence-Grounded Executive Report",
        "description": "Natural-language 8-section executive report with strict grounding, REV-ID citations, and insufficient-evidence guardrails.",
    },
    "v2_structured": {
        "file": "summary_prompt_v2_structured.txt",
        "strategy": "Structured Executive",
        "description": "Enforces the 8 executive report sections in clear business prose.",
    },
    "v1_basic": {
        "file": "summary_prompt_v1_basic.txt",
        "strategy": "Basic Instruction",
        "description": "Concise natural-language 8-section summary prompt.",
    },
    "role_strategist": {
        "file": "summary_prompt_role.txt",
        "strategy": "Role-Based",
        "description": "Adopts Senior Product & Customer Experience Advisor persona.",
    },
    "few_shot_cited": {
        "file": "summary_prompt_fewshot.txt",
        "strategy": "Few-Shot",
        "description": "Demonstrates narrative citation style and frequency vs isolated-issue framing.",
    },
}


def load_prompt_template(prompt_key: str = "v3_evidence (Recommended)") -> tuple[str, dict[str, str]]:
    """Load prompt template text and metadata from `prompts/`."""
    meta = SUMMARY_PROMPT_REGISTRY.get(prompt_key) or next(iter(SUMMARY_PROMPT_REGISTRY.values()))
    path = Path(PROMPTS_DIR) / meta["file"]
    if path.exists():
        return path.read_text(encoding="utf-8"), meta
    return "Summarize these product reviews strictly from data:\n{metrics_context}\n{reviews_context}", meta


def _infer_dataset_subject(df: pd.DataFrame) -> str:
    """Identify a human-readable product/category label strictly from dataframe text/columns."""
    if df is None or df.empty:
        return "the analyzed product"

    if "category" in df.columns:
        cats = [str(c).strip() for c in df["category"].dropna().unique() if str(c).strip() not in {"", "General", "nan"}]
        if len(cats) == 1:
            return f"{cats[0]} products"
        if 1 < len(cats) <= 3:
            return f"products across {', '.join(cats)}"

    if "product_name" in df.columns:
        prods = [
            str(p).strip()
            for p in df["product_name"].dropna().unique()
            if str(p).strip() not in {"", "Uploaded Product", "Unspecified Product", "Product", "nan"}
            and not re.fullmatch(r"[A-Z0-9]{8,14}", str(p).strip())
        ]
        if len(prods) == 1:
            return prods[0]

    text_col = "full_text" if "full_text" in df.columns else "review_text"
    sample_text = " ".join(df[text_col].dropna().astype(str).head(60).tolist()).lower()
    known_brands = [
        ("sandisk", "SanDisk"), ("samsung", "Samsung"), ("kingston", "Kingston"),
        ("sony", "Sony"), ("anker", "Anker"), ("apple", "Apple"), ("gopro", "GoPro"),
    ]
    found_brand = ""
    for pat, label in known_brands:
        if len(re.findall(rf"\b{pat}\b", sample_text)) >= 3:
            found_brand = label
            break

    noun_candidates = [
        ("microsd", "microSD memory cards"), ("memory card", "memory cards"),
        ("sd card", "SD cards"), ("flash drive", "flash drives"),
        ("headphones", "headphones"), ("earbuds", "earbuds"),
        ("toothbrush", "toothbrushes"), ("charger", "chargers"),
        ("camera", "cameras"), ("speaker", "speakers"),
    ]
    found_noun = ""
    for pat, label in noun_candidates:
        if len(re.findall(rf"\b{re.escape(pat)}s?\b", sample_text)) >= 3:
            found_noun = label
            break

    if found_brand and found_noun:
        return f"{found_brand} {found_noun}"
    if found_brand:
        return f"{found_brand} products"
    if found_noun:
        return found_noun
    return "the reviewed product"


def _clean_clause_quote(text: str, max_chars: int = 105) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    clean = re.sub(r"^(?:Five|Four|Three|Two|One)\s+Stars?\s*[-:]\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"^[-:,.;\s]+", "", clean).strip()
    return truncate_text(clean, max_chars)


def _collect_aspect_evidence_map(
    aspect_results: dict[str, Any] | None,
    df: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build aspect stats + real sample clauses/IDs keyed by canonical aspect."""
    if not aspect_results:
        return {}, list(CANONICAL_ASPECT_ORDER)

    asp_df = aspect_results.get("aspect_summary_df", pd.DataFrame())
    mentions_df = aspect_results.get("mentions_df", pd.DataFrame())

    if asp_df is None or asp_df.empty:
        return {}, list(CANONICAL_ASPECT_ORDER)

    rev_sent_map: dict[str, str] = {}
    if df is not None and not df.empty and "predicted_sentiment" in df.columns and "review_id" in df.columns:
        rev_sent_map = dict(zip(df["review_id"].astype(str), df["predicted_sentiment"].astype(str)))

    neg_false_cue = re.compile(r"\b(no\s+lost|no\s+missing|no\s+issues?|zero\s+issues?|no\s+problems?)\b", re.IGNORECASE)

    evidence_map: dict[str, dict[str, Any]] = {}
    for _, r in asp_df.iterrows():
        aspect = str(r["aspect"])
        pos_quotes: list[str] = []
        neg_quotes: list[str] = []
        sub_labels: list[str] = []
        if mentions_df is not None and not mentions_df.empty:
            asp_m = mentions_df[mentions_df["aspect"] == aspect]
            sub_counts = Counter(asp_m["sub_aspect"].dropna().astype(str).tolist())
            sub_labels = [k for k, _ in sub_counts.most_common(3) if k.lower() != aspect.lower()]

            pos_rows = asp_m[asp_m["aspect_sentiment"] == "Positive"]
            if rev_sent_map:
                pos_pref = pos_rows[pos_rows["review_id"].astype(str).map(rev_sent_map.get) == "Positive"]
                pos_rows = pd.concat([pos_pref, pos_rows[~pos_rows.index.isin(pos_pref.index)]])
            seen_rev: set[str] = set()
            for _, mr in pos_rows.iterrows():
                rid = str(mr["review_id"])
                cq = _clean_clause_quote(mr["clause"], 95)
                if rid in seen_rev or len(cq) < 8:
                    continue
                seen_rev.add(rid)
                pos_quotes.append(f"[{rid}] \"{cq}\"")
                if len(pos_quotes) >= 2:
                    break

            neg_rows = asp_m[asp_m["aspect_sentiment"] == "Negative"]
            if rev_sent_map:
                neg_pref = neg_rows[neg_rows["review_id"].astype(str).map(rev_sent_map.get) == "Negative"]
                neg_rows = pd.concat([neg_pref, neg_rows[~neg_rows.index.isin(neg_pref.index)]])
            seen_rev = set()
            for _, mr in neg_rows.iterrows():
                rid = str(mr["review_id"])
                cq = _clean_clause_quote(mr["clause"], 95)
                if rid in seen_rev or len(cq) < 8 or neg_false_cue.search(cq):
                    continue
                seen_rev.add(rid)
                neg_quotes.append(f"[{rid}] \"{cq}\"")
                if len(neg_quotes) >= 2:
                    break

        evidence_map[aspect] = {
            "aspect": aspect,
            "total_mentions": int(r["total_mentions"]),
            "positive_count": int(r["positive_count"]),
            "negative_count": int(r["negative_count"]),
            "neutral_count": int(r["neutral_count"]),
            "positive_pct": float(r["positive_pct"]),
            "negative_pct": float(r["negative_pct"]),
            "net_sentiment_score": float(r["net_sentiment_score"]),
            "sub_aspects": sub_labels,
            "pos_quotes": pos_quotes,
            "neg_quotes": neg_quotes,
        }

    missing = [a for a in CANONICAL_ASPECT_ORDER if a not in evidence_map]
    return evidence_map, missing


def _collect_complaint_evidence(complaint_results: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Combine complaint summary metrics with real [REV-xxxxx] evidence examples."""
    if not complaint_results:
        return []
    cmp_df = complaint_results.get("complaint_summary_df", pd.DataFrame())
    rec_df = complaint_results.get("complaint_records_df", pd.DataFrame())
    if cmp_df is None or cmp_df.empty:
        return []

    items: list[dict[str, Any]] = []
    for _, r in cmp_df.iterrows():
        label = str(r["complaint"])
        ev_quotes: list[str] = []
        ev_ids: list[str] = []
        if rec_df is not None and not rec_df.empty:
            sub = rec_df[rec_df["complaint"] == label]
            # Prefer negative reviews as clearest evidence when available
            neg_sub = sub[sub["sentiment"] == "Negative"]
            ordered = pd.concat([neg_sub, sub[sub["sentiment"] != "Negative"]]) if not neg_sub.empty else sub
            seen: set[str] = set()
            for _, rr in ordered.iterrows():
                rid = str(rr["review_id"])
                if rid in seen:
                    continue
                seen.add(rid)
                ev_ids.append(f"[{rid}]")
                ev_quotes.append(f"[{rid}] \"{truncate_text(rr['excerpt'], 140)}\"")
                if len(ev_quotes) >= 2:
                    break

        items.append({
            "complaint": label,
            "category": str(r["category"]),
            "count": int(r["count"]),
            "pct_of_reviews": float(r["pct_of_reviews"]),
            "negative_count": int(r.get("negative_count", 0)),
            "negative_share_pct": float(r.get("negative_share_pct", 0.0)),
            "priority": str(r["priority"]),
            "evidence_ids": ev_ids,
            "evidence_quotes": ev_quotes,
            "sample_evidence": str(r.get("sample_evidence", "")),
        })
    return items


def build_summary_context(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None = None,
    complaint_results: dict[str, Any] | None = None,
    max_samples_per_sentiment: int = 6,
) -> dict[str, str]:
    """Assemble strictly grounded statistical, aspect, complaint, and verbatim review context strings."""
    total = int(sentiment_summary.get("total_reviews", len(df)))
    pos_cnt = int(sentiment_summary.get("positive_count", 0))
    neg_cnt = int(sentiment_summary.get("negative_count", 0))
    neu_cnt = int(sentiment_summary.get("neutral_count", 0))
    pos_pct = sentiment_summary.get("positive_pct", 0.0)
    neg_pct = sentiment_summary.get("negative_pct", 0.0)
    neu_pct = sentiment_summary.get("neutral_pct", 0.0)

    has_rating = "rating" in df.columns and df["rating"].notna().any()
    avg_rating = f"{df['rating'].mean():.2f} / 5.0" if has_rating else "Not provided in dataset"
    rating_dist_str = ""
    if has_rating:
        r_counts = df["rating"].dropna().round(0).astype(int).value_counts().sort_index(ascending=False)
        rating_dist_str = ", ".join(f"{star}★: {int(cnt)}" for star, cnt in r_counts.items())

    subject = _infer_dataset_subject(df)
    metrics_lines = [
        f"- Analyzed Subject / Product Context: {subject}",
        f"- Total Analyzed Reviews: {total}",
        f"- Average Star Rating: {avg_rating}" + (f" (Distribution: {rating_dist_str})" if rating_dist_str else ""),
        f"- Positive Reviews (Predicted): {pos_cnt} ({pos_pct}%)",
        f"- Negative Reviews (Predicted): {neg_cnt} ({neg_pct}%)",
        f"- Neutral Reviews (Predicted): {neu_cnt} ({neu_pct}%)",
    ]
    if "review_date" in df.columns and df["review_date"].notna().any():
        valid_dates = df["review_date"].dropna()
        metrics_lines.append(
            f"- Review Date Span: {valid_dates.min().strftime('%Y-%m-%d')} to {valid_dates.max().strftime('%Y-%m-%d')}"
        )
    metrics_context = "\n".join(metrics_lines)

    aspect_map, missing_aspects = _collect_aspect_evidence_map(aspect_results, df=df)
    min_aspect_mentions = 2 if total >= 10 else 1

    signals_lines: list[str] = []
    sufficient_aspects = [
        info for info in aspect_map.values() if info["total_mentions"] >= min_aspect_mentions
    ]
    insufficient_aspects = list(missing_aspects) + [
        a for a, info in aspect_map.items() if info["total_mentions"] < min_aspect_mentions
    ]

    if sufficient_aspects:
        signals_lines.append("Aspect-Based Sentiment Findings (Sufficient Data):")
        for info in sufficient_aspects:
            ev_parts = []
            if info["pos_quotes"]:
                ev_parts.append(f"Pos evidence: {'; '.join(info['pos_quotes'][:2])}")
            if info["neg_quotes"]:
                ev_parts.append(f"Neg evidence: {'; '.join(info['neg_quotes'][:2])}")
            ev_str = f" | {' ; '.join(ev_parts)}" if ev_parts else ""
            signals_lines.append(
                f"  * {info['aspect']}: {info['total_mentions']} mentions "
                f"(Positive: {info['positive_count']} [{info['positive_pct']}%], "
                f"Negative: {info['negative_count']} [{info['negative_pct']}%], "
                f"Neutral: {info['neutral_count']}){ev_str}"
            )
    if insufficient_aspects:
        signals_lines.append(
            f"Aspects with Insufficient Data (<{min_aspect_mentions} mentions): {', '.join(insufficient_aspects)}"
        )

    cmp_items = _collect_complaint_evidence(complaint_results)
    if cmp_items:
        signals_lines.append("\nExtracted Customer Complaints:")
        for item in cmp_items:
            scope_tag = "Recurring" if item["count"] >= 2 else "Isolated (1 review)"
            ev_str = f" | Evidence: {'; '.join(item['evidence_quotes'][:2])}" if item["evidence_quotes"] else ""
            signals_lines.append(
                f"  * [{scope_tag}] {item['complaint']} ({item['category']}) — {item['count']} reviews "
                f"({item['pct_of_reviews']}%), Priority: {item['priority']}, "
                f"Negative share: {item['negative_share_pct']}%{ev_str}"
            )
    else:
        signals_lines.append("\nExtracted Customer Complaints: No recurring complaint patterns matched.")

    signals_context = "\n".join(signals_lines) if signals_lines else "No strong aspect or complaint patterns detected."

    text_col = "full_text" if "full_text" in df.columns else "review_text"
    sent_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else None
    sample_lines: list[str] = []
    if sent_col:
        for label in ("Positive", "Negative", "Neutral"):
            sub = df[df[sent_col] == label].copy()
            if has_rating:
                asc = True if label == "Negative" else False
                sub = sub.sort_values(by="rating", ascending=asc, na_position="last")
            for idx, row in sub.head(max_samples_per_sentiment).iterrows():
                rev_id = row.get("review_id", f"REV-{idx}")
                r_tag = f", Rating: {row['rating']:.0f}★" if has_rating and pd.notna(row.get("rating")) else ""
                sample_lines.append(f"[{rev_id}] ({label}{r_tag}) {truncate_text(row.get(text_col, ''), 220)}")
    else:
        for idx, row in df.head(max_samples_per_sentiment * 2).iterrows():
            rev_id = row.get("review_id", f"REV-{idx}")
            sample_lines.append(f"[{rev_id}] {truncate_text(row.get(text_col, ''), 220)}")

    reviews_context = "\n".join(sample_lines) if sample_lines else "No review text available."
    return {
        "metrics_context": metrics_context,
        "signals_context": signals_context,
        "reviews_context": reviews_context,
    }


def render_prompt(template: str, ctx: dict[str, str]) -> str:
    """Substitute context variables into a prompt template safely."""
    return (
        template
        .replace("{metrics_context}", ctx["metrics_context"])
        .replace("{signals_context}", ctx["signals_context"])
        .replace("{reviews_context}", ctx["reviews_context"])
    )


def generate_ai_summary(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None = None,
    complaint_results: dict[str, Any] | None = None,
    prompt_key: str = "v3_evidence (Recommended)",
    custom_prompt_template: str | None = None,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """
    Generate a readable 8-section Natural-Language Executive Report from the analyzed dataset.
    Uses external LLM when configured, or falls back transparently to a strictly grounded
    template-based natural-language report clearly labeled as local fallback.
    """
    if df is None or df.empty:
        return {
            "summary_markdown": "Insufficient review data: uploaded dataset is empty.",
            "prompt_key": prompt_key,
            "prompt_text": "",
            "mode": "Empty Dataset",
            "model_used": "None",
            "latency_sec": 0.0,
            "is_fallback": True,
            "source_context": "",
        }

    template, meta = load_prompt_template(prompt_key)
    if custom_prompt_template:
        template = custom_prompt_template

    ctx = build_summary_context(df, sentiment_summary, aspect_results, complaint_results)
    rendered_prompt = render_prompt(template, ctx)
    source_context = f"{ctx['metrics_context']}\n\n{ctx['signals_context']}\n\n{ctx['reviews_context']}"

    client = llm_client or LLMClient()
    if client.is_external_available():
        resp = client.generate(rendered_prompt, temperature=0.2, max_tokens=1800)
        if resp.get("ok") and resp.get("text"):
            return {
                "summary_markdown": resp["text"],
                "prompt_key": prompt_key,
                "prompt_strategy": meta["strategy"],
                "prompt_text": rendered_prompt,
                "mode": f"External LLM ({resp['provider']})",
                "model_used": resp["model"],
                "latency_sec": resp["latency_sec"],
                "is_fallback": False,
                "source_context": source_context,
            }

    fallback_md = _build_extractive_summary(
        df=df,
        sentiment_summary=sentiment_summary,
        aspect_results=aspect_results,
        complaint_results=complaint_results,
        strategy=meta["strategy"],
    )
    return {
        "summary_markdown": fallback_md,
        "prompt_key": prompt_key,
        "prompt_strategy": meta["strategy"],
        "prompt_text": rendered_prompt,
        "mode": "Local Template-Based Executive Report (No External LLM Key)",
        "model_used": "local-template-executive-fallback",
        "latency_sec": 0.01,
        "is_fallback": True,
        "source_context": source_context,
    }


def _clean_review_quote(text: str, max_chars: int = 160) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    clean = re.sub(r"^(?:Five|Four|Three|Two|One)\s+Stars?\s*[-:]\s*", "", clean, flags=re.IGNORECASE)
    return truncate_text(clean, max_chars)


def _format_natural_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _build_recommendation_for_issue(item: dict[str, Any]) -> str:
    """Create a grounded, evidence-specific Problem / Why It Matters / Action recommendation."""
    complaint = item["complaint"]
    cnt = item["count"]
    pct = item["pct_of_reviews"]
    prio = item["priority"]
    cites = ", ".join(item["evidence_ids"][:2])
    cite_suffix = f"; e.g., {cites}" if cites else ""
    problem_phrase = complaint.replace(" / ", " or ").lower()
    lower = complaint.lower()

    if "defective" in lower or "stopped working" in lower:
        why = "Unexpected product failures early in ownership undermine customer trust, increase refund requests, and can generate strong negative word-of-mouth."
        action = "Review supplier batch quality logs and failure-rate patterns across returned units, and verify pre-shipment quality assurance checks."
    elif "battery" in lower or "charging" in lower:
        why = "Short battery runtime or unreliable charging prevents customers from using the product reliably day-to-day, directly reducing perceived value."
        action = "Audit battery cell consistency and charging hardware specifications, and clarify realistic expected runtime in product documentation."
    elif "overheat" in lower:
        why = "Excessive heating creates both a comfort issue and a potential safety perception risk that leads buyers to discontinue use."
        action = "Investigate thermal behavior under sustained load and test whether firmware, ventilation, or component tolerances require adjustment."
    elif "connectivity" in lower or "compatibility" in lower:
        why = "Customers who cannot pair, mount, or connect the product with their existing devices often perceive the product as unusable even if the hardware works elsewhere."
        action = "Publish clear device compatibility lists on product listings and include concise setup or formatting instructions in the box."
    elif "packaging" in lower or "damaged arrival" in lower:
        why = "Items arriving damaged or missing components create immediate dissatisfaction before the customer even uses the product and add avoidable replacement costs."
        action = "Inspect fulfillment packing standards, protective cushioning, and kitting checklists for missing accessories or crushed parcels."
    elif "delivery" in lower:
        why = "Delayed or inaccurate deliveries erode customer satisfaction from the outset and can negatively color buyers' overall impression of the purchase."
        action = "Review fulfillment handoff times and carrier SLA performance to identify where shipping delays are occurring."
    elif "build" in lower or "material" in lower:
        why = "Fragile or cheap-feeling materials shorten product lifespan and lead buyers to question durability relative to price."
        action = "Inspect material durability on high-stress parts and address recurring breakage points with suppliers."
    elif "customer service" in lower or "refund" in lower:
        why = "Slow or unhelpful post-purchase support compounds initial product issues and turns recoverable buyers into vocal detractors."
        action = "Streamline return/warranty escalation workflows and audit response times for defective-item tickets."
    elif "performance" in lower or "speed" in lower:
        why = "Slower-than-expected speeds or freezing frustrate buyers who purchased the product expecting advertised responsiveness."
        action = "Benchmark real-world speed against advertised claims and provide clear guidance on optimal setup or usage conditions."
    else:
        why = "Recurring friction in this area lowers overall customer satisfaction and increases the likelihood of negative ratings."
        action = "Audit affected customer reviews in detail and monitor whether targeted product or listing updates reduce complaint volume."

    return (
        f"- **Address {complaint} ({prio} Priority — {cnt} reviews, {pct}% of analyzed feedback{cite_suffix})**\n"
        f"  - *Problem Identified:* Customers report {problem_phrase} across multiple reviews"
        + (f" ({cites}).\n" if cites else ".\n")
        + f"  - *Why It Matters:* {why}\n"
        f"  - *Suggested Action:* {action}"
    )


def _build_extractive_summary(
    df: pd.DataFrame,
    sentiment_summary: dict[str, Any],
    aspect_results: dict[str, Any] | None,
    complaint_results: dict[str, Any] | None,
    strategy: str = "Evidence-Grounded Executive Report",
) -> str:
    """
    Build a readable, natural-language 8-section Executive Report strictly grounded
    in verified dataset counts, aspect metrics, complaint frequencies, and review quotes.
    Clearly identifies itself as a local template-based synthesis (never pretends to be an LLM).
    """
    total = int(sentiment_summary.get("total_reviews", len(df)))
    pos_cnt = int(sentiment_summary.get("positive_count", 0))
    neg_cnt = int(sentiment_summary.get("negative_count", 0))
    neu_cnt = int(sentiment_summary.get("neutral_count", 0))
    pos_pct = float(sentiment_summary.get("positive_pct", 0.0))
    neg_pct = float(sentiment_summary.get("negative_pct", 0.0))
    neu_pct = float(sentiment_summary.get("neutral_pct", 0.0))

    has_rating = "rating" in df.columns and df["rating"].notna().any()
    avg_rating_num = float(df["rating"].mean()) if has_rating else None
    avg_rating_str = f"{avg_rating_num:.2f} out of 5.0" if avg_rating_num is not None else None
    subject = _infer_dataset_subject(df)

    text_col = "full_text" if "full_text" in df.columns else "review_text"
    sent_col = "predicted_sentiment" if "predicted_sentiment" in df.columns else None

    low_data_notice = ""
    if total < 5:
        low_data_notice = (
            f"> **Insufficient Sample Size Notice:** Only **{total} review{'s' if total != 1 else ''}** "
            f"{'are' if total != 1 else 'is'} available in this dataset. Conclusions below reflect very "
            f"limited evidence and should not be treated as broad customer consensus.\n\n"
        )

    # Gather evidence slices
    aspect_map, missing_aspects = _collect_aspect_evidence_map(aspect_results, df=df)
    cmp_items = _collect_complaint_evidence(complaint_results)
    top_appreciated = aspect_results.get("top_appreciated", []) if aspect_results else []
    top_criticized = aspect_results.get("top_criticized", []) if aspect_results else []

    recurring_cmps = [c for c in cmp_items if c["count"] >= 2]
    isolated_cmps = [c for c in cmp_items if c["count"] == 1]

    # Pick clearest representative quotes (prefer rating-consistent ones when ratings exist)
    pos_quotes: list[str] = []
    neg_quotes: list[str] = []
    if sent_col:
        pos_df = df[df[sent_col] == "Positive"].copy()
        if has_rating:
            pos_df = pos_df.sort_values(by="rating", ascending=False, na_position="last")
        for idx, r in pos_df.head(3).iterrows():
            rid = r.get("review_id", idx)
            pos_quotes.append(f"[{rid}] \"{_clean_review_quote(r.get(text_col, ''), 145)}\"")

        neg_df = df[df[sent_col] == "Negative"].copy()
        if has_rating:
            neg_df = neg_df.sort_values(by="rating", ascending=True, na_position="last")
        for idx, r in neg_df.head(3).iterrows():
            rid = r.get("review_id", idx)
            neg_quotes.append(f"[{rid}] \"{_clean_review_quote(r.get(text_col, ''), 145)}\"")

    # ------------------------------------------------------------------
    # 1. Executive Summary
    # ------------------------------------------------------------------
    if pos_pct >= 70:
        mood_phrase = "overwhelmingly favorable"
        mood_meaning = "indicating strong general customer approval alongside a smaller set of specific pain points"
    elif pos_pct >= 45:
        mood_phrase = "generally positive but mixed"
        mood_meaning = "showing that while many buyers are satisfied, noticeable pockets of friction weigh down overall consistency"
    else:
        mood_phrase = "predominantly critical"
        mood_meaning = "signaling substantial dissatisfaction that warrants prompt product and quality attention"

    strength_names = [ASPECT_DISPLAY_LABELS.get(a["aspect"], a["aspect"]).lower() for a in top_appreciated[:3]]
    strength_summary = (
        f"Customers most consistently praise {_format_natural_list(strength_names)}."
        if strength_names
        else "Positive remarks focus broadly on day-to-day usefulness and general satisfaction."
    )

    if recurring_cmps:
        top_cmp_names = [c["complaint"].lower() for c in recurring_cmps[:2]]
        concern_summary = (
            f"On the downside, the primary recurring concerns center on {_format_natural_list(top_cmp_names)}, "
            f"which represent the clearest areas requiring management attention."
        )
    elif top_criticized:
        crit_names = [ASPECT_DISPLAY_LABELS.get(a["aspect"], a["aspect"]).lower() for a in top_criticized[:2]]
        concern_summary = (
            f"Negative feedback appears more concentrated around {_format_natural_list(crit_names)}, "
            f"though recurring complaint volume remains relatively limited."
        )
    else:
        concern_summary = "No high-frequency recurring complaint patterns emerged across the reviewed sample."

    rating_clause = f", carrying an average customer rating of **{avg_rating_str}**" if avg_rating_str else ""
    sec1 = (
        f"This report evaluates **{total:,} customer reviews** covering **{subject}**{rating_clause}. "
        f"Overall customer feedback is **{mood_phrase}** ({pos_pct}% positive compared with {neg_pct}% negative), "
        f"{mood_meaning}.\n\n"
        f"{strength_summary} {concern_summary}"
    )

    # ------------------------------------------------------------------
    # 2. Overall Customer Sentiment
    # ------------------------------------------------------------------
    if pos_pct >= 70:
        dist_meaning = (
            f"This distribution shows strong positive consensus: roughly {round(pos_pct / 10)} out of every 10 "
            f"analyzed reviews express satisfaction with the product experience."
        )
    elif pos_pct >= 45:
        dist_meaning = (
            "This balance points to a divided customer base where positive experiences outweigh complaints, "
            "yet negative feedback is common enough to noticeably affect overall brand perception."
        )
    else:
        dist_meaning = (
            "This breakdown reflects widespread customer frustration, with negative experiences matching or "
            "outnumbering favorable reviews across the sample."
        )

    if neu_pct >= 15:
        neu_meaning = (
            f"Neutral or mixed reviews represent a meaningful share (**{neu_cnt:,} reviews**, or **{neu_pct}%**), "
            f"typically reflecting customers who received functional products that fell short of enthusiasm due to minor caveats."
        )
    elif neu_cnt > 0:
        neu_meaning = (
            f"Neutral reviews make up a smaller portion (**{neu_cnt:,} reviews**, or **{neu_pct}%**), "
            f"suggesting that most reviewers form a clear positive or negative impression rather than remaining indifferent."
        )
    else:
        neu_meaning = (
            "No reviews were classified as neutral, indicating polarized feedback where buyers either praised the product or reported specific problems."
        )

    rating_interpretation = (
        f" Consistent with the text sentiment, recorded star ratings average **{avg_rating_str}**."
        if avg_rating_str
        else " Explicit numeric star ratings were not included in this dataset, so sentiment figures rely solely on written review text."
    )

    sec2 = (
        f"Automated sentiment analysis categorized **{pos_cnt:,} reviews ({pos_pct}%) as positive**, "
        f"**{neg_cnt:,} reviews ({neg_pct}%) as negative**, and **{neu_cnt:,} reviews ({neu_pct}%) as neutral**. "
        f"{dist_meaning}{rating_interpretation}\n\n"
        f"{neu_meaning} Because automated text classification can occasionally misread sarcasm or terse phrasing, "
        f"these percentages should be interpreted as directional indicators supported by the underlying review examples below."
    )

    # ------------------------------------------------------------------
    # 3. Customer Appreciation and Product Strengths
    # ------------------------------------------------------------------
    if top_appreciated:
        lead_templates = [
            "stands out as a major driver of customer appreciation",
            "is another frequently praised aspect",
            "also receives consistently favorable feedback",
            "adds further strength to customer satisfaction",
        ]
        app_sentences = []
        for idx_a, item in enumerate(top_appreciated[:4]):
            asp = item["aspect"]
            label = ASPECT_DISPLAY_LABELS.get(asp, asp)
            info = aspect_map.get(asp, {})
            sub_txt = (
                f", particularly regarding {_format_natural_list([s.lower() for s in info.get('sub_aspects', [])[:2]])}"
                if info.get("sub_aspects")
                else ""
            )
            quote_txt = f" For instance, {info['pos_quotes'][0]}." if info.get("pos_quotes") else ""
            verb = lead_templates[idx_a % len(lead_templates)]
            app_sentences.append(
                f"- **{label}** {verb}, with **{int(item['positive_count'])} "
                f"positive mentions** out of {int(item['total_mentions'])} references ({item['positive_pct']}% favorable){sub_txt}.{quote_txt}"
            )
        app_body = "\n".join(app_sentences)
    elif pos_quotes:
        app_body = (
            "While individual product aspects were not tagged frequently enough to isolate one dominant feature, "
            "positive reviews consistently highlight general satisfaction and dependable everyday use."
        )
    else:
        app_body = "There is insufficient positive review evidence in the current sample to identify clear product strengths."

    if pos_quotes:
        app_body += f"\n\nRepresentative customer praise includes: {'; '.join(pos_quotes[:2])}."
    sec3 = app_body

    # ------------------------------------------------------------------
    # 4. Customer Dissatisfaction and Product Weaknesses
    # ------------------------------------------------------------------
    if neg_cnt == 0 and not top_criticized:
        sec4 = (
            "No negative reviews or criticized product aspects were detected in the current dataset, "
            "though this may reflect limited sample coverage rather than complete absence of user issues."
        )
    else:
        weak_parts = []
        if top_criticized:
            weak_bullets = []
            for item in top_criticized[:3]:
                asp = item["aspect"]
                label = ASPECT_DISPLAY_LABELS.get(asp, asp)
                info = aspect_map.get(asp, {})
                quote_txt = f" Customers note issues such as {info['neg_quotes'][0]}." if info.get("neg_quotes") else ""
                weak_bullets.append(
                    f"- **{label}** generated **{int(item['negative_count'])} negative mentions** "
                    f"({item['negative_pct']}% of {int(item['total_mentions'])} total mentions on this topic).{quote_txt}"
                )
            weak_parts.append("\n".join(weak_bullets))
        else:
            weak_parts.append(
                f"Although **{neg_cnt:,} reviews ({neg_pct}%)** express dissatisfaction, critical comments are spread across "
                f"varied individual experiences rather than concentrating on a single tracked aspect."
            )
        if neg_quotes:
            weak_parts.append(f"Examples of dissatisfied customer feedback include: {'; '.join(neg_quotes[:2])}.")
        sec4 = "\n\n".join(weak_parts)

    # ------------------------------------------------------------------
    # 5. Recurring Customer Complaints
    # ------------------------------------------------------------------
    if recurring_cmps:
        lead_cmp = recurring_cmps[0]
        rec_intro = (
            f"Analyzing complaint patterns across all {total:,} reviews reveals **{len(recurring_cmps)} recurring complaint "
            f"categor{'ies' if len(recurring_cmps) != 1 else 'y'}** (appearing in two or more reviews). "
            f"The most frequent issue is **{lead_cmp['complaint']}** ({lead_cmp['count']} reviews, or "
            f"**{lead_cmp['pct_of_reviews']}%** of the dataset), rated **{lead_cmp['priority']} priority** "
            f"because {lead_cmp['negative_share_pct']}% of these reports come from negative reviews."
        )
        rec_bullets = []
        for item in recurring_cmps[:5]:
            ev_txt = f" — e.g., {item['evidence_quotes'][0]}" if item["evidence_quotes"] else ""
            rec_bullets.append(
                f"- **{item['complaint']} ({item['priority']} Priority):** Reported in **{item['count']} reviews "
                f"({item['pct_of_reviews']}%)** under *{item['category']}*{ev_txt}."
            )
        iso_note = ""
        if isolated_cmps:
            iso_names = _format_natural_list([f"{c['complaint'].lower()} ({', '.join(c['evidence_ids'][:1])})" for c in isolated_cmps[:3]])
            iso_note = (
                f"\n\nIn addition, {len(isolated_cmps)} isolated complaint theme{'s' if len(isolated_cmps) != 1 else ''} "
                f"appeared in only a single review each ({iso_names}). Because isolated remarks do not establish a trend, "
                f"they should be monitored rather than prioritized immediately."
            )
        sec5 = (
            f"{rec_intro}\n\n" + "\n".join(rec_bullets) + iso_note +
            "\n\n*Note: Complaint frequency highlights where customer pain concentrates, though review counts alone "
            "do not prove a single underlying manufacturing or operational cause without internal QA verification.*"
        )
    elif isolated_cmps:
        iso_names = _format_natural_list([c["complaint"].lower() for c in isolated_cmps[:4]])
        sec5 = (
            f"No multi-review recurring complaint categories were detected in this dataset. Only isolated single-review "
            f"mentions appeared ({iso_names}), which provides insufficient evidence to classify any issue as a systematic defect."
        )
    else:
        sec5 = (
            "No recurring customer complaint themes matched across the analyzed reviews. Either customer complaints are "
            "too sparse or too varied to form distinct recurring categories in this sample."
        )

    # ------------------------------------------------------------------
    # 6. Aspect-Based Analysis
    # ------------------------------------------------------------------
    min_aspect_mentions = 2 if total >= 10 else 1
    covered_aspects = [
        aspect_map[a]
        for a in CANONICAL_ASPECT_ORDER
        if a in aspect_map and aspect_map[a]["total_mentions"] >= min_aspect_mentions
    ]
    insufficient_aspect_names = [
        ASPECT_DISPLAY_LABELS.get(a, a)
        for a in CANONICAL_ASPECT_ORDER
        if a not in aspect_map or aspect_map[a]["total_mentions"] < min_aspect_mentions
    ]

    if covered_aspects:
        asp_paragraphs = []
        for info in covered_aspects:
            label = ASPECT_DISPLAY_LABELS.get(info["aspect"], info["aspect"])
            pos_p = info["positive_pct"]
            neg_p = info["negative_pct"]
            if pos_p >= 65:
                tone = "strongly positive"
                meaning = "indicating that this dimension acts as a reliable strength for buyers"
            elif neg_p >= 50:
                tone = "predominantly negative"
                meaning = "pointing to a clear source of customer friction"
            else:
                tone = "mixed"
                meaning = "showing both satisfied users and notable customer complaints"

            sub_note = (
                f" Mentions frequently touch on {_format_natural_list([s.lower() for s in info['sub_aspects'][:3]])}."
                if info["sub_aspects"]
                else ""
            )
            ev_note = ""
            if info["pos_quotes"] and info["neg_quotes"]:
                ev_note = f" Positive feedback cites {info['pos_quotes'][0]}, whereas critics report {info['neg_quotes'][0]}."
            elif info["pos_quotes"]:
                ev_note = f" Supporting feedback includes {info['pos_quotes'][0]}."
            elif info["neg_quotes"]:
                ev_note = f" Critical feedback includes {info['neg_quotes'][0]}."

            asp_paragraphs.append(
                f"**{label}** received **{info['total_mentions']} mentions** and leans **{tone}** "
                f"({info['positive_pct']}% positive vs. {info['negative_pct']}% negative), {meaning}.{sub_note}{ev_note}"
            )

        sec6 = "\n\n".join(asp_paragraphs)
        if insufficient_aspect_names:
            sec6 += (
                f"\n\n*Coverage Limitation:* Too few customer comments referenced "
                f"**{_format_natural_list(insufficient_aspect_names)}** (fewer than {min_aspect_mentions} mentions each) "
                f"to draw reliable conclusions on those dimensions."
            )
    else:
        sec6 = (
            "Individual product aspects (such as performance, battery, quality, price/value, design, delivery, "
            "customer service, durability, connectivity, and packaging) did not appear with sufficient frequency "
            "in this sample to support aspect-level conclusions."
        )

    # ------------------------------------------------------------------
    # 7. Business Recommendations
    # ------------------------------------------------------------------
    rec_items: list[str] = []
    if total >= 5 and recurring_cmps:
        for item in recurring_cmps[:4]:
            rec_items.append(_build_recommendation_for_issue(item))
    elif total >= 5 and top_criticized:
        for item in top_criticized[:2]:
            asp_name = item["aspect"]
            synthetic_item = {
                "complaint": f"{ASPECT_DISPLAY_LABELS.get(asp_name, asp_name)} dissatisfaction",
                "category": asp_name,
                "count": int(item["negative_count"]),
                "pct_of_reviews": round((int(item["negative_count"]) / max(1, total)) * 100, 1),
                "priority": "Medium" if int(item["negative_count"]) >= 3 else "Low",
                "evidence_ids": [],
            }
            rec_items.append(_build_recommendation_for_issue(synthetic_item))

    if not rec_items:
        rec_items.append(
            "- **Expand Feedback Monitoring Before Making Product Changes**\n"
            "  - *Problem Identified:* The analyzed sample contains insufficient recurring complaint volume "
            f"({total:,} total reviews) to justify major engineering or operational overhauls.\n"
            "  - *Why It Matters:* Acting on sparse or single-review complaints risks misallocating resources.\n"
            "  - *Suggested Action:* Continue collecting customer reviews and monitor whether isolated concerns evolve into recurring patterns."
        )

    sec7 = "\n\n".join(rec_items)

    # ------------------------------------------------------------------
    # 8. Final Conclusion
    # ------------------------------------------------------------------
    if recurring_cmps:
        focus_area = _format_natural_list([c["complaint"].lower() for c in recurring_cmps[:2]])
        priority_msg = (
            f"Management should prioritize investigating **{focus_area}**, as resolving these recurring pain points "
            f"offers the clearest path to reducing returns and strengthening customer confidence."
        )
    elif top_criticized:
        focus_area = _format_natural_list([ASPECT_DISPLAY_LABELS.get(a["aspect"], a["aspect"]).lower() for a in top_criticized[:2]])
        priority_msg = f"Management should pay closest attention to **{focus_area}** while preserving the strengths customers already appreciate."
    else:
        priority_msg = "Current evidence indicates stable satisfaction with no urgent recurring defect cluster; maintaining existing quality standards and continuing routine monitoring is recommended."

    limitations = []
    if total < 30:
        limitations.append(f"small dataset size ({total} reviews)")
    if not has_rating:
        limitations.append("absence of star ratings")
    if insufficient_aspect_names:
        limitations.append("sparse coverage on unmentioned product aspects")
    limitation_note = (
        f" Key analytical limitations include {_format_natural_list(limitations)}."
        if limitations
        else " Findings should be paired with internal return and warranty data before confirming root causes."
    )

    sec8 = (
        f"Overall, customer feedback for **{subject}** across {total:,} reviews is **{mood_phrase}**, "
        f"anchored by positive reception around {_format_natural_list(strength_names) if strength_names else 'core functionality'}. "
        f"{priority_msg}{limitation_note}"
    )

    return (
        f"{low_data_notice}"
        f"### 1. Executive Summary\n{sec1}\n\n"
        f"### 2. Overall Customer Sentiment\n{sec2}\n\n"
        f"### 3. Customer Appreciation and Product Strengths\n{sec3}\n\n"
        f"### 4. Customer Dissatisfaction and Product Weaknesses\n{sec4}\n\n"
        f"### 5. Recurring Customer Complaints\n{sec5}\n\n"
        f"### 6. Aspect-Based Analysis\n{sec6}\n\n"
        f"### 7. Business Recommendations\n{sec7}\n\n"
        f"### 8. Final Conclusion\n{sec8}"
    )
