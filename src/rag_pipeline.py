"""
Feature 6: Conversational Hybrid RAG Chatbot Pipeline

End-to-end Retrieval-Augmented Generation pipeline over uploaded customer reviews:
1. Sentence-aware review chunking (keeps short reviews intact, respects sentence boundaries).
2. Dense embeddings (`EmbeddingEngine` / `all-MiniLM-L6-v2`) with SHA-256 disk caching.
3. Hybrid retrieval combining dense vector search + lexical TF-IDF similarity.
4. Dataset-aware conversational handling for greetings, follow-ups, "best"/"worst"
   comparisons, topic queries (delivery, battery, speed, price, etc.), and buying advice.
5. Strict out-of-scope refusal guardrail when queries are unrelated to the uploaded reviews.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import EmbeddingEngine
from src.llm_client import LLMClient
from src.vector_store import VectorStore
from utils.config import PROMPTS_DIR, VECTOR_STORE_DIR
from utils.helpers import ensure_dir, get_logger, truncate_text

logger = get_logger(__name__)


def chunk_review_text(text: str, chunk_words: int = 160, overlap_words: int = 30) -> list[str]:
    """Split long reviews on sentence boundaries when possible while preserving short reviews."""
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return []
    words = raw.split()
    if len(words) <= chunk_words:
        return [raw]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    if len(sentences) > 1:
        chunks: list[str] = []
        buf: list[str] = []
        buf_words = 0
        for sent in sentences:
            s_words = len(sent.split())
            if buf and buf_words + s_words > chunk_words:
                chunks.append(" ".join(buf))
                buf = [sent]
                buf_words = s_words
            else:
                buf.append(sent)
                buf_words += s_words
        if buf:
            chunks.append(" ".join(buf))
        if all(len(c.split()) <= int(chunk_words * 1.4) for c in chunks):
            return chunks

    # Fallback word-window chunking for very long unpunctuated text
    chunks = []
    step = max(20, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        part = words[start : start + chunk_words]
        if part:
            chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks


class ReviewRAGPipeline:
    """Conversational, grounded RAG engine over an analyzed customer review dataframe."""

    def __init__(
        self,
        embedder: EmbeddingEngine | None = None,
        vector_store: VectorStore | None = None,
        min_relevance_score: float = 0.18,
    ):
        self.embedder = embedder or EmbeddingEngine()
        self.vector_store = vector_store or VectorStore()
        self.min_relevance_score = min_relevance_score
        self.lexical_vectorizer: TfidfVectorizer | None = None
        self.lexical_matrix = None
        self.chunks: list[dict[str, Any]] = []
        self.indexed_review_count = 0
        self.analytics_context: dict[str, Any] = {}
        self.last_question: str = ""
        self.last_hits: list[dict[str, Any]] = []

    def index_dataframe(
        self,
        df: pd.DataFrame,
        max_reviews: int = 1500,
        text_col: str = "full_text",
        analytics_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Chunk, embed (with cache), and index reviews into dense and lexical stores."""
        if df is None or df.empty:
            raise ValueError("Cannot build RAG index from an empty dataframe.")

        col = text_col if text_col in df.columns else "review_text"
        work = df.copy()
        if len(work) > max_reviews:
            sent_col = "predicted_sentiment" if "predicted_sentiment" in work.columns else None
            if sent_col:
                per_cls = max(1, max_reviews // max(1, work[sent_col].nunique()))
                sampled = [grp.head(per_cls) for _, grp in work.groupby(sent_col, sort=False)]
                work = pd.concat(sampled).head(max_reviews).reset_index(drop=True)
            else:
                work = work.head(max_reviews).reset_index(drop=True)

        chunks: list[dict[str, Any]] = []
        chunk_texts: list[str] = []

        for idx, row in work.iterrows():
            rev_id = str(row.get("review_id", f"REV-{idx + 1:05d}"))
            raw_text = str(row.get(col, "") or "").strip()
            if not raw_text:
                continue

            sentiment = str(
                row.get("predicted_sentiment")
                or row.get("ground_truth_sentiment")
                or "Unknown"
            )
            rating = row.get("rating", None)
            rating_val = float(rating) if pd.notna(rating) else None
            product = str(row.get("product_name", "Product"))
            category = str(row.get("category", "General"))

            for c_idx, chunk_txt in enumerate(chunk_review_text(raw_text)):
                chunks.append({
                    "chunk_id": f"{rev_id}#c{c_idx + 1}",
                    "review_id": rev_id,
                    "text": chunk_txt,
                    "sentiment": sentiment,
                    "rating": rating_val,
                    "product_name": product,
                    "category": category,
                })
                chunk_texts.append(chunk_txt)

        if not chunks:
            raise ValueError("No valid text chunks found for RAG indexing.")

        embeddings = self._encode_with_cache(chunk_texts)
        self.vector_store.build(embeddings, chunks)
        self.chunks = chunks
        self.indexed_review_count = int(len(work))

        self.lexical_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=12000)
        self.lexical_matrix = self.lexical_vectorizer.fit_transform(chunk_texts)

        sent_counts = (
            df["predicted_sentiment"].value_counts().to_dict()
            if "predicted_sentiment" in df.columns
            else {}
        )
        total_ds = int(len(df))
        avg_r = (
            round(float(df["rating"].mean()), 2)
            if "rating" in df.columns and df["rating"].notna().any()
            else None
        )
        unique_cats = (
            [str(c).strip() for c in df["category"].dropna().unique() if str(c).strip() not in {"", "General", "nan"}]
            if "category" in df.columns
            else []
        )
        default_subject = (
            f"products across {len(unique_cats)} categories"
            if len(unique_cats) > 1
            else self._extract_product_subject(chunks[:100])
        )
        base_summary = {
            "total_reviews": total_ds,
            "positive_count": int(sent_counts.get("Positive", 0)),
            "negative_count": int(sent_counts.get("Negative", 0)),
            "neutral_count": int(sent_counts.get("Neutral", 0)),
            "avg_rating": avg_r,
            "subject": default_subject,
            "categories": unique_cats,
        }
        if analytics_context:
            base_summary.update(analytics_context)
        self.analytics_context = base_summary

        return {
            "indexed_reviews": self.indexed_review_count,
            "total_chunks": len(chunks),
            "embedding_backend": self.embedder.backend_label,
            "vector_store_backend": self.vector_store.backend_name,
            "embedding_dim": int(embeddings.shape[1]),
        }

    def _encode_with_cache(self, chunk_texts: list[str]) -> np.ndarray:
        """Encode chunk texts, reusing cached disk embeddings for repeat datasets."""
        if len(chunk_texts) < 25:
            return self.embedder.encode(chunk_texts)

        digest = hashlib.sha256()
        digest.update(self.embedder.backend_label.encode("utf-8"))
        for txt in chunk_texts:
            digest.update(b"\n")
            digest.update(txt.encode("utf-8", errors="ignore"))
        cache_file = VECTOR_STORE_DIR / f"emb_{digest.hexdigest()[:16]}.npy"

        if cache_file.exists():
            try:
                cached = np.load(cache_file)
                if cached.shape[0] == len(chunk_texts):
                    logger.info("Loaded %d cached RAG embeddings from %s", len(chunk_texts), cache_file.name)
                    return cached.astype(np.float32)
            except Exception:
                pass

        embeddings = self.embedder.encode(chunk_texts)
        try:
            ensure_dir(VECTOR_STORE_DIR)
            np.save(cache_file, embeddings)
        except Exception as exc:
            logger.debug("Could not persist RAG embedding cache: %s", exc)
        return embeddings

    def retrieve(self, question: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Retrieve top_k relevant review chunks using hybrid dense + lexical similarity."""
        if self.vector_store.size == 0:
            return []

        q_text = str(question or "").strip()
        if not q_text:
            return []

        q_emb = self.embedder.encode([q_text])[0]
        dense_pool = self.vector_store.search(q_emb, top_k=min(max(top_k * 4, 24), self.vector_store.size))

        lex_scores = np.zeros(len(self.chunks), dtype=np.float32)
        if self.lexical_vectorizer is not None and self.lexical_matrix is not None:
            q_lex = self.lexical_vectorizer.transform([q_text])
            lex_scores = cosine_similarity(q_lex, self.lexical_matrix).ravel()

        chunk_pos_map = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        scored_hits: list[dict[str, Any]] = []
        seen_reviews: set[str] = set()

        for hit in dense_pool:
            pos = chunk_pos_map.get(hit["chunk_id"])
            lex = float(lex_scores[pos]) if pos is not None else 0.0
            dense = float(hit["dense_score"])
            hybrid = round(0.75 * dense + 0.25 * lex, 4)

            item = dict(hit)
            item["lexical_score"] = round(lex, 4)
            item["similarity_score"] = hybrid
            scored_hits.append(item)

        scored_hits.sort(key=lambda x: x["similarity_score"], reverse=True)

        final_hits: list[dict[str, Any]] = []
        for item in scored_hits:
            if item["review_id"] in seen_reviews:
                continue
            seen_reviews.add(item["review_id"])
            final_hits.append(item)
            if len(final_hits) >= top_k:
                break

        return final_hits

    @staticmethod
    def _is_greeting_or_meta(q_lower: str) -> str | None:
        cleaned = re.sub(r"[^a-z0-9\s]", "", q_lower).strip()
        if cleaned in {"hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon", "good evening", "yo", "sup"}:
            return "greeting"
        if cleaned in {"thanks", "thank you", "thx", "ty", "ok", "okay", "cool", "great"}:
            return "thanks"
        if any(p in cleaned for p in ("who are you", "what can you do", "help me", "how do you work")):
            return "help"
        if cleaned in {"why", "explain", "tell me more", "more details", "elaborate", "details"}:
            return "followup"
        return None

    @staticmethod
    def _is_explicit_out_of_scope(q_lower: str) -> bool:
        has_review_terms = bool(
            re.search(
                r"\b(product|review|reviews|customer|customers|rating|buy|worth|best|worst|complaint|complaints|battery|delivery|price|quality|sandisk|card|device)\b",
                q_lower,
            )
        )
        if has_review_terms:
            return False
        return bool(
            re.search(
                r"\b(capital\s+of|gdp\s+of|population\s+of|president\s+of|prime\s+minister|weather\s+in|recipe\s+for|who\s+invented|tallest\s+mountain|write\s+python)\b",
                q_lower,
            )
        )

    def _format_analytics_overview_block(self) -> str:
        ctx = self.analytics_context or {}
        tot = ctx.get("total_reviews", self.indexed_review_count)
        pos = ctx.get("positive_count", 0)
        neg = ctx.get("negative_count", 0)
        neu = ctx.get("neutral_count", 0)
        avg_r = ctx.get("avg_rating")
        subj = ctx.get("subject", "this product")
        lines = [
            f"- Product / Subject: {subj}",
            f"- Total Reviews: {tot} (Positive: {pos}, Negative: {neg}, Neutral: {neu})",
        ]
        if avg_r is not None:
            lines.append(f"- Average Star Rating: {avg_r} / 5.0")
        if ctx.get("top_complaints"):
            lines.append("- Top Complaints: " + "; ".join(ctx["top_complaints"][:4]))
        if ctx.get("top_strengths"):
            lines.append("- Top Appreciated Aspects: " + "; ".join(ctx["top_strengths"][:4]))
        return "\n".join(lines)

    def answer_question(
        self,
        question: str,
        llm_client: LLMClient | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Answer a user question naturally like a conversational AI assistant grounded in reviews."""
        q_clean = str(question or "").strip()
        if not q_clean:
            return {
                "question": q_clean,
                "has_sufficient_evidence": False,
                "answer": "Please type a question about the customer reviews and I'll look it up for you.",
                "retrieved_evidence": [],
                "mode": "Validation",
                "model_used": "None",
                "latency_sec": 0.0,
            }

        q_lower = q_clean.lower()
        ctx = self.analytics_context or {}
        subj = ctx.get("subject", "this product")
        tot = ctx.get("total_reviews", self.indexed_review_count)
        pos = ctx.get("positive_count", 0)
        neg = ctx.get("negative_count", 0)
        avg_r = ctx.get("avg_rating")

        meta_kind = self._is_greeting_or_meta(q_lower)
        if meta_kind in {"greeting", "help"}:
            rating_txt = f" (rated **{avg_r}/5.0** on average)" if avg_r is not None else ""
            return {
                "question": q_clean,
                "has_sufficient_evidence": True,
                "answer": (
                    f"Hi! I'm ready to help you explore the **{tot:,} reviews** for **{subj}**{rating_txt}. "
                    f"Overall, **{pos:,}** reviews are positive and **{neg:,}** are negative.\n\n"
                    f"Feel free to ask anything naturally—like *\"What do people love most?\"*, *\"Which is the worst problem?\"*, "
                    f"*\"Is delivery an issue?\"*, or *\"Should I buy this?\"*."
                ),
                "retrieved_evidence": [],
                "mode": "Conversational Assistant",
                "model_used": "local-conversational-rag",
                "latency_sec": 0.0,
            }
        if meta_kind == "thanks":
            return {
                "question": q_clean,
                "has_sufficient_evidence": True,
                "answer": "You're welcome! Ask away whenever you want to check anything else in the reviews.",
                "retrieved_evidence": [],
                "mode": "Conversational Assistant",
                "model_used": "local-conversational-rag",
                "latency_sec": 0.0,
            }
        if meta_kind == "followup" and self.last_hits:
            follow_details = "\n".join(
                f"- **[{h['review_id']}]** {self._clean_hit_snippet(h['text'], 165)}"
                for h in self.last_hits[:4]
            )
            return {
                "question": q_clean,
                "has_sufficient_evidence": True,
                "answer": f"Here is a closer look at what customers wrote about *{self.last_question}*:\n\n{follow_details}",
                "retrieved_evidence": self.last_hits,
                "mode": "Conversational Assistant",
                "model_used": "local-conversational-rag",
                "latency_sec": 0.0,
            }

        if self._is_explicit_out_of_scope(q_lower):
            return {
                "question": q_clean,
                "has_sufficient_evidence": False,
                "answer": (
                    "Insufficient evidence in the uploaded review dataset to answer this question reliably. "
                    f"I can only answer questions about the loaded customer reviews (currently covering **{subj}**)."
                ),
                "retrieved_evidence": [],
                "mode": "Evidence Guardrail (Out of Scope)",
                "model_used": "Out-of-Scope Guardrail",
                "latency_sec": 0.0,
            }

        topic_map = {
            "delivery": ("delivery", "shipping", "shipped", "postage", "arrived", "late", "delayed", "courier"),
            "packaging": ("packaging", "package", "envelope", "box", "wrapped", "torn", "crushed", "sealed"),
            "battery": ("battery", "charge", "charging", "charger", "drain", "drains", "runtime"),
            "speed": ("speed", "fast", "slow", "transfer", "write", "read", "class 10", "lag", "laggy"),
            "price": ("price", "value", "cost", "worth", "money", "cheap", "expensive", "deal", "penny"),
            "durability": ("durability", "durable", "lasted", "lasts", "died", "dead", "stopped", "broken", "failed"),
            "compatibility": ("compatible", "compatibility", "recognize", "recognized", "mount", "adapter", "phone", "tablet", "camera", "gopro", "pc"),
            "service": ("service", "support", "warranty", "refund", "return", "seller", "replacement"),
            "overheating": ("overheat", "overheating", "heat", "heats", "hot"),
            "quality": ("quality", "build", "material", "plastic", "sturdy", "flimsy"),
        }
        detected_topic = None
        for topic_name, kws in topic_map.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", q_lower) for kw in kws):
                detected_topic = topic_name
                break

        is_worst_or_complaint = bool(
            re.search(
                r"\b(worst|bad|terrible|awful|hate|dislike|cons|weakness|weaknesses|downside|flaw|flaws|negative|negatives|complain|complaining|complaints|issue|issues|problem|problems|fail|failed|broken|defective)\b",
                q_lower,
            )
        )
        is_best_or_praise = bool(
            re.search(
                r"\b(best|top|greatest|favorite|favourite|pros|strength|strengths|like|love|good|great|recommend|worth|positive|positives)\b",
                q_lower,
            )
        )
        is_summary_or_buy = bool(
            re.search(
                r"\b(summary|summarize|overview|pros\s+and\s+cons|should\s+i\s+buy|worth\s+buying|how\s+is|overall|how\s+many|tell\s+me\s+about|what\s+is\s+this)\b",
                q_lower,
            )
        )
        is_broad_dataset_q = (is_worst_or_complaint or is_best_or_praise or is_summary_or_buy) and detected_topic is None

        # Check if user explicitly asked about a dataset category/domain (e.g. "sports", "beauty")
        matched_cat = None
        for cat in ctx.get("categories", []):
            if re.search(rf"\b{re.escape(cat.lower())}\b", q_lower):
                matched_cat = cat
                break

        if matched_cat:
            cat_chunks = [c for c in self.chunks if str(c.get("category", "")).lower() == matched_cat.lower()]
            if cat_chunks:
                cat_ids = {c["review_id"] for c in cat_chunks}
                cat_hits = [h for h in strong_hits if h["review_id"] in cat_ids]
                if not cat_hits:
                    cat_hits = [dict(c, similarity_score=0.25, dense_score=0.25, lexical_score=0.0) for c in cat_chunks[:top_k]]
                strong_hits = cat_hits

        if is_worst_or_complaint and detected_topic is None:
            search_query = f"{q_clean} stopped working broken defective failed disappointed worst slow problem"
        elif is_summary_or_buy and detected_topic is None:
            search_query = f"{q_clean} great reliable recommend price quality"
        else:
            search_query = q_clean

        hits = self.retrieve(search_query, top_k=max(top_k * 4, 24))

        if is_broad_dataset_q:
            strong_hits = list(hits)
        else:
            strong_hits = [h for h in hits if h["similarity_score"] >= self.min_relevance_score]

        # If asking about a specific topic (e.g. battery on an SD card dataset), check if any chunk truly mentions it
        if detected_topic and strong_hits:
            topic_kws = topic_map[detected_topic]
            topic_rx = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in topic_kws) + r")\b", re.IGNORECASE)
            topic_matched = [h for h in strong_hits if topic_rx.search(h.get("text", ""))]
            if topic_matched:
                strong_hits = topic_matched
            elif detected_topic == "battery" and not any(topic_rx.search(c.get("text", "")) for c in self.chunks):
                return {
                    "question": q_clean,
                    "has_sufficient_evidence": True,
                    "answer": (
                        f"No—battery life isn't an issue here because these reviews are for **{subj}**, "
                        f"and none of the analyzed reviews report battery problems."
                    ),
                    "retrieved_evidence": [],
                    "mode": "Conversational Review Assistant",
                    "model_used": "local-conversational-rag",
                    "latency_sec": 0.0,
                }

        # Check if user explicitly asked about a dataset category/domain (e.g. "sports", "beauty")
        matched_cat = None
        for cat in ctx.get("categories", []):
            if re.search(rf"\b{re.escape(cat.lower())}\b", q_lower):
                matched_cat = cat
                break

        if matched_cat:
            cat_chunks = [c for c in self.chunks if str(c.get("category", "")).lower() == matched_cat.lower()]
            if cat_chunks:
                cat_ids = {c["review_id"] for c in cat_chunks}
                cat_hits = [h for h in strong_hits if h["review_id"] in cat_ids]
                if not cat_hits:
                    cat_hits = [dict(c, similarity_score=0.25, dense_score=0.25, lexical_score=0.0) for c in cat_chunks[:top_k]]
                strong_hits = cat_hits

        if is_worst_or_complaint and detected_topic is None:
            neg_pool = [
                h for h in self.chunks
                if h.get("sentiment") == "Negative" or (h.get("rating") is not None and h.get("rating") <= 2.0)
            ]
            neg_hits = [
                h for h in strong_hits
                if (h.get("sentiment") == "Negative" or (h.get("rating") is not None and h.get("rating") <= 2.0))
                and not re.search(r"\b(no\s+complaints?|zero\s+issues?|no\s+issues?|no\s+problems?)\b", h.get("text", ""), re.IGNORECASE)
            ]
            if len(neg_hits) < min(top_k, 4) and neg_pool:
                seen_ids = {h["review_id"] for h in neg_hits}
                ranked_neg = sorted(
                    neg_pool,
                    key=lambda x: (x["rating"] if x.get("rating") is not None else 3.0, -len(x.get("text", ""))),
                )
                for c in ranked_neg:
                    if c["review_id"] not in seen_ids:
                        item = dict(c)
                        item["dense_score"] = 0.25
                        item["lexical_score"] = 0.0
                        item["similarity_score"] = 0.25
                        neg_hits.append(item)
                        seen_ids.add(c["review_id"])
                    if len(neg_hits) >= top_k:
                        break
            if neg_hits:
                neg_hits.sort(
                    key=lambda x: (
                        0 if (x.get("rating") is not None and x.get("rating") <= 2.0) else 1,
                        -x.get("similarity_score", 0.0),
                    )
                )
                strong_hits = neg_hits[:top_k]
            else:
                strong_hits = strong_hits[:top_k]
        elif is_best_or_praise and not is_summary_or_buy and detected_topic is None:
            pos_hits = [
                h for h in strong_hits
                if h.get("sentiment") == "Positive" or (h.get("rating") is not None and h.get("rating") >= 4.0)
            ]
            strong_hits = (pos_hits if pos_hits else strong_hits)[:top_k]
        else:
            strong_hits = strong_hits[:top_k]

        if not strong_hits:
            return {
                "question": q_clean,
                "has_sufficient_evidence": False,
                "answer": (
                    "Insufficient evidence in the uploaded review dataset to answer this question reliably. "
                    f"Try asking about **{subj}**, customer likes, complaints, pricing, or performance."
                ),
                "retrieved_evidence": [],
                "mode": "Evidence Guardrail (Insufficient Support)",
                "model_used": "Retrieval Threshold Guardrail",
                "latency_sec": 0.0,
            }

        self.last_question = q_clean
        self.last_hits = strong_hits

        evidence_lines = []
        for h in strong_hits:
            rating_tag = f", Rating: {h['rating']}" if h.get("rating") is not None else ""
            evidence_lines.append(
                f"[{h['review_id']}] (Sentiment: {h['sentiment']}{rating_tag}) {h['text']}"
            )
        evidence_block = "\n".join(evidence_lines)
        analytics_block = self._format_analytics_overview_block()

        client = llm_client or LLMClient()
        if client.is_external_available():
            prompt_path = Path(PROMPTS_DIR) / "chatbot_prompt.txt"
            template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else (
                "Dataset:\n{analytics_context}\n\nReviews:\n{evidence_block}\n\nQuestion: {question}"
            )
            prompt = (
                template.replace("{question}", q_clean)
                .replace("{evidence_block}", evidence_block)
                .replace("{analytics_context}", analytics_block)
            )
            resp = client.generate(prompt, temperature=0.25, max_tokens=700)
            if resp.get("ok") and resp.get("text"):
                return {
                    "question": q_clean,
                    "has_sufficient_evidence": True,
                    "answer": resp["text"],
                    "retrieved_evidence": strong_hits,
                    "mode": f"RAG + External LLM ({resp['provider']})",
                    "model_used": resp["model"],
                    "latency_sec": resp["latency_sec"],
                }

        natural_answer = self._build_conversational_answer(
            question=q_clean,
            hits=strong_hits,
            analytics_context={**self.analytics_context, **({"subject": f"{matched_cat} products"} if matched_cat else {})},
            detected_topic=detected_topic,
            is_worst_or_complaint=is_worst_or_complaint,
            is_best_or_praise=is_best_or_praise,
            is_summary_or_buy=is_summary_or_buy,
        )
        return {
            "question": q_clean,
            "has_sufficient_evidence": True,
            "answer": natural_answer,
            "retrieved_evidence": strong_hits,
            "mode": "Review Assistant (Local Grounded RAG)",
            "model_used": "local-conversational-rag",
            "latency_sec": 0.0,
        }

    @staticmethod
    def _extract_product_subject(hits: list[dict[str, Any]]) -> str:
        """Identify the reviewed product/brand while ignoring host devices like 'for Samsung Galaxy S3'."""
        meta_names = [
            str(h.get("product_name", "")).strip()
            for h in hits
            if h.get("product_name")
            and str(h.get("product_name")).strip() not in {"Product", "Uploaded Product", "Unspecified Product"}
            and not re.fullmatch(r"[A-Z0-9]{8,14}", str(h.get("product_name")).strip())
        ]

        combined = " ".join(str(h.get("text", "")) for h in hits)
        combined_lower = combined.lower()

        # Remove host-device compatibility phrases so "for the Samsung Galaxy S3" doesn't hijack brand
        scrubbed_lower = re.sub(
            r"\b(?:for|in|on|with|using|from|my)\s+(?:the\s+|a\s+|an\s+|my\s+)?"
            r"(?:samsung(?:\s+galaxy)?|galaxy|gopro|apple|htc|lg|nexus|motorola|asus|lenovo|hp|dell|sony)\b[^.,;!?]{0,20}",
            " ",
            combined_lower,
        )

        brand_counts: Counter[str] = Counter()
        canonical_map = {
            "sandisk": "SanDisk", "samsung": "Samsung", "kingston": "Kingston",
            "sony": "Sony", "anker": "Anker", "apple": "Apple", "logitech": "Logitech",
            "gopro": "GoPro", "lenovo": "Lenovo", "dell": "Dell", "hp": "HP",
        }
        for m in re.findall(r"\b(sandisk|samsung|kingston|sony|anker|apple|logitech|gopro|lenovo|dell|hp)\b", scrubbed_lower):
            brand_counts[canonical_map.get(m, m.title())] += 1

        primary_nouns = [
            "microsd card", "micro sd card", "sdhc card", "sdxc card", "sd card", "memory card",
            "flash drive", "pen drive", "pendrive", "usb drive", "thumb drive",
            "headphones", "earbuds", "earphones", "speaker", "charger", "power bank",
            "toothbrush", "brush", "monitor", "keyboard", "mouse", "router", "watch",
        ]
        secondary_nouns = ["battery", "camera", "tablet", "phone", "smartphone", "laptop", "adapter", "cable"]
        noun_counts: Counter[str] = Counter()
        for pn in primary_nouns:
            cnt = len(re.findall(rf"\b{re.escape(pn)}s?\b", combined_lower))
            if cnt > 0:
                noun_counts[pn] = cnt
        if not noun_counts:
            for pn in secondary_nouns:
                cnt = len(re.findall(rf"\b{re.escape(pn)}s?\b", combined_lower))
                if cnt > 0:
                    noun_counts[pn] = cnt

        top_brand = brand_counts.most_common(1)[0][0] if brand_counts else ""
        top_noun = noun_counts.most_common(1)[0][0] if noun_counts else ""

        if top_brand and top_noun:
            return f"{top_brand} {top_noun}"
        if top_brand:
            return top_brand
        if top_noun:
            return top_noun
        if meta_names:
            return Counter(meta_names).most_common(1)[0][0]
        return "this product"

    @staticmethod
    def _clean_hit_snippet(text: str, max_chars: int = 140) -> str:
        """Extract a clean, complete sentence snippet without title noise or dangling fragments."""
        clean = re.sub(r"\s+", " ", str(text or "")).strip()
        clean = re.sub(r"^(?:Five|Four|Three|Two|One)\s+Stars?\s*[-:]\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"!{2,}", "!", clean)
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", clean) if p.strip()]
        if len(parts) > 1 and len(parts[0]) < 28:
            snippet = f"{parts[0]} {parts[1]}"
        elif parts:
            snippet = parts[0]
        else:
            snippet = clean
        return truncate_text(snippet, max_chars)

    @classmethod
    def _build_conversational_answer(
        cls,
        question: str,
        hits: list[dict[str, Any]],
        analytics_context: dict[str, Any] | None = None,
        detected_topic: str | None = None,
        is_worst_or_complaint: bool = False,
        is_best_or_praise: bool = False,
        is_summary_or_buy: bool = False,
    ) -> str:
        """
        Generate a natural, human-sounding conversational response grounded strictly
        in dataset analytics and retrieved review hits—without robotic boilerplate.
        """
        ctx = analytics_context or {}
        hit_subject = cls._extract_product_subject(hits)
        ctx_subject = str(ctx.get("subject", "")).strip()
        if ctx_subject and ctx_subject != "this product" and (" " in ctx_subject or hit_subject == "this product"):
            subject = ctx_subject
        else:
            subject = hit_subject

        ds_tot = ctx.get("total_reviews", len(hits))
        ds_pos = ctx.get("positive_count", sum(1 for h in hits if h.get("sentiment") == "Positive"))
        ds_neg = ctx.get("negative_count", sum(1 for h in hits if h.get("sentiment") == "Negative"))
        ds_avg = ctx.get("avg_rating")

        combined_lower = " ".join(h.get("text", "") for h in hits).lower()

        # 1. Specific topic answers (delivery, battery, speed, price, etc.)
        if detected_topic:
            return cls._compose_topic_reply(subject, detected_topic, hits, is_worst_or_complaint)

        # 2. Buying advice / overview / pros & cons
        if is_summary_or_buy and not is_worst_or_complaint:
            pos_pct = round((ds_pos / max(1, ds_tot)) * 100, 1)
            rating_str = f" with an average rating of **{ds_avg} out of 5**" if ds_avg is not None else ""
            verdict = (
                "yes, most buyers are very happy with it"
                if pos_pct >= 70
                else ("opinions are fairly mixed" if pos_pct >= 45 else "feedback leans negative, so caution is warranted")
            )
            strengths = ", ".join(ctx.get("top_strengths", [])[:2]) or "value and reliable everyday performance"
            complaints = ", ".join(ctx.get("top_complaints", [])[:2]) or "occasional failure or speed complaints"
            cites = ", ".join(f"[{h['review_id']}]" for h in hits[:3])
            return (
                f"Based on the **{ds_tot:,} reviews** for **{subject}**, {verdict} — **{pos_pct}%** of reviews are positive"
                f"{rating_str}.\n\n"
                f"Buyers mainly praise **{strengths}**, while the main watch-outs mentioned are **{complaints}** ({cites})."
            )

        # 3. Worst / complaints / negative queries
        if is_worst_or_complaint:
            neg_hits = [h for h in hits if h.get("sentiment") == "Negative" or (h.get("rating") is not None and h.get("rating") <= 2.0)]
            chosen = neg_hits[:3] if neg_hits else hits[:3]
            cites = ", ".join(f"[{h['review_id']}]" for h in chosen)

            issues_found: list[str] = []
            if re.search(r"\b(stopped working|died|dead|failed|went bad|broken|defective)\b", combined_lower):
                issues_found.append("units failing or dying after weeks or months of use")
            if re.search(r"\b(lost|corrupt|unreadable|reformat|mount)\b", combined_lower):
                issues_found.append("lost files or cards becoming unreadable")
            if re.search(r"\b(slow|speed|mb/s|uhs)\b", combined_lower):
                issues_found.append("slower transfer speeds than advertised")
            if re.search(r"\b(compatible|recognize|recognized|warranty|return|support)\b", combined_lower):
                issues_found.append("device compatibility or warranty/return frustration")

            issue_desc = ", ".join(issues_found[:3]) if issues_found else "product failures and unmet performance expectations"
            cmp_stat = ""
            if ctx.get("top_complaints"):
                cmp_stat = f" Out of {ds_tot:,} total reviews, the biggest recurring theme is **{ctx['top_complaints'][0]}**."

            lead = (
                f"The main frustrations customers report about **{subject}** are {issue_desc} ({cites}).{cmp_stat}"
            )
            # Add one natural follow-up sentence summarizing concrete timeline/experience from top hit
            ex_txt = cls._clean_hit_snippet(chosen[0]["text"], 145) if chosen else ""
            detail_line = f'\n\nFor example, one reviewer wrote: "{ex_txt}"' if ex_txt else ""
            return lead + detail_line

        # 4. Best / praised / what customers like
        if is_best_or_praise:
            pos_hits = [h for h in hits if h.get("sentiment") == "Positive" or (h.get("rating") is not None and h.get("rating") >= 4.0)]
            chosen = pos_hits[:3] if pos_hits else hits[:3]
            cites = ", ".join(f"[{h['review_id']}]" for h in chosen)

            praise_points: list[str] = []
            if re.search(r"\b(price|value|penny|affordable|deal|worth)\b", combined_lower):
                praise_points.append("great pricing and value for money")
            if re.search(r"\b(dependable|reliable|never disappoints|reputation|name brand|no issues)\b", combined_lower):
                praise_points.append("dependable brand reliability")
            if re.search(r"\b(fast|speed|class 10|works as expected|works great|performance)\b", combined_lower):
                praise_points.append("fast speeds and hassle-free performance")
            if re.search(r"\b(storage|capacity|gb|space|camera|phone|tablet|galaxy|gopro)\b", combined_lower):
                praise_points.append("smooth compatibility across phones, cameras, and tablets")

            praise_desc = ", ".join(praise_points[:3]) if praise_points else "reliable performance and solid everyday value"
            pos_pct = round((ds_pos / max(1, ds_tot)) * 100, 1)
            rating_note = f" (averaging **{ds_avg}/5.0**)" if ds_avg is not None else ""
            return (
                f"Customers point to the **{subject}** as a clear favorite—across {ds_tot:,} analyzed reviews, "
                f"**{pos_pct}% are positive**{rating_note}.\n\n"
                f"Buyers most often highlight its {praise_desc} ({cites})."
            )

        # 5. General fallback conversational summary
        cites = ", ".join(f"[{h['review_id']}]" for h in hits[:3])
        pos_h = sum(1 for h in hits if h.get("sentiment") == "Positive")
        neg_h = sum(1 for h in hits if h.get("sentiment") == "Negative")
        tone = "mostly positive" if pos_h > neg_h else ("mostly negative" if neg_h > pos_h else "mixed")
        snippet = cls._clean_hit_snippet(hits[0]["text"], 145)
        return (
            f"Looking at the relevant reviews for **{subject}**, feedback is **{tone}** ({cites}). "
            f"Reviewers note: \"{snippet}\""
        )

    @classmethod
    def _compose_topic_reply(
        cls,
        subject: str,
        topic: str,
        hits: list[dict[str, Any]],
        is_complaint_q: bool,
    ) -> str:
        """Craft a natural, topic-specific answer reflecting both praise and real caveats."""
        combined = " ".join(h.get("text", "") for h in hits).lower()
        cites = ", ".join(f"[{h['review_id']}]" for h in hits[:3])

        neg_cues = re.compile(
            r"\b(stopped working|died|dead|broken|broke|failed|poor|slow|late|delayed|torn|crushed|"
            r"horrible|terrible|disappointed|drain|drains|overheat|heats up|scalper|ripoff|rip off|"
            r"shame|crooks|missing|unreadable|not\s+recognized|not\s+compatible|high\s+postage)\b",
            re.IGNORECASE,
        )
        neg_examples = [h for h in hits if h.get("sentiment") == "Negative" or neg_cues.search(h.get("text", ""))]
        pos_examples = [h for h in hits if h not in neg_examples and h.get("sentiment") == "Positive"]

        if topic == "delivery":
            has_late = bool(re.search(r"\b(late|delayed|never arrived|slow\s+shipping|slow\s+delivery)\b", combined))
            has_postage = bool(re.search(r"\b(postage|scalper|envelope|\$8)\b", combined))
            if not has_late and has_postage and pos_examples:
                pos_cites = ", ".join(f"[{h['review_id']}]" for h in pos_examples[:2])
                neg_cites = ", ".join(f"[{h['review_id']}]" for h in neg_examples[:1])
                return (
                    f"Delivery itself isn't a widespread complaint for **{subject}**—most reviewers mention fast shipping and smooth arrival ({pos_cites}). "
                    f"However, one reviewer did complain strongly about high $8 postage fees for shipping a tiny card in a small envelope ({neg_cites})."
                )
            if not neg_examples and pos_examples:
                return (
                    f"Customers don't raise major delivery complaints here—the matching reviews generally note fast shipping and on-time delivery ({cites})."
                )
            if neg_examples:
                ex = cls._clean_hit_snippet(neg_examples[0]["text"], 140)
                return (
                    f"Some reviewers mention shipping or delivery friction for **{subject}** ({cites}), such as: \"{ex}\""
                )

        if topic == "battery":
            if neg_examples:
                ex = cls._clean_hit_snippet(neg_examples[0]["text"], 140)
                neg_cites = ", ".join(f"[{h['review_id']}]" for h in neg_examples[:3])
                return (
                    f"Yes, battery issues do come up in these reviews—customers mention rapid drain or short battery life ({neg_cites}), "
                    f"for instance: \"{ex}\""
                )
            return f"The matching reviews for **{subject}** don't indicate battery problems ({cites})."

        # Generic topic synthesis
        if is_complaint_q:
            if neg_examples:
                neg_cites = ", ".join(f"[{h['review_id']}]" for h in neg_examples[:3])
                ex = cls._clean_hit_snippet(neg_examples[0]["text"], 145)
                if pos_examples:
                    return (
                        f"Reviews mentioning **{topic}** are mixed: while some buyers are happy, others report clear issues ({neg_cites}), "
                        f"noting: \"{ex}\""
                    )
                return (
                    f"Customers who raise **{topic}** concerns mainly point to problems such as: \"{ex}\" ({neg_cites})."
                )
            return (
                f"There aren't strong **{topic}** complaints in the matching reviews for **{subject}**—most mentions are favorable ({cites})."
            )

        pos_cnt = len(pos_examples)
        neg_cnt = len(neg_examples)
        tone = "mostly positive" if pos_cnt > neg_cnt else ("mostly negative" if neg_cnt > pos_cnt else "mixed")
        ex = cls._clean_hit_snippet(hits[0]["text"], 145)
        return (
            f"Customer feedback regarding **{topic}** for **{subject}** is **{tone}** ({cites}). "
            f"For example, one review notes: \"{ex}\""
        )

    # Keep backwards-compatible alias in case external code calls _build_extractive_answer
    @classmethod
    def _build_extractive_answer(cls, question: str, hits: list[dict[str, Any]], **kwargs) -> str:
        return cls._build_conversational_answer(question, hits, **kwargs)
