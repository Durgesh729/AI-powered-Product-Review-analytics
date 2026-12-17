"""
In-memory session state and JSON serialization helpers for the FastAPI dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd


def sanitize_records(df: pd.DataFrame, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Convert a DataFrame into JSON-safe records (no NaN, NaT, or numpy scalars)."""
    if df is None or df.empty:
        return []
    sub = df.head(max_rows).copy() if max_rows else df.copy()
    for col in sub.columns:
        if pd.api.types.is_datetime64_any_dtype(sub[col]):
            sub[col] = sub[col].dt.strftime("%Y-%m-%d").fillna("")
    # Replace NaN/inf with None for valid JSON encoding
    sub = sub.replace([np.inf, -np.inf], np.nan)
    records = sub.to_dict(orient="records")
    cleaned: list[dict[str, Any]] = []
    for row in records:
        item: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                item[k] = None
            elif isinstance(v, (np.integer,)):
                item[k] = int(v)
            elif isinstance(v, (np.floating,)):
                item[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                item[k] = bool(v)
            else:
                item[k] = v
        cleaned.append(item)
    return cleaned


@dataclass
class AnalyticsWorkspaceState:
    """Holds the latest ingested and analyzed dataset state for interactive tabs."""

    source_name: str = ""
    raw_df: pd.DataFrame | None = None
    analyzed_df: pd.DataFrame | None = None
    ingestion_report: Any = None
    sentiment_summary: dict[str, Any] = field(default_factory=dict)
    aspect_results: dict[str, Any] = field(default_factory=dict)
    complaint_results: dict[str, Any] = field(default_factory=dict)
    rag_pipeline: Any = None
    rag_stats: dict[str, Any] = field(default_factory=dict)
    rag_lock: Lock = field(default_factory=Lock, repr=False)
    last_rag_question: str = ""
    last_rag_hits: list[dict[str, Any]] = field(default_factory=list)
    last_summary_result: dict[str, Any] | None = None
    last_summary_eval: dict[str, Any] | None = None


class WorkspaceStore:
    """Thread-safe container keyed by session_id (defaults to 'default')."""

    def __init__(self):
        self._lock = Lock()
        self._sessions: dict[str, AnalyticsWorkspaceState] = {}

    def get(self, session_id: str = "default") -> AnalyticsWorkspaceState:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = AnalyticsWorkspaceState()
            return self._sessions[session_id]

    def set(self, session_id: str, state: AnalyticsWorkspaceState):
        with self._lock:
            self._sessions[session_id] = state

