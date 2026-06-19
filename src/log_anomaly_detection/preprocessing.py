from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from .constants import (
    ANOMALY_TYPES,
    PAD_TOKEN,
    SEGMENT_PATTERN,
    TIMESTAMP_PATTERN,
    TYPE_KEYWORDS,
)


def normalize_line(text: str) -> str:
    """Normalize volatile IDs, timestamps, and numeric tokens in a log line."""
    line = str(text).lower()
    line = TIMESTAMP_PATTERN.sub("", line)
    line = SEGMENT_PATTERN.sub(" SEGID ", line)
    line = re.sub(r"\bid_[0-9a-f]+\b", " NODEID ", line)
    line = re.sub(r"<ADDR>", " ADDR ", line)
    line = re.sub(r"<PATH>", " PATH ", line)
    line = re.sub(r"\b\d+(?:\.\d+)?\b", " NUM ", line)
    return re.sub(r"\s+", " ", line).strip()


def extract_line_features(line: str) -> tuple[int, list[int], int]:
    """Extract compact rule-based features from one raw log line."""
    severity = 2 if "ERROR" in line else (1 if "WARN" in line else 0)
    lower = line.lower()
    keyword_counts = [
        min(sum(1 for keyword in TYPE_KEYWORDS[anomaly_type] if keyword in lower), 3)
        for anomaly_type in ANOMALY_TYPES
    ]
    segment_count = len(SEGMENT_PATTERN.findall(line))
    return severity, keyword_counts, segment_count


def build_line_table(dataframes: list[pd.DataFrame]) -> tuple[list[str], dict[str, int]]:
    """Build a stable line vocabulary from one or more dataframes."""
    lines = [PAD_TOKEN]
    line_to_idx = {PAD_TOKEN: 0}

    for dataframe in dataframes:
        for text in dataframe["log_text"]:
            for raw_line in str(text).splitlines():
                normalized = normalize_line(raw_line)
                if normalized and normalized not in line_to_idx:
                    line_to_idx[normalized] = len(lines)
                    lines.append(normalized)

    return lines, line_to_idx


def build_line_matrix(lines: list[str], n_features: int = 1024) -> np.ndarray:
    """Convert normalized lines into hashed character n-gram vectors."""
    vectorizer = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        n_features=n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
    return vectorizer.fit_transform(lines).astype(np.float32).toarray()


def build_length_stats(train_df: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Estimate per-type anomaly span length priors from labeled training data."""
    all_spans = [
        int(row.primary_end_idx) - int(row.primary_start_idx) + 1
        for _, row in train_df[train_df["has_anomaly"] == 1].iterrows()
    ]
    default_span = int(np.median(all_spans)) if all_spans else 1
    default_max = int(np.quantile(all_spans, 0.95)) if all_spans else 5
    default_max = max(default_span, default_max, 1)

    stats: dict[str, dict[str, object]] = {}
    for anomaly_type in ANOMALY_TYPES:
        rows = train_df[train_df.primary_anomaly_type == anomaly_type]
        spans = [
            int(row.primary_end_idx) - int(row.primary_start_idx) + 1
            for _, row in rows.iterrows()
        ]

        if not spans:
            stats[anomaly_type] = {
                "mode": default_span,
                "min": 1,
                "max": default_max,
                "prior": {default_span: 1.0},
            }
            continue

        counts = Counter(spans)
        min_span = max(min(spans), 1)
        max_span = max(min_span, min(max(spans), int(np.quantile(spans, 0.95))))
        stats[anomaly_type] = {
            "mode": counts.most_common(1)[0][0],
            "min": min_span,
            "max": max_span,
            "prior": {span: count / len(spans) for span, count in counts.items()},
        }

    return stats
