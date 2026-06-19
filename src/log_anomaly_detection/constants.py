from __future__ import annotations

import re

SEED = 42
PAD_TOKEN = "<PAD>"

SEGMENT_PATTERN = re.compile(r"seg_[0-9a-f]+")
TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ")

ANOMALY_TYPES = [
    "timeout_retry",
    "resource_exhaustion",
    "slow_burn_warning",
    "state_conflict",
    "parameter_drift",
    "out_of_order",
    "missing_step",
    "duplicate_event",
    "cross_component_mismatch",
    "partial_recovery_loop",
]

LABELS = ["none", *ANOMALY_TYPES]
TYPE_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_TYPE = {idx: label for label, idx in TYPE_TO_ID.items()}

TYPE_KEYWORDS = {
    "timeout_retry": ["timeout", "retry", "budget", "attempt", "deadline", "response"],
    "resource_exhaustion": ["resource", "exhaust", "memory", "oom", "reserve", "quota", "rejected"],
    "slow_burn_warning": ["slow", "burn", "p95", "latency", "service time", "exceeded", "rising"],
    "state_conflict": ["conflict", "state", "transition", "disagreement", "invalid", "unresolved"],
    "parameter_drift": ["drift", "parameter", "policy", "effective", "mismatch", "profile"],
    "out_of_order": ["sequence", "ordering", "backward", "unexpectedly", "out of order"],
    "missing_step": ["phase gap", "without stable", "commit observed", "marker", "missing", "expected"],
    "duplicate_event": ["duplicate", "repeated", "already", "suspected", "delivery", "twice"],
    "cross_component_mismatch": [
        "cross component",
        "mismatch",
        "handoff",
        "peer",
        "reconcile",
        "exposed older",
        "non alignment",
    ],
    "partial_recovery_loop": [
        "recovery loop",
        "stabilization",
        "repair",
        "repeated cycle",
        "exhausted max",
        "budget",
    ],
}
