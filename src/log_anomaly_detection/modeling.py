from __future__ import annotations

import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

SEED = 42
PAD_TOKEN = "<PAD>"
SEG_RE = re.compile(r"seg_[0-9a-f]+")
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ")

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
LABELS = ["none"] + ANOMALY_TYPES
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
    "partial_recovery_loop": ["recovery loop", "stabilization", "repair", "repeated cycle", "exhausted max", "budget"],
}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_line(text: str) -> str:
    line = str(text).lower()
    line = TS_RE.sub("", line)
    line = SEG_RE.sub(" SEGID ", line)
    line = re.sub(r"\bid_[0-9a-f]+\b", " NODEID ", line)
    line = re.sub(r"<ADDR>", " ADDR ", line)
    line = re.sub(r"<PATH>", " PATH ", line)
    line = re.sub(r"\b\d+(?:\.\d+)?\b", " NUM ", line)
    return re.sub(r"\s+", " ", line).strip()


def extract_line_features(line: str) -> tuple[int, list[int], int]:
    severity = 2 if "ERROR" in line else (1 if "WARN" in line else 0)
    lower = line.lower()
    keyword_counts = [
        min(sum(1 for keyword in TYPE_KEYWORDS[anomaly_type] if keyword in lower), 3)
        for anomaly_type in ANOMALY_TYPES
    ]
    segment_count = len(SEG_RE.findall(line))
    return severity, keyword_counts, segment_count


def build_line_table(dataframes: list[pd.DataFrame]) -> tuple[list[str], dict[str, int]]:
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
    all_spans = []
    for _, row in train_df[train_df["has_anomaly"] == 1].iterrows():
        all_spans.append(int(row.primary_end_idx) - int(row.primary_start_idx) + 1)

    default_span = int(np.median(all_spans)) if all_spans else 1
    default_max = int(np.quantile(all_spans, 0.95)) if all_spans else 5
    default_max = max(default_span, default_max, 1)

    stats: dict[str, dict[str, object]] = {}
    for anomaly_type in ANOMALY_TYPES:
        spans = []
        rows = train_df[train_df.primary_anomaly_type == anomaly_type]
        for _, row in rows.iterrows():
            spans.append(int(row.primary_end_idx) - int(row.primary_start_idx) + 1)

        if not spans:
            stats[anomaly_type] = {
                "mode": default_span,
                "min": 1,
                "max": default_max,
                "prior": {default_span: 1.0},
            }
            continue

        counts = Counter(spans)
        total = len(spans)
        min_span = max(min(spans), 1)
        max_span = max(min_span, min(max(spans), int(np.quantile(spans, 0.95))))
        stats[anomaly_type] = {
            "mode": counts.most_common(1)[0][0],
            "min": min_span,
            "max": max_span,
            "prior": {span: count / total for span, count in counts.items()},
        }

    return stats


class SeqDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, line_to_idx: dict[str, int], max_lines: int = 200):
        self.items = []

        for _, row in dataframe.iterrows():
            raw_lines = str(row.log_text).splitlines()
            if not raw_lines:
                raw_lines = [""]
            raw_lines = raw_lines[:max_lines]

            line_ids = []
            severities = []
            keyword_features = []
            segment_counts = []
            for line in raw_lines:
                line_ids.append(line_to_idx.get(normalize_line(line), 0))
                severity, keywords, segment_count = extract_line_features(line)
                severities.append(severity)
                keyword_features.append(keywords)
                segment_counts.append(segment_count)

            has_anomaly = int(getattr(row, "has_anomaly", 0)) == 1
            if has_anomaly:
                start = int(row.primary_start_idx)
                end = int(row.primary_end_idx)
                label_id = TYPE_TO_ID[str(row.primary_anomaly_type)]
            else:
                start, end, label_id = -1, -1, 0

            n_lines = len(raw_lines)
            start_labels = [0] * n_lines
            end_labels = [0] * n_lines
            span_labels = [0.0] * n_lines

            if has_anomaly:
                clipped_start = min(max(start, 0), n_lines - 1)
                clipped_end = min(max(end, clipped_start), n_lines - 1)
                start_labels[clipped_start] = label_id
                end_labels[clipped_end] = label_id
                for idx in range(clipped_start, clipped_end + 1):
                    span_labels[idx] = 1.0

            self.items.append(
                {
                    "line_ids": torch.tensor(line_ids, dtype=torch.long),
                    "sevs": torch.tensor(severities, dtype=torch.long),
                    "kw_feats": torch.tensor(keyword_features, dtype=torch.float32),
                    "seg_counts": torch.tensor(segment_counts, dtype=torch.float32),
                    "n_lines": n_lines,
                    "start_labels": torch.tensor(start_labels, dtype=torch.long),
                    "end_labels": torch.tensor(end_labels, dtype=torch.long),
                    "span_labels": torch.tensor(span_labels, dtype=torch.float32),
                    "doc_label": torch.tensor(label_id, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        return self.items[idx]


def seq_collate(batch: list[dict[str, torch.Tensor | int]]) -> dict[str, torch.Tensor]:
    return {
        "line_ids": pad_sequence([x["line_ids"] for x in batch], batch_first=True, padding_value=0),
        "sevs": pad_sequence([x["sevs"] for x in batch], batch_first=True, padding_value=0),
        "kw_feats": pad_sequence([x["kw_feats"] for x in batch], batch_first=True, padding_value=0),
        "seg_counts": pad_sequence([x["seg_counts"] for x in batch], batch_first=True, padding_value=0),
        "lengths": torch.tensor([x["n_lines"] for x in batch], dtype=torch.long),
        "start_labels": pad_sequence([x["start_labels"] for x in batch], batch_first=True, padding_value=-100),
        "end_labels": pad_sequence([x["end_labels"] for x in batch], batch_first=True, padding_value=-100),
        "span_labels": pad_sequence([x["span_labels"] for x in batch], batch_first=True, padding_value=-1.0),
        "doc_label": torch.stack([x["doc_label"] for x in batch]),
    }


class LogSpanGRU(nn.Module):
    def __init__(self, line_matrix: np.ndarray, num_types: int, num_line_features: int = 10):
        super().__init__()
        char_dim = line_matrix.shape[1]
        self.char_emb = nn.Embedding.from_pretrained(
            torch.tensor(line_matrix, dtype=torch.float32),
            freeze=True,
            padding_idx=0,
        )
        self.char_proj = nn.Linear(char_dim, 128)
        self.sev_emb = nn.Embedding(3, 8)
        self.kw_proj = nn.Linear(num_line_features, 32)
        self.seg_proj = nn.Linear(1, 8)
        self.pos_proj = nn.Sequential(nn.Linear(3, 16), nn.ReLU())
        self.fusion = nn.Linear(128 + 8 + 32 + 8 + 16, 256)
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.dropout = nn.Dropout(0.3)
        self.start_head = nn.Linear(512, num_types)
        self.end_head = nn.Linear(512, num_types)
        self.span_head = nn.Linear(512, 1)
        self.doc_head = nn.Linear(512, num_types)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        line_ids = batch["line_ids"]
        severities = batch["sevs"]
        keyword_features = batch["kw_feats"]
        segment_counts = batch["seg_counts"]
        lengths = batch["lengths"]
        _, n_steps = line_ids.shape

        char_feat = self.char_proj(self.char_emb(line_ids))
        severity_feat = self.sev_emb(severities)
        keyword_feat = self.kw_proj(keyword_features)
        segment_feat = self.seg_proj(segment_counts.unsqueeze(-1))

        positions = torch.arange(n_steps, device=line_ids.device).float()
        relative_pos = positions.unsqueeze(0) / torch.clamp(lengths.float().unsqueeze(1) - 1, min=1.0)
        inverse_pos = 1.0 - relative_pos
        middle_distance = 1.0 - (relative_pos - 0.5).abs() * 2
        position_feat = self.pos_proj(torch.stack([relative_pos, inverse_pos, middle_distance], dim=-1))

        features = torch.cat([char_feat, severity_feat, keyword_feat, segment_feat, position_feat], dim=-1)
        encoded = self.dropout(self.fusion(features))
        packed = pack_padded_sequence(encoded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        output, _ = pad_packed_sequence(packed_out, batch_first=True)
        output = self.dropout(output)

        start_logits = self.start_head(output)
        end_logits = self.end_head(output)
        span_logits = self.span_head(output).squeeze(-1)

        mask = (torch.arange(n_steps, device=output.device).unsqueeze(0) < lengths.unsqueeze(1)).float()
        pooled = (output * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1).float()
        doc_logits = self.doc_head(pooled)
        return start_logits, end_logits, span_logits, doc_logits


def decode_spans(
    start_probs: np.ndarray,
    end_probs: np.ndarray,
    span_probs: np.ndarray,
    doc_probs: np.ndarray,
    length_stats: dict[str, dict[str, object]],
) -> tuple[float, int, int, str]:
    best = (-1e18, -1, -1, "none")
    n_lines = len(start_probs)
    if n_lines == 0:
        return best

    for label_id in range(1, len(LABELS)):
        label = ID_TO_TYPE[label_id]
        stats = length_stats[label]
        min_len = int(stats["min"])
        max_len = min(n_lines, int(stats["max"]))
        if max_len < min_len:
            max_len = min_len

        for start in range(n_lines - min_len + 1):
            max_end = min(n_lines - 1, start + max_len - 1)
            for end in range(start + min_len - 1, max_end + 1):
                span_len = end - start + 1
                start_p = max(float(start_probs[start, label_id]), 1e-8)
                end_p = max(float(end_probs[end, label_id]), 1e-8)
                span_p = float(np.mean(span_probs[start : end + 1]))
                doc_p = max(float(doc_probs[label_id]), 1e-8)
                score = (start_p**0.35) * (end_p**0.35) * (span_p**0.20) * (doc_p**0.10)
                score += 0.03 * dict(stats["prior"]).get(span_len, 0.0)
                score -= 0.002 * start

                if score > best[0]:
                    best = (score, start, end, label)

    return best


def train_model(model: LogSpanGRU, dataset: SeqDataset, args: object, device: str = "cpu") -> LogSpanGRU:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=seq_collate, num_workers=0)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    class_weights = torch.tensor([0.3] + [1.0] * (len(LABELS) - 1), dtype=torch.float32, device=device)
    ce_line = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
    ce_doc = nn.CrossEntropyLoss(weight=class_weights)
    bce_span = nn.BCEWithLogitsLoss()

    print(f"Training: {len(dataset)} samples, {args.epochs} epochs, device={device}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        started_at = time.time()

        for step, batch in enumerate(loader, 1):
            batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
            start_logits, end_logits, span_logits, doc_logits = model(batch)

            loss = 0.6 * ce_line(start_logits.reshape(-1, len(LABELS)), batch["start_labels"].reshape(-1))
            loss = loss + 0.6 * ce_line(end_logits.reshape(-1, len(LABELS)), batch["end_labels"].reshape(-1))
            loss = loss + 0.4 * ce_doc(doc_logits, batch["doc_label"])

            span_mask = batch["span_labels"] >= 0
            if span_mask.any():
                loss = loss + 0.4 * bce_span(span_logits[span_mask], batch["span_labels"][span_mask])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())

            if step % 50 == 0:
                print(
                    f"  epoch={epoch + 1} step={step}/{len(loader)} "
                    f"loss={float(loss.detach()):.4f} elapsed={time.time() - started_at:.1f}s",
                    flush=True,
                )

        scheduler.step()
        print(
            f"epoch={epoch + 1} loss={total_loss / max(len(loader), 1):.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

    return model


@torch.no_grad()
def predict(
    model: LogSpanGRU,
    loader: DataLoader,
    device: str,
    length_stats: dict[str, dict[str, object]],
) -> list[tuple[float, int, int, str]]:
    model.eval()
    predictions = []
    for batch in loader:
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        start_logits, end_logits, span_logits, doc_logits = model(batch)
        start_probs = F.softmax(start_logits, dim=-1).cpu().numpy()
        end_probs = F.softmax(end_logits, dim=-1).cpu().numpy()
        span_probs = torch.sigmoid(span_logits).cpu().numpy()
        doc_probs = F.softmax(doc_logits, dim=-1).cpu().numpy()

        for idx in range(len(batch["lengths"])):
            n_lines = int(batch["lengths"][idx])
            predictions.append(
                decode_spans(
                    start_probs[idx, :n_lines],
                    end_probs[idx, :n_lines],
                    span_probs[idx, :n_lines],
                    doc_probs[idx],
                    length_stats,
                )
            )

    return predictions


def official_score_df(
    dataframe: pd.DataFrame,
    predictions: list[tuple[float, int, int, str]],
    threshold: float,
) -> tuple[float, float, float, float]:
    scores = np.array([prediction[0] for prediction in predictions])
    pred_has_anomaly = (scores >= threshold).astype(int)
    true_has_anomaly = dataframe["has_anomaly"].to_numpy()
    f1_detect = f1_score(true_has_anomaly, pred_has_anomaly, average="macro", zero_division=0)

    ious = []
    y_true = []
    y_pred = []
    for idx, (_, start, end, label) in enumerate(predictions):
        if pred_has_anomaly[idx] and dataframe.iloc[idx]["has_anomaly"] == 1:
            true_start = int(dataframe.iloc[idx]["primary_start_idx"])
            true_end = int(dataframe.iloc[idx]["primary_end_idx"])
            intersection = max(0, min(end, true_end) - max(start, true_start) + 1)
            union = max(end, true_end) - min(start, true_start) + 1
            ious.append(intersection / union if union > 0 else 0.0)
            y_true.append(dataframe.iloc[idx]["primary_anomaly_type"])
            y_pred.append(label)

    iou_mean = float(np.mean(ious)) if ious else 0.0
    f1_type = f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0.0
    official = 0.15 * f1_detect + 0.50 * iou_mean + 0.35 * f1_type
    return official, f1_detect, iou_mean, f1_type


def write_submission(
    dataframe: pd.DataFrame,
    predictions: list[tuple[float, int, int, str]],
    threshold: float,
    out_path: Path,
) -> None:
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for idx, (score, start, end, label) in enumerate(predictions):
        if score >= threshold:
            rows.append(
                {
                    "id": dataframe.iloc[idx]["id"],
                    "has_anomaly": 1,
                    "primary_start_idx": start,
                    "primary_end_idx": end,
                    "primary_anomaly_type": label,
                    "all_spans": f"{start}|{end}|{label}",
                }
            )
        else:
            rows.append(
                {
                    "id": dataframe.iloc[idx]["id"],
                    "has_anomaly": 0,
                    "primary_start_idx": -1,
                    "primary_end_idx": -1,
                    "primary_anomaly_type": "none",
                    "all_spans": "",
                }
            )

    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved: {out_path}", flush=True)


def train_validation_split(
    dataframe: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = dataframe.primary_anomaly_type.astype(str)
    counts = labels.value_counts()
    n_classes = labels.nunique()
    n_validation = int(np.ceil(len(dataframe) * test_size)) if test_size < 1 else int(test_size)
    n_train = len(dataframe) - n_validation

    can_stratify = counts.min() >= 2 and n_validation >= n_classes and n_train >= n_classes
    if can_stratify:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, validation_idx = next(splitter.split(dataframe, labels))
    else:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(dataframe))
        validation_idx = indices[:n_validation]
        train_idx = indices[n_validation:]

    train_df = dataframe.iloc[train_idx].reset_index(drop=True)
    validation_df = dataframe.iloc[validation_idx].reset_index(drop=True)
    return train_df, validation_df
