from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

from .constants import ID_TO_TYPE, LABELS, SEED
from .dataset import SeqDataset, seq_collate
from .model import LogSpanGRU


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(model: LogSpanGRU, dataset: SeqDataset, args: object, device: str = "cpu") -> LogSpanGRU:
    """Train the multi-task sequence model."""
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
            batch = _move_batch_to_device(batch, device)
            start_logits, end_logits, span_logits, doc_logits = model(batch)
            loss = _compute_loss(start_logits, end_logits, span_logits, doc_logits, batch, ce_line, ce_doc, bce_span)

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
    """Generate decoded anomaly span predictions."""
    model.eval()
    predictions = []

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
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


def decode_spans(
    start_probs: np.ndarray,
    end_probs: np.ndarray,
    span_probs: np.ndarray,
    doc_probs: np.ndarray,
    length_stats: dict[str, dict[str, object]],
) -> tuple[float, int, int, str]:
    """Search over candidate spans and return the highest-scoring anomaly."""
    best = (-1e18, -1, -1, "none")
    n_lines = len(start_probs)
    if n_lines == 0:
        return best

    for label_id in range(1, len(LABELS)):
        label = ID_TO_TYPE[label_id]
        stats = length_stats[label]
        min_len = int(stats["min"])
        max_len = max(min(n_lines, int(stats["max"])), min_len)

        for start in range(n_lines - min_len + 1):
            max_end = min(n_lines - 1, start + max_len - 1)
            for end in range(start + min_len - 1, max_end + 1):
                score = _span_score(start, end, label_id, start_probs, end_probs, span_probs, doc_probs, stats)
                if score > best[0]:
                    best = (score, start, end, label)

    return best


def official_score_df(
    dataframe: pd.DataFrame,
    predictions: list[tuple[float, int, int, str]],
    threshold: float,
) -> tuple[float, float, float, float]:
    """Compute the local validation score used by the original experiment."""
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
    """Write predictions using the competition-style submission schema."""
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
    """Use stratified validation when the sample has enough rows per class."""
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

    return dataframe.iloc[train_idx].reset_index(drop=True), dataframe.iloc[validation_idx].reset_index(drop=True)


def _compute_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    span_logits: torch.Tensor,
    doc_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    ce_line: nn.CrossEntropyLoss,
    ce_doc: nn.CrossEntropyLoss,
    bce_span: nn.BCEWithLogitsLoss,
) -> torch.Tensor:
    loss = 0.6 * ce_line(start_logits.reshape(-1, len(LABELS)), batch["start_labels"].reshape(-1))
    loss = loss + 0.6 * ce_line(end_logits.reshape(-1, len(LABELS)), batch["end_labels"].reshape(-1))
    loss = loss + 0.4 * ce_doc(doc_logits, batch["doc_label"])

    span_mask = batch["span_labels"] >= 0
    if span_mask.any():
        loss = loss + 0.4 * bce_span(span_logits[span_mask], batch["span_labels"][span_mask])
    return loss


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def _span_score(
    start: int,
    end: int,
    label_id: int,
    start_probs: np.ndarray,
    end_probs: np.ndarray,
    span_probs: np.ndarray,
    doc_probs: np.ndarray,
    stats: dict[str, object],
) -> float:
    span_len = end - start + 1
    start_p = max(float(start_probs[start, label_id]), 1e-8)
    end_p = max(float(end_probs[end, label_id]), 1e-8)
    span_p = float(np.mean(span_probs[start : end + 1]))
    doc_p = max(float(doc_probs[label_id]), 1e-8)
    score = (start_p**0.35) * (end_p**0.35) * (span_p**0.20) * (doc_p**0.10)
    score += 0.03 * dict(stats["prior"]).get(span_len, 0.0)
    score -= 0.002 * start
    return score
