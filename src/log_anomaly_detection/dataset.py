from __future__ import annotations

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .constants import TYPE_TO_ID
from .preprocessing import extract_line_features, normalize_line


class SeqDataset(Dataset):
    """PyTorch dataset that converts multi-line logs into sequence tensors."""

    def __init__(self, dataframe: pd.DataFrame, line_to_idx: dict[str, int], max_lines: int = 200):
        self.items = []

        for _, row in dataframe.iterrows():
            raw_lines = str(row.log_text).splitlines() or [""]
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

            n_lines = len(raw_lines)
            label_id = 0
            start_labels = [0] * n_lines
            end_labels = [0] * n_lines
            span_labels = [0.0] * n_lines

            if int(getattr(row, "has_anomaly", 0)) == 1:
                start = int(row.primary_start_idx)
                end = int(row.primary_end_idx)
                label_id = TYPE_TO_ID[str(row.primary_anomaly_type)]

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
    """Pad variable-length log sequences into a batch."""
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
