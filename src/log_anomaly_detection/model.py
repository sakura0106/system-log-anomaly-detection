from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LogSpanGRU(nn.Module):
    """BiGRU multi-task model for log anomaly detection and span localization."""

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
        position_feat = self._position_features(n_steps, lengths, line_ids.device)

        features = torch.cat([char_feat, severity_feat, keyword_feat, segment_feat, position_feat], dim=-1)
        encoded = self.dropout(self.fusion(features))
        packed = pack_padded_sequence(encoded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        output, _ = pad_packed_sequence(packed_out, batch_first=True)
        output = self.dropout(output)

        start_logits = self.start_head(output)
        end_logits = self.end_head(output)
        span_logits = self.span_head(output).squeeze(-1)
        doc_logits = self.doc_head(self._masked_mean_pool(output, lengths, n_steps))
        return start_logits, end_logits, span_logits, doc_logits

    def _position_features(self, n_steps: int, lengths: torch.Tensor, device: torch.device) -> torch.Tensor:
        positions = torch.arange(n_steps, device=device).float()
        relative_pos = positions.unsqueeze(0) / torch.clamp(lengths.float().unsqueeze(1) - 1, min=1.0)
        inverse_pos = 1.0 - relative_pos
        middle_distance = 1.0 - (relative_pos - 0.5).abs() * 2
        return self.pos_proj(torch.stack([relative_pos, inverse_pos, middle_distance], dim=-1))

    @staticmethod
    def _masked_mean_pool(output: torch.Tensor, lengths: torch.Tensor, n_steps: int) -> torch.Tensor:
        mask = (torch.arange(n_steps, device=output.device).unsqueeze(0) < lengths.unsqueeze(1)).float()
        return (output * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1).float()
