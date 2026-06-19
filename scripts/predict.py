from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from log_anomaly_detection import (  # noqa: E402
    LABELS,
    LogSpanGRU,
    SeqDataset,
    build_length_stats,
    build_line_matrix,
    build_line_table,
    predict,
    seq_collate,
    write_submission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained log anomaly detector.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "log_span_gru.pt")
    parser.add_argument("--output-path", type=Path, default=ROOT / "outputs" / "submission.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-lines", type=int, default=200)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    train_path = args.train_path or args.data_dir / "train.csv"
    test_path = args.test_path or args.data_dir / "test.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    lines, line_to_idx = build_line_table([train_df, test_df])
    line_matrix = build_line_matrix(lines)
    length_stats = build_length_stats(train_df)

    checkpoint = torch.load(args.model_path, map_location=args.device)
    model = LogSpanGRU(line_matrix, len(LABELS)).to(args.device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state"], strict=False)
    if set(missing) != {"char_emb.weight"} or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing}, unexpected={unexpected}")

    dataset = SeqDataset(test_df, line_to_idx, max_lines=args.max_lines)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=seq_collate)
    predictions = predict(model, loader, args.device, length_stats)
    write_submission(test_df, predictions, float(checkpoint["threshold"]), args.output_path)


if __name__ == "__main__":
    main()
