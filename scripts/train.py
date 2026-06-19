from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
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
    official_score_df,
    predict,
    seed_everything,
    seq_collate,
    train_model,
    train_validation_split,
    write_submission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BiGRU sequence model for log anomaly detection.")
    parser.add_argument("--mode", choices=["cv", "fit"], default="cv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-lines", type=int, default=200)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def select_threshold(validation_df: pd.DataFrame, predictions: list[tuple[float, int, int, str]]) -> tuple[float, tuple[float, float, float, float]]:
    scores = np.array([prediction[0] for prediction in predictions])
    best_threshold = float(np.median(scores))
    best_metrics = (-1.0, 0.0, 0.0, 0.0)

    for threshold in np.quantile(scores, np.linspace(0.05, 0.95, 37)):
        metrics = official_score_df(validation_df, predictions, float(threshold))
        if metrics[0] > best_metrics[0]:
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def build_common_inputs(train_df: pd.DataFrame, test_df: pd.DataFrame | None) -> tuple[dict[str, int], np.ndarray, dict[str, dict[str, object]]]:
    dataframes = [train_df]
    if test_df is not None:
        dataframes.append(test_df)
    lines, line_to_idx = build_line_table(dataframes)
    line_matrix = build_line_matrix(lines)
    length_stats = build_length_stats(train_df)
    print(f"Unique normalized log lines: {len(lines):,}", flush=True)
    print(f"Line feature matrix: {line_matrix.shape}", flush=True)
    return line_to_idx, line_matrix, length_stats


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={args.device}", flush=True)

    train_path = args.train_path or args.data_dir / "train.csv"
    test_path = args.test_path or args.data_dir / "test.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if test_path.exists() else None
    print(f"train={train_df.shape}", flush=True)
    if test_df is not None:
        print(f"test={test_df.shape}", flush=True)

    line_to_idx, line_matrix, length_stats = build_common_inputs(train_df, test_df)

    if args.mode == "cv":
        fit_df, validation_df = train_validation_split(train_df, test_size=args.test_size, seed=args.seed)
        fit_dataset = SeqDataset(fit_df, line_to_idx, max_lines=args.max_lines)
        validation_dataset = SeqDataset(validation_df, line_to_idx, max_lines=args.max_lines)
        model = LogSpanGRU(line_matrix, len(LABELS))
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
        model = train_model(model, fit_dataset, args, device=args.device)

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            collate_fn=seq_collate,
        )
        validation_predictions = predict(model, validation_loader, args.device, length_stats)
        best_threshold, metrics = select_threshold(validation_df, validation_predictions)
        print(
            f"Best CV threshold={best_threshold:.4f} "
            f"official={metrics[0]:.6f} detect={metrics[1]:.4f} iou={metrics[2]:.4f} type={metrics[3]:.4f}",
            flush=True,
        )
        return

    calibration_train, calibration_validation = train_validation_split(train_df, test_size=args.test_size, seed=args.seed)
    calibration_model = LogSpanGRU(line_matrix, len(LABELS))
    calibration_dataset = SeqDataset(calibration_train, line_to_idx, max_lines=args.max_lines)
    calibration_model = train_model(calibration_model, calibration_dataset, args, device=args.device)

    validation_dataset = SeqDataset(calibration_validation, line_to_idx, max_lines=args.max_lines)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size * 2, shuffle=False, collate_fn=seq_collate)
    validation_predictions = predict(calibration_model, validation_loader, args.device, length_stats)
    best_threshold, metrics = select_threshold(calibration_validation, validation_predictions)
    print(
        f"Calibrated threshold={best_threshold:.4f} "
        f"official={metrics[0]:.6f} detect={metrics[1]:.4f} iou={metrics[2]:.4f} type={metrics[3]:.4f}",
        flush=True,
    )

    final_dataset = SeqDataset(train_df, line_to_idx, max_lines=args.max_lines)
    final_model = LogSpanGRU(line_matrix, len(LABELS))
    final_model = train_model(final_model, final_dataset, args, device=args.device)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    state = {key: value.cpu() for key, value in final_model.state_dict().items() if key != "char_emb.weight"}
    checkpoint = {
        "model_state": state,
        "threshold": best_threshold,
        "labels": LABELS,
        "line_features": line_matrix.shape[1],
        "max_lines": args.max_lines,
    }
    model_path = args.model_dir / "log_span_gru.pt"
    torch.save(checkpoint, model_path)
    print(f"Saved model: {model_path}", flush=True)

    if test_df is not None:
        test_dataset = SeqDataset(test_df, line_to_idx, max_lines=args.max_lines)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False, collate_fn=seq_collate)
        test_predictions = predict(final_model, test_loader, args.device, length_stats)
        write_submission(test_df, test_predictions, best_threshold, args.output_dir / "submission.csv")


if __name__ == "__main__":
    main()
