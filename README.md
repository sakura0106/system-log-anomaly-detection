# System Log Anomaly Detection

An end-to-end data science and cybersecurity project for detecting, locating, and classifying anomalous events in distributed storage system logs.

## Overview

System logs often contain early signals of service degradation, resource pressure, state conflicts, and abnormal execution flows. This project treats each log sample as a multi-line sequence and builds a neural sequence model to identify abnormal events at both the sample level and the line-span level.

The model predicts:

- whether a log sample contains an anomaly
- the start and end lines of the primary anomalous span
- the anomaly category, such as timeout retry, resource exhaustion, state conflict, missing step, or duplicate event

The implementation combines lightweight log feature engineering with a BiGRU-based multi-task model. It is designed as a compact, reproducible project at the intersection of data science and cybersecurity.

## Repository Structure

```text
.
+-- data/
|   +-- train.csv          # 100-row sample
|   +-- test.csv           # 100-row sample
|   +-- README.md
+-- scripts/
|   +-- train.py           # cross-validation and model fitting
|   +-- predict.py         # inference with a trained checkpoint
+-- src/log_anomaly_detection/
|   +-- __init__.py
|   +-- constants.py       # labels, regex patterns, keyword dictionaries
|   +-- preprocessing.py   # log normalization and feature extraction
|   +-- dataset.py         # PyTorch dataset and batch collation
|   +-- model.py           # BiGRU model definition
|   +-- training.py        # training, scoring, decoding, submission writing
|   +-- modeling.py        # compatibility exports
+-- requirements.txt
+-- README.md
```

Legacy analysis scripts, figures, and generated model outputs are intentionally excluded from version control.

## Data

This repository includes a compact 100-row sample for code demonstration and repository review.

Expected training columns:

- `id`
- `log_text`
- `has_anomaly`
- `primary_start_idx`
- `primary_end_idx`
- `primary_anomaly_type`
- `all_spans`

Expected test columns:

- `id`
- `log_text`

## Quick Start

Install the dependencies in `requirements.txt` or use an existing Conda environment with CUDA-enabled PyTorch. In the original workspace, the project was run with a Conda environment named `deeplearning`.

Run a quick CUDA smoke test on the included sample:

```bash
conda run -n deeplearning python scripts/train.py --mode cv --epochs 1 --batch-size 8 --device cuda
```

Train a checkpoint and write a sample submission:

```bash
conda run -n deeplearning python scripts/train.py --mode fit --epochs 1 --batch-size 8 --device cuda
```

Run inference from the saved checkpoint:

```bash
conda run -n deeplearning python scripts/predict.py --device cuda
```

If CUDA is unavailable on another machine, replace `--device cuda` with `--device cpu`.

Generated artifacts are written to `models/` and `outputs/`, both of which are ignored by Git.

## Model

The model uses line-level representations built from:

- normalized character n-gram features
- log severity signals from INFO, WARN, and ERROR lines
- anomaly-type keyword indicators
- segment-ID count features
- relative position features within each log sequence

These features are passed into a bidirectional GRU encoder with four prediction heads:

- start-line classification
- end-line classification
- anomalous-span scoring
- sample-level anomaly type classification

This structure allows the model to detect an anomaly, localize its main span, and classify its failure pattern in one training pipeline.

## Output

The prediction script writes a submission-style CSV with the following fields:

- `id`
- `has_anomaly`
- `primary_start_idx`
- `primary_end_idx`
- `primary_anomaly_type`
- `all_spans`

## License

This project is licensed under the MIT License.
