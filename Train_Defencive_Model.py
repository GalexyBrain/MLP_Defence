#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_adv_gate_mlp_run.py
-------------------------
CLI runner that:
- Loads a CSV with a label column (ints 0..n-1)
- Splits 70/10/20 (Train/Cal/Test)
- Builds preprocessing and saves _global_dl assets
- Trains ADV-Gate MLP++ with adaptive-aware adversarial training
- Calibrates τ* by CRC on the calibration split
- Exports model + TorchScript + rich results and diagnostics

Example:
python train_adv_gate_mlp_run.py \
  --csv features_extracted.csv --label-col label \
  --results-dir results_baseLineMLP_training \
  --models-dir models --model-name DL-MLP
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from New_Defence_Model import (
    ADVGateMLP,
    TabularPreprocessor,
    TrainConfig,
    compute_label_stats,
    detect_outliers_z,
    drift_report_train_val,
)

from sklearn.model_selection import train_test_split


# ------------------------- #
#   Helpers                 #
# ------------------------- #

def split_70_10_20(
    X: pd.DataFrame, y: np.ndarray, seed: int = 1337
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns indices (itr, ical, ite) for 70/10/20 split.
    We first split test=20%, then from remaining split cal=10/80=12.5% of remaining -> 10% of total.
    """
    idx = np.arange(len(X))
    itr_cal, ite = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    # within itr_cal (80%), carve out cal = 1/8 = 12.5% -> 10% overall
    itr, ical = train_test_split(itr_cal, test_size=0.125, stratify=y[itr_cal], random_state=seed)
    return itr, ical, ite


def ensure_layout(models_dir: Path, results_dir: Path, model_name: str) -> Dict[str, Path]:
    paths = {
        "models_model": models_dir / model_name / "model.pt",
        "models_global": models_dir / "_global_dl",
        "results_model": results_dir / model_name,
        "results_global": results_dir / "_global_dl",
        "torchscript": models_dir / model_name / "hybrid.pt",
    }
    for k, p in paths.items():
        p.parent.mkdir(parents=True, exist_ok=True)
    return paths


# ------------------------- #
#   Main                    #
# ------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV with features + label col")
    ap.add_argument("--label-col", required=True, help="Label column name (ints 0..n-1)")
    ap.add_argument("--results-dir", default="results_defenceModel_training", help="Results root dir")
    ap.add_argument("--models-dir", default="models", help="Models root dir")
    ap.add_argument("--model-name", default="hybrid_model", help="Model name folder under models/ and results/")
    ap.add_argument("--seed", type=int, default=69)
    # optional manual feature lists
    ap.add_argument("--categorical-cols", default="", help="Comma-separated categorical cols (optional)")
    ap.add_argument("--numeric-cols", default="", help="Comma-separated numeric cols (optional)")
    # training hyperparams (override if desired)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--alpha-crc", type=float, default=0.02)
    ap.add_argument("--delta-crc", type=float, default=0.05)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    results_dir = Path(args.results_dir)
    models_dir = Path(args.models_dir)
    paths = ensure_layout(models_dir, results_dir, args.model_name)

    # Load data
    df = pd.read_csv(csv_path)
    if args.label_col not in df.columns:
        raise ValueError(f"Label column '{args.label_col}' not found in CSV.")
    y = df[args.label_col].astype(int).values
    Xdf = df.drop(columns=[args.label_col])

    # Split indices
    itr, ical, ite = split_70_10_20(Xdf, y, seed=args.seed)
    with open(paths["models_global"] / "split_indices.json", "w") as f:
        json.dump({"train": itr.tolist(), "cal": ical.tolist(), "test": ite.tolist()}, f, indent=2)

    # Build preprocessor
    cat_cols = [c for c in args.categorical_cols.split(",") if c] or None
    num_cols = [c for c in args.numeric_cols.split(",") if c] or None
    pre = TabularPreprocessor(categorical=cat_cols, numeric=num_cols)
    pre.fit(Xdf.iloc[itr])  # fit only on TRAIN as per protocol
    pre.save_globals(paths["models_global"])

    # Transform all splits
    X_train = pre.transform(Xdf.iloc[itr])
    y_train = y[itr]
    X_cal = pre.transform(Xdf.iloc[ical])
    y_cal = y[ical]
    X_test = pre.transform(Xdf.iloc[ite])
    y_test = y[ite]

    # For early stopping we also feed a small "val" = cal split
    X_val, y_val = X_cal, y_cal

    # Numeric attack mask (prevent gradient on OHE features)
    numeric_count = len(pre.numeric_cols or [])
    numeric_mask = np.zeros(len(pre.feature_names_), dtype=bool)
    numeric_mask[:numeric_count] = True if numeric_count > 0 else False

    # Instantiate and train
    cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        alpha_crc=args.alpha_crc,
        delta_crc=args.delta_crc,
        mlp_hidden=[2048, 2048, 1024, 1024, 1024, 512, 512, 512, 256, 256, 128],
        mlp_dropout=0.2,
        mlp_activation="relu",
        mlp_use_batchnorm=True,
        mlp_use_residual=True,
        use_distill=False,
    )
    model = ADVGateMLP(d_in=X_train.shape[1], n_classes=len(np.unique(y)), config=cfg)
    train_info = model.fit(X_train, y_train, X_cal, y_cal, numeric_mask=numeric_mask, X_val=X_val, y_val=y_val)

    # Save model weights and TorchScript
    model.save_state(paths["models_model"])
    if cfg.export_script:
        model.export_torchscript(paths["torchscript"])

    # Global diagnostics (_global_dl in results/)
    results_global = paths["results_global"]
    results_global.mkdir(parents=True, exist_ok=True)
    # Label stats
    with open(results_global / "label_stats.json", "w") as f:
        json.dump(compute_label_stats(y_train), f, indent=2)
    # Class weights (sklearn-style inv freq)
    classes, counts = np.unique(y_train, return_counts=True)
    cw = (counts.sum() / (len(classes) * counts)).astype(float)
    with open(results_global / "class_weights.json", "w") as f:
        json.dump({int(c): float(w) for c, w in zip(classes, cw)}, f, indent=2)
    # Data quality / outliers
    if pre.numeric_cols:
        outliers = detect_outliers_z(Xdf.iloc[itr][pre.numeric_cols])
    else:
        outliers = {}
    with open(results_global / "outliers.json", "w") as f:
        json.dump(outliers, f, indent=2)
    # Minimal data quality
    dq = {
        "n_rows_train": int(len(itr)),
        "n_rows_cal": int(len(ical)),
        "n_rows_test": int(len(ite)),
        "n_features_total": int(len(pre.feature_names_)),
        "n_features_numeric": int(len(pre.numeric_cols or [])),
        "n_features_categorical": int(len(pre.categorical_cols or [])),
        "missing_values_train": int(Xdf.iloc[itr].isna().sum().sum()),
    }
    with open(results_global / "data_quality.json", "w") as f:
        json.dump(dq, f, indent=2)
    # Drift report (train vs cal)
    if pre.numeric_cols:
        dr = drift_report_train_val(Xdf.iloc[itr][pre.numeric_cols], Xdf.iloc[ical][pre.numeric_cols])
        dr.to_csv(results_global / "drift_report.csv", index=False)
        dr.to_json(results_global / "drift_report.json", orient="records", indent=2)
    else:
        # create empty files
        pd.DataFrame(columns=["feature", "train_mean", "val_mean", "delta_mean", "train_std", "val_std", "delta_std"]).to_csv(
            results_global / "drift_report.csv", index=False
        )
        with open(results_global / "drift_report.json", "w") as f:
            json.dump([], f)

    # Per-model results (metrics, plots, importances, thresholds, calibration)
    results_model = paths["results_model"]
    model.write_metrics_and_plots(
        out_dir_model=results_model,
        out_dir_global=results_global,
        preprocessor=pre,
        splits={"train": itr, "cal": ical, "test": ite},
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    # Final: friendly print + tree hint
    print(json.dumps({"tau_star": train_info["tau_star"], "best_val": train_info["best_val"]}, indent=2))
    print("\nSaved layout:")
    print(f"- {paths['models_model']}")
    print(f"- {paths['torchscript']}")
    print(f"- {results_model}/ (metrics, plots, reports)")
    print(f"- {results_global}/ (globals: label_stats, class_weights, data_quality, drift, outliers)")
    print(f"- {paths['models_global']}/ (scaler & feature columns & split_indices.json)")


if __name__ == "__main__":
    main()
