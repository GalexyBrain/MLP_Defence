# train_MPL.py
# -----------------------------------------------
# Single-model MLP for URL-feature dataset (binary label 0/1)
# Extras for generalization: input noise/dropout, SWA, grad clipping.
# Saves to:
#   models/MLP_Torch/
#   results_mlp/MLP_Torch/run_YYYYmmdd_HHMMSS/
# -----------------------------------------------

import os
import json
import math
import argparse
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Tuple, Dict
from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    average_precision_score, confusion_matrix, matthews_corrcoef,
    brier_score_loss, classification_report, roc_curve, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from joblib import dump

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
# Legacy AMP (fallback)
from torch.cuda.amp import autocast as legacy_autocast, GradScaler as LegacyGradScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------
# Verbose helpers
# -----------------------
def vprint(*args, **kwargs):
    print(*args, **kwargs, flush=True)

def banner(msg: str):
    vprint("\n" + "="*80)
    vprint(msg)
    vprint("="*80)

# -----------------------
# AMP helpers (future-proof)
# -----------------------
def make_autocast(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            return torch.amp.autocast(device_type="cuda")
        except Exception:
            return legacy_autocast(enabled=True)
    return nullcontext()

def make_grad_scaler(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            return torch.amp.GradScaler("cuda")
        except Exception:
            return LegacyGradScaler(enabled=True)
    class _DummyScaler:
        def scale(self, loss): return loss
        def step(self, opt): opt.step()
        def update(self): pass
        def unscale_(self, opt): pass
    return _DummyScaler()

# -----------------------
# Reproducibility
# -----------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -----------------------
# Config
# -----------------------
@dataclass
class TrainConfig:
    seed: int = 42
    test_size: float = 0.2
    val_size: float = 0.15
    max_epochs: int = 150
    patience: int = 15
    batch_size: int = 4096
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Optimization
    lr: float = 3e-4
    weight_decay: float = 3e-4
    grad_clip: float = 1.0

    # Model
    dropout: float = 0.4
    input_dropout: float = 0.1
    input_noise_std: float = 0.02
    hidden_dims: Tuple[int, ...] = (256, 256, 128, 64, 32)

    # SWA
    use_swa: bool = True
    swa_start_frac: float = 0.7         # start SWA at 70% of epochs
    swa_lr: float = 1e-4                # learning rate during SWA phase
    swa_anneal_epochs: int = 5

    # I/O
    num_workers: int = 0
    results_root: str = "results_mlp"
    model_root: str = "models"
    model_name: str = "MLP_Torch"
    target_col: str = "label"
    drop_cols: Tuple[str, ...] = ("url",)
    threshold_strategy: str = "max_f1"  # or "youden"
    class_weight_mode: str = "balanced" # or "none"

# -----------------------
# Model
# -----------------------
class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_dims: List[int], dropout: float,
                 input_dropout: float = 0.0, input_noise_std: float = 0.0):
        super().__init__()
        self.input_do = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        self.input_noise_std = float(input_noise_std)

        layers = []
        prev = in_features
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]  # binary logit
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.training and self.input_noise_std > 0:
            x = x + torch.randn_like(x) * self.input_noise_std
        x = self.input_do(x)
        return self.net(x).squeeze(1)  # logits

# -----------------------
# Data utilities
# -----------------------
def load_and_prepare(csv_path: str, target: str, drop_cols: Tuple[str, ...]) -> Tuple[pd.DataFrame, pd.Series]:
    vprint(f"[Data] Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    vprint(f"[Data] Columns: {list(df.columns)}")
    for c in drop_cols:
        if c in df.columns:
            vprint(f"[Data] Dropping column: {c}")
            df = df.drop(columns=[c])
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target not in num_cols:
        raise ValueError(f"Target '{target}' must be numeric and present in CSV. Found numeric: {num_cols}")
    X = df.drop(columns=[target]).select_dtypes(include=[np.number])
    y = df[target].astype(int)
    vprint(f"[Data] Feature shape: {X.shape}, Target shape: {y.shape}")
    return X, y

def scale_fit_transform(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    vprint("[Prep] Fitting StandardScaler on train and transforming splits...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled   = scaler.transform(X_val.values)
    X_test_scaled  = scaler.transform(X_test.values)
    return scaler, X_train_scaled, X_val_scaled, X_test_scaled

def make_loaders(Xtr, ytr, Xval, yval, Xte, yte, batch_size: int, num_workers: int):
    vprint(f"[Prep] Building DataLoaders (batch_size={batch_size})...")
    tr_ds  = TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr.values, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(Xval, dtype=torch.float32), torch.tensor(yval.values, dtype=torch.float32))
    te_ds  = TensorDataset(torch.tensor(Xte, dtype=torch.float32),  torch.tensor(yte.values, dtype=torch.float32))
    tr_loader  = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    te_loader  = DataLoader(te_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return tr_loader, val_loader, te_loader

# -----------------------
# Metrics / plotting
# -----------------------
def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, strategy: str = "max_f1"):
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        if strategy == "max_f1":
            score = f1
        else:
            tp = np.sum((y_true == 1) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            score = tpr - fpr
        if score > best_score:
            best_score, best_t = score, t
    return float(best_t), float(best_score)

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = float("nan")
    ap = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else float("nan")
    brier = brier_score_loss(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc,
        "average_precision": ap,
        "mcc": mcc,
        "brier": brier,
        "confusion_matrix": cm
    }

def _make_plateau_scheduler(optimizer, mode="min", factor=0.5, patience=2):
    try:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, verbose=False
        )
    except TypeError:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )

def save_curves(y_true: np.ndarray, y_prob: np.ndarray, out_dir: str):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "roc_curve.png"), bbox_inches='tight'); plt.close()

    plt.figure()
    plt.plot(rec, prec, label="PR")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "pr_curve.png"), bbox_inches='tight'); plt.close()

def save_confusion(cm: np.ndarray, out_dir: str, labels=("Benign(0)", "Malicious(1)")):
    fig, ax = plt.subplots()
    ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks); ax.set_yticklabels(labels)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel('True label'); ax.set_xlabel('Predicted label')
    fig.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), bbox_inches='tight'); plt.close()

def save_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, out_dir: str, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins) - 1
    bin_acc, bin_conf = [], []
    for b in range(n_bins):
        idx = bin_ids == b
        if np.any(idx):
            bin_conf.append(y_prob[idx].mean())
            bin_acc.append(y_true[idx].mean())
    plt.figure()
    plt.plot([0,1],[0,1],'--', label="Perfect")
    if len(bin_conf) > 0:
        plt.plot(bin_conf, bin_acc, marker='o', label="Empirical")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve"); plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig(os.path.join(out_dir, "calibration_curve.png"), bbox_inches='tight'); plt.close()

# -----------------------
# Training / evaluation
# -----------------------
def train_one_epoch(model, loader, optimizer, criterion, device, scaler, grad_clip: float):
    model.train()
    running_loss = 0.0
    auto = make_autocast(device)
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with auto:
            logits = model(xb)
            loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        # clip after unscale (if available)
        try:
            scaler.unscale_(optimizer)
        except AttributeError:
            pass
        if grad_clip and grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * xb.size(0)
    return running_loss / len(loader.dataset)

@torch.no_grad()
def evaluate_logits(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, logits = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logit = model(xb)
        ys.append(yb.numpy())
        logits.append(logit.detach().cpu().numpy())
    y_true = np.concatenate(ys) if ys else np.array([])
    y_logit = np.concatenate(logits) if logits else np.array([])
    y_prob  = 1 / (1 + np.exp(-y_logit)) if y_logit.size > 0 else np.array([])
    return y_true, y_prob, y_logit

def bce_loss_with_class_weight(pos_weight: float, device: str):
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))

def run_training(config: TrainConfig,
                 X_train, y_train, X_val, y_val,
                 X_test, y_test,
                 final_out_dir: str,
                 features: List[str],
                 model_dir: str) -> Dict:

    device = config.device
    in_dim = X_train.shape[1]
    banner("[Train] Starting training (single model w/ regularization)")

    # Class weight (positive class = 1)
    if config.class_weight_mode == "balanced":
        classes = np.array([0, 1])
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train.values)
        pos_weight = float(cw[1] / cw[0])
        vprint(f"[Train] Class weights -> pos_weight={pos_weight:.4f}")
    else:
        pos_weight = 1.0
        vprint("[Train] Class weights disabled")

    # Loaders
    tr_loader, val_loader, te_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        config.batch_size, config.num_workers
    )

    # Model/opt/sched
    model = MLP(in_dim, list(config.hidden_dims), config.dropout,
                input_dropout=config.input_dropout,
                input_noise_std=config.input_noise_std).to(device)
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = bce_loss_with_class_weight(pos_weight, device)
    plateau_sched = _make_plateau_scheduler(optimizer, mode="min", factor=0.5, patience=3)
    scaler = make_grad_scaler(device)

    # SWA setup
    use_swa = bool(config.use_swa)
    swa_start_epoch = int(max(1, config.swa_start_frac * config.max_epochs))
    if use_swa:
        swa_model = AveragedModel(model)
        swa_model.to(device)
        swa_sched = SWALR(optimizer, swa_lr=config.swa_lr,
                          anneal_epochs=config.swa_anneal_epochs, anneal_strategy="cos")
        vprint(f"[Train] SWA enabled: start at epoch {swa_start_epoch}/{config.max_epochs}, swa_lr={config.swa_lr}")

    vprint(f"[Train] Device={device} | Hidden={config.hidden_dims} | Dropout={config.dropout} "
           f"| InputDropout={config.input_dropout} | NoiseStd={config.input_noise_std} "
           f"| LR={config.lr} | WD={config.weight_decay} | Batch={config.batch_size}")

    best_val_auc = -1.0
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        train_loss = train_one_epoch(model, tr_loader, optimizer, criterion, device, scaler, config.grad_clip)

        # Validation (base model)
        y_val_true, y_val_prob, _ = evaluate_logits(model, val_loader, device)
        try:
            val_auc = roc_auc_score(y_val_true, y_val_prob) if len(np.unique(y_val_true)) > 1 else float("nan")
            val_ap  = average_precision_score(y_val_true, y_val_prob) if y_val_prob.size > 0 else float("nan")
        except ValueError:
            val_auc, val_ap = float("nan"), float("nan")

        # Scheduler step: Plateau until SWA start, then SWA LR
        if use_swa and epoch >= swa_start_epoch:
            swa_sched.step()
            swa_model.update_parameters(model)
        else:
            val_loss_proxy = 1.0 - (0.0 if (val_auc is None or math.isnan(val_auc)) else val_auc)
            plateau_sched.step(val_loss_proxy)

        lr_now = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": float(val_auc), "val_ap": float(val_ap), "lr": lr_now})
        vprint(f"[Epoch {epoch:03d}/{config.max_epochs}] loss={train_loss:.4f}  val_auc={val_auc:.4f}  val_ap={val_ap:.4f}  lr={lr_now:.2e}")

        if (not math.isnan(val_auc)) and (val_auc > best_val_auc):
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= config.patience:
            vprint(f"[EarlyStop] No improvement for {config.patience} epochs. Stopping.")
            break

    # Restore best base model
    if best_state is not None:
        model.load_state_dict(best_state)
        vprint(f"[Train] Restored best model (val_auc={best_val_auc:.4f}).")
    else:
        vprint("[Train] Warning: best_state is None (dataset may be tiny).")

    # If SWA enabled, finalize SWA (update BN), compare val AUC, and use SWA if better
    if use_swa:
        vprint("[SWA] Updating batch-norm statistics for SWA model...")
        update_bn(tr_loader, swa_model, device=device)
        y_val_true_swa, y_val_prob_swa, _ = evaluate_logits(swa_model, val_loader, device)
        try:
            val_auc_swa = roc_auc_score(y_val_true_swa, y_val_prob_swa)
        except ValueError:
            val_auc_swa = float("nan")
        vprint(f"[SWA] Base val_auc={best_val_auc:.4f} | SWA val_auc={val_auc_swa:.4f}")
        if not math.isnan(val_auc_swa) and (val_auc_swa >= best_val_auc):
            vprint("[SWA] Using SWA weights for calibration & test.")
            model = swa_model  # switch to SWA for the remainder

    # ----- Calibrate (Platt scaling on validation logits) -----
    vprint("[Calib] Fitting Platt scaler on validation logits...")
    y_val_true_raw, _, y_val_logit_raw = evaluate_logits(model, val_loader, device)
    platt = LogisticRegression(solver="lbfgs", max_iter=1000)
    if y_val_logit_raw.size == 0:
        vprint("[Calib] Warning: validation split is empty—skipping calibration.")
        def apply_platt(logits: np.ndarray) -> np.ndarray:
            return 1 / (1 + np.exp(-logits))
    else:
        platt.fit(y_val_logit_raw.reshape(-1, 1), y_val_true_raw)
        def apply_platt(logits: np.ndarray) -> np.ndarray:
            return platt.predict_proba(logits.reshape(-1, 1))[:, 1]

    # Threshold (post-calibration)
    vprint("[Thresh] Selecting decision threshold on validation set...")
    y_val_true2, _, y_val_logit2 = evaluate_logits(model, val_loader, device)
    y_val_prob_post = apply_platt(y_val_logit2) if y_val_logit2.size > 0 else np.array([])
    if y_val_prob_post.size > 0:
        best_thr, _ = find_best_threshold(y_val_true2, y_val_prob_post, strategy=config.threshold_strategy)
    else:
        vprint("[Thresh] Warning: empty validation probs; using default 0.5 threshold.")
        best_thr = 0.5
    vprint(f"[Thresh] Chosen threshold: {best_thr:.3f}")

    # ----- Evaluate on TEST with calibrated probs -----
    vprint("[Eval] Evaluating on test set...")
    y_test_true, _, y_test_logit = evaluate_logits(model, te_loader, device)
    y_test_prob_post = apply_platt(y_test_logit) if y_test_logit.size > 0 else np.array([])
    test_metrics = compute_metrics(y_test_true, y_test_prob_post, threshold=best_thr) if y_test_prob_post.size > 0 else {
        "threshold": best_thr, "accuracy": float("nan"), "precision": float("nan"),
        "recall": float("nan"), "f1": float("nan"), "roc_auc": float("nan"),
        "average_precision": float("nan"), "mcc": float("nan"), "brier": float("nan"),
        "confusion_matrix": [[0,0],[0,0]]
    }
    vprint(f"[Eval] Test metrics: {json.dumps(test_metrics, indent=2)}")

    # Save training log
    pd.DataFrame(history).to_csv(os.path.join(final_out_dir, "training_log.csv"), index=False)

    # Curves & confusion
    if y_test_prob_post.size > 0:
        save_curves(y_test_true, y_test_prob_post, final_out_dir)
        save_calibration_curve(y_test_true, y_test_prob_post, final_out_dir)
        cm = np.array(test_metrics["confusion_matrix"])
        save_confusion(cm=cm, out_dir=final_out_dir)
        y_pred_test = (y_test_prob_post >= best_thr).astype(int)
        with open(os.path.join(final_out_dir, "classification_report.txt"), "w") as f:
            f.write(classification_report(y_test_true, y_pred_test, digits=4))
        pd.DataFrame({
            "y_true": y_test_true.astype(int),
            "y_prob": y_test_prob_post,
            "y_pred": y_pred_test.astype(int)
        }).to_csv(os.path.join(final_out_dir, "predictions_test.csv"), index=False)
    else:
        vprint("[Eval] Skipping plots/reports (no test probabilities).")

    # Save config & features
    with open(os.path.join(final_out_dir, "metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)
    with open(os.path.join(final_out_dir, "config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2)
    with open(os.path.join(final_out_dir, "features.json"), "w") as f:
        json.dump({"features": features}, f, indent=2)

    # ------- Persist trained model and calibrator in models/ -------
    vprint("[Save] Persisting trained model and scaler/calibrator in models/ ...")
    torch.save({
        "in_dim": in_dim,
        "hidden_dims": list(config.hidden_dims),
        "dropout": config.dropout,
        "input_dropout": config.input_dropout,
        "input_noise_std": config.input_noise_std,
        "state_dict": model.state_dict()
    }, os.path.join(model_dir, "model.pt"))
    dump(platt, os.path.join(model_dir, "platt.joblib"))
    vprint(f"[Save] Model -> {os.path.join(model_dir, 'model.pt')}")
    vprint(f"[Save] Platt  -> {os.path.join(model_dir, 'platt.joblib')}")

    return {
        "best_val_auc": float(best_val_auc),
        "best_threshold": float(best_thr),
        "test_metrics": test_metrics
    }

# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Train ONE MLP on URL-features (regularized).")
    parser.add_argument("--csv", required=True, help="Path to CSV with features and label.")
    parser.add_argument("--target", default="label", help="Target column name.")
    parser.add_argument("--drop-cols", nargs="*", default=["url"], help="Columns to drop (e.g., url).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Manual tuning knobs
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[256,256,128,64,32],
                        help="Hidden layer sizes, e.g. --hidden-dims 256 256 128 64 32")
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--input-dropout", type=float, default=0.1)
    parser.add_argument("--input-noise-std", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    # SWA controls
    parser.add_argument("--use-swa", type=int, default=1, help="1=enable SWA, 0=disable")
    parser.add_argument("--swa-start-frac", type=float, default=0.7)
    parser.add_argument("--swa-lr", type=float, default=1e-4)
    parser.add_argument("--swa-anneal-epochs", type=int, default=5)
    args = parser.parse_args()

    cfg = TrainConfig(
        seed=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        device=args.device,
        hidden_dims=tuple(args.hidden_dims),
        dropout=args.dropout,
        input_dropout=args.input_dropout,
        input_noise_std=args.input_noise_std,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        use_swa=bool(args.use_swa),
        swa_start_frac=args.swa_start_frac,
        swa_lr=args.swa_lr,
        swa_anneal_epochs=args.swa_anneal_epochs,
        target_col=args.target,
        drop_cols=tuple(args.drop_cols),
    )

    banner("[Env] Versions & Device")
    vprint(f"torch={torch.__version__}  numpy={np.__version__}  pandas={pd.__version__}")
    import sklearn
    vprint(f"sklearn={sklearn.__version__}")
    vprint(f"device={cfg.device}")
    if torch.cuda.is_available():
        vprint(f"CUDA devices: {torch.cuda.device_count()} | Current: {torch.cuda.get_device_name(0)}")

    set_seed(cfg.seed)

    # Folders
    model_dir = os.path.join(cfg.model_root, cfg.model_name)
    results_dir_root = os.path.join(cfg.results_root, cfg.model_name)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir_root, exist_ok=True)

    # Timestamped run dir
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir_root, f"run_{stamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Load data
    X, y = load_and_prepare(args.csv, cfg.target_col, cfg.drop_cols)
    features = X.columns.tolist()

    # Stats
    banner("[Data] Split & Stats")
    vprint(f"Total samples={len(y)}, positives={int((y==1).sum())}, negatives={int((y==0).sum())}")
    if len(y) < 50:
        vprint("[Warn] Dataset appears very small; AUC/PR can be unstable.")

    # Splits
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=y
    )
    vprint(f"Train+Val size={len(y_train_full)} | Test size={len(y_test)}")

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=cfg.val_size, random_state=cfg.seed, stratify=y_train_full
    )
    vprint(f"Train size={len(y_train)} | Val size={len(y_val)}")

    # Impute + scale
    X_train = X_train.fillna(X_train.median(numeric_only=True))
    X_val   = X_val.fillna(X_train.median(numeric_only=True))
    X_test  = X_test.fillna(X_train.median(numeric_only=True))

    scaler, Xtr_s, Xval_s, Xte_s = scale_fit_transform(X_train, X_val, X_test)

    # Save scaler & features
    dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    with open(os.path.join(model_dir, "features.json"), "w") as f:
        json.dump({"features": features}, f, indent=2)
    vprint(f"[Save] Scaler -> {os.path.join(model_dir, 'scaler.joblib')}")
    vprint(f"[Save] Features -> {os.path.join(model_dir, 'features.json')}")

    # Train final single model
    info = run_training(cfg, Xtr_s, y_train, Xval_s, y_val, Xte_s, y_test, run_dir, features, model_dir)

    # Save run summary
    summary = {
        "timestamp": stamp,
        "train_config": asdict(cfg),
        "best_val_auc": info["best_val_auc"],
        "best_threshold": info["best_threshold"],
        "test_metrics": info["test_metrics"]
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    vprint(f"[Save] Summary -> {os.path.join(run_dir, 'summary.json')}")

    banner("[Done]")
    print(json.dumps({
        "run_dir": run_dir,
        "model_dir": model_dir,
        "best_val_auc": info["best_val_auc"],
        "best_threshold": info["best_threshold"],
        "test_metrics": info["test_metrics"]
    }, indent=2))

if __name__ == "__main__":
    main()
