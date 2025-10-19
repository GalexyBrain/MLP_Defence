#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MLP-only Deep Learning trainer (Python 3.13+), aligned artifacts for tabular binary classification.

Features:
- Train-only scaler (no leakage), stratified 70/10/20 split (indices saved)
- Global diagnostics: data_quality.json, drift_report.csv/json, outliers.json, label_stats.json, class_weights.json
- Per-model diagnostics: metrics_train/val/test.json, thresholds_val.csv, metrics_test_at_opt_threshold.json,
  confusion_matrix.json/.png, roc_curve.png, pr_curve.png, calibration.png + calibration_stats.txt,
  legacy metrics.json, classification_report.txt
- Generalization gaps
- Permutation-based feature_importance.csv/.png
- Residual MLP blocks (projection when dimensions change)
- LR schedulers: cosine, step, or reduce-on-plateau (on val AUC)
- Model spec & summary persisted for auditability

This script is MLP-only and self-contained.
"""

from pathlib import Path
from datetime import datetime, timezone
import os, gc, json, math, warnings, argparse, random
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix, log_loss,
    classification_report, PrecisionRecallDisplay, RocCurveDisplay,
    roc_curve, precision_recall_curve
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import IsolationForest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# --- CUDA hygiene
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- Config (YOUR CURRENT DEFAULTS) ----------------
CONFIG = {
    "dataset_csv": "features_extracted.csv",
    "label_col": "label",

    "models_dir": "models",
    "results_dir": "results_baseLineMLP_training",
    "random_state": 42,

    "train_ratio": 0.70,
    "val_ratio":   0.10,
    "test_ratio":  0.20,

    # Training (tabular)
    "epochs_tabular": 100,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "patience": 10,
    "min_delta_auc": 1e-4,

    # Batch sizes
    "batch_size_gpu_tabular": 4096,
    "batch_size_cpu_tabular": 4096,
    "grad_accum_tabular": 1,

    # Diagnostics
    "drift_bins": 10,
    "ece_bins": 15,
    "isoforest_contamination": 0.02,

    # Permutation importance (tabular)
    "perm_importance_repeats": 3,

    # ---------------- MLP hyperparameters ----------------
    "mlp_hidden": [2048, 2048, 1024, 1024, 1024, 512, 512, 512, 256, 256, 128],
    "mlp_dropout": 0.2,
    "mlp_activation": "relu",      # relu|gelu|silu
    "mlp_use_batchnorm": True,
    "mlp_use_residual": True,      # residual blocks ON by default; use --no-residual to disable

    "optimizer": "adam",           # adamw|adam
    # Schedulers: cosine|step|plateau
    "use_scheduler": True,
    "scheduler": "plateau",
    "scheduler_step_size": 5,
    "scheduler_gamma": 0.5,

    # ReduceLROnPlateau settings (used only when scheduler='plateau')
    "plateau_factor": 0.5,
    "plateau_patience": 2,
    "plateau_threshold": 1e-3,
    "plateau_cooldown": 0,
    "plateau_min_lr": 1e-6,
    "plateau_eps": 1e-08,
}

# -------------- Small utils --------------
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def safe_name(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")

def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def save_text(text: str, path: Path):
    path.write_text(text, encoding="utf-8")

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def parse_hidden(s: str):
    if s.strip() == "": return []
    parts = [p for chunk in s.replace(",", " ").split() for p in [chunk] if p]
    return [int(x) for x in parts]

def current_lr(optimizer):
    return float(optimizer.param_groups[0]["lr"])

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -------------- Metrics & diagnostics --------------
def expected_calibration_error(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).clip(1e-7, 1-1e-7)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0; total = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (y_prob >= lo) & ((y_prob < hi) if i < n_bins-1 else (y_prob <= hi))
        if not np.any(mask): continue
        acc = np.mean(y_true[mask])
        conf = np.mean(y_prob[mask])
        ece += (np.sum(mask)/total) * abs(acc - conf)
    return float(ece)

def sweep_thresholds(y_true, y_prob, thresholds=None):
    if thresholds is None: thresholds = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred)
        f1   = f1_score(y_true, y_pred)
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        bal  = balanced_accuracy_score(y_true, y_pred)
        j    = rec + spec - 1.0
        rows.append({"threshold": float(t), "precision": float(prec), "recall": float(rec),
                     "f1": float(f1), "specificity": float(spec), "balanced_accuracy": float(bal),
                     "youden_j": float(j)})
    df = pd.DataFrame(rows)
    t_f1 = float(df.loc[df["f1"].idxmax(), "threshold"]) if len(df) else 0.5
    t_j  = float(df.loc[df["youden_j"].idxmax(), "threshold"]) if len(df) else 0.5
    return df, t_f1, t_j

def rich_metrics(y_true, y_score, y_pred, proba=None, ece_bins=15):
    out = {}
    out["samples"] = int(len(y_true))
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["kappa"] = float(cohen_kappa_score(y_true, y_pred))
    try: out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except Exception: out["roc_auc"] = None
    try: out["pr_auc"] = float(average_precision_score(y_true, y_score))
    except Exception: out["pr_auc"] = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    out["specificity"] = float(tn / (tn + fp) if (tn + fp) else 0.0)
    out["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if proba is not None:
        out["brier"] = float(np.mean((proba - y_true)**2))
        out["log_loss_ce"] = float(log_loss(y_true, proba, labels=[0,1]))
        out["ece"] = float(expected_calibration_error(y_true, proba, n_bins=ece_bins))
    else:
        out["brier"] = None; out["log_loss_ce"] = None; out["ece"] = None
    return out

def data_quality_report(df: pd.DataFrame, label_col: str):
    num_rows = int(df.shape[0])
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric = [c for c in df.columns if c not in numeric_cols + [label_col]]
    miss = df.isna().sum().to_dict()
    infs = {c: int(np.isinf(df[c]).sum()) for c in numeric_cols}
    dup_rows = int(df.duplicated().sum())
    const_cols = [c for c in numeric_cols if df[c].nunique(dropna=False) <= 1]
    near_const = [c for c in numeric_cols if df[c].value_counts(normalize=True, dropna=False).iloc[0] >= 0.99]
    return {
        "rows": num_rows,
        "non_numeric_excluded": non_numeric,
        "missing_counts": miss,
        "infinite_counts": infs,
        "duplicate_rows": dup_rows,
        "constant_numeric_columns": const_cols,
        "near_constant_numeric_columns_(>=99%_same_value)": near_const
    }

def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    v = np.unique(np.concatenate([a, b]))
    cdfa = np.searchsorted(np.sort(a), v, side="right") / a.size
    cdfb = np.searchsorted(np.sort(b), v, side="right") / b.size
    return float(np.max(np.abs(cdfa - cdfb)))

def psi(train_col: np.ndarray, test_col: np.ndarray, bins=10) -> float:
    eps = 1e-8
    qs = np.linspace(0, 1, bins+1)
    cuts = np.unique(np.quantile(train_col, qs))
    if cuts.size < 2: return 0.0
    def frac(x):
        idx = np.searchsorted(cuts, x, side="right") - 1
        idx = np.clip(idx, 0, cuts.size-2)
        counts = np.bincount(idx, minlength=cuts.size-1).astype(float)
        return counts / max(1, x.size)
    p = np.clip(frac(train_col), eps, None)
    q = np.clip(frac(test_col),  eps, None)
    return float(np.sum((q - p) * np.log(q / p)))

def drift_report(Xtr_raw, Xte_raw, feat_names, bins=10):
    rows = []
    for j, name in enumerate(feat_names):
        col_tr = Xtr_raw[:, j]; col_te = Xte_raw[:, j]
        rows.append({
            "feature": name,
            "ks": ks_statistic(col_tr, col_te),
            "psi": psi(col_tr, col_te, bins=bins),
            "train_mean": float(np.mean(col_tr)),
            "test_mean": float(np.mean(col_te))
        })
    return pd.DataFrame(rows).sort_values(["psi", "ks"], ascending=False)

# ====================== DL tabular model: Residual MLP ONLY ======================
class ResidualBlock(nn.Module):
    """Two-layer MLP block with optional projection for mismatched dims."""
    def __init__(self, in_dim, out_dim, p_drop=0.2, activation="relu", use_bn=True):
        super().__init__()
        Act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim) if use_bn else nn.Identity()
        self.act1 = Act(inplace=True) if activation == "relu" else Act()
        self.drop1 = nn.Dropout(p_drop)

        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim) if use_bn else nn.Identity()

        self.proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.final_act = Act(inplace=True) if activation == "relu" else Act()
        self.drop_out = nn.Dropout(p_drop)

    def forward(self, x):
        residual = x
        z = self.fc1(x)
        z = self.bn1(z)
        z = self.act1(z)
        z = self.drop1(z)
        z = self.fc2(z)
        z = self.bn2(z)
        z = z + self.proj(residual)
        z = self.final_act(z)
        z = self.drop_out(z)
        return z

class MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 128, 128, 64), p_drop=0.2,
                 activation="relu", use_batchnorm=True, use_residual=True):
        super().__init__()
        Act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []
        prev = in_dim

        if use_residual:
            # Stack residual blocks; each block outputs hidden[i]
            for h in hidden:
                layers.append(ResidualBlock(prev, h, p_drop=p_drop, activation=activation, use_bn=use_batchnorm))
                prev = h
        else:
            # Plain feedforward stack
            for h in hidden:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.BatchNorm1d(h) if use_batchnorm else nn.Identity())
                layers.append(Act(inplace=True) if activation == "relu" else Act())
                layers.append(nn.Dropout(p_drop))
                prev = h

        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, 1)

    def forward(self, x):  # x: (B, F)
        return self.head(self.backbone(x)).squeeze(-1)

# -------------- Inference helpers --------------
@torch.no_grad()
def infer_proba(model, loader, device):
    model.eval()
    sig = nn.Sigmoid()
    outs, labs = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).float()
        logits = model(xb)
        probs = sig(logits).detach().cpu().numpy()
        outs.append(probs); labs.append(yb.numpy())
    return np.concatenate(outs), np.concatenate(labs)

@torch.no_grad()
def infer_proba_array(model, X_np, device):
    bs = 65536
    sig = nn.Sigmoid()
    model.eval()
    out = []
    for i in range(0, len(X_np), bs):
        xb = torch.from_numpy(X_np[i:i+bs]).to(device).float()
        out.append(sig(model(xb)).detach().cpu().numpy())
    return np.concatenate(out)

# -------------- Feature importance (permutation on ROC-AUC) --------------
def permutation_importance_tabular(model, X_test, y_test, device, repeats=3):
    base = roc_auc_score(y_test, infer_proba_array(model, X_test, device))
    rng = np.random.default_rng(123)
    importances = np.zeros(X_test.shape[1], dtype=float)
    for j in range(X_test.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X_test.copy()
            rng.shuffle(Xp[:, j])
            prob = infer_proba_array(model, Xp, device)
            try:
                auc = roc_auc_score(y_test, prob)
            except Exception:
                auc = np.nan
            drops.append(base - auc if not np.isnan(auc) else 0.0)
        importances[j] = float(np.mean(drops))
    return importances

def _normalize_importance(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    vmax = np.nanmax(v) if v.size else 0.0
    vmin = np.nanmin(v) if v.size else 0.0
    if not np.isfinite(vmax) or vmax == vmin:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)

# ====================== Training loop ======================
def build_optimizer(params, cfg):
    opt_name = (cfg.get("optimizer") or "adamw").lower()
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

def build_scheduler(optimizer, cfg):
    if not cfg.get("use_scheduler", False):
        return None
    name = (cfg.get("scheduler") or "cosine").lower()
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(cfg.get("scheduler_step_size", 5)),
            gamma=float(cfg.get("scheduler_gamma", 0.5))
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max",
            factor=float(cfg.get("plateau_factor", 0.5)),
            patience=int(cfg.get("plateau_patience", 2)),
            threshold=float(cfg.get("plateau_threshold", 1e-3)),
            cooldown=int(cfg.get("plateau_cooldown", 0)),
            min_lr=float(cfg.get("plateau_min_lr", 1e-6)),
            eps=float(cfg.get("plateau_eps", 1e-8))
        )
    # cosine default
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs_tabular"]))

def train_model(name, model, train_loader, val_loader, device, cfg, patience=5, epochs=20, grad_accum=1):
    # class imbalance → pos_weight
    if isinstance(train_loader.dataset, TensorDataset):
        y_tr = train_loader.dataset.tensors[1].cpu().numpy()
    else:
        y_tr = train_loader.dataset.y
    pos = int((y_tr == 1).sum()); neg = int((y_tr == 0).sum())
    pos_weight = torch.tensor([neg / max(1, pos)], device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = build_optimizer(model.parameters(), cfg)
    sched = build_scheduler(opt, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_auc, no_improve, best_state = -1.0, 0, None
    for epoch in range(1, epochs+1):
        model.train()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        step = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True).float()

            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
                logits = model(xb)
                raw_loss = criterion(logits, yb)
                loss = raw_loss / max(1, grad_accum)

            scaler.scale(loss).backward()
            step += 1
            if step % max(1, grad_accum) == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running += raw_loss.item() * xb.size(0)

        if step % max(1, grad_accum) != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

        # Validation AUC for early stopping / schedulers
        with torch.no_grad():
            val_probs, val_y = infer_proba(model, val_loader, device)
            try: val_auc = roc_auc_score(val_y, val_probs)
            except Exception: val_auc = float("nan")

        # Step schedulers
        if sched is not None:
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(val_auc)  # monitors validation AUC (maximize)
            else:
                try: sched.step()
                except Exception: pass

        print(f"[{name}] Epoch {epoch:02d}/{epochs}  loss={running/len(train_loader.dataset):.6f}  "
              f"val_auc={val_auc:.6f}  lr={current_lr(opt):.6g}")

        improved = (not math.isnan(val_auc)) and (val_auc > best_auc + cfg["min_delta_auc"])
        if improved:
            best_auc = val_auc; no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{name}] Early stopping. Best val AUC={best_auc:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_state

def write_legacy_and_plots(name, y_true, y_pred, y_score, rdir: Path, ece_bins: int):
    # legacy metrics.json + classification_report.txt + plots
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    try: auc = roc_auc_score(y_true, y_score)
    except Exception: auc = None
    legacy = {
        "model": name,
        "samples_evaluated": int(len(y_true)),
        "accuracy": round(float(acc), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1_score": round(float(f1), 6),
        "auc_roc": (round(float(auc), 6) if auc is not None else None),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    save_json(legacy, rdir / "metrics.json")

    report_txt = classification_report(y_true, y_pred, digits=4)
    header = f"Performance Analysis for: {name}\n" + "=" * (24 + len(name)) + "\n"
    body = (
        f"Samples (evaluated):\t{len(y_true)}\n"
        f"Accuracy:\t\t{legacy['accuracy']}\n"
        f"Precision:\t\t{legacy['precision']}\n"
        f"Recall:\t\t\t{legacy['recall']}\n"
        f"F1-Score:\t\t{legacy['f1_score']}\n"
        f"AUC-ROC Score:\t\t{legacy['auc_roc']}\n"
        + "=" * (24 + len(name)) + "\n\n"
        "Detailed Classification Report\n"
        "------------------------------\n" + report_txt
    )
    save_text(body, rdir / "classification_report.txt")

    # confusion JSON + PNG
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    save_json({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, rdir / "confusion_matrix.json")
    fig, ax = plt.subplots(figsize=(5.5,5))
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    ax.set_title(f"Confusion Matrix: {name}")
    fig.tight_layout(); fig.savefig(rdir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # ROC
    try:
        fig, ax = plt.subplots(figsize=(6,5))
        RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
        ax.set_title(f"ROC: {name}"); fig.tight_layout()
        fig.savefig(rdir / "roc_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # PR
    try:
        fig, ax = plt.subplots(figsize=(6,5))
        PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax)
        ax.set_title(f"Precision-Recall: {name}"); fig.tight_layout()
        fig.savefig(rdir / "pr_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # Calibration plot + stats
    try:
        fig, ax = plt.subplots(figsize=(6,5))
        CalibrationDisplay.from_predictions(y_true, y_score, n_bins=ece_bins, ax=ax)
        ax.set_title(f"Calibration: {name}"); fig.tight_layout()
        fig.savefig(rdir / "calibration.png", dpi=200); plt.close(fig)
        save_text(
            f"Brier: {np.mean((y_score - y_true)**2):.6f}\n"
            f"ECE(bins={ece_bins}): {expected_calibration_error(y_true, y_score, ece_bins):.6f}\n"
            f"LogLoss (cross-entropy): {log_loss(y_true, y_score, labels=[0,1]):.6f}\n",
            rdir / "calibration_stats.txt"
        )
    except Exception:
        pass

# ------------------------- CLI -------------------------
def build_arg_parser():
    p = argparse.ArgumentParser(description="Residual-MLP tabular trainer (binary classification).")
    # Data & splits
    p.add_argument("--csv", dest="dataset_csv", type=str, default=CONFIG["dataset_csv"])
    p.add_argument("--label-col", type=str, default=CONFIG["label_col"])
    p.add_argument("--train-ratio", type=float, default=CONFIG["train_ratio"])
    p.add_argument("--val-ratio", type=float, default=CONFIG["val_ratio"])
    p.add_argument("--test-ratio", type=float, default=CONFIG["test_ratio"])
    p.add_argument("--random-state", type=int, default=CONFIG["random_state"])
    # Paths
    p.add_argument("--models-dir", type=str, default=CONFIG["models_dir"])
    p.add_argument("--results-dir", type=str, default=CONFIG["results_dir"])
    # Training
    p.add_argument("--epochs", dest="epochs_tabular", type=int, default=CONFIG["epochs_tabular"])
    p.add_argument("--lr", type=float, default=CONFIG["lr"])
    p.add_argument("--weight-decay", type=float, default=CONFIG["weight_decay"])
    p.add_argument("--patience", type=int, default=CONFIG["patience"])
    p.add_argument("--min-delta-auc", type=float, default=CONFIG["min_delta_auc"])
    p.add_argument("--batch-size-gpu", dest="batch_size_gpu_tabular", type=int, default=CONFIG["batch_size_gpu_tabular"])
    p.add_argument("--batch-size-cpu", dest="batch_size_cpu_tabular", type=int, default=CONFIG["batch_size_cpu_tabular"])
    p.add_argument("--grad-accum", dest="grad_accum_tabular", type=int, default=CONFIG["grad_accum_tabular"])
    # Diagnostics
    p.add_argument("--drift-bins", type=int, default=CONFIG["drift_bins"])
    p.add_argument("--ece-bins", type=int, default=CONFIG["ece_bins"])
    p.add_argument("--isoforest-contamination", type=float, default=CONFIG["isoforest_contamination"])
    p.add_argument("--perm-importance-repeats", type=int, default=CONFIG["perm_importance_repeats"])
    # MLP hyperparameters
    p.add_argument("--hidden-dims", type=str, default=" ".join(map(str, CONFIG["mlp_hidden"])),
                   help='Hidden sizes, space or comma separated, e.g. "1024 512 512 256 256 256 128 128 64"')
    p.add_argument("--dropout", dest="mlp_dropout", type=float, default=CONFIG["mlp_dropout"])
    p.add_argument("--activation", dest="mlp_activation", type=str, choices=["relu","gelu","silu"],
                   default=CONFIG["mlp_activation"])
    p.add_argument("--no-batchnorm", dest="mlp_use_batchnorm", action="store_false",
                   help="Disable BatchNorm (enabled by default).")
    p.set_defaults(mlp_use_batchnorm=CONFIG["mlp_use_batchnorm"])
    p.add_argument("--no-residual", dest="mlp_use_residual", action="store_false",
                   help="Disable residual blocks (enabled by default).")
    p.set_defaults(mlp_use_residual=CONFIG["mlp_use_residual"])
    # Optimizer & scheduler
    p.add_argument("--optimizer", type=str, choices=["adamw","adam"], default=CONFIG["optimizer"])
    p.add_argument("--use-scheduler", action="store_true", default=CONFIG["use_scheduler"])
    p.add_argument("--no-scheduler", dest="use_scheduler", action="store_false",
                   help="Disable LR scheduler.")
    p.add_argument("--scheduler", type=str, choices=["cosine","step","plateau"], default=CONFIG["scheduler"])
    p.add_argument("--scheduler-step-size", type=int, default=CONFIG["scheduler_step_size"])
    p.add_argument("--scheduler-gamma", type=float, default=CONFIG["scheduler_gamma"])
    # Plateau params
    p.add_argument("--plateau-factor", type=float, default=CONFIG["plateau_factor"])
    p.add_argument("--plateau-patience", type=int, default=CONFIG["plateau_patience"])
    p.add_argument("--plateau-threshold", type=float, default=CONFIG["plateau_threshold"])
    p.add_argument("--plateau-cooldown", type=int, default=CONFIG["plateau_cooldown"])
    p.add_argument("--plateau-min-lr", type=float, default=CONFIG["plateau_min_lr"])
    p.add_argument("--plateau-eps", type=float, default=CONFIG["plateau_eps"])
    return p

def apply_args_to_config(cfg, args):
    d = vars(args); cfg.update(d)
    cfg["mlp_hidden"] = parse_hidden(d["hidden_dims"]) or cfg["mlp_hidden"]
    return cfg

def model_num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def summarize_and_save_model_spec(name: str, model: nn.Module, cfg: dict, feature_cols, outdir: Path):
    spec = {
        "model": name,
        "in_dim": len(feature_cols),
        "hidden": list(cfg["mlp_hidden"]),
        "dropout": float(cfg["mlp_dropout"]),
        "activation": cfg["mlp_activation"],
        "use_batchnorm": bool(cfg["mlp_use_batchnorm"]),
        "use_residual": bool(cfg["mlp_use_residual"]),
        "optimizer": cfg["optimizer"],
        "lr": float(cfg["lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "scheduler_enabled": bool(cfg["use_scheduler"]),
        "scheduler": cfg["scheduler"] if cfg["use_scheduler"] else None,
        "scheduler_params": {
            "step_size": cfg["scheduler_step_size"],
            "gamma": cfg["scheduler_gamma"],
            "plateau": {
                "factor": cfg["plateau_factor"],
                "patience": cfg["plateau_patience"],
                "threshold": cfg["plateau_threshold"],
                "cooldown": cfg["plateau_cooldown"],
                "min_lr": cfg["plateau_min_lr"],
                "eps": cfg["plateau_eps"],
            }
        },
        "batch_size": int(cfg["batch_size_gpu_tabular"] if torch.cuda.is_available() else cfg["batch_size_cpu_tabular"]),
        "epochs": int(cfg["epochs_tabular"]),
        "random_state": int(cfg["random_state"]),
        "parameters": int(model_num_params(model)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_cols,
    }
    save_json(spec, outdir / "model_spec.json")
    print(f"[MODEL] {name} | params={spec['parameters']} | hidden={spec['hidden']} "
          f"| residual={spec['use_residual']} | act={spec['activation']} | bn={spec['use_batchnorm']}")

# -------------- Main --------------
def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = apply_args_to_config(CONFIG.copy(), args)

    # Reproducibility: seed NumPy/PyTorch/Python RNGs
    seed_everything(int(cfg["random_state"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    models_root = ensure_dir(Path(cfg["models_dir"]))
    results_root = ensure_dir(Path(cfg["results_dir"]))
    global_models = ensure_dir(models_root / "_global_dl")
    global_res = ensure_dir(results_root / "_global_dl")

    # ===== Load dataset =====
    csv_path = Path(cfg["dataset_csv"]); assert csv_path.exists(), f"{csv_path} not found."
    df = pd.read_csv(csv_path)
    assert cfg["label_col"] in df.columns, f"Missing label column: {cfg['label_col']}"

    # Label mapping
    def map_label(v):
        if isinstance(v, (int, np.integer)): return int(v)
        s = str(v).strip().lower()
        return 1 if s in {"1","true","malicious","phishing","malware","bad"} else 0

    df[cfg["label_col"]] = df[cfg["label_col"]].apply(map_label).astype(np.int64)
    y_all = df[cfg["label_col"]].to_numpy(dtype=np.int64)
    assert set(np.unique(y_all)) <= {0,1}, "Labels must map to {0,1}"

    # ===== Shared stratified split of indices =====
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx_all, y_all, test_size=(1.0 - cfg["train_ratio"]), random_state=int(cfg["random_state"]), stratify=y_all
    )
    idx_val, idx_te, y_val, y_te = train_test_split(
        idx_tmp, y_tmp,
        test_size=(cfg["test_ratio"]/(cfg["val_ratio"]+cfg["test_ratio"])),
        random_state=int(cfg["random_state"]), stratify=y_tmp
    )
    save_json({"train_idx": idx_tr.tolist(), "val_idx": idx_val.tolist(), "test_idx": idx_te.tolist()},
              global_models / "split_indices.json")
    print(f"[SPLIT] Sizes -> train {len(idx_tr)}, val {len(idx_val)}, test {len(idx_te)}")

    # ===== Global diagnostics
    num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in num_cols_all if c != cfg["label_col"]]
    save_json(data_quality_report(df[feature_cols + [cfg["label_col"]]], cfg["label_col"]), global_res / "data_quality.json")

    # Raw arrays for drift (before scaling)
    X_raw_all = df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    X_tr_raw, X_val_raw, X_te_raw = X_raw_all[idx_tr], X_raw_all[idx_val], X_raw_all[idx_te]

    # Fit scaler on TRAIN only
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_val = scaler.transform(X_val_raw)
    X_te  = scaler.transform(X_te_raw)
    joblib.dump(scaler, global_models / "scaler.joblib")
    save_json({"feature_columns": feature_cols}, global_models / "feature_columns.json")
    print("[Global] Saved scaler & feature_columns.")

    # Label stats
    def counts(v):
        u, c = np.unique(v, return_counts=True); d = {int(k): int(vv) for k, vv in zip(u, c)}
        return {"counts": d, "ratio_pos": float(d.get(1,0)/max(1,sum(d.values())))}
    save_json({"train": counts(y_tr), "val": counts(y_val), "test": counts(y_te)}, global_res / "label_stats.json")

    # Drift on RAW distributions
    ddf = drift_report(X_tr_raw, X_te_raw, np.array(feature_cols), bins=cfg["drift_bins"])
    ddf.to_csv(global_res / "drift_report.csv", index=False)
    save_json({
        "top_by_psi": ddf.head(20).to_dict(orient="records"),
        "psi_guidance": "PSI <0.1 stable; 0.1–0.25 moderate; >0.25 major shift",
        "ks_guidance":  "KS <0.1 small; 0.1–0.2 moderate; >0.2 large"
    }, global_res / "drift_report.json")

    # Outlier scan (fit on TRAIN scaled)
    iso = IsolationForest(n_estimators=200, random_state=int(cfg["random_state"]), contamination=cfg["isoforest_contamination"])
    iso.fit(X_tr)
    def outlier_frac(Xp): return float(np.mean(iso.predict(Xp) == -1))
    save_json({
        "contamination_cfg": cfg["isoforest_contamination"],
        "train_flagged_fraction": outlier_frac(X_tr),
        "val_flagged_fraction": outlier_frac(X_val),
        "test_flagged_fraction": outlier_frac(X_te)
    }, global_res / "outliers.json")

    # Class weights
    cls_w = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
    save_json({"class_weights_(0,1)": [float(cls_w[0]), float(cls_w[1])]}, global_res / "class_weights.json")

    # ===== Dataloaders (tabular)
    y_tr_np, y_val_np, y_te_np = y_tr, y_val, y_te
    device_is_cuda = (device.type == "cuda")
    bs_tab = cfg["batch_size_gpu_tabular"] if device_is_cuda else cfg["batch_size_cpu_tabular"]

    tr_loader_tab = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr_np)),
                               batch_size=bs_tab, shuffle=True, num_workers=4, pin_memory=device_is_cuda)
    val_loader_tab = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val_np)),
                                batch_size=bs_tab, shuffle=False, num_workers=4, pin_memory=device_is_cuda)
    te_loader_tab  = DataLoader(TensorDataset(torch.from_numpy(X_te),  torch.from_numpy(y_te_np)),
                                batch_size=bs_tab, shuffle=False, num_workers=4, pin_memory=device_is_cuda)

    # ===== Train MLP =====
    def run_tabular_model(name, model):
        mname = safe_name(name)
        mdir = ensure_dir(models_root / mname)
        rdir = ensure_dir(results_root / mname)

        # Persist and print the exact spec so you can confirm hidden dims are used
        summarize_and_save_model_spec(name, model, cfg, feature_cols, rdir)

        model, state = train_model(name, model.to(device), tr_loader_tab, val_loader_tab, device, cfg,
                                   patience=cfg["patience"], epochs=cfg["epochs_tabular"],
                                   grad_accum=cfg["grad_accum_tabular"])
        torch.save(state, mdir / "model.pt")

        # Per-split metrics
        p_tr, y_tru = infer_proba(model, tr_loader_tab, device)
        p_va, y_vau = infer_proba(model, val_loader_tab, device)
        p_te, y_teu = infer_proba(model, te_loader_tab,  device)
        yhat_tr = (p_tr >= 0.5).astype(int)
        yhat_va = (p_va >= 0.5).astype(int)
        yhat_te = (p_te >= 0.5).astype(int)

        m_train = rich_metrics(y_tru, p_tr, yhat_tr, p_tr, ece_bins=cfg["ece_bins"])
        m_val   = rich_metrics(y_vau, p_va, yhat_va, p_va, ece_bins=cfg["ece_bins"])
        m_test  = rich_metrics(y_teu, p_te, yhat_te, p_te, ece_bins=cfg["ece_bins"])
        m_train["split"] = "train"; m_val["split"] = "val"; m_test["split"] = "test"
        for d, fn in [(m_train,"metrics_train.json"), (m_val,"metrics_val.json"), (m_test,"metrics_test.json")]:
            save_json(d, rdir / fn)

        # Threshold sweep on VAL -> apply to TEST
        sweep_df, t_f1, t_j = sweep_thresholds(y_vau, p_va)
        sweep_df.to_csv(rdir / "thresholds_val.csv", index=False)
        t_star = float(t_f1)
        yhat_opt = (p_te >= t_star).astype(int)
        m_test_opt = rich_metrics(y_teu, p_te, yhat_opt, p_te, ece_bins=cfg["ece_bins"])
        m_test_opt["threshold_used"] = t_star
        save_json(m_test_opt, rdir / "metrics_test_at_opt_threshold.json")

        # Legacy files + plots
        write_legacy_and_plots(name, y_teu, yhat_te, p_te, rdir, cfg["ece_bins"])

        # Generalization gaps
        gaps = {
            "acc_gap_train_val": float(m_train["accuracy"] - m_val["accuracy"]),
            "acc_gap_train_test": float(m_train["accuracy"] - m_test["accuracy"]),
            "auc_gap_train_val": float(m_train["roc_auc"] - m_val["roc_auc"]) if (m_train["roc_auc"] is not None and m_val["roc_auc"] is not None) else None,
            "auc_gap_train_test": float(m_train["roc_auc"] - m_test["roc_auc"]) if (m_train["roc_auc"] is not None and m_test["roc_auc"] is not None) else None
        }
        save_json(gaps, rdir / "generalization_gap.json")

        # Permutation feature importance (tabular)
        try:
            imps = permutation_importance_tabular(model, X_te, y_teu, device,
                                                  repeats=cfg["perm_importance_repeats"])
            df_fi = pd.DataFrame({"feature": feature_cols, "importance": imps}).sort_values("importance", ascending=False)
            df_fi.to_csv(rdir / "feature_importance.csv", index=False)
            fig_h = max(4.0, 0.36 * len(df_fi)); fig_w = max(7.0, 0.28 * len(df_fi) if len(df_fi) > 35 else 7.0)
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.barh(df_fi["feature"][::-1], df_fi["importance"][::-1])
            ax.set_title(f"Feature Importances (perm ΔAUC): {name}")
            ax.set_xlabel("Importance (ΔAUC)")
            fig.tight_layout(); fig.savefig(rdir / "feature_importance.png", dpi=200); plt.close(fig)
        except Exception:
            pass

        print(f"[OK] Saved model -> {mdir}")
        print(f"[OK] Saved results -> {rdir}")

    mlp = MLPNet(
        in_dim=len(feature_cols),
        hidden=tuple(CONFIG["mlp_hidden"] if isinstance(CONFIG["mlp_hidden"], list) else CONFIG["mlp_hidden"]),
        p_drop=float(CONFIG["mlp_dropout"]),
        activation=CONFIG["mlp_activation"],
        use_batchnorm=bool(CONFIG["mlp_use_batchnorm"]),
        use_residual=bool(CONFIG["mlp_use_residual"])
    )
    # NOTE: use cfg (post-CLI) for training; use cfg also for spec save.
    # Rebuild using cfg to reflect CLI overrides precisely:
    mlp = MLPNet(
        in_dim=len(feature_cols),
        hidden=tuple(cfg["mlp_hidden"]),
        p_drop=float(cfg["mlp_dropout"]),
        activation=cfg["mlp_activation"],
        use_batchnorm=bool(cfg["mlp_use_batchnorm"]),
        use_residual=bool(cfg["mlp_use_residual"])
    )

    run_tabular_model("DL-MLP", mlp)
    cleanup_cuda()

    print("\n[DONE] Residual-MLP (tabular) trained with outputs aligned to ML script.")

if __name__ == "__main__":
    main()
