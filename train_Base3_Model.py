#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MLP-only multiclass trainer (0=benign, 1=malicious, 2=ADV) — OOM-safe, DL-style diagnostics.

Outputs:
- Train-only scaler and shared 70/10/20 split indices (models_dir/_global)
- Global diagnostics (results_dir/_global):
    data_quality.json, drift_report.csv/json, outliers.json, label_stats.json, class_weights.json
- Per-model diagnostics (results_dir/<Model>/):
    metrics_train.json, metrics_val.json, metrics_test.json
    thresholds_val_class_<c>.csv, metrics_test_at_opt_threshold_class_<c>.json
    confusion_matrix.json/.png, roc_curve.png (OvR, all classes), pr_curve.png (OvR, all classes),
    calibration.png (+ calibration_stats.txt), legacy metrics.json, classification_report.txt
    feature_importance.csv/.png  (permutation ΔAUC_ovr)
- Generalization gaps (train↔val/test for acc and AUC_ovr)
- model_spec.json persisted (architecture, optimizer, etc.)

Notes:
- Residual blocks with projection when dims change (toggle via --no-residual)
- Early stopping on VAL macro-F1; ReduceLROnPlateau on VAL macro-F1
- Attentive to Python 3.13 DataLoader quirks (workers=0 default; pin_memory toggle)
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, warnings, os, time, gc, sys, math, random, traceback

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix, classification_report, log_loss,
    roc_auc_score, average_precision_score,
    RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay,
    roc_curve, precision_recall_curve
)
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------- Default CONFIG (override via CLI) ----------------
CONFIG = {
    "data": "features_base3_strict_cap.csv",
    "label_col": "label",
    "models_dir": "models_base3_mlp",
    "results_dir": "results_base3_training",

    "seed": 42,
    "train_ratio": 0.70,
    "val_ratio":   0.10,
    "test_ratio":  0.20,

    # System / DataLoader (Py3.13-safe defaults)
    "dl_workers": (0 if sys.version_info >= (3,13) else 4),
    "pin_memory": True,

    # Training (DL)
    "epochs": 100,
    "batch_gpu": 8192,
    "batch_cpu": 8192,
    "patience": 5,
    "min_delta": 1e-4,
    "lr": 3e-4,
    "weight_decay": 1e-5,
    "plateau_factor": 0.5,
    "plateau_patience": 1,
    "plateau_min_lr": 1e-5,

    # MLP architecture
    "hidden_dims": [1024, 1024, 512, 512, 256, 256, 256, 128],
    "dropout": 0.2,
    "activation": "relu",      # relu|gelu|silu
    "use_batchnorm": True,
    "use_residual": True,
}

# ---------------- Utilities ----------------
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True); return path

def save_text(text: str, path: Path):
    path.write_text(text, encoding="utf-8")

def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def mem_gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def parse_hidden(s: str):
    if s is None: return None
    s = s.strip()
    if s == "": return None
    parts = [p for chunk in s.replace(",", " ").split() for p in [chunk] if p]
    return [int(x) for x in parts]

# ---------------- Data / Diagnostics helpers ----------------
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

# ---------------- Metrics (multiclass) ----------------
def expected_calibration_error_binary(y_true_bin, y_prob, n_bins=15):
    y_true = np.asarray(y_true_bin).astype(int)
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

def ece_multiclass_macro(y_true, prob_mat, n_bins=15, classes=(0,1,2)):
    y_bin = label_binarize(y_true, classes=list(classes))
    vals = []
    for i, _ in enumerate(classes):
        vals.append(expected_calibration_error_binary(y_bin[:, i], prob_mat[:, i], n_bins))
    return float(np.mean(vals)) if vals else None

def brier_multiclass(y_true, prob_mat, classes=(0,1,2)):
    y_bin = label_binarize(y_true, classes=list(classes))
    return float(np.mean((prob_mat - y_bin)**2))

def rich_metrics_multiclass(y_true, y_pred, prob_mat=None, classes=(0,1,2), ece_bins=15):
    out = {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    try:
        out["auc_ovr"] = float(roc_auc_score(y_true, prob_mat, multi_class="ovr")) if prob_mat is not None else None
        out["auc_ovo"] = float(roc_auc_score(y_true, prob_mat, multi_class="ovo")) if prob_mat is not None else None
    except Exception:
        out["auc_ovr"] = None; out["auc_ovo"] = None
    if prob_mat is not None:
        out["brier_mc"] = brier_multiclass(y_true, prob_mat, classes)
        try:
            out["log_loss_ce"] = float(log_loss(y_true, prob_mat, labels=list(classes)))
        except Exception:
            out["log_loss_ce"] = None
        try:
            out["ece_macro"] = ece_multiclass_macro(y_true, prob_mat, ece_bins, classes)
        except Exception:
            out["ece_macro"] = None
    else:
        out["brier_mc"] = None; out["log_loss_ce"] = None; out["ece_macro"] = None
    return out

def sweep_thresholds_ovr(y_true, proba, pos_class, thresholds=None):
    """One-vs-rest sweep for a class; returns DataFrame + best thresholds."""
    if thresholds is None: thresholds = np.linspace(0.01, 0.99, 99)
    y_pos = (np.asarray(y_true) == pos_class).astype(int)
    rows = []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_pos, y_pred, labels=[0,1]).ravel()
        prec = precision_score(y_pos, y_pred, zero_division=0)
        rec  = recall_score(y_pos, y_pred)
        f1   = f1_score(y_pos, y_pred)
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        bal  = balanced_accuracy_score(y_pos, y_pred)
        j    = rec + spec - 1.0
        rows.append({"threshold": float(t), "precision": float(prec), "recall": float(rec),
                     "f1": float(f1), "specificity": float(spec),
                     "balanced_accuracy": float(bal), "youden_j": float(j)})
    df = pd.DataFrame(rows)
    t_f1 = float(df.loc[df["f1"].idxmax(), "threshold"]) if len(df) else 0.5
    t_j  = float(df.loc[df["youden_j"].idxmax(), "threshold"]) if len(df) else 0.5
    return df, t_f1, t_j

# ---------------- Model: Residual MLP (multiclass) ----------------
class ResidualBlock(nn.Module):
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
        r = x
        z = self.fc1(x); z = self.bn1(z); z = self.act1(z); z = self.drop1(z)
        z = self.fc2(z); z = self.bn2(z)
        z = z + self.proj(r)
        z = self.final_act(z); z = self.drop_out(z)
        return z

class MLPNetMulti(nn.Module):
    def __init__(self, in_dim: int, out_classes=3, hidden=(256,128,64),
                 p_drop=0.2, activation="relu", use_batchnorm=True, use_residual=True):
        super().__init__()
        Act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []; prev = in_dim
        if use_residual:
            for h in hidden:
                layers.append(ResidualBlock(prev, h, p_drop, activation, use_batchnorm))
                prev = h
        else:
            for h in hidden:
                layers += [nn.Linear(prev, h),
                           (nn.BatchNorm1d(h) if use_batchnorm else nn.Identity()),
                           (Act(inplace=True) if activation == "relu" else Act()),
                           nn.Dropout(p_drop)]
                prev = h
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, out_classes)
    def forward(self, x):
        return self.head(self.backbone(x))

# ---------------- Inference & FI ----------------
@torch.no_grad()
def infer_probs_mc(model, loader, device):
    model.eval()
    outs, labs = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).float()
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        outs.append(probs); labs.append(yb.numpy())
    return np.concatenate(outs), np.concatenate(labs)

def permutation_importance_multiclass_ovr_auc(model, X_test_np, y_test, device, repeats=3):
    """Permutation FI: drop in AUC_ovr averaged across classes."""
    with torch.no_grad():
        base_probs = []
        bs = 65536
        for i in range(0, len(X_test_np), bs):
            xb = torch.from_numpy(X_test_np[i:i+bs]).to(device).float()
            base_probs.append(torch.softmax(model(xb), dim=-1).detach().cpu().numpy())
        base_probs = np.concatenate(base_probs)
    try:
        base_auc = roc_auc_score(y_test, base_probs, multi_class="ovr")
    except Exception:
        base_auc = np.nan

    rng = np.random.default_rng(123)
    F = X_test_np.shape[1]
    importances = np.zeros(F, dtype=float)
    for j in range(F):
        drops = []
        for _ in range(repeats):
            Xp = X_test_np.copy()
            rng.shuffle(Xp[:, j])
            with torch.no_grad():
                probs = []
                for i in range(0, len(Xp), 65536):
                    xb = torch.from_numpy(Xp[i:i+65536]).to(device).float()
                    probs.append(torch.softmax(model(xb), dim=-1).detach().cpu().numpy())
                probs = np.concatenate(probs)
            try:
                auc = roc_auc_score(y_test, probs, multi_class="ovr")
            except Exception:
                auc = np.nan
            drops.append(base_auc - auc if (not np.isnan(base_auc) and not np.isnan(auc)) else 0.0)
        importances[j] = float(np.mean(drops))
    return importances

def write_feature_importance(rdir: Path, feature_names, importances, title: str):
    df_fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    df_fi.to_csv(rdir / "feature_importance.csv", index=False)
    top = min(40, len(df_fi))
    fig_h = max(4.0, 0.32 * top)
    fig, ax = plt.subplots(figsize=(8, fig_h))
    ax.barh(df_fi["feature"].head(top)[::-1], df_fi["importance"].head(top)[::-1])
    ax.set_title(title); ax.set_xlabel("Importance (perm ΔAUC_ovr)")
    fig.tight_layout(); fig.savefig(rdir / "feature_importance.png", dpi=200); plt.close(fig)

# ---------------- Plots & legacy ----------------
def write_legacy_and_plots_multiclass(name, y_true, y_pred, prob_mat, rdir: Path, ece_bins: int):
    # legacy metrics.json + classification_report.txt
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro")
    f1m = f1_score(y_true, y_pred, average="macro")
    try: auc = roc_auc_score(y_true, prob_mat, multi_class="ovr")
    except Exception: auc = None
    legacy = {
        "model": name,
        "samples_evaluated": int(len(y_true)),
        "accuracy": round(float(acc), 6),
        "precision_macro": round(float(prec), 6),
        "recall_macro": round(float(rec), 6),
        "f1_macro": round(float(f1m), 6),
        "auc_ovr": (round(float(auc), 6) if auc is not None else None),
        "timestamp": now_utc(),
    }
    save_json(legacy, rdir / "metrics.json")
    save_text(classification_report(y_true, y_pred, digits=4), rdir / "classification_report.txt")

    # confusion JSON + PNG
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    save_json({"labels":[0,1,2], "matrix": cm.tolist()}, rdir / "confusion_matrix.json")
    fig, ax = plt.subplots(figsize=(6,5.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=[0,1,2], ax=ax)
    ax.set_title(f"Confusion Matrix: {name}"); fig.tight_layout()
    fig.savefig(rdir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # ROC OvR (all classes one plot)
    try:
        y_bin = label_binarize(y_true, classes=[0,1,2])
        fig, ax = plt.subplots(figsize=(7,5.5))
        for i, cls in enumerate([0,1,2]):
            RocCurveDisplay.from_predictions(y_bin[:, i], prob_mat[:, i], name=f"class {cls}", ax=ax)
        ax.plot([0,1],[0,1], linestyle="--", linewidth=1)
        ax.set_title(f"ROC (OvR): {name}"); fig.tight_layout()
        fig.savefig(rdir / "roc_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # PR OvR
    try:
        y_bin = label_binarize(y_true, classes=[0,1,2])
        fig, ax = plt.subplots(figsize=(7,5.5))
        for i, cls in enumerate([0,1,2]):
            PrecisionRecallDisplay.from_predictions(y_bin[:, i], prob_mat[:, i], name=f"class {cls}", ax=ax)
        ax.set_title(f"Precision-Recall (OvR): {name}"); fig.tight_layout()
        fig.savefig(rdir / "pr_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # Calibration (per-class on same axes)
    try:
        y_bin = label_binarize(y_true, classes=[0,1,2])
        fig, ax = plt.subplots(figsize=(7,5.5))
        ax.plot([0,1],[0,1], linestyle="--", linewidth=1)
        from sklearn.calibration import CalibrationDisplay
        for i, cls in enumerate([0,1,2]):
            disp = CalibrationDisplay.from_predictions(y_bin[:, i], prob_mat[:, i], n_bins=15, ax=ax)
            if hasattr(disp, "line_"): disp.line_.set_label(f"class {cls}")
        ax.set_title(f"Calibration (OvR): {name}")
        ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction of Positives")
        ax.legend()
        fig.tight_layout(); fig.savefig(rdir / "calibration.png", dpi=200); plt.close(fig)
        save_text(
            f"Brier (multiclass): {brier_multiclass(y_true, prob_mat):.6f}\n"
            f"ECE macro (bins=15): {ece_multiclass_macro(y_true, prob_mat, 15):.6f}\n"
            f"LogLoss (CE): {log_loss(y_true, prob_mat, labels=[0,1,2]):.6f}\n",
            rdir / "calibration_stats.txt"
        )
    except Exception:
        pass

# ---------------- Spec & params ----------------
def model_num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def summarize_and_save_model_spec(name: str, model: nn.Module, cfg: dict, feature_cols, outdir: Path):
    spec = {
        "model": name,
        "in_dim": len(feature_cols),
        "hidden": list(cfg["hidden_dims"]),
        "dropout": float(cfg["dropout"]),
        "activation": cfg["activation"],
        "use_batchnorm": bool(cfg["use_batchnorm"]),
        "use_residual": bool(cfg["use_residual"]),
        "optimizer": "adamw",
        "lr": float(cfg["lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "scheduler": "plateau",
        "scheduler_params": {
            "factor": cfg["plateau_factor"],
            "patience": cfg["plateau_patience"],
            "min_lr": cfg["plateau_min_lr"],
        },
        "batch_size": int(cfg["batch_gpu"] if torch.cuda.is_available() else cfg["batch_cpu"]),
        "epochs": int(cfg["epochs"]),
        "random_state": int(cfg["seed"]),
        "parameters": int(model_num_params(model)),
        "timestamp": now_utc(),
        "feature_columns": feature_cols,
        "classes": [0,1,2],
    }
    save_json(spec, outdir / "model_spec.json")
    print(f"[MODEL] {name} | params={spec['parameters']} | hidden={spec['hidden']} "
          f"| residual={spec['use_residual']} | act={spec['activation']} | bn={spec['use_batchnorm']}")

# ---------------- DataLoader (Py3.13-safe) ----------------
def make_loader(X_np, y_np, batch_size: int, shuffle: bool, device, workers: int, pin_mem: bool):
    Xc = np.ascontiguousarray(X_np, dtype=np.float32)
    yc = np.ascontiguousarray(y_np, dtype=np.int64)
    ds = TensorDataset(torch.from_numpy(Xc), torch.from_numpy(yc))
    dl_kwargs = dict(
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(max(0, workers)),
        pin_memory=bool(pin_mem and device.type == "cuda"),
    )
    if dl_kwargs["num_workers"] > 0:
        dl_kwargs["persistent_workers"] = True
    return DataLoader(ds, **dl_kwargs)

# ---------------- Training ----------------
def train_mlp(name, model, train_loader, val_loader, test_loader, device,
              out_mdir: Path, out_rdir: Path, feature_names, cfg):
    ensure_dir(out_mdir); ensure_dir(out_rdir)

    # Class weights for CE
    y_tr = train_loader.dataset.tensors[1].cpu().numpy()
    classes = np.unique(y_tr)
    cls_w = compute_class_weight("balanced", classes=classes, y=y_tr)
    weight = torch.tensor(cls_w, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=float(cfg["plateau_factor"]),
        patience=int(cfg["plateau_patience"]), threshold=float(cfg["min_delta"]),
        min_lr=float(cfg["plateau_min_lr"])
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))

    best_score, noimp, best_state = -np.inf, 0, None
    for ep in range(1, int(cfg["epochs"])+1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True).long()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            epoch_loss += loss.item() * xb.size(0)

        # Validate on macro-F1
        val_probs, val_y = infer_probs_mc(model, val_loader, device)
        val_pred = val_probs.argmax(axis=1)
        val_f1 = f1_score(val_y, val_pred, average="macro")
        scheduler.step(val_f1)

        improved = (val_f1 > best_score + float(cfg["min_delta"]))
        print(f"[{name}] Epoch {ep:03d}/{cfg['epochs']}  "
              f"train_loss={epoch_loss/len(train_loader.dataset):.6f}  val_f1={val_f1:.6f}  lr={opt.param_groups[0]['lr']:.3g}")
        if improved:
            best_score = val_f1; noimp = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            noimp += 1
            if noimp >= int(cfg["patience"]):
                print(f"[{name}] Early stopping at epoch {ep}. Best val macro-F1={best_score:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(best_state, out_mdir / "model.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Per-split probs/preds
    tr_p, tr_y = infer_probs_mc(model, train_loader, device); tr_hat = tr_p.argmax(axis=1)
    va_p, va_y = infer_probs_mc(model, val_loader,   device); va_hat = va_p.argmax(axis=1)
    te_p, te_y = infer_probs_mc(model, test_loader,  device); te_hat = te_p.argmax(axis=1)

    # Metrics JSONs
    for split, y, yhat, p in [("train", tr_y, tr_hat, tr_p),
                              ("val",   va_y, va_hat, va_p),
                              ("test",  te_y, te_hat, te_p)]:
        m = rich_metrics_multiclass(y, yhat, p, classes=(0,1,2), ece_bins=15)
        save_json(m, out_rdir / f"metrics_{split}.json")

    # Legacy + plots
    write_legacy_and_plots_multiclass(name, te_y, te_hat, te_p, out_rdir, ece_bins=15)

    # Threshold sweeps per class on VAL → apply to TEST
    for c in (0,1,2):
        sweep_df, t_f1, t_j = sweep_thresholds_ovr(va_y, va_p[:, c], pos_class=c)
        sweep_df.to_csv(out_rdir / f"thresholds_val_class_{c}.csv", index=False)

        y_bin = (te_y == c).astype(int)
        yhat_opt = (te_p[:, c] >= t_f1).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_bin, yhat_opt, labels=[0,1]).ravel()
        try:
            auc = roc_auc_score(y_bin, te_p[:, c]); ap = average_precision_score(y_bin, te_p[:, c])
        except Exception:
            auc, ap = None, None
        save_json({
            "class": c,
            "threshold_used": float(t_f1),
            "precision": float(precision_score(y_bin, yhat_opt, zero_division=0)),
            "recall": float(recall_score(y_bin, yhat_opt)),
            "f1": float(f1_score(y_bin, yhat_opt)),
            "specificity": float(tn / (tn + fp) if (tn + fp) else 0.0),
            "balanced_accuracy": float(balanced_accuracy_score(y_bin, yhat_opt)),
            "auc_roc_ovr": (float(auc) if auc is not None else None),
            "ap_pr": (float(ap) if ap is not None else None),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        }, out_rdir / f"metrics_test_at_opt_threshold_class_{c}.json")

    # Generalization gaps
    mt = json.loads((out_rdir / "metrics_train.json").read_text())
    mv = json.loads((out_rdir / "metrics_val.json").read_text())
    mte= json.loads((out_rdir / "metrics_test.json").read_text())
    gaps = {
        "acc_gap_train_val": float(mt["accuracy"] - mv["accuracy"]),
        "acc_gap_train_test": float(mt["accuracy"] - mte["accuracy"]),
        "auc_ovr_gap_train_val": (float(mt["auc_ovr"] - mv["auc_ovr"]) if (mt["auc_ovr"] is not None and mv["auc_ovr"] is not None) else None),
        "auc_ovr_gap_train_test": (float(mt["auc_ovr"] - mte["auc_ovr"]) if (mt["auc_ovr"] is not None and mte["auc_ovr"] is not None) else None),
    }
    save_json(gaps, out_rdir / "generalization_gap.json")

    # Permutation FI for DL (ΔAUC_ovr)
    try:
        X_te_np = test_loader.dataset.tensors[0].numpy()
        fi_vec = permutation_importance_multiclass_ovr_auc(model, X_te_np, te_y, device, repeats=3)
        write_feature_importance(out_rdir, feature_names, fi_vec,
                                 title=f"Feature Importances (perm ΔAUC_ovr): {name}")
        fi_map = {fn: float(v) for fn, v in zip(feature_names, fi_vec)}
    except Exception:
        fi_vec = np.zeros(len(feature_names), dtype=float)
        fi_map = {fn: 0.0 for fn in feature_names}
    save_json({"feature_importance_perm_auc_ovr": fi_map}, out_rdir / "other_metrics.json")

# ---------------- CLI ----------------
def build_arg_parser():
    p = argparse.ArgumentParser(description="MLP-only multiclass trainer with DL-style diagnostics.")
    p.add_argument("--data", default=CONFIG["data"])
    p.add_argument("--label-col", default=CONFIG["label_col"])
    p.add_argument("--models-dir", default=CONFIG["models_dir"])
    p.add_argument("--results-dir", default=CONFIG["results_dir"])

    p.add_argument("--seed", type=int, default=CONFIG["seed"])
    p.add_argument("--train-ratio", type=float, default=CONFIG["train_ratio"])
    p.add_argument("--val-ratio", type=float, default=CONFIG["val_ratio"])
    p.add_argument("--test-ratio", type=float, default=CONFIG["test_ratio"])

    # Dataloader/system
    p.add_argument("--dl-workers", type=int, default=CONFIG["dl_workers"])
    p.add_argument("--no-pin-memory", action="store_true")

    # Training
    p.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    p.add_argument("--batch-gpu", type=int, default=CONFIG["batch_gpu"])
    p.add_argument("--batch-cpu", type=int, default=CONFIG["batch_cpu"])
    p.add_argument("--patience", type=int, default=CONFIG["patience"])
    p.add_argument("--min-delta", type=float, default=CONFIG["min_delta"])
    p.add_argument("--lr", type=float, default=CONFIG["lr"])
    p.add_argument("--weight-decay", type=float, default=CONFIG["weight_decay"])
    p.add_argument("--plateau-factor", type=float, default=CONFIG["plateau_factor"])
    p.add_argument("--plateau-patience", type=int, default=CONFIG["plateau_patience"])
    p.add_argument("--plateau-min-lr", type=float, default=CONFIG["plateau_min_lr"])

    # MLP hyperparameters
    p.add_argument("--hidden-dims", type=str, default=" ".join(map(str, CONFIG["hidden_dims"])),
                   help='Hidden sizes, space or comma separated, e.g. "512 512 256 256 128"')
    p.add_argument("--dropout", type=float, default=CONFIG["dropout"])
    p.add_argument("--activation", type=str, choices=["relu","gelu","silu"], default=CONFIG["activation"])
    p.add_argument("--no-batchnorm", dest="use_batchnorm", action="store_false")
    p.set_defaults(use_batchnorm=CONFIG["use_batchnorm"])
    p.add_argument("--no-residual", dest="use_residual", action="store_false")
    p.set_defaults(use_residual=CONFIG["use_residual"])
    return p

def apply_args_to_config(cfg, args):
    d = vars(args)
    cfg.update(d)
    cfg["pin_memory"] = (not d.get("no_pin_memory", False))
    parsed = parse_hidden(d.get("hidden_dims", ""))
    cfg["hidden_dims"] = parsed or cfg["hidden_dims"]
    return cfg

# ---------------- Main ----------------
def main():
    # CUDA hygiene
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    args = build_arg_parser().parse_args()
    cfg = apply_args_to_config(CONFIG.copy(), args)

    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Paths
    data_csv = Path(cfg["data"]); assert data_csv.exists(), f"Data CSV not found: {data_csv}"
    models_root = ensure_dir(Path(cfg["models_dir"]))
    results_root = ensure_dir(Path(cfg["results_dir"]))
    global_m = ensure_dir(models_root / "_global")
    global_r = ensure_dir(results_root / "_global")

    # ===== Load data =====
    df = pd.read_csv(data_csv)
    assert cfg["label_col"] in df.columns, f"Missing label column: {cfg['label_col']}"

    # Numeric-only features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    assert cfg["label_col"] in numeric_cols, f"Label column '{cfg['label_col']}' must be numeric."
    feature_cols = [c for c in numeric_cols if c != cfg["label_col"]]

    y_all = df[cfg["label_col"]].to_numpy(dtype=np.int64)
    uniq = set(np.unique(y_all).tolist())
    assert uniq <= {0,1,2}, f"Expected labels in {{0,1,2}}, got: {sorted(uniq)}"
    n_classes = 3

    # ===== Shared split (then scale TRAIN only) =====
    rs = int(cfg["seed"])
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx_all, y_all, test_size=(1.0 - cfg["train_ratio"]), random_state=rs, stratify=y_all
    )
    idx_val, idx_te, y_val, y_te = train_test_split(
        idx_tmp, y_tmp,
        test_size=(cfg["test_ratio"]/(cfg["val_ratio"]+cfg["test_ratio"])),
        random_state=rs, stratify=y_tmp
    )
    save_json({"train_idx": idx_tr.tolist(), "val_idx": idx_val.tolist(), "test_idx": idx_te.tolist()},
              global_m / "split_indices.json")

    # Raw arrays for drift (pre-scale)
    X_raw_all = df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    X_tr_raw, X_val_raw, X_te_raw = X_raw_all[idx_tr], X_raw_all[idx_val], X_raw_all[idx_te]

    # Train-only scaler
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw); X_val = scaler.transform(X_val_raw); X_te = scaler.transform(X_te_raw)
    joblib.dump(scaler, global_m / "scaler.joblib")
    save_json({"feature_columns": feature_cols}, global_m / "feature_columns.json")
    save_json({"shapes": {
        "train": [int(X_tr.shape[0]), int(X_tr.shape[1])],
        "val":   [int(X_val.shape[0]), int(X_val.shape[1])],
        "test":  [int(X_te.shape[0]),  int(X_te.shape[1])] },
        "timestamp": now_utc()}, global_m / "split_info.json")

    # ===== Global diagnostics =====
    save_json(data_quality_report(df[feature_cols + [cfg["label_col"]]], cfg["label_col"]), global_r / "data_quality.json")
    ddf = drift_report(X_tr_raw, X_te_raw, np.array(feature_cols), bins=10)
    ddf.to_csv(global_r / "drift_report.csv", index=False)
    save_json({
        "top_by_psi": ddf.head(20).to_dict(orient="records"),
        "psi_guidance": "PSI <0.1 stable; 0.1–0.25 moderate; >0.25 major shift",
        "ks_guidance":  "KS <0.1 small; 0.1–0.2 moderate; >0.2 large"
    }, global_r / "drift_report.json")

    iso = IsolationForest(n_estimators=200, random_state=rs, contamination=0.02).fit(X_tr)
    def outlier_frac(Xp): return float(np.mean(iso.predict(Xp) == -1))
    save_json({
        "contamination_cfg": 0.02,
        "train_flagged_fraction": outlier_frac(X_tr),
        "val_flagged_fraction": outlier_frac(X_val),
        "test_flagged_fraction": outlier_frac(X_te)
    }, global_r / "outliers.json")

    cls_w = compute_class_weight("balanced", classes=np.array([0,1,2]), y=y_tr)
    save_json({"class_weights_(0,1,2)": [float(x) for x in cls_w]}, global_r / "class_weights.json")

    # ===== DataLoaders =====
    bs = int(cfg["batch_gpu"] if device.type == "cuda" else cfg["batch_cpu"])
    workers = int(cfg["dl_workers"])
    pin_mem = bool(cfg["pin_memory"])

    tr_loader = make_loader(X_tr, y_tr, bs, True,  device, workers, pin_mem)
    val_loader= make_loader(X_val, y_val, bs, False, device, workers, pin_mem)
    te_loader = make_loader(X_te,  y_te,  bs, False, device, workers, pin_mem)

    # ===== Build & persist model spec =====
    name = "DL-MLP"
    mdir = ensure_dir(models_root / name.replace(" ", "_"))
    rdir = ensure_dir(results_root / name.replace(" ", "_"))

    model = MLPNetMulti(
        in_dim=X_tr.shape[1], out_classes=n_classes,
        hidden=tuple(cfg["hidden_dims"]), p_drop=float(cfg["dropout"]),
        activation=cfg["activation"], use_batchnorm=bool(cfg["use_batchnorm"]),
        use_residual=bool(cfg["use_residual"])
    ).to(device)

    summarize_and_save_model_spec(name, model, cfg, feature_cols, rdir)

    # ===== Train & evaluate =====
    train_mlp(name, model, tr_loader, val_loader, te_loader, device, mdir, rdir, feature_cols, cfg)

    print("\n[DONE] MLP trained with upgraded multiclass outputs.")
    print(f"  Models : {models_root}")
    print(f"  Results: {results_root}")

if __name__ == "__main__":
    main()
