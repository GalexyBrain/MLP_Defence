#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TabKANet trainer for binary tabular classification (Python 3.10+).

Faithful to TabKANet's design:
- KAN-based Numerical Embedding Module (one KAN per numeric feature)
- Token stack (numeric tokens + optional categorical tokens) + [CLS]
- Transformer encoder over tokens
- CLS head → binary logit

Artifacts (aligned with your MLP script):
- Train-only scaler + shared 70/10/20 stratified indices (models/_global_dl)
- Global diagnostics: data_quality.json, drift_report.csv/json, outliers.json,
  label_stats.json, class_weights.json
- Per-model: metrics_train.json, metrics_val.json, metrics_test.json,
  thresholds_val.csv, metrics_test_at_opt_threshold.json,
  confusion_matrix.json/.png, roc_curve.png, pr_curve.png,
  calibration.png + calibration_stats.txt, legacy metrics.json, classification_report.txt
- Generalization gaps (train↔val/test) for accuracy & AUC
- Permutation feature_importance.csv/.png (ΔAUC per original numeric feature)
- Model spec & summary (results/TabKANet/model_spec.json), state_dict (models/TabKANet/model.pt)

References:
- TabKANet (KAN numerical embedding + Transformer): arXiv 2409.08806 & GitHub. 
- KAN layers via pykan (KindXiaoming/pykan); call .speed() for fast numeric training.

Author: You.
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import os, gc, json, math, warnings, argparse, random
from dataclasses import asdict, dataclass
from typing import List, Tuple, Dict, Optional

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
    classification_report, PrecisionRecallDisplay, RocCurveDisplay
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import IsolationForest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# --- Optional CUDA hygiene
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ===================== Config =====================
CONFIG = {
    # Data
    "dataset_csv": "features_extracted.csv",
    "label_col": "label",

    # Paths
    "models_dir": "models",
    "results_dir": "results_tabkanet_training",
    "random_state": 42,

    # Split
    "train_ratio": 0.70,
    "val_ratio":   0.10,
    "test_ratio":  0.20,

    # Training
    "epochs": 100,
    "lr": 2e-4,
    "weight_decay": 1e-5,
    "patience": 12,
    "min_delta_auc": 1e-4,

    # Batch sizes
    "batch_size_gpu": 4096,
    "batch_size_cpu": 4096,
    "grad_accum": 1,

    # Diagnostics
    "drift_bins": 10,
    "ece_bins": 15,
    "isoforest_contamination": 0.02,

    # Permutation importance (ΔAUC)
    "perm_importance_repeats": 3,

    # =================== TabKANet hyperparams ===================
    # KAN numerical embedding per numeric feature: 1 → kan_hidden → emb_dim
    "kan_grid": 7,         # spline grid size
    "kan_k": 3,            # spline order
    "kan_hidden": 32,      # hidden width in KAN( [1, kan_hidden, emb_dim] )
    "num_emb_dim": 64,     # embedding dim produced per numeric feature
    "num_layernorm": True, # LayerNorm after KAN

    # Optional categorical handling (hash trick)
    "use_categorical": False,
    "cat_hash_bins": 100_000,  # hashing buckets per categorical column
    "cat_emb_dim": 16,         # embedding per categorical column
    "cat_dropout": 0.0,

    # Token mixing via Transformer
    "n_transformer_layers": 2,
    "n_heads": 4,
    "ffn_mult": 4,             # feedforward dim = ffn_mult * model_dim
    "attn_dropout": 0.1,
    "ffn_dropout": 0.1,
    "pre_ln": True,            # Pre-LN Transformer
    "cls_dropout": 0.1,

    # Optimizer/Scheduler
    "optimizer": "adamw",      # adam|adamw
    "use_scheduler": True,
    "scheduler": "plateau",    # cosine|step|plateau
    "scheduler_step_size": 5,
    "scheduler_gamma": 0.5,
    "plateau_factor": 0.5,
    "plateau_patience": 2,
    "plateau_threshold": 1e-3,
    "plateau_cooldown": 0,
    "plateau_min_lr": 1e-6,
    "plateau_eps": 1e-08,
}

# ===================== Utilities =====================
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

def parse_int_list(s: str) -> List[int]:
    if s.strip() == "": return []
    parts = [p for chunk in s.replace(",", " ").split() for p in [chunk] if p]
    return [int(x) for x in parts]

def current_lr(optimizer):
    return float(optimizer.param_groups[0]["lr"])

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ---- Metrics & diagnostics ----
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
    from sklearn.metrics import balanced_accuracy_score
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
        "non_numeric_detected": non_numeric,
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

# ===================== KAN-based numeric embedding =====================
try:
    from kan import KAN
except Exception as e:
    raise SystemExit(
        "pykan is required. Install via: pip install pykan\n"
        f"Import error: {e}"
    )

class KANEncoder1D(nn.Module):
    """
    Wraps a pykan.KAN mapping 1 -> emb_dim per numeric feature.
    width = [1, kan_hidden, emb_dim]; grid, k as config; .speed() for fast branch.
    """
    def __init__(self, emb_dim: int, kan_hidden: int, grid: int, k: int, use_ln: bool = True):
        super().__init__()
        self.kan = KAN(width=[1, kan_hidden, emb_dim], grid=grid, k=k)
        # Disable symbolic branch for speed (recommended by pykan docs)
        try:
            self.kan.speed()
        except Exception:
            pass
        self.ln = nn.LayerNorm(emb_dim) if use_ln else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,) numeric column
        if x.dim() == 1:
            x = x.unsqueeze(1)  # (B,1)
        y = self.kan(x)        # (B, emb_dim)
        return self.ln(y)

# ===================== Categorical hashing embed (optional) =====================
class CatHashEmbedding(nn.Module):
    """
    Hash-trick embedding per categorical column into cat_emb_dim.
    Uses independent Embedding for each categorical column with fixed bucket size.
    """
    def __init__(self, n_cols: int, n_buckets: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.n_cols = n_cols
        self.embs = nn.ModuleList([nn.Embedding(n_buckets, emb_dim) for _ in range(n_cols)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x_int: torch.Tensor) -> torch.Tensor:
        # x_int: (B, C) integer hashed IDs per categorical column
        outs = []
        for j, emb in enumerate(self.embs):
            tok = emb(x_int[:, j])  # (B, emb_dim)
            outs.append(tok)
        out = torch.stack(outs, dim=1) if outs else x_int.new_zeros((x_int.size(0), 0, 1))
        return self.drop(out)  # (B, C, emb_dim)

# ===================== Transformer encoder (Pre-LN) =====================
class TransformerEncoder(nn.Module):
    def __init__(self, model_dim: int, n_layers: int, n_heads: int, ffn_mult: int,
                 attn_drop: float, ffn_drop: float, pre_ln: bool = True):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=n_heads,
            dim_feedforward=model_dim * ffn_mult,
            dropout=attn_drop,
            batch_first=True,
            activation="gelu",
            norm_first=pre_ln
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ffn_drop = nn.Dropout(ffn_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        z = self.encoder(x)     # (B, T, D)
        return self.ffn_drop(z)

# ===================== TabKANet model =====================
class TabKANet(nn.Module):
    """
    Numeric features: one KANEncoder1D per numeric column -> tokens (B, N_num, num_emb_dim)
    Optional categorical features: CatHashEmbedding -> tokens (B, N_cat, cat_emb_dim)
    Tokens projected to common D, concatenated, prepend [CLS], add column-id embeddings,
    Transformer encoder, CLS head.
    """
    def __init__(self, n_num: int, n_cat: int, cfg: dict):
        super().__init__()
        self.n_num = n_num
        self.n_cat = n_cat

        # Token dims
        num_emb_dim = int(cfg["num_emb_dim"])
        cat_emb_dim = int(cfg["cat_emb_dim"])
        self.model_dim = max(num_emb_dim, cat_emb_dim) if n_cat > 0 else num_emb_dim

        # Numeric encoders (KAN per column)
        self.num_encoders = nn.ModuleList([
            KANEncoder1D(emb_dim=num_emb_dim,
                         kan_hidden=int(cfg["kan_hidden"]),
                         grid=int(cfg["kan_grid"]),
                         k=int(cfg["kan_k"]),
                         use_ln=bool(cfg["num_layernorm"]))
            for _ in range(n_num)
        ])

        # Categorical encoders (hash-trick)
        if n_cat > 0:
            self.cat_hash_bins = int(cfg["cat_hash_bins"])
            self.cat_embed = CatHashEmbedding(n_cols=n_cat,
                                              n_buckets=self.cat_hash_bins,
                                              emb_dim=cat_emb_dim,
                                              dropout=float(cfg["cat_dropout"]))
        else:
            self.cat_embed = None
            self.cat_hash_bins = 0

        # Project tokens to common model_dim if needed
        self.num_proj = (nn.Identity() if num_emb_dim == self.model_dim
                         else nn.Linear(num_emb_dim, self.model_dim))
        self.cat_proj = (nn.Identity() if (n_cat == 0 or cat_emb_dim == self.model_dim)
                         else nn.Linear(cat_emb_dim, self.model_dim))

        # Column (feature-id) embeddings for numeric and categorical tokens
        self.num_col_emb = nn.Embedding(n_num if n_num > 0 else 1, self.model_dim)
        self.cat_col_emb = nn.Embedding(n_cat if n_cat > 0 else 1, self.model_dim) if n_cat > 0 else None

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.model_dim))
        nn.init.normal_(self.cls_token, std=0.02)

        # Transformer encoder
        self.encoder = TransformerEncoder(
            model_dim=self.model_dim,
            n_layers=int(cfg["n_transformer_layers"]),
            n_heads=int(cfg["n_heads"]),
            ffn_mult=int(cfg["ffn_mult"]),
            attn_drop=float(cfg["attn_dropout"]),
            ffn_drop=float(cfg["ffn_dropout"]),
            pre_ln=bool(cfg["pre_ln"])
        )

        self.cls_drop = nn.Dropout(float(cfg["cls_dropout"]))
        self.head = nn.Linear(self.model_dim, 1)

    def forward(self, x_num: torch.Tensor, x_cat_h: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_num: (B, N_num) float32
        x_cat_h: (B, N_cat) int64 hashed ids (optional)
        returns logits: (B,)
        """
        B = x_num.size(0)
        tokens = []

        # Numeric tokens
        if self.n_num > 0:
            num_tok_list = []
            for j, enc in enumerate(self.num_encoders):
                num_tok = enc(x_num[:, j])  # (B, num_emb_dim)
                num_tok_list.append(self.num_proj(num_tok))
            num_tokens = torch.stack(num_tok_list, dim=1)  # (B, N_num, D)
            # add feature-id embeddings
            num_ids = torch.arange(self.n_num, device=x_num.device).unsqueeze(0).expand(B, -1)  # (B,N_num)
            num_tokens = num_tokens + self.num_col_emb(num_ids)  # (B, N_num, D)
            tokens.append(num_tokens)

        # Categorical tokens
        if self.n_cat > 0 and x_cat_h is not None:
            cat_tokens = self.cat_embed(x_cat_h)  # (B, N_cat, cat_emb_dim)
            cat_tokens = self.cat_proj(cat_tokens)  # (B, N_cat, D)
            cat_ids = torch.arange(self.n_cat, device=x_num.device).unsqueeze(0).expand(B, -1)
            cat_tokens = cat_tokens + self.cat_col_emb(cat_ids)
            tokens.append(cat_tokens)

        # Concat + CLS
        if len(tokens) > 0:
            x = torch.cat(tokens, dim=1)  # (B, T, D)
        else:
            # Should not happen, but guard
            x = x_num.new_zeros((B, 0, self.model_dim))

        cls = self.cls_token.expand(B, -1, -1)  # (B,1,D)
        x = torch.cat([cls, x], dim=1)          # (B, 1+T, D)

        z = self.encoder(x)                     # (B, 1+T, D)
        cls_out = z[:, 0, :]                    # (B, D)
        logits = self.head(self.cls_drop(cls_out)).squeeze(-1) # (B,)
        return logits

# ===================== Optim & sched =====================
def build_optimizer(params, cfg):
    name = (cfg.get("optimizer") or "adamw").lower()
    if name == "adam":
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
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs"]))

# ===================== Training helpers =====================
@torch.no_grad()
def infer_proba(model, loader, device):
    model.eval()
    sig = nn.Sigmoid()
    outs, labs = [], []
    for batch in loader:
        if len(batch) == 3:
            xb_num, xb_cat, yb = batch
            xb_cat = xb_cat.to(device, non_blocking=True).long()
        else:
            xb_num, yb = batch
            xb_cat = None
        xb_num = xb_num.to(device, non_blocking=True).float()
        logits = model(xb_num, xb_cat)
        probs = sig(logits).detach().cpu().numpy()
        outs.append(probs); labs.append(yb.numpy())
    return np.concatenate(outs), np.concatenate(labs)

def train_one(model, train_loader, val_loader, device, cfg):
    # class imbalance → pos_weight
    if isinstance(train_loader.dataset, TensorDataset):
        y_tr = train_loader.dataset.tensors[-1].cpu().numpy()
    else:
        y_tr = train_loader.dataset.y
    pos = int((y_tr == 1).sum()); neg = int((y_tr == 0).sum())
    pos_weight = torch.tensor([neg / max(1, pos)], device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = build_optimizer(model.parameters(), cfg)
    sched = build_scheduler(opt, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_auc, no_improve, best_state = -1.0, 0, None
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        step = 0
        for batch in train_loader:
            if len(batch) == 3:
                xb_num, xb_cat, yb = batch
                xb_cat = xb_cat.to(device, non_blocking=True).long()
            else:
                xb_num, yb = batch
                xb_cat = None
            xb_num = xb_num.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True).float()

            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
                logits = model(xb_num, xb_cat)
                raw_loss = criterion(logits, yb)
                loss = raw_loss / max(1, int(cfg["grad_accum"]))

            scaler.scale(loss).backward()
            step += 1
            if step % max(1, int(cfg["grad_accum"])) == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running += raw_loss.item() * xb_num.size(0)

        if step % max(1, int(cfg["grad_accum"])) != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

        # Validation AUC
        with torch.no_grad():
            val_probs, val_y = infer_proba(model, val_loader, device)
            try: val_auc = roc_auc_score(val_y, val_probs)
            except Exception: val_auc = float("nan")

        # schedulers
        if sched is not None:
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(val_auc)
            else:
                try: sched.step()
                except Exception: pass

        print(f"[TabKANet] Epoch {epoch:02d}/{cfg['epochs']}  "
              f"loss={running/len(train_loader.dataset):.6f}  val_auc={val_auc:.6f}  lr={current_lr(opt):.6g}")

        improved = (not math.isnan(val_auc)) and (val_auc > best_auc + float(cfg["min_delta_auc"]))
        if improved:
            best_auc = val_auc; no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= int(cfg["patience"]):
                print(f"[TabKANet] Early stopping. Best val AUC={best_auc:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_state

def write_legacy_and_plots(name, y_true, y_pred, y_score, rdir: Path, ece_bins: int):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred); f1 = f1_score(y_true, y_pred)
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

# ===================== CLI =====================
def build_arg_parser():
    p = argparse.ArgumentParser(description="TabKANet trainer (binary classification).")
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
    p.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    p.add_argument("--lr", type=float, default=CONFIG["lr"])
    p.add_argument("--weight-decay", type=float, default=CONFIG["weight_decay"])
    p.add_argument("--patience", type=int, default=CONFIG["patience"])
    p.add_argument("--min-delta-auc", type=float, default=CONFIG["min_delta_auc"])
    p.add_argument("--batch-size-gpu", dest="batch_size_gpu", type=int, default=CONFIG["batch_size_gpu"])
    p.add_argument("--batch-size-cpu", dest="batch_size_cpu", type=int, default=CONFIG["batch_size_cpu"])
    p.add_argument("--grad-accum", dest="grad_accum", type=int, default=CONFIG["grad_accum"])
    # Diagnostics
    p.add_argument("--drift-bins", type=int, default=CONFIG["drift_bins"])
    p.add_argument("--ece-bins", type=int, default=CONFIG["ece_bins"])
    p.add_argument("--isoforest-contamination", type=float, default=CONFIG["isoforest_contamination"])
    p.add_argument("--perm-importance-repeats", type=int, default=CONFIG["perm_importance_repeats"])
    # KAN numeric embedding
    p.add_argument("--kan-grid", type=int, default=CONFIG["kan_grid"])
    p.add_argument("--kan-k", type=int, default=CONFIG["kan_k"])
    p.add_argument("--kan-hidden", type=int, default=CONFIG["kan_hidden"])
    p.add_argument("--num-emb-dim", type=int, default=CONFIG["num_emb_dim"])
    p.add_argument("--no-num-layernorm", dest="num_layernorm", action="store_false")
    p.set_defaults(num_layernorm=CONFIG["num_layernorm"])
    # Categorical
    p.add_argument("--use-categorical", action="store_true", default=CONFIG["use_categorical"])
    p.add_argument("--no-categorical", dest="use_categorical", action="store_false")
    p.add_argument("--cat-hash-bins", type=int, default=CONFIG["cat_hash_bins"])
    p.add_argument("--cat-emb-dim", type=int, default=CONFIG["cat_emb_dim"])
    p.add_argument("--cat-dropout", type=float, default=CONFIG["cat_dropout"])
    # Transformer
    p.add_argument("--n-layers", type=int, default=CONFIG["n_transformer_layers"])
    p.add_argument("--n-heads", type=int, default=CONFIG["n_heads"])
    p.add_argument("--ffn-mult", type=int, default=CONFIG["ffn_mult"])
    p.add_argument("--attn-drop", type=float, default=CONFIG["attn_dropout"])
    p.add_argument("--ffn-drop", type=float, default=CONFIG["ffn_dropout"])
    p.add_argument("--pre-ln", action="store_true", default=CONFIG["pre_ln"])
    p.add_argument("--post-ln", dest="pre_ln", action="store_false")
    p.add_argument("--cls-dropout", type=float, default=CONFIG["cls_dropout"])
    # Optimizer & scheduler
    p.add_argument("--optimizer", type=str, choices=["adamw","adam"], default=CONFIG["optimizer"])
    p.add_argument("--use-scheduler", action="store_true", default=CONFIG["use_scheduler"])
    p.add_argument("--no-scheduler", dest="use_scheduler", action="store_false")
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
    return cfg

def model_num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def summarize_and_save_model_spec(name: str, model: nn.Module, cfg: dict, numeric_cols, categorical_cols, outdir: Path):
    spec = {
        "model": name,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "num_numeric": len(numeric_cols),
        "num_categorical": len(categorical_cols),
        "num_emb_dim": int(cfg["num_emb_dim"]),
        "kan_hidden": int(cfg["kan_hidden"]),
        "kan_grid": int(cfg["kan_grid"]),
        "kan_k": int(cfg["kan_k"]),
        "num_layernorm": bool(cfg["num_layernorm"]),
        "cat_hash_bins": int(cfg["cat_hash_bins"]) if cfg["use_categorical"] else 0,
        "cat_emb_dim": int(cfg["cat_emb_dim"]) if cfg["use_categorical"] else 0,
        "transformer": {
            "n_layers": int(cfg["n_layers"]),
            "n_heads": int(cfg["n_heads"]),
            "ffn_mult": int(cfg["ffn_mult"]),
            "attn_dropout": float(cfg["attn_drop"]),
            "ffn_dropout": float(cfg["ffn_drop"]),
            "pre_ln": bool(cfg["pre_ln"]),
        },
        "optimizer": cfg["optimizer"],
        "lr": float(cfg["lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "scheduler_enabled": bool(cfg["use_scheduler"]),
        "scheduler": cfg["scheduler"] if cfg["use_scheduler"] else None,
        "batch_size": int(cfg["batch_size_gpu"] if torch.cuda.is_available() else cfg["batch_size_cpu"]),
        "epochs": int(cfg["epochs"]),
        "random_state": int(cfg["random_state"]),
        "parameters": int(model_num_params(model)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    save_json(spec, outdir / "model_spec.json")
    print(f"[MODEL] {name} | params={spec['parameters']} | num_tokens={spec['num_numeric'] + spec['num_categorical']} "
          f"| dim={model.model_dim if hasattr(model, 'model_dim') else 'N/A'}")

# ===================== Main =====================
def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = apply_args_to_config(CONFIG.copy(), args)

    seed_everything(int(cfg["random_state"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    models_root = ensure_dir(Path(cfg["models_dir"]))
    results_root = ensure_dir(Path(cfg["results_dir"]))
    global_models = ensure_dir(models_root / "_global_dl")
    global_res = ensure_dir(results_root / "_global_dl")

    # ===== Load dataset =====
    csv_path = Path(cfg["dataset_csv"])
    assert csv_path.exists(), f"{csv_path} not found."
    df = pd.read_csv(csv_path)

    assert cfg["label_col"] in df.columns, f"Missing label column: {cfg['label_col']}"
    # Map label to {0,1}
    def map_label(v):
        if isinstance(v, (int, np.integer)): return int(v)
        s = str(v).strip().lower()
        return 1 if s in {"1","true","malicious","phishing","malware","bad"} else 0
    df[cfg["label_col"]] = df[cfg["label_col"]].apply(map_label).astype(np.int64)
    y_all = df[cfg["label_col"]].to_numpy(dtype=np.int64)
    assert set(np.unique(y_all)) <= {0,1}, "Labels must map to {0,1}"

    # Identify columns
    numeric_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols_numeric = [c for c in numeric_cols_all if c != cfg["label_col"]]
    # Treat any non-numeric (object/string) as categorical; we'll hash them
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols_all + [cfg["label_col"]]]
    categorical_cols = non_numeric_cols if cfg["use_categorical"] else []

    # ===== Shared stratified split =====
    idx_all = np.arange(len(df))
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx_all, y_all, test_size=(1.0 - cfg["train_ratio"]),
        random_state=int(cfg["random_state"]), stratify=y_all
    )
    idx_val, idx_te, y_val, y_te = train_test_split(
        idx_tmp, y_tmp,
        test_size=(cfg["test_ratio"]/(cfg["val_ratio"]+cfg["test_ratio"])),
        random_state=int(cfg["random_state"]), stratify=y_tmp
    )
    save_json({"train_idx": idx_tr.tolist(), "val_idx": idx_val.tolist(), "test_idx": idx_te.tolist()},
              global_models / "split_indices.json")
    print(f"[SPLIT] Sizes -> train {len(idx_tr)}, val {len(idx_val)}, test {len(idx_te)}")

    # ===== Global diagnostics =====
    save_json(data_quality_report(df[feature_cols_numeric + categorical_cols + [cfg["label_col"]]], cfg["label_col"]),
              global_res / "data_quality.json")

    # Raw arrays (numeric only, before scaling) for drift
    X_raw_num_all = df.loc[:, feature_cols_numeric].to_numpy(dtype=np.float32) if feature_cols_numeric else np.zeros((len(df),0), dtype=np.float32)
    X_tr_raw, X_val_raw, X_te_raw = X_raw_num_all[idx_tr], X_raw_num_all[idx_val], X_raw_num_all[idx_te]

    # Train-only StandardScaler for numeric
    scaler = StandardScaler() if feature_cols_numeric else None
    if feature_cols_numeric:
        X_tr_num = scaler.fit_transform(X_tr_raw)
        X_val_num = scaler.transform(X_val_raw)
        X_te_num  = scaler.transform(X_te_raw)
        joblib.dump(scaler, global_models / "scaler.joblib")
    else:
        X_tr_num = np.zeros((len(idx_tr), 0), dtype=np.float32)
        X_val_num = np.zeros((len(idx_val), 0), dtype=np.float32)
        X_te_num  = np.zeros((len(idx_te), 0), dtype=np.float32)
    save_json({"feature_columns_numeric": feature_cols_numeric}, global_models / "feature_columns_numeric.json")
    if categorical_cols:
        save_json({"categorical_columns": categorical_cols}, global_models / "categorical_columns.json")
    print("[Global] Saved scaler & feature column lists.")

    # Label stats
    def counts(v):
        u, c = np.unique(v, return_counts=True); d = {int(k): int(vv) for k, vv in zip(u, c)}
        return {"counts": d, "ratio_pos": float(d.get(1,0)/max(1,sum(d.values())))}
    save_json({"train": counts(y_tr), "val": counts(y_val), "test": counts(y_te)}, global_res / "label_stats.json")

    # Drift on RAW numeric
    if feature_cols_numeric:
        ddf = drift_report(X_tr_raw, X_te_raw, np.array(feature_cols_numeric), bins=cfg["drift_bins"])
        ddf.to_csv(global_res / "drift_report.csv", index=False)
        save_json({
            "top_by_psi": ddf.head(20).to_dict(orient="records"),
            "psi_guidance": "PSI <0.1 stable; 0.1–0.25 moderate; >0.25 major shift",
            "ks_guidance":  "KS <0.1 small; 0.1–0.2 moderate; >0.2 large"
        }, global_res / "drift_report.json")

    # Outlier scan (fit on TRAIN scaled numeric)
    if feature_cols_numeric:
        iso = IsolationForest(n_estimators=200, random_state=int(cfg["random_state"]),
                              contamination=cfg["isoforest_contamination"])
        iso.fit(X_tr_num)
        def outlier_frac(Xp): return float(np.mean(iso.predict(Xp) == -1))
        save_json({
            "contamination_cfg": cfg["isoforest_contamination"],
            "train_flagged_fraction": outlier_frac(X_tr_num),
            "val_flagged_fraction": outlier_frac(X_val_num),
            "test_flagged_fraction": outlier_frac(X_te_num)
        }, global_res / "outliers.json")

    # Class weights
    cls_w = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
    save_json({"class_weights_(0,1)": [float(cls_w[0]), float(cls_w[1])]}, global_res / "class_weights.json")

    # ===== Build hashed categorical matrices (if any) =====
    def hash_col(series: pd.Series, n_buckets: int) -> np.ndarray:
        # stable hashing to [0, n_buckets)
        # Using pandas factorize on string of python hash could vary; use numpy hashing
        vals = series.fillna("__NA__").astype(str).values
        # simple 64-bit hashing
        h = np.vectorize(lambda s: (hash(s) & 0xffffffffffffffff) % n_buckets)(vals).astype(np.int64)
        return h

    if categorical_cols and cfg["use_categorical"]:
        X_cat_all = np.stack([hash_col(df[c], int(cfg["cat_hash_bins"])) for c in categorical_cols], axis=1)
        X_tr_cat = X_cat_all[idx_tr]; X_val_cat = X_cat_all[idx_val]; X_te_cat = X_cat_all[idx_te]
    else:
        X_tr_cat = np.zeros((len(idx_tr), 0), dtype=np.int64)
        X_val_cat = np.zeros((len(idx_val), 0), dtype=np.int64)
        X_te_cat  = np.zeros((len(idx_te), 0), dtype=np.int64)

    # ===== Dataloaders =====
    device_is_cuda = (device.type == "cuda")
    bs = int(cfg["batch_size_gpu"] if device_is_cuda else cfg["batch_size_cpu"])

    has_cat = X_tr_cat.shape[1] > 0
    if has_cat:
        tr_ds = TensorDataset(torch.from_numpy(X_tr_num), torch.from_numpy(X_tr_cat), torch.from_numpy(y_tr))
        va_ds = TensorDataset(torch.from_numpy(X_val_num), torch.from_numpy(X_val_cat), torch.from_numpy(y_val))
        te_ds = TensorDataset(torch.from_numpy(X_te_num),  torch.from_numpy(X_te_cat),  torch.from_numpy(y_te))
    else:
        tr_ds = TensorDataset(torch.from_numpy(X_tr_num), torch.from_numpy(y_tr))
        va_ds = TensorDataset(torch.from_numpy(X_val_num), torch.from_numpy(y_val))
        te_ds = TensorDataset(torch.from_numpy(X_te_num),  torch.from_numpy(y_te))

    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True,  num_workers=4, pin_memory=device_is_cuda)
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=device_is_cuda)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=device_is_cuda)

    # ===== Build model =====
    n_num = X_tr_num.shape[1]
    n_cat = X_tr_cat.shape[1] if has_cat else 0
    model = TabKANet(n_num=n_num, n_cat=n_cat, cfg=cfg).to(device)

    # ===== Train =====
    name = "TabKANet"
    mname = safe_name(name)
    mdir = ensure_dir(models_root / mname)
    rdir = ensure_dir(results_root / mname)

    summarize_and_save_model_spec(name, model, cfg, feature_cols_numeric, categorical_cols, rdir)

    model, state = train_one(model, tr_loader, va_loader, device, cfg)
    torch.save(state, mdir / "model.pt")

    # ===== Metrics per split =====
    p_tr, y_tru = infer_proba(model, tr_loader, device)
    p_va, y_vau = infer_proba(model, va_loader, device)
    p_te, y_teu = infer_proba(model, te_loader, device)

    yhat_tr = (p_tr >= 0.5).astype(int)
    yhat_va = (p_va >= 0.5).astype(int)
    yhat_te = (p_te >= 0.5).astype(int)

    m_train = rich_metrics(y_tru, p_tr, yhat_tr, p_tr, ece_bins=int(cfg["ece_bins"])); m_train["split"] = "train"
    m_val   = rich_metrics(y_vau, p_va, yhat_va, p_va, ece_bins=int(cfg["ece_bins"]));  m_val["split"] = "val"
    m_test  = rich_metrics(y_teu, p_te, yhat_te, p_te, ece_bins=int(cfg["ece_bins"]));  m_test["split"] = "test"

    for d, fn in [(m_train,"metrics_train.json"), (m_val,"metrics_val.json"), (m_test,"metrics_test.json")]:
        save_json(d, rdir / fn)

    # Threshold sweep on VAL → apply to TEST
    sweep_df, t_f1, t_j = sweep_thresholds(y_vau, p_va)
    sweep_df.to_csv(rdir / "thresholds_val.csv", index=False)
    t_star = float(t_f1)
    yhat_opt = (p_te >= t_star).astype(int)
    m_test_opt = rich_metrics(y_teu, p_te, yhat_opt, p_te, ece_bins=int(cfg["ece_bins"]))
    m_test_opt["threshold_used"] = t_star
    save_json(m_test_opt, rdir / "metrics_test_at_opt_threshold.json")

    # Legacy & plots (on TEST at 0.5)
    write_legacy_and_plots(name, y_teu, yhat_te, p_te, rdir, int(cfg["ece_bins"]))

    # Generalization gaps
    gaps = {
        "acc_gap_train_val": float(m_train["accuracy"] - m_val["accuracy"]),
        "acc_gap_train_test": float(m_train["accuracy"] - m_test["accuracy"]),
        "auc_gap_train_val": float(m_train["roc_auc"] - m_val["roc_auc"]) if (m_train["roc_auc"] is not None and m_val["roc_auc"] is not None) else None,
        "auc_gap_train_test": float(m_train["roc_auc"] - m_test["roc_auc"]) if (m_train["roc_auc"] is not None and m_test["roc_auc"] is not None) else None
    }
    save_json(gaps, rdir / "generalization_gap.json")

    # Permutation feature importance (numeric features only) — ΔAUC
    try:
        if n_num > 0:
            base_auc = roc_auc_score(y_teu, p_te)
            rng = np.random.default_rng(123)
            drops = []
            for j, feat in enumerate(feature_cols_numeric):
                aucs = []
                for _ in range(int(cfg["perm_importance_repeats"])):
                    Xp_num = X_te_num.copy()
                    rng.shuffle(Xp_num[:, j])
                    # rebuild a temp DataLoader (keep categorical intact)
                    if has_cat:
                        ds = TensorDataset(torch.from_numpy(Xp_num), torch.from_numpy(X_te_cat), torch.from_numpy(y_te))
                    else:
                        ds = TensorDataset(torch.from_numpy(Xp_num), torch.from_numpy(y_te))
                    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=device_is_cuda)
                    prob, _ = infer_proba(model, dl, device)
                    try:
                        aucs.append(roc_auc_score(y_teu, prob))
                    except Exception:
                        aucs.append(np.nan)
                delta = float(base_auc - np.nanmean(aucs))
                drops.append((feat, delta))
            df_fi = pd.DataFrame(drops, columns=["feature","importance"]).sort_values("importance", ascending=False)
            df_fi.to_csv(rdir / "feature_importance.csv", index=False)
            # Plot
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
    cleanup_cuda()

if __name__ == "__main__":
    main()
