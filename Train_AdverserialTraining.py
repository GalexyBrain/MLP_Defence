#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adversarially-Trained Defensive Distillation (Teacher + Student) for tabular binary classification
-------------------------------------------------------------------------------------------------
- Residual MLP backbone with a 2-logit head (softmax over {0,1})
- Teacher: temperature-softened cross-entropy (T >= 1), optional adversarial training
- Student: blended loss  alpha*CE(hard) + (1-alpha)*T^2 * KL(student_T || teacher_T),
          optional adversarial *distillation* (teacher + student on the same adv inputs)
- Clean/adversarial mixing with configurable ratio
- Per-feature clamping in the *scaled* space (bounds derived from train set)
- Fixed early-stopping (no premature exit on first epoch)
- Diagnostics: metrics_train/val/test.json, thresholds_val.csv, *_at_opt_threshold.json,
               confusion_matrix.png/json, roc_curve.png, pr_curve.png, calibration.png (+stats),
               plus ADV counterparts (thresholds_val_adv.csv, metrics_test_adv*.json)

Outputs
-------
models_advTranied/
  _global_dl/{scaler.joblib, feature_columns.json, split_indices.json, scaled_feature_bounds.json}
  DistillTeacher-MLP/model.pt
  DistillStudent-MLP/model.pt

results_advTranied/
  DistillTeacher-MLP/...
  DistillStudent-MLP/...

Example
-------
python Train_AdversarialTraining.py \
  --csv features_extracted.csv --label-col label \
  --epochs-teacher 40 --epochs-student 60 \
  --temperature 4.0 --alpha 0.5 \
  --use-scheduler --scheduler plateau \
  --adv-mode pgd --adv-eps 0.5 --adv-steps 5 --adv-alpha 0.2 --adv-rand-init \
  --adv-ratio 1.0

Notes
-----
- Epsilon/alpha are in *standardized units* (after StandardScaler on TRAIN only).
- By default we adversarially train BOTH teacher and student (can be changed via flags).
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import os, gc, json, math, warnings, argparse, random
from typing import Tuple, Dict, List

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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# ---- CUDA hygiene
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- Default CONFIG ----------------
CONFIG = {
    # Data
    "dataset_csv": "features_extracted.csv",
    "label_col": "label",

    # Paths (kept your names)
    "models_dir": "models_advTranied",
    "results_dir": "results_advTranied",
    "random_state": 42,

    # Split
    "train_ratio": 0.70,
    "val_ratio":   0.10,
    "test_ratio":  0.20,

    # Teacher training
    "epochs_teacher": 40,
    "lr_teacher": 1e-3,
    "wd_teacher": 1e-5,
    "adv_train_teacher": True,   # <---- new

    # Student training
    "epochs_student": 60,
    "lr_student": 1e-3,
    "wd_student": 1e-5,
    "adv_train_student": True,   # <---- new

    # Early stopping on Val AUC
    "patience": 8,
    "min_delta_auc": 1e-4,

    # Batch sizes
    "batch_size_gpu": 4096,
    "batch_size_cpu": 4096,
    "grad_accum": 1,

    # LR scheduler (cosine|step|plateau|none)
    "use_scheduler": True,
    "scheduler": "plateau",
    "scheduler_step_size": 5,
    "scheduler_gamma": 0.5,
    "plateau_factor": 0.5,
    "plateau_patience": 2,
    "plateau_threshold": 1e-3,
    "plateau_cooldown": 0,
    "plateau_min_lr": 1e-6,
    "plateau_eps": 1e-8,

    # Distillation params
    "temperature": 4.0,     # T >= 1
    "alpha": 0.5,           # weight for hard CE in student loss

    # MLP hyperparameters
    "mlp_hidden": [1024, 1024, 512, 512, 256, 256, 128],
    "mlp_dropout": 0.2,
    "mlp_activation": "relu",    # relu|gelu|silu
    "mlp_use_batchnorm": True,
    "mlp_use_residual": True,

    # Adversarial training (on scaled features)
    "adv_mode": "pgd",      # none|fgsm|pgd
    "adv_eps": 0.5,         # L_inf epsilon in standardized units
    "adv_alpha": 0.2,       # PGD/FGSM step size (standardized units)
    "adv_steps": 5,         # PGD steps (ignored for fgsm)
    "adv_rand_init": True,  # random start within [-eps, eps]
    "adv_ratio": 1.0,       # fraction of adversarial batches (0..1). 1.0 = always adv
    "adv_clip_quantile": 0.0, # 0=use exact min/max; otherwise e.g. 0.001 uses [q,1-q] bounds

    # Diagnostics
    "ece_bins": 15,
    "perm_importance_repeats": 0,  # set >0 to compute permutation ΔAUC (can be slow)
}

# ---------------- Utils ----------------
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def save_text(text: str, path: Path):
    path.write_text(text, encoding="utf-8")

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])

def parse_hidden(s: str) -> List[int]:
    if s.strip() == "": return []
    parts = [p for chunk in s.replace(",", " ").split() for p in [chunk] if p]
    return [int(x) for x in parts]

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
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, balanced_accuracy_score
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

def rich_metrics_binary(y_true, prob_pos, y_pred_bin, ece_bins=15) -> Dict:
    out = {}
    out["samples"] = int(len(y_true))
    out["accuracy"] = float(accuracy_score(y_true, y_pred_bin))
    out["precision"] = float(precision_score(y_true, y_pred_bin, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred_bin))
    out["f1"] = float(f1_score(y_true, y_pred_bin))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred_bin))
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred_bin))
    out["kappa"] = float(cohen_kappa_score(y_true, y_pred_bin))
    try: out["roc_auc"] = float(roc_auc_score(y_true, prob_pos))
    except Exception: out["roc_auc"] = None
    try: out["pr_auc"] = float(average_precision_score(y_true, prob_pos))
    except Exception: out["pr_auc"] = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0,1]).ravel()
    out["specificity"] = float(tn / (tn + fp) if (tn + fp) else 0.0)
    out["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["brier"] = float(np.mean((prob_pos - y_true)**2))
    out["log_loss_ce"] = float(log_loss(y_true, prob_pos, labels=[0,1]))
    out["ece"] = float(expected_calibration_error(y_true, prob_pos, n_bins=ece_bins))
    return out

def classification_report_to_text(name: str, y_true, y_pred_bin, prob_pos, ece_bins: int) -> str:
    report_txt = classification_report(y_true, y_pred_bin, digits=4)
    auc = None
    try: auc = roc_auc_score(y_true, prob_pos)
    except Exception: pass
    header = f"Performance Analysis for: {name}\n" + "=" * (24 + len(name)) + "\n"
    body = (
        f"Samples (evaluated):\t{len(y_true)}\n"
        f"Accuracy:\t\t{accuracy_score(y_true, y_pred_bin):.6f}\n"
        f"Precision:\t\t{precision_score(y_true, y_pred_bin, zero_division=0):.6f}\n"
        f"Recall:\t\t\t{recall_score(y_true, y_pred_bin):.6f}\n"
        f"F1-Score:\t\t{f1_score(y_true, y_pred_bin):.6f}\n"
        f"AUC-ROC Score:\t\t{auc if auc is None else round(float(auc), 6)}\n"
        + "=" * (24 + len(name)) + "\n\n"
        "Detailed Classification Report\n"
        "------------------------------\n" + report_txt
    )
    return body

def plots_and_legacy(name: str, y_true, prob_pos, y_pred, outdir: Path, ece_bins: int):
    # Confusion
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(5.5,5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    ax.set_title(f"Confusion Matrix: {name}")
    fig.tight_layout(); fig.savefig(outdir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # ROC
    try:
        fig, ax = plt.subplots(figsize=(6,5))
        RocCurveDisplay.from_predictions(y_true, prob_pos, ax=ax)
        ax.set_title(f"ROC: {name}"); fig.tight_layout()
        fig.savefig(outdir / "roc_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # PR
    try:
        fig, ax = plt.subplots(figsize=(6,5))
        PrecisionRecallDisplay.from_predictions(y_true, prob_pos, ax=ax)
        ax.set_title(f"Precision-Recall: {name}"); fig.tight_layout()
        fig.savefig(outdir / "pr_curve.png", dpi=200); plt.close(fig)
    except Exception:
        pass

    # Calibration
    try:
        from sklearn.calibration import CalibrationDisplay
        fig, ax = plt.subplots(figsize=(6,5))
        CalibrationDisplay.from_predictions(y_true, prob_pos, n_bins=ece_bins, ax=ax)
        ax.set_title(f"Calibration: {name}")
        fig.tight_layout(); fig.savefig(outdir / "calibration.png", dpi=200); plt.close(fig)
        save_text(
            f"Brier: {np.mean((prob_pos - y_true)**2):.6f}\n"
            f"ECE(bins={ece_bins}): {expected_calibration_error(y_true, prob_pos, ece_bins):.6f}\n"
            f"LogLoss (cross-entropy): {log_loss(y_true, prob_pos, labels=[0,1]):.6f}\n",
            outdir / "calibration_stats.txt"
        )
    except Exception:
        pass

# ---------------- Model ----------------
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

class ResidualMLP2Logits(nn.Module):
    """Two-logit head for clean temperature-softmax usage."""
    def __init__(self, in_dim: int, hidden: Tuple[int,...], p_drop=0.2,
                 activation="relu", use_batchnorm=True, use_residual=True):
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
                           nn.BatchNorm1d(h) if use_batchnorm else nn.Identity(),
                           Act(inplace=True) if activation == "relu" else Act(),
                           nn.Dropout(p_drop)]
                prev = h
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, 2)

    def forward(self, x):  # logits
        return self.head(self.backbone(x))

# ---------------- Train helpers ----------------
def build_optimizer(params, lr, wd):
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

def build_scheduler(optimizer, cfg):
    if not cfg.get("use_scheduler", False) or (cfg.get("scheduler","none") == "none"):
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
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs_student"]))

def softmax_T(logits: torch.Tensor, T: float) -> torch.Tensor:
    return F.softmax(logits / T, dim=1)

def log_softmax_T(logits: torch.Tensor, T: float) -> torch.Tensor:
    return F.log_softmax(logits / T, dim=1)

def ce_with_temperature(logits: torch.Tensor, targets: torch.Tensor, T: float) -> torch.Tensor:
    return F.nll_loss(log_softmax_T(logits, T), targets)

def kl_div_T(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    log_p = log_softmax_T(student_logits, T)
    q = softmax_T(teacher_logits, T).detach()
    return F.kl_div(log_p, q, reduction="batchmean")

@torch.no_grad()
def eval_prob_pos(model: nn.Module, loader: DataLoader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labs = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).float()
        logits = model(xb)
        p = F.softmax(logits, dim=1)[:, 1]
        probs.append(p.detach().cpu().numpy()); labs.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(labs)

# ---------------- Adversarial machinery ----------------
def _compute_bounds(X_tr_scaled: np.ndarray, q: float) -> Tuple[np.ndarray, np.ndarray]:
    if q <= 0.0:
        lo = X_tr_scaled.min(axis=0)
        hi = X_tr_scaled.max(axis=0)
    else:
        lo = np.quantile(X_tr_scaled, q, axis=0)
        hi = np.quantile(X_tr_scaled, 1.0 - q, axis=0)
    lo = lo.astype(np.float32); hi = hi.astype(np.float32)
    return lo, hi

def _clamp_per_feature(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return torch.max(torch.min(x, hi), lo)

def _pgd_like(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor,
    eps: float, alpha: float, steps: int, rand_init: bool,
    lo: torch.Tensor, hi: torch.Tensor,
    loss_fn, device: torch.device
) -> torch.Tensor:
    """L_inf PGD (FGSM if steps==1); project to L_inf ball around x0 and clamp to [lo,hi]."""
    x0 = x.detach()
    if rand_init:
        x = x0 + torch.empty_like(x0).uniform_(-eps, eps)
    else:
        x = x0.clone()

    x = _clamp_per_feature(x, lo, hi).detach()
    x.requires_grad_(True)

    for _ in range(steps):
        logits = model(x)
        loss = loss_fn(logits, y)
        grad = torch.autograd.grad(loss, x, retain_graph=False, create_graph=False)[0]
        x = x.detach() + alpha * torch.sign(grad.detach())
        # project back to L_inf ball
        x = torch.max(torch.min(x, x0 + eps), x0 - eps)
        # clamp per-feature
        x = _clamp_per_feature(x, lo, hi)
        x.requires_grad_(True)

    return x.detach()

def make_adv_batch(
    model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, cfg: Dict,
    lo: torch.Tensor, hi: torch.Tensor, device: torch.device,
    loss_for_attack="ce", T: float = 1.0
) -> torch.Tensor:
    """Create adversarial examples for a batch."""
    if cfg["adv_mode"] == "none":
        return xb

    eps = float(cfg["adv_eps"])
    alpha = float(cfg["adv_alpha"])
    steps = 1 if cfg["adv_mode"] == "fgsm" else int(cfg["adv_steps"])
    rand_init = bool(cfg["adv_rand_init"])

    if loss_for_attack == "ce":
        def lf(logits, y):
            return F.cross_entropy(logits, y)
    elif loss_for_attack == "ce_T":
        def lf(logits, y):
            return ce_with_temperature(logits, y, T)
    else:
        def lf(logits, y):
            return F.cross_entropy(logits, y)

    return _pgd_like(model, xb, yb, eps, alpha, steps, rand_init, lo, hi, lf, device)

# ---------------- Training loops (fixed early stopping) ----------------
def train_teacher(model, train_loader, val_loader, device, cfg, outdir: Path,
                  lo_t: torch.Tensor, hi_t: torch.Tensor) -> Dict:
    model = model.to(device)
    opt = build_optimizer(model.parameters(), cfg["lr_teacher"], cfg["wd_teacher"])
    sched = build_scheduler(opt, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    T = float(cfg["temperature"])
    use_adv = bool(cfg["adv_train_teacher"]) and (cfg["adv_mode"] != "none")
    adv_ratio = float(cfg["adv_ratio"])

    best_auc, no_improve, best_state = -1.0, 0, None
    for epoch in range(1, int(cfg["epochs_teacher"]) + 1):
        model.train(); running = 0.0; step = 0
        opt.zero_grad(set_to_none=True)

        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).long()

            use_adv_batch = use_adv and (adv_ratio >= 1.0 or torch.rand(1, device=device).item() < adv_ratio)
            if use_adv_batch:
                xb_adv = make_adv_batch(model, xb, yb, cfg, lo_t, hi_t, device, loss_for_attack="ce_T", T=T)
                x_for = xb_adv
            else:
                x_for = xb

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x_for)
                # Temperature-softened CE (Papernot teacher)
                loss = ce_with_temperature(logits, yb, T) / max(1, cfg["grad_accum"])

            scaler.scale(loss).backward()
            step += 1
            if step % max(1, cfg["grad_accum"]) == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running += loss.item() * xb.size(0)

        if step % max(1, cfg["grad_accum"]) != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

        # Validation
        with torch.no_grad():
            p_val, y_val = eval_prob_pos(model, val_loader, device)
            try: val_auc = roc_auc_score(y_val, p_val)
            except Exception: val_auc = float("nan")

        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(val_auc)
        elif sched is not None:
            sched.step()

        print(f"[Teacher] Epoch {epoch:02d}/{cfg['epochs_teacher']}  loss={(running/len(train_loader.dataset)):.6f}  "
              f"val_auc={val_auc:.6f}  lr={current_lr(opt):.6g}")

        # ---- FIXED early stopping ----
        improved = (not math.isnan(val_auc)) and (val_auc > best_auc + cfg["min_delta_auc"])
        if improved:
            best_auc = val_auc
            no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"[Teacher] Early stopping. Best Val AUC={best_auc:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    torch.save(best_state, outdir.parent / "model.pt")
    return {"best_auc": float(best_auc)}

def train_student(student, teacher, train_loader, val_loader, device, cfg, outdir: Path,
                  lo_t: torch.Tensor, hi_t: torch.Tensor) -> Dict:
    student = student.to(device)
    teacher = teacher.to(device).eval()
    opt = build_optimizer(student.parameters(), cfg["lr_student"], cfg["wd_student"])
    sched = build_scheduler(opt, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    T = float(cfg["temperature"])
    alpha = float(cfg["alpha"])
    use_adv = bool(cfg["adv_train_student"]) and (cfg["adv_mode"] != "none")
    adv_ratio = float(cfg["adv_ratio"])

    best_auc, no_improve, best_state = -1.0, 0, None
    for epoch in range(1, int(cfg["epochs_student"]) + 1):
        student.train(); running = 0.0; step = 0
        opt.zero_grad(set_to_none=True)

        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).long()

            # Choose clean vs adversarial batch
            use_adv_batch = use_adv and (adv_ratio >= 1.0 or torch.rand(1, device=device).item() < adv_ratio)
            if use_adv_batch:
                # Craft adv against STUDENT (standard robust training)
                xb_adv = make_adv_batch(student, xb, yb, cfg, lo_t, hi_t, device, loss_for_attack="ce")
                x_for = xb_adv
            else:
                x_for = xb

            with torch.no_grad():
                t_logits = teacher(x_for)  # teacher on the *same* inputs (adversarial distillation if adv used)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                s_logits = student(x_for)
                ce_hard = F.cross_entropy(s_logits, yb)
                kl = kl_div_T(s_logits, t_logits, T) * (T * T)
                loss = (alpha * ce_hard + (1.0 - alpha) * kl) / max(1, cfg["grad_accum"])

            scaler.scale(loss).backward()
            step += 1
            if step % max(1, cfg["grad_accum"]) == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            running += loss.item() * xb.size(0)

        if step % max(1, cfg["grad_accum"]) != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

        # Validation
        with torch.no_grad():
            p_val, y_val = eval_prob_pos(student, val_loader, device)
            try: val_auc = roc_auc_score(y_val, p_val)
            except Exception: val_auc = float("nan")

        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(val_auc)
        elif sched is not None:
            sched.step()

        print(f"[Student] Epoch {epoch:02d}/{cfg['epochs_student']}  loss={(running/len(train_loader.dataset)):.6f}  "
              f"val_auc={val_auc:.6f}  lr={current_lr(opt):.6g}")

        # ---- FIXED early stopping ----
        improved = (not math.isnan(val_auc)) and (val_auc > best_auc + cfg["min_delta_auc"])
        if improved:
            best_auc = val_auc
            no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"[Student] Early stopping. Best Val AUC={best_auc:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    student.eval()
    torch.save(best_state, outdir.parent / "model.pt")
    return {"best_auc": float(best_auc)}

# ---------------- Spec save ----------------
def model_num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_model_spec(name: str, model: nn.Module, cfg: dict, feature_cols: List[str], outdir: Path):
    spec = {
        "model": name,
        "in_dim": len(feature_cols),
        "hidden": list(cfg["mlp_hidden"]),
        "dropout": float(cfg["mlp_dropout"]),
        "activation": cfg["mlp_activation"],
        "use_batchnorm": bool(cfg["mlp_use_batchnorm"]),
        "use_residual": bool(cfg["mlp_use_residual"]),
        "parameters": int(model_num_params(model)),
        "optimizer": "adamw",
        "epochs": int(cfg["epochs_teacher"] if "Teacher" in name else cfg["epochs_student"]),
        "temperature": float(cfg["temperature"]) if ("Teacher" in name or "Student" in name) else None,
        "alpha": float(cfg["alpha"]) if "Student" in name else None,
        "adv_mode": cfg["adv_mode"],
        "adv_eps": float(cfg["adv_eps"]),
        "adv_alpha": float(cfg["adv_alpha"]),
        "adv_steps": int(cfg["adv_steps"]),
        "adv_rand_init": bool(cfg["adv_rand_init"]),
        "adv_ratio": float(cfg["adv_ratio"]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_cols
    }
    save_json(spec, outdir / "model_spec.json")
    print(f"[MODEL] {name} | params={spec['parameters']} | hidden={spec['hidden']} "
          f"| residual={spec['use_residual']} | act={spec['activation']} | bn={spec['use_batchnorm']}")

# ---------------- Adversarial evaluation ----------------
@torch.no_grad()
def eval_clean(model, loader, device, ece_bins):
    p, y = eval_prob_pos(model, loader, device)
    yhat = (p >= 0.5).astype(int)
    return p, y, yhat, rich_metrics_binary(y, p, yhat, ece_bins)

def eval_adv(model, loader, device, cfg, lo_t, hi_t, ece_bins):
    model.eval()
    probs, labs = [], []
    # generate adversarial examples *against the evaluated model*
    for xb, yb in loader:
        xb = xb.to(device).float()
        yb = yb.to(device).long()
        xb_adv = make_adv_batch(model, xb, yb, cfg, lo_t, hi_t, device, loss_for_attack="ce")
        logits = model(xb_adv)
        p = F.softmax(logits, dim=1)[:, 1]
        probs.append(p.detach().cpu().numpy()); labs.append(yb.cpu().numpy())
    p = np.concatenate(probs); y = np.concatenate(labs)
    yhat = (p >= 0.5).astype(int)
    return p, y, yhat, rich_metrics_binary(y, p, yhat, ece_bins)

# ---------------- Main ----------------
def main():
    # CLI
    p = argparse.ArgumentParser(description="Adversarially-trained Defensive Distillation (Teacher + Student).")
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
    # Teacher
    p.add_argument("--epochs-teacher", type=int, default=CONFIG["epochs_teacher"])
    p.add_argument("--lr-teacher", type=float, default=CONFIG["lr_teacher"])
    p.add_argument("--wd-teacher", type=float, default=CONFIG["wd_teacher"])
    p.add_argument("--no-adv-train-teacher", dest="adv_train_teacher", action="store_false")
    p.set_defaults(adv_train_teacher=CONFIG["adv_train_teacher"])
    # Student
    p.add_argument("--epochs-student", type=int, default=CONFIG["epochs_student"])
    p.add_argument("--lr-student", type=float, default=CONFIG["lr_student"])
    p.add_argument("--wd-student", type=float, default=CONFIG["wd_student"])
    p.add_argument("--no-adv-train-student", dest="adv_train_student", action="store_false")
    p.set_defaults(adv_train_student=CONFIG["adv_train_student"])
    # Early stop
    p.add_argument("--patience", type=int, default=CONFIG["patience"])
    p.add_argument("--min-delta-auc", type=float, default=CONFIG["min_delta_auc"])
    # Batching
    p.add_argument("--batch-size-gpu", type=int, default=CONFIG["batch_size_gpu"])
    p.add_argument("--batch-size-cpu", type=int, default=CONFIG["batch_size_cpu"])
    p.add_argument("--grad-accum", type=int, default=CONFIG["grad_accum"])
    # Scheduler
    p.add_argument("--use-scheduler", action="store_true", default=CONFIG["use_scheduler"])
    p.add_argument("--no-scheduler", dest="use_scheduler", action="store_false")
    p.add_argument("--scheduler", type=str, choices=["cosine","step","plateau","none"], default=CONFIG["scheduler"])
    p.add_argument("--scheduler-step-size", type=int, default=CONFIG["scheduler_step_size"])
    p.add_argument("--scheduler-gamma", type=float, default=CONFIG["scheduler_gamma"])
    p.add_argument("--plateau-factor", type=float, default=CONFIG["plateau_factor"])
    p.add_argument("--plateau-patience", type=int, default=CONFIG["plateau_patience"])
    p.add_argument("--plateau-threshold", type=float, default=CONFIG["plateau_threshold"])
    p.add_argument("--plateau-cooldown", type=int, default=CONFIG["plateau_cooldown"])
    p.add_argument("--plateau-min-lr", type=float, default=CONFIG["plateau_min_lr"])
    p.add_argument("--plateau-eps", type=float, default=CONFIG["plateau_eps"])
    # Distillation
    p.add_argument("--temperature", type=float, default=CONFIG["temperature"])
    p.add_argument("--alpha", type=float, default=CONFIG["alpha"])
    # MLP
    p.add_argument("--hidden-dims", type=str, default=" ".join(map(str, CONFIG["mlp_hidden"])))
    p.add_argument("--dropout", dest="mlp_dropout", type=float, default=CONFIG["mlp_dropout"])
    p.add_argument("--activation", dest="mlp_activation", type=str, choices=["relu","gelu","silu"], default=CONFIG["mlp_activation"])
    p.add_argument("--no-batchnorm", dest="mlp_use_batchnorm", action="store_false")
    p.set_defaults(mlp_use_batchnorm=CONFIG["mlp_use_batchnorm"])
    p.add_argument("--no-residual", dest="mlp_use_residual", action="store_false")
    p.set_defaults(mlp_use_residual=CONFIG["mlp_use_residual"])
    # Adversarial training config
    p.add_argument("--adv-mode", type=str, choices=["none","fgsm","pgd"], default=CONFIG["adv_mode"])
    p.add_argument("--adv-eps", type=float, default=CONFIG["adv_eps"])
    p.add_argument("--adv-alpha", type=float, default=CONFIG["adv_alpha"])
    p.add_argument("--adv-steps", type=int, default=CONFIG["adv_steps"])
    p.add_argument("--adv-rand-init", action="store_true", default=CONFIG["adv_rand_init"])
    p.add_argument("--no-adv-rand-init", dest="adv_rand_init", action="store_false")
    p.add_argument("--adv-ratio", type=float, default=CONFIG["adv_ratio"])
    p.add_argument("--adv-clip-quantile", type=float, default=CONFIG["adv_clip_quantile"])
    # Diagnostics
    p.add_argument("--ece-bins", type=int, default=CONFIG["ece_bins"])
    p.add_argument("--perm-importance-repeats", type=int, default=CONFIG["perm_importance_repeats"])
    args = p.parse_args()

    # Merge CLI → cfg
    cfg = CONFIG.copy()
    cfg.update(vars(args))
    cfg["mlp_hidden"] = parse_hidden(cfg["hidden_dims"]) or CONFIG["mlp_hidden"]

    # Reproducibility
    seed_everything(int(cfg["random_state"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Paths
    models_root = ensure_dir(Path(cfg["models_dir"]))
    results_root = ensure_dir(Path(cfg["results_dir"]))
    global_dir = ensure_dir(models_root / "_global_dl")

    # Load CSV
    csv_path = Path(cfg["dataset_csv"]); assert csv_path.exists(), f"{csv_path} not found"
    df = pd.read_csv(csv_path)
    assert cfg["label_col"] in df.columns, f"Missing label column: {cfg['label_col']}"

    # Label mapping to {0,1}
    def map_label(v):
        if isinstance(v, (int, np.integer)): return int(v)
        s = str(v).strip().lower()
        return 1 if s in {"1","true","malicious","phishing","malware","bad"} else 0

    df[cfg["label_col"]] = df[cfg["label_col"]].apply(map_label).astype(np.int64)
    y_all = df[cfg["label_col"]].to_numpy(np.int64)

    num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in num_cols_all if c != cfg["label_col"]]
    X_all = df.loc[:, feature_cols].to_numpy(dtype=np.float32)

    # Load or create scaler + feature_columns + split
    scaler_path = global_dir / "scaler.joblib"
    feat_path = global_dir / "feature_columns.json"
    split_path = global_dir / "split_indices.json"
    bounds_path = global_dir / "scaled_feature_bounds.json"

    if scaler_path.exists() and feat_path.exists() and split_path.exists():
        saved_feats = json.loads(feat_path.read_text(encoding="utf-8"))
        if isinstance(saved_feats, dict) and "feature_columns" in saved_feats:
            saved_feats = saved_feats["feature_columns"]
        assert list(saved_feats) == list(feature_cols), "Feature column order/name mismatch vs existing artifacts."
        scaler = joblib.load(scaler_path)
        splits = json.loads(split_path.read_text(encoding="utf-8"))
        idx_tr = np.array(splits["train_idx"])
        idx_val = np.array(splits["val_idx"])
        idx_te = np.array(splits["test_idx"])
        print("[Global] Reusing scaler + split_indices from _global_dl")
    else:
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
        save_json({"train_idx": idx_tr.tolist(), "val_idx": idx_val.tolist(), "test_idx": idx_te.tolist()}, split_path)
        save_json({"feature_columns": feature_cols}, feat_path)
        scaler = StandardScaler().fit(X_all[idx_tr])
        joblib.dump(scaler, scaler_path)
        print("[Global] Saved new scaler, feature_columns, and split_indices")

    # Transform (scaled space)
    X_tr = scaler.transform(X_all[idx_tr]); y_tr = y_all[idx_tr]
    X_val = scaler.transform(X_all[idx_val]); y_val = y_all[idx_val]
    X_te  = scaler.transform(X_all[idx_te]);  y_te  = y_all[idx_te]

    # Feature bounds in scaled space (for clamping attacks)
    if bounds_path.exists():
        b = json.loads(bounds_path.read_text(encoding="utf-8"))
        lo_np = np.array(b["lo"], dtype=np.float32); hi_np = np.array(b["hi"], dtype=np.float32)
    else:
        q = max(0.0, float(cfg["adv_clip_quantile"]))
        lo_np, hi_np = _compute_bounds(X_tr, q)
        save_json({"lo": lo_np.tolist(), "hi": hi_np.tolist()}, bounds_path)

    lo_t = torch.from_numpy(lo_np).to(device).view(1, -1)
    hi_t = torch.from_numpy(hi_np).to(device).view(1, -1)

    # Class weights (for CE); not used inside distillation KL
    cls_w = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
    _ = torch.tensor(cls_w, dtype=torch.float32, device=device)  # (kept for possible future use)

    # DataLoaders (labels as class indices)
    bs = cfg["batch_size_gpu"] if device.type == "cuda" else cfg["batch_size_cpu"]
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                           batch_size=bs, shuffle=True, num_workers=4, pin_memory=(device.type=="cuda"))
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                            batch_size=bs, shuffle=False, num_workers=4, pin_memory=(device.type=="cuda"))
    te_loader  = DataLoader(TensorDataset(torch.from_numpy(X_te),  torch.from_numpy(y_te)),
                            batch_size=bs, shuffle=False, num_workers=4, pin_memory=(device.type=="cuda"))

    # Build models
    def build_model():
        return ResidualMLP2Logits(
            in_dim=len(feature_cols),
            hidden=tuple(cfg["mlp_hidden"]),
            p_drop=float(cfg["mlp_dropout"]),
            activation=cfg["mlp_activation"],
            use_batchnorm=bool(cfg["mlp_use_batchnorm"]),
            use_residual=bool(cfg["mlp_use_residual"])
        )

    # ----- Teacher -----
    teacher_name = "DistillTeacher-MLP"
    t_models_dir = ensure_dir(models_root / teacher_name)
    t_results_dir = ensure_dir(results_root / teacher_name)
    teacher = build_model()
    save_model_spec(teacher_name, teacher, cfg, feature_cols, t_results_dir)

    _ = train_teacher(teacher, tr_loader, val_loader, device, cfg, t_models_dir, lo_t, hi_t)

    # Teacher diagnostics (CLEAN)
    with torch.no_grad():
        p_tr, y_tru = eval_prob_pos(teacher, tr_loader, device)
        p_va, y_vau = eval_prob_pos(teacher, val_loader, device)
        p_te, y_teu = eval_prob_pos(teacher, te_loader,  device)
    yhat_tr = (p_tr >= 0.5).astype(int)
    yhat_va = (p_va >= 0.5).astype(int)
    yhat_te = (p_te >= 0.5).astype(int)

    m_tr = rich_metrics_binary(y_tru, p_tr, yhat_tr, cfg["ece_bins"]); m_tr["split"] = "train"
    m_va = rich_metrics_binary(y_vau, p_va, yhat_va, cfg["ece_bins"]); m_va["split"] = "val"
    m_te = rich_metrics_binary(y_teu, p_te, yhat_te, cfg["ece_bins"]); m_te["split"] = "test"
    for d, fn in [(m_tr,"metrics_train.json"), (m_va,"metrics_val.json"), (m_te,"metrics_test.json")]:
        save_json(d, t_results_dir / fn)

    # Threshold sweep on CLEAN VAL → apply to CLEAN TEST
    sweep_df, t_f1, t_j = sweep_thresholds(y_vau, p_va)
    sweep_df.to_csv(t_results_dir / "thresholds_val.csv", index=False)
    t_star = float(t_f1); yhat_opt = (p_te >= t_star).astype(int)
    m_test_opt = rich_metrics_binary(y_teu, p_te, yhat_opt, cfg["ece_bins"]); m_test_opt["threshold_used"] = t_star
    save_json(m_test_opt, t_results_dir / "metrics_test_at_opt_threshold.json")

    # Teacher adversarial eval (VAL+TEST)
    p_va_adv, y_va_adv, yhat_va_adv, m_va_adv = eval_adv(teacher, val_loader, device, cfg, lo_t, hi_t, cfg["ece_bins"])
    sweep_df_adv, t_f1_adv, _ = sweep_thresholds(y_va_adv, p_va_adv)
    sweep_df_adv.to_csv(t_results_dir / "thresholds_val_adv.csv", index=False)

    p_te_adv, y_te_adv, yhat_te_adv, m_te_adv = eval_adv(teacher, te_loader, device, cfg, lo_t, hi_t, cfg["ece_bins"])
    yhat_te_adv_opt = (p_te_adv >= float(t_f1_adv)).astype(int)
    m_te_adv_opt = rich_metrics_binary(y_te_adv, p_te_adv, yhat_te_adv_opt, cfg["ece_bins"])
    m_te_adv_opt["threshold_used"] = float(t_f1_adv)
    save_json(m_va_adv, t_results_dir / "metrics_val_adv.json")
    save_json(m_te_adv, t_results_dir / "metrics_test_adv.json")
    save_json(m_te_adv_opt, t_results_dir / "metrics_test_adv_at_opt_threshold.json")

    # Reports & plots (clean)
    save_text(classification_report_to_text(teacher_name, y_teu, yhat_te, p_te, cfg["ece_bins"]),
              t_results_dir / "classification_report.txt")
    plots_and_legacy(teacher_name, y_teu, p_te, yhat_te, t_results_dir, cfg["ece_bins"])

    print(f"[OK] Teacher saved -> {t_models_dir}")
    print(f"[OK] Teacher results -> {t_results_dir}")

    # ----- Student -----
    student_name = "DistillStudent-MLP"
    s_models_dir = ensure_dir(models_root / student_name)
    s_results_dir = ensure_dir(results_root / student_name)
    student = build_model()
    save_model_spec(student_name, student, cfg, feature_cols, s_results_dir)

    _ = train_student(student, teacher, tr_loader, val_loader, device, cfg, s_models_dir, lo_t, hi_t)

    # Student diagnostics (CLEAN)
    with torch.no_grad():
        sp_tr, sy_tru = eval_prob_pos(student, tr_loader, device)
        sp_va, sy_vau = eval_prob_pos(student, val_loader, device)
        sp_te, sy_teu = eval_prob_pos(student, te_loader,  device)
    syhat_tr = (sp_tr >= 0.5).astype(int)
    syhat_va = (sp_va >= 0.5).astype(int)
    syhat_te = (sp_te >= 0.5).astype(int)

    sm_tr = rich_metrics_binary(sy_tru, sp_tr, syhat_tr, cfg["ece_bins"]); sm_tr["split"] = "train"
    sm_va = rich_metrics_binary(sy_vau, sp_va, syhat_va, cfg["ece_bins"]); sm_va["split"] = "val"
    sm_te = rich_metrics_binary(sy_teu, sp_te, syhat_te, cfg["ece_bins"]); sm_te["split"] = "test"
    for d, fn in [(sm_tr,"metrics_train.json"), (sm_va,"metrics_val.json"), (sm_te,"metrics_test.json")]:
        save_json(d, s_results_dir / fn)

    # Threshold sweep on CLEAN VAL → CLEAN TEST
    sweep_df_s, s_t_f1, s_t_j = sweep_thresholds(sy_vau, sp_va)
    sweep_df_s.to_csv(s_results_dir / "thresholds_val.csv", index=False)
    s_star = float(s_t_f1); syhat_opt = (sp_te >= s_star).astype(int)
    sm_test_opt = rich_metrics_binary(sy_teu, sp_te, syhat_opt, cfg["ece_bins"]); sm_test_opt["threshold_used"] = s_star
    save_json(sm_test_opt, s_results_dir / "metrics_test_at_opt_threshold.json")

    # Student adversarial eval
    sp_va_adv, sy_va_adv, syhat_va_adv, sm_va_adv = eval_adv(student, val_loader, device, cfg, lo_t, hi_t, cfg["ece_bins"])
    sweep_df_s_adv, s_t_f1_adv, _ = sweep_thresholds(sy_va_adv, sp_va_adv)
    sweep_df_s_adv.to_csv(s_results_dir / "thresholds_val_adv.csv", index=False)

    sp_te_adv, sy_te_adv, syhat_te_adv, sm_te_adv = eval_adv(student, te_loader, device, cfg, lo_t, hi_t, cfg["ece_bins"])
    syhat_te_adv_opt = (sp_te_adv >= float(s_t_f1_adv)).astype(int)
    sm_te_adv_opt = rich_metrics_binary(sy_te_adv, sp_te_adv, syhat_te_adv_opt, cfg["ece_bins"])
    sm_te_adv_opt["threshold_used"] = float(s_t_f1_adv)
    save_json(sm_va_adv, s_results_dir / "metrics_val_adv.json")
    save_json(sm_te_adv, s_results_dir / "metrics_test_adv.json")
    save_json(sm_te_adv_opt, s_results_dir / "metrics_test_adv_at_opt_threshold.json")

    save_text(classification_report_to_text(student_name, sy_teu, syhat_te, sp_te, cfg["ece_bins"]),
              s_results_dir / "classification_report.txt")
    plots_and_legacy(student_name, sy_teu, sp_te, syhat_te, s_results_dir, cfg["ece_bins"])

    print(f"[OK] Student saved -> {s_models_dir}")
    print(f"[OK] Student results -> {s_results_dir}")
    print("\n[DONE] Adversarially-trained Defensive Distillation complete.")

    # Simple generalization gaps
    gaps = {
        "teacher": {
            "acc_gap_train_val": float(m_tr["accuracy"] - m_va["accuracy"]),
            "acc_gap_train_test": float(m_tr["accuracy"] - m_te["accuracy"]),
            "auc_gap_train_val": (None if (m_tr["roc_auc"] is None or m_va["roc_auc"] is None)
                                  else float(m_tr["roc_auc"] - m_va["roc_auc"])),
            "auc_gap_train_test": (None if (m_tr["roc_auc"] is None or m_te["roc_auc"] is None)
                                   else float(m_tr["roc_auc"] - m_te["roc_auc"]))
        },
        "student": {
            "acc_gap_train_val": float(sm_tr["accuracy"] - sm_va["accuracy"]),
            "acc_gap_train_test": float(sm_tr["accuracy"] - sm_te["accuracy"]),
            "auc_gap_train_val": (None if (sm_tr["roc_auc"] is None or sm_va["roc_auc"] is None)
                                  else float(sm_tr["roc_auc"] - sm_va["roc_auc"])),
            "auc_gap_train_test": (None if (sm_tr["roc_auc"] is None or sm_te["roc_auc"] is None)
                                   else float(sm_tr["roc_auc"] - sm_te["roc_auc"]))
        }
    }
    save_json(gaps, results_root / "generalization_gaps_teacher_student.json")

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup_cuda()
