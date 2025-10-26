#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attack_baseLine.py — Adversarial evaluation for Residual-MLP (tabular, binary)
FGSM, I-FGSM & PGD (L∞), with robust artifact loading and feature/split validation.

Key robustness improvements:
- Accepts multiple schemas for feature_columns.json:
    * ["f1","f2",...] OR [{"name":"f1"}, ...] OR {"feature_columns":[...]} / {"columns":[...]} / {"features":[...]}
- Validates and reorders features to EXACT training order when possible.
- Verifies in_dim against model_spec.json; raises helpful errors if mismatch.
- Accepts many split_indices.json key variants (train_idx/trainIndices/train/etc.).
- Clear logs & saved attack_config.json; prevents silent accuracy collapse.

Outputs (under <results_dir>/<Model>/_adv):
- metrics_clean.json
- metrics_fgsm_eps{...}.json
- metrics_ifgsm_eps{...}_a{...}_s{...}.json
- metrics_pgd_eps{...}_a{...}_s{...}.json
- sample_adv_{fgsm/ifgsm/pgd}_*.csv
- attack_summary.csv
- attack_config.json

Defaults set to run with:
    --csv features_extracted.csv
    --label-col label
    --models-dir models
    --results-dir results_attack_BaseLine
    --spec-results-dir results_baseLineMLP_training
    --model-name DL-MLP
    --split test
    --fgsm-eps 0.5
    --pgd-eps 0.50
    --pgd-alpha 0.05
    --pgd-steps 15
    --pgd-random-start
    --clip-mode std_k --clip-k 6
"""

from pathlib import Path
from datetime import datetime, timezone
import os, json, math, argparse, warnings, random
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix, log_loss
)
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# -------------------- Default CONFIG --------------------
CONFIG: Dict[str, Any] = {
    # Data & I/O
    "dataset_csv": "features_extracted.csv",
    "label_col": "label",
    "models_dir": "models",
    "results_dir": "results_attack_BaseLine",
    "spec_results_dir": "results_baseLineMLP_training",  # trainer's results dir (for model_spec.json)
    "model_name": "DL-MLP",
    "split": "test",                       # train|val|test
    "batch_size": 8192,
    "num_workers": 4,
    "random_state": 42,

    # Attacks
    "fgsm_eps": 0.5,                       # 0 disables FGSM
    "ifgsm_eps": 0.0,                      # 0 disables I-FGSM (enable with >0)
    "ifgsm_alpha": 0.0,                    # if <=0, auto-set to eps/steps
    "ifgsm_steps": 15,
    "pgd_eps": 0.50,                       # 0 disables PGD
    "pgd_alpha": 0.05,
    "pgd_steps": 15,
    "pgd_random_start": True,

    # Clamping: none|train_minmax|std_k
    "clip_mode": "std_k",
    "clip_k": 6.0,                         # used if clip_mode == std_k

    # Samples to save
    "save_samples": 200,

    # ---- Fallback model hyperparams (used only if spec is missing) ----
    "fallback_hidden": [512, 512, 256, 256, 128],
    "fallback_dropout": 0.2,
    "fallback_activation": "relu",         # relu|gelu|silu
    "fallback_use_batchnorm": True,
    "fallback_use_residual": True,
}

# -------------------- Utils --------------------
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def parse_hidden(s: str):
    if s is None: return None
    s = s.strip()
    if s == "": return None
    parts = [p for chunk in s.replace(",", " ").split() for p in [chunk] if p]
    return [int(x) for x in parts]

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -------------------- Robust loaders --------------------
def load_feature_columns(feat_path: Path, df_cols: List[str], label_col: str) -> List[str]:
    """
    Accepts any of:
      - ["f1","f2",...]
      - [{"name":"f1"}, {"name":"f2"}, ...]
      - {"feature_columns":[...]} or {"columns":[...]} or {"features":[...]}
    Returns a clean ordered list of feature names, guaranteed to exclude label_col.
    """
    raw = json.loads(feat_path.read_text(encoding="utf-8"))
    candidate: Optional[List[str]] = None

    def normalize_list(x):
        out = []
        for item in x:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and "name" in item and isinstance(item["name"], str):
                out.append(item["name"])
            else:
                raise ValueError(f"Unsupported feature entry in list: {item!r}")
        return out

    if isinstance(raw, list):
        candidate = normalize_list(raw)
    elif isinstance(raw, dict):
        for key in ["feature_columns", "columns", "features"]:
            if key in raw:
                if isinstance(raw[key], list):
                    candidate = normalize_list(raw[key])
                    break
        if candidate is None and len(raw) == 1:
            only_key = next(iter(raw.keys()))
            if isinstance(raw[only_key], list):
                candidate = normalize_list(raw[only_key])
    else:
        raise TypeError(f"feature_columns.json must be list or dict, got {type(raw).__name__}")

    if candidate is None or not candidate:
        raise ValueError("Could not parse any feature columns from feature_columns.json")

    # Ensure label not included
    candidate = [c for c in candidate if c != label_col]

    # Keep only columns that actually exist in the CSV; hard error on missing
    missing = [c for c in candidate if c not in df_cols]
    if missing:
        raise ValueError(
            "The following features from feature_columns.json are missing in the CSV: "
            + ", ".join(missing)
        )
    return candidate

def extract_indices(split_dict: Dict[str, Any], target: str, n: int) -> List[int]:
    """
    Return positional indices for 'train'/'val'/'test' from a flexible split_indices.json.
    Tries many common key variants. Falls back to full range if not found (with a warning).
    """
    variants = {
        "train": ["train_idx", "train_indices", "train", "tr_idx", "tr_indices"],
        "val":   ["val_idx", "val_indices", "validation_idx", "validation_indices", "val", "valid", "cal_idx", "cal_indices"],
        "test":  ["test_idx", "test_indices", "test", "te_idx", "te_indices"]
    }
    for key in variants[target]:
        if key in split_dict:
            idx = split_dict[key]
            if isinstance(idx, list):
                return idx
    for v in split_dict.values():
        if isinstance(v, dict):
            for key in variants[target]:
                if key in v and isinstance(v[key], list):
                    return v[key]
    print(f"[WARN] Could not find indices for split='{target}' in split_indices.json; using full dataset range [0..{n-1}]")
    return list(range(n))

def intersect_and_reorder(feature_cols: List[str], df_cols: List[str]) -> List[str]:
    """
    If CSV contains a superset or different order, reorder to feature_cols; ensure all present.
    """
    missing = [c for c in feature_cols if c not in df_cols]
    if missing:
        raise ValueError(
            "CSV is missing columns required by the trained model: " + ", ".join(missing)
        )
    return feature_cols

# -------------------- Metrics --------------------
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

# -------------------- Model --------------------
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
    def __init__(self, in_dim: int, hidden, p_drop=0.2,
                 activation="relu", use_batchnorm=True, use_residual=True):
        super().__init__()
        Act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []; prev = in_dim
        if use_residual:
            for h in hidden:
                layers.append(ResidualBlock(prev, h, p_drop=p_drop, activation=activation, use_bn=use_batchnorm))
                prev = h
        else:
            for h in hidden:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.BatchNorm1d(h) if use_batchnorm else nn.Identity())
                layers.append(Act(inplace=True) if activation == "relu" else Act())
                layers.append(nn.Dropout(p_drop))
                prev = h
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)

# -------------------- Adversarial attacks --------------------
@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    sig = nn.Sigmoid()
    outs, labs = [], []
    for xb, yb in loader:
        xb = xb.to(device).float()
        logits = model(xb)
        probs = sig(logits).cpu().numpy()
        outs.append(probs); labs.append(yb.numpy())
    return np.concatenate(outs), np.concatenate(labs)

def clamp_features(x_adv, x0, eps, clip_mode, clip_data):
    """Project to L∞ ball around x0 and (optionally) clamp to box in scaled space."""
    x_adv = torch.max(torch.min(x_adv, x0 + eps), x0 - eps)
    if clip_mode == "train_minmax":
        lo, hi = clip_data["min"], clip_data["max"]  # tensors [F]
        x_adv = torch.max(torch.min(x_adv, hi), lo)
    elif clip_mode == "std_k":
        k = float(clip_data["k"])
        x_adv = torch.clamp(x_adv, -k, +k)
    return x_adv

def fgsm_batch(model, xb, yb, eps, clip_mode, clip_data):
    """FGSM (Goodfellow et al. 2015): x_adv = x + eps * sign(∇_x L)."""
    model.eval()
    x0 = xb.clone().detach()
    xb = x0.clone().detach().requires_grad_(True)
    y = yb.float()
    logits = model(xb)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    model.zero_grad(set_to_none=True)
    loss.backward()
    grad_sign = xb.grad.detach().sign()
    x_adv = xb + eps * grad_sign
    x_adv = clamp_features(x_adv, x0, eps, clip_mode, clip_data)
    return x_adv.detach()

def pgd_batch(model, xb, yb, eps, alpha, steps, clip_mode, clip_data, random_start=True):
    """
    PGD (Madry et al. 2017) under L∞:
      x_0 = x + U(-eps, eps) if random_start else x
      for t in 1..T:
         x_{t+1} = Π_{B∞(x, eps)} [ x_t + alpha * sign(∇_x L) ]
    """
    model.eval()
    x0 = xb.clone().detach()
    if random_start:
        x_adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
        x_adv = clamp_features(x_adv, x0, eps, clip_mode, clip_data)
    else:
        x_adv = x0.clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        y = yb.float()
        logits = model(x_adv)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        model.zero_grad(set_to_none=True)
        if x_adv.grad is not None:
            x_adv.grad.zero_()
        loss.backward()
        grad_sign = x_adv.grad.detach().sign()
        x_adv = x_adv + alpha * grad_sign
        x_adv = clamp_features(x_adv.detach(), x0, eps, clip_mode, clip_data)
    return x_adv.detach()

def ifgsm_batch(model, xb, yb, eps, alpha, steps, clip_mode, clip_data):
    """
    I-FGSM (Kurakin et al. 2016): same update rule as PGD but NO random start.
    If alpha <= 0, we set alpha = eps / steps.
    """
    if alpha is None or alpha <= 0:
        alpha = float(eps) / float(max(steps, 1))
    return pgd_batch(model, xb, yb, eps=eps, alpha=alpha, steps=steps,
                     clip_mode=clip_mode, clip_data=clip_data, random_start=False)

# -------------------- Argparse --------------------
def build_arg_parser():
    p = argparse.ArgumentParser(description="FGSM / I-FGSM / PGD adversarial evaluation for Residual-MLP (tabular).")
    # Data & I/O
    p.add_argument("--csv", type=str, default=CONFIG["dataset_csv"])
    p.add_argument("--label-col", type=str, default=CONFIG["label_col"])
    p.add_argument("--models-dir", type=str, default=CONFIG["models_dir"])
    p.add_argument("--results-dir", type=str, default=CONFIG["results_dir"],
                   help="Where trainer wrote results/<Model>. Also used for adv outputs.")
    p.add_argument("--spec-results-dir", type=str, default=CONFIG["spec_results_dir"],
                   help="If model_spec.json lives in a DIFFERENT results dir than --results-dir, set this.")
    p.add_argument("--model-name", type=str, default=CONFIG["model_name"])
    p.add_argument("--split", type=str, choices=["train","val","test"], default=CONFIG["split"])
    p.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    p.add_argument("--num-workers", type=int, default=CONFIG["num_workers"])
    p.add_argument("--random-state", type=int, default=CONFIG["random_state"])

    # FGSM
    p.add_argument("--fgsm-eps", type=float, default=CONFIG["fgsm_eps"],
                   help="If > 0, run FGSM with this epsilon (scaled space).")

    # I-FGSM
    p.add_argument("--ifgsm-eps", type=float, default=CONFIG["ifgsm_eps"],
                   help="If > 0, run I-FGSM with this epsilon (scaled space).")
    p.add_argument("--ifgsm-alpha", type=float, default=CONFIG["ifgsm_alpha"],
                   help="Step size for I-FGSM; if <=0, uses eps/steps.")
    p.add_argument("--ifgsm-steps", type=int, default=CONFIG["ifgsm_steps"],
                   help="Number of I-FGSM steps.")

    # PGD
    p.add_argument("--pgd-eps", type=float, default=CONFIG["pgd_eps"],
                   help="If > 0, run PGD with this epsilon (scaled space).")
    p.add_argument("--pgd-alpha", type=float, default=CONFIG["pgd_alpha"],
                   help="Step size for PGD (scaled space).")
    p.add_argument("--pgd-steps", type=int, default=CONFIG["pgd_steps"],
                   help="Number of PGD steps.")
    p.add_argument("--pgd-random-start", action="store_true", default=CONFIG["pgd_random_start"],
                   help="Start PGD at a random point in the L∞ ball.")
    p.add_argument("--no-pgd-random-start", dest="pgd_random_start", action="store_false")

    # Clamping
    p.add_argument("--clip-mode", type=str, choices=["none","train_minmax","std_k"], default=CONFIG["clip_mode"])
    p.add_argument("--clip-k", type=float, default=CONFIG["clip_k"], help="Used when --clip-mode std_k.")

    # Samples to save
    p.add_argument("--save-samples", type=int, default=CONFIG["save_samples"], help="Save first N samples' norms.")

    # -------- Fallback hyperparams (used only if spec is missing) --------
    p.add_argument("--hidden-dims", type=str, default="",
                   help='Hidden sizes (space/comma separated) to reconstruct model if spec missing.')
    p.add_argument("--activation", type=str, choices=["relu","gelu","silu"], default=CONFIG["fallback_activation"])
    p.add_argument("--dropout", type=float, default=CONFIG["fallback_dropout"])
    p.add_argument("--use-batchnorm", action="store_true", default=CONFIG["fallback_use_batchnorm"])
    p.add_argument("--no-batchnorm", dest="use_batchnorm", action="store_false")
    p.add_argument("--use-residual", action="store_true", default=CONFIG["fallback_use_residual"])
    p.add_argument("--no-residual", dest="use_residual", action="store_false")
    return p

def apply_args_to_config(cfg, args):
    d = vars(args); cfg.update(d)
    parsed = parse_hidden(d.get("hidden_dims", ""))
    cfg["_fallback_hidden_overridden"] = parsed is not None and len(parsed or []) > 0
    if cfg["_fallback_hidden_overridden"]:
        cfg["fallback_hidden"] = parsed
    return cfg

# -------------------- Main --------------------
def main():
    args = build_arg_parser().parse_args()
    cfg = apply_args_to_config(CONFIG.copy(), args)
    seed_everything(int(cfg["random_state"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Paths
    models_root = Path(cfg["models_dir"])
    spec_root = Path(cfg["spec_results_dir"]) if cfg["spec_results_dir"] else Path(cfg["results_dir"])
    results_root = Path(cfg["results_dir"])
    global_models = models_root / "_global_dl"
    model_dir = models_root / cfg["model_name"]
    result_model_dir = results_root / cfg["model_name"]
    adv_dir = ensure_dir(result_model_dir / "_adv")

    # Save config snapshot for reproducibility
    save_json({k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}, adv_dir / "attack_config.json")

    # ---- Load scaler, features, indices
    scaler_path = global_models / "scaler.joblib"
    feat_path = global_models / "feature_columns.json"
    split_idx_path = global_models / "split_indices.json"
    assert scaler_path.exists(), f"Missing scaler: {scaler_path}"
    assert feat_path.exists(), f"Missing feature_columns: {feat_path}"
    assert split_idx_path.exists(), f"Missing split indices: {split_idx_path}"

    # ---- Load CSV
    csv_path = Path(cfg["csv"])
    assert csv_path.exists(), f"CSV not found: {csv_path}"
    df = pd.read_csv(csv_path)
    assert cfg["label_col"] in df.columns, f"Missing label column: {cfg['label_col']}"

    # Parse features robustly from JSON and validate against CSV
    feature_cols_json = load_feature_columns(feat_path, list(df.columns), cfg["label_col"])

    # ---- Read split indices (robust)
    split_idx_raw = json.loads(split_idx_path.read_text(encoding="utf-8"))
    n_rows = len(df)
    if cfg["split"] == "train":
        idx = extract_indices(split_idx_raw, "train", n_rows)
    elif cfg["split"] == "val":
        idx = extract_indices(split_idx_raw, "val", n_rows)
    else:
        idx = extract_indices(split_idx_raw, "test", n_rows)

    # ---- Label mapping
    def map_label(v):
        if isinstance(v, (int, np.integer)): return int(v)
        s = str(v).strip().lower()
        return 1 if s in {"1","true","malicious","phishing","malware","bad"} else 0

    df[cfg["label_col"]] = df[cfg["label_col"]].apply(map_label).astype(np.int64)

    # ---- Load / verify model spec (if exists)
    spec_path = spec_root / cfg["model_name"] / "model_spec.json"
    spec = None
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        in_dim_spec = int(spec["in_dim"])
        print(f"[MODEL] Spec loaded: {spec_path} (in_dim={in_dim_spec})")
    else:
        print(f"[WARN] model_spec.json NOT found at {spec_path}")
        print("      Reconstructing from CLI/CONFIG. If unintended, pass --spec-results-dir to where training wrote specs.")
        in_dim_spec = None

    # Finalize feature order to EXACT training order:
    feature_cols = intersect_and_reorder(feature_cols_json, list(df.columns))

    # If spec has in_dim, enforce dimensionality match here (pre-scaler)
    if in_dim_spec is not None and len(feature_cols) != in_dim_spec:
        raise ValueError(
            f"Feature dimension mismatch: feature_columns.json gives {len(feature_cols)} features "
            f"but model_spec.json expects in_dim={in_dim_spec}. "
            f"Fix your feature_columns.json or ensure you are pointing to the correct training artifacts."
        )

    # ---- Prepare X/y with chosen split (iloc = positional)
    X_raw = df.iloc[idx][feature_cols].to_numpy(dtype=np.float32)
    y = df.iloc[idx][cfg["label_col"]].to_numpy(dtype=np.int64)

    # ---- Load scaler and transform
    scaler: StandardScaler = joblib.load(scaler_path)
    X = scaler.transform(X_raw).astype(np.float32)

    # ---- Optional clip bounds pre-computation
    clip_data = {}
    if cfg["clip_mode"] == "train_minmax":
        train_idx = extract_indices(split_idx_raw, "train", n_rows)
        X_train_raw = df.iloc[train_idx][feature_cols].to_numpy(dtype=np.float32)
        X_train_scaled = scaler.transform(X_train_raw).astype(np.float32)
        x_min = torch.from_numpy(np.min(X_train_scaled, axis=0))
        x_max = torch.from_numpy(np.max(X_train_scaled, axis=0))
        clip_data = {"min": x_min.to(device), "max": x_max.to(device)}
    elif cfg["clip_mode"] == "std_k":
        clip_data = {"k": float(cfg["clip_k"])}

    # ---- DataLoader
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    loader = DataLoader(
        ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        pin_memory=(device.type == "cuda")
    )

    # ---- Build model & load weights
    if spec is not None:
        in_dim = int(spec["in_dim"])
        hidden = list(spec["hidden"])
        activation = spec.get("activation", "relu")
        use_bn = bool(spec.get("use_batchnorm", True))
        use_residual = bool(spec.get("use_residual", True))
        dropout = float(spec.get("dropout", 0.2))
    else:
        in_dim = len(feature_cols)
        hidden = list(cfg["fallback_hidden"])
        activation = cfg["activation"]
        use_bn = bool(cfg["use_batchnorm"])
        use_residual = bool(cfg["use_residual"])
        dropout = float(cfg["dropout"])

    model = MLPNet(in_dim=in_dim, hidden=hidden, p_drop=dropout,
                   activation=activation, use_batchnorm=use_bn, use_residual=use_residual).to(device)

    ckpt_path = model_dir / "model.pt"
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[MODEL] Loaded {cfg['model_name']} | in_dim={in_dim} | hidden={hidden} | residual={use_residual} | act={activation} | bn={use_bn}")

    # ---- Evaluate clean
    clean_probs, labels = predict_proba(model, loader, device)
    clean_preds = (clean_probs >= 0.5).astype(np.int64)
    clean_metrics = rich_metrics(labels, clean_probs, clean_preds, proba=clean_probs, ece_bins=15)
    clean_metrics.update({"split": cfg["split"], "timestamp": now_iso(), "attack": "clean"})
    save_json(clean_metrics, adv_dir / "metrics_clean.json")
    print(f"[CLEAN] acc={clean_metrics['accuracy']:.4f} auc={clean_metrics['roc_auc']} f1={clean_metrics['f1']:.4f}")

    # For summary CSV
    summary_rows = []
    def add_summary_row(name, params, metrics, extra=None):
        row = {"attack": name, **(params or {})}
        for k in ["accuracy","f1","roc_auc","pr_auc","balanced_accuracy","mcc","ece","brier","log_loss_ce"]:
            row[k] = metrics.get(k, None)
        if extra: row.update(extra)
        summary_rows.append(row)
    add_summary_row("clean", {"split": cfg["split"]}, clean_metrics)

    ece_bins = 15
    sig = nn.Sigmoid()

    # ---- FGSM ----
    if cfg["fgsm_eps"] and float(cfg["fgsm_eps"]) > 0.0:
        eps = float(cfg["fgsm_eps"])
        y_all = []; prob_all = []; pred_all = []
        l2_norms = []; linf_norms = []
        saved_rows = []; processed = 0

        for xb_cpu, yb_cpu in loader:
            xb = xb_cpu.to(device).float()
            yb = yb_cpu.to(device).float()

            x_adv = fgsm_batch(model, xb, yb, eps=eps, clip_mode=cfg["clip_mode"], clip_data=clip_data)

            with torch.no_grad():
                logits = model(x_adv)
                probs = sig(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(np.int64)

            prob_all.append(probs)
            pred_all.append(preds)
            y_all.append(yb_cpu.numpy())

            delta = (x_adv - xb).detach().cpu().numpy()
            linf_norms.append(np.max(np.abs(delta), axis=1))
            l2_norms.append(np.linalg.norm(delta, ord=2, axis=1))

            if len(saved_rows) < int(cfg["save_samples"]):
                n_take = min(int(cfg["save_samples"]) - len(saved_rows), len(xb_cpu))
                for i in range(n_take):
                    saved_rows.append({
                        "idx": int(processed + i),
                        "y": int(yb_cpu[i].item()),
                        "linf": float(np.max(np.abs(delta[i]))),
                        "l2": float(np.linalg.norm(delta[i], ord=2))
                    })
            processed += len(xb_cpu)

        probs = np.concatenate(prob_all)
        preds = np.concatenate(pred_all)
        ys = np.concatenate(y_all)

        metrics = rich_metrics(ys, probs, preds, proba=probs, ece_bins=ece_bins)
        metrics.update({
            "attack": "fgsm",
            "eps": eps,
            "clip_mode": cfg["clip_mode"],
            "split": cfg["split"],
            "timestamp": now_iso(),
            "delta_linf_mean": float(np.mean(np.concatenate(linf_norms))),
            "delta_l2_mean": float(np.mean(np.concatenate(l2_norms))),
        })
        save_json(metrics, adv_dir / f"metrics_fgsm_eps{eps}.json")
        add_summary_row("fgsm", {"eps": eps, "split": cfg["split"], "clip_mode": cfg["clip_mode"]}, metrics)

        if saved_rows:
            pd.DataFrame(saved_rows).to_csv(adv_dir / f"sample_adv_fgsm_eps{eps}.csv", index=False)

        print(f"[FGSM eps={eps}] acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']} f1={metrics['f1']:.4f}")

    # ---- I-FGSM ----
    if cfg["ifgsm_eps"] and float(cfg["ifgsm_eps"]) > 0.0:
        eps = float(cfg["ifgsm_eps"])
        steps = int(cfg["ifgsm_steps"])
        alpha = float(cfg["ifgsm_alpha"]) if cfg["ifgsm_alpha"] is not None else 0.0
        if alpha <= 0:
            alpha = eps / float(max(steps, 1))

        y_all = []; prob_all = []; pred_all = []
        l2_norms = []; linf_norms = []
        saved_rows = []; processed = 0

        for xb_cpu, yb_cpu in loader:
            xb = xb_cpu.to(device).float()
            yb = yb_cpu.to(device).float()

            x_adv = ifgsm_batch(model, xb, yb, eps=eps, alpha=alpha, steps=steps,
                                clip_mode=cfg["clip_mode"], clip_data=clip_data)

            with torch.no_grad():
                logits = model(x_adv)
                probs = sig(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(np.int64)

            prob_all.append(probs)
            pred_all.append(preds)
            y_all.append(yb_cpu.numpy())

            delta = (x_adv - xb).detach().cpu().numpy()
            linf_norms.append(np.max(np.abs(delta), axis=1))
            l2_norms.append(np.linalg.norm(delta, ord=2, axis=1))

            if len(saved_rows) < int(cfg["save_samples"]):
                n_take = min(int(cfg["save_samples"]) - len(saved_rows), len(xb_cpu))
                for i in range(n_take):
                    saved_rows.append({
                        "idx": int(processed + i),
                        "y": int(yb_cpu[i].item()),
                        "linf": float(np.max(np.abs(delta[i]))),
                        "l2": float(np.linalg.norm(delta[i], ord=2))
                    })
            processed += len(xb_cpu)

        probs = np.concatenate(prob_all)
        preds = np.concatenate(pred_all)
        ys = np.concatenate(y_all)

        metrics = rich_metrics(ys, probs, preds, proba=probs, ece_bins=ece_bins)
        metrics.update({
            "attack": "ifgsm",
            "eps": eps, "alpha": alpha, "steps": steps,
            "clip_mode": cfg["clip_mode"],
            "split": cfg["split"],
            "timestamp": now_iso(),
            "delta_linf_mean": float(np.mean(np.concatenate(linf_norms))),
            "delta_l2_mean": float(np.mean(np.concatenate(l2_norms))),
        })
        save_json(metrics, adv_dir / f"metrics_ifgsm_eps{eps}_a{alpha}_s{steps}.json")
        add_summary_row("ifgsm", {"eps": eps, "alpha": alpha, "steps": steps,
                                  "split": cfg["split"], "clip_mode": cfg["clip_mode"]}, metrics)

        if saved_rows:
            pd.DataFrame(saved_rows).to_csv(adv_dir / f"sample_adv_ifgsm_eps{eps}_a{alpha}_s{steps}.csv", index=False)

        print(f"[I-FGSM eps={eps}, alpha={alpha}, steps={steps}] "
              f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']} f1={metrics['f1']:.4f}")

    # ---- PGD ----
    if cfg["pgd_eps"] and float(cfg["pgd_eps"]) > 0.0:
        eps = float(cfg["pgd_eps"])
        alpha = float(cfg["pgd_alpha"])
        steps = int(cfg["pgd_steps"])
        rnd = bool(cfg["pgd_random_start"])

        y_all = []; prob_all = []; pred_all = []
        l2_norms = []; linf_norms = []
        saved_rows = []; processed = 0

        for xb_cpu, yb_cpu in loader:
            xb = xb_cpu.to(device).float()
            yb = yb_cpu.to(device).float()

            x_adv = pgd_batch(model, xb, yb, eps=eps, alpha=alpha, steps=steps,
                              clip_mode=cfg["clip_mode"], clip_data=clip_data,
                              random_start=rnd)

            with torch.no_grad():
                logits = model(x_adv)
                probs = sig(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(np.int64)

            prob_all.append(probs)
            pred_all.append(preds)
            y_all.append(yb_cpu.numpy())

            delta = (x_adv - xb).detach().cpu().numpy()
            linf_norms.append(np.max(np.abs(delta), axis=1))
            l2_norms.append(np.linalg.norm(delta, ord=2, axis=1))

            if len(saved_rows) < int(cfg["save_samples"]):
                n_take = min(int(cfg["save_samples"]) - len(saved_rows), len(xb_cpu))
                for i in range(n_take):
                    saved_rows.append({
                        "idx": int(processed + i),
                        "y": int(yb_cpu[i].item()),
                        "linf": float(np.max(np.abs(delta[i]))),
                        "l2": float(np.linalg.norm(delta[i], ord=2))
                    })
            processed += len(xb_cpu)

        probs = np.concatenate(prob_all)
        preds = np.concatenate(pred_all)
        ys = np.concatenate(y_all)

        metrics = rich_metrics(ys, probs, preds, proba=probs, ece_bins=ece_bins)
        metrics.update({
            "attack": "pgd",
            "eps": eps, "alpha": alpha, "steps": steps, "random_start": rnd,
            "clip_mode": cfg["clip_mode"],
            "split": cfg["split"],
            "timestamp": now_iso(),
            "delta_linf_mean": float(np.mean(np.concatenate(linf_norms))),
            "delta_l2_mean": float(np.mean(np.concatenate(l2_norms))),
        })
        save_json(metrics, adv_dir / f"metrics_pgd_eps{eps}_a{alpha}_s{steps}.json")
        add_summary_row("pgd", {"eps": eps, "alpha": alpha, "steps": steps, "random_start": rnd,
                                "split": cfg["split"], "clip_mode": cfg["clip_mode"]}, metrics)

        if saved_rows:
            pd.DataFrame(saved_rows).to_csv(adv_dir / f"sample_adv_pgd_eps{eps}_a{alpha}_s{steps}.csv", index=False)

        print(f"[PGD eps={eps}, alpha={alpha}, steps={steps}, random_start={rnd}] "
              f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']} f1={metrics['f1']:.4f}")

    # ---- Summary CSV ----
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(adv_dir / "attack_summary.csv", index=False)
        print(f"[OK] Wrote summary -> {adv_dir/'attack_summary.csv'}")

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    main()
