#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_and_train_adv_detector.py

Phase A: Generate a *balanced* adversarial-detector dataset from features_extracted.csv
         (writes features_adversarial_defense_dataset.csv) with detailed tqdm logs.
         - Balance ONLY on is_adv (cap ADV <= ratio * NAT).
         - Evenly distribute ADV budget across PRESENT source models.
         - Optionally distribute per-model budget across attack families/recipes.
         - Guardrails on per-parent caps; clear guidance when capacity is low.

Phase B: Train multiple *adversarial detectors* on the generated dataset and keep ONLY
         the best model by validation AUROC (pos class = is_adv==1).
         - Preserves your folder structure and artifact names.
         - Only the *metrics JSON contents* adopt the richer schema:
             accuracy, precision, recall, f1, balanced_accuracy, mcc, kappa,
             roc_auc, pr_auc, specificity, confusion, brier, ece, log_loss_ce,
             samples, split, timestamp

Notes
-----
- Expects a StandardScaler and feature schema at models/_global by default.
  If missing, this script will *create them automatically* from features_extracted.csv
  (fit on a 70/30 train split, persisted for consistency).
- Source models attacked by default (skips missing): DL-MLP (you can add others later)
- Uses GPU where available for surrogate training/PGD; LightGBM tries GPU first then CPU.

Author: you
"""
from __future__ import annotations

import os, json, gc, math, warnings, random, argparse, hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --------------------- ML libs (lazy failover) ---------------------
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# LightGBM
import lightgbm as lgb

# XGBoost (optional)
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# sklearn bits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, log_loss, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

# Torch (surrogates + PGD/CW)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# --------------------- DEFAULT CONFIG ---------------------
CFG: Dict[str, Any] = {
    # I/O and names
    "input_csv": "features_extracted.csv",
    "defense_csv": "features_adversarial_defense_dataset.csv",
    "models_dir": "models",
    "global_dir": "models/_global",
    "results_dir": "results_defense_features",
    "model_dir_name": "Defense-LGBM",

    # source models (presence checked)
    "source_models": ["DL-MLP"],

    # attacks to use
    "attacks": ["FGSM", "PGD", "CW", "NOISE"],

    # random/seed
    "random_state": 42,

    # balancing knobs (on is_adv only)
    "target_adv_to_nat_ratio": 1.0,  # ADV cap = ratio * NAT
    "max_adv_per_parent": 5,         # cap ADV per original parent row
    "nat_cap": None,                 # optional downsample of NAT rows before balancing
    "distribute_budget_by_attack": True,

    # which parents to attack (defaults to test split)
    "use_test_split_for_attacks": True,
    "max_attack_parents": None,      # limit parents used for crafting

    # flush chunk size for streaming csv
    "flush_every_rows": 200_000,

    # tqdm display
    "tqdm_ncols": 110,

    # surrogate / torch attack batch sizes
    "tab_attack_bs": 4096,
    "lin_attack_bs": 65536,

    # surrogate training
    "surr_base_epochs": 6,
    "surr_base_lr": 3e-4,
    "surr_base_wd": 1e-5,
    "surr_ft_epochs": 6,
    "surr_ft_lr": 3e-4,
    "surr_ft_wd": 1e-5,

    # FGSM/PGD/CW recipes in z-space
    "fgsm_eps_list": [0.2, 0.4, 0.6],
    "pgd_recipes": [
        (0.2, 0.05, 10, 1),
        (0.4, 0.05, 20, 2),
        (0.6, 0.10, 30, 4),
    ],
    "cw_steps": 50,
    "cw_lr": 0.05,
    "cw_c": 1.0,
    "cw_kappa": 0.0,
    "cw_l2_clip": 0.6,

    # noise baselines
    "noise_uniform_eps_list": [0.2, 0.4, 0.6],
    "noise_gauss_sigma_list": [0.05, 0.10, 0.20],
    "noise_dropout_p_list": [0.02, 0.05],

    # detector training config
    "train_ratio": 0.70,
    "val_ratio":   0.10,
    "test_ratio":  0.20,
    "pred_chunk_rows": 100_000,

    # LightGBM hyperparams
    "lgbm": {
        "num_boost_round": 4000,
        "early_stopping_rounds": 200,
        "learning_rate": 0.03,
        "num_leaves": 128,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "verbose_eval": 50,
    },
    # XGB hyp
    "xgb": {
        "n_estimators": 10000,
        "learning_rate": 0.05,
        "max_depth": 8,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "early_stopping_rounds": 200,
        "verbose_eval": 50,
    },
    # LogReg hyp
    "logreg": {
        "C": 1.0,
        "max_iter": 4000,
        "n_jobs": -1,
        "class_weight": "balanced",
        "solver": "saga",
        "penalty": "l2",
    },
}

NON_FEATURE_COLS = {
    "orig_label", "is_adv", "attack_type", "source_model", "parent_idx"
}

# ===================== UTILITIES =====================
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def save_json(obj, p: Path):
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def detect_numeric_features(df: pd.DataFrame) -> List[str]:
    feats = [c for c in df.columns if c not in NON_FEATURE_COLS and c.lower() != "label"]
    feats = [c for c in feats if pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce"))]
    if not feats:
        raise AssertionError("No numeric feature columns found.")
    return feats

def map_label(v) -> int:
    if isinstance(v, (int, np.integer)): return int(v)
    s = str(v).strip().lower()
    return 1 if s in {"1","true","malicious","phishing","malware","bad"} else 0

# ===================== PREPROCESSOR & SCHEMA =====================
def build_or_load_scaler_and_schema(df: pd.DataFrame, global_dir: Path, seed: int) -> Tuple[StandardScaler, List[str]]:
    scaler_path = global_dir / "scaler.joblib"
    feat_path   = global_dir / "feature_columns.json"
    if scaler_path.exists() and feat_path.exists():
        scaler: StandardScaler = joblib.load(scaler_path)
        saved = json.loads(feat_path.read_text(encoding="utf-8"))
        feature_cols = list(saved.get("feature_columns", [])) if isinstance(saved, dict) else list(saved)
        if feature_cols:
            print(f"[INFO] Reusing scaler & feature schema from {global_dir}")
            return scaler, feature_cols

    print("[INFO] Creating scaler and feature schema (first time)...")
    feats = detect_numeric_features(df)
    y = df["label"].apply(map_label).astype(int).to_numpy() if "label" in df.columns else np.zeros(len(df), dtype=int)
    idx_train, _ = train_test_split(np.arange(len(df)), test_size=0.30, random_state=seed, stratify=y if y.sum() and y.sum()!=len(y) else None)
    X_train = pd.DataFrame({c: pd.to_numeric(df.loc[idx_train, c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32) for c in feats})[feats].to_numpy(np.float32)
    scaler = StandardScaler().fit(X_train)
    ensure_dir(global_dir)
    joblib.dump(scaler, scaler_path)
    save_json({"feature_columns": feats}, feat_path)
    print(f"[OK] Saved scaler -> {scaler_path}\n[OK] Saved feature schema -> {feat_path}")
    return scaler, feats

def load_tabular_scaled(df: pd.DataFrame, global_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str], StandardScaler, Tuple[np.ndarray, np.ndarray]]:
    scaler_path = global_dir / "scaler.joblib"
    feat_path   = global_dir / "feature_columns.json"
    assert scaler_path.exists(), f"Missing scaler at {scaler_path}"
    assert feat_path.exists(),   f"Missing schema at {feat_path}"
    scaler: StandardScaler = joblib.load(scaler_path)
    saved = json.loads(feat_path.read_text(encoding="utf-8"))
    feature_cols = list(saved.get("feature_columns", [])) if isinstance(saved, dict) else list(saved)
    assert feature_cols, "feature_columns.json has empty feature_columns"

    X_df = pd.DataFrame(index=df.index)
    means = getattr(scaler, "mean_", None)
    for i, col in enumerate(feature_cols):
        s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mean_val = 0.0 if means is None else float(means[i])
        X_df[col] = s.fillna(mean_val).astype(np.float32)
    X = X_df[feature_cols].to_numpy(np.float32)
    Xz = scaler.transform(X).astype(np.float32, copy=False)
    z_min = Xz.min(axis=0)
    z_max = Xz.max(axis=0)
    return X, Xz, feature_cols, scaler, (z_min, z_max)

# ===================== DOMAIN ENFORCEMENT =====================
def infer_feature_domains(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, set]:
    domains = {"binary": set(), "ratio": set(), "intish": set(), "nonneg": set()}
    for c in feature_cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        uniq = set(pd.unique(s.astype(np.float32)))
        lowc = c.lower()
        if uniq.issubset({0.0, 1.0}): domains["binary"].add(c)
        if "ratio" in lowc or "fraction" in lowc: domains["ratio"].add(c)
        if any(k in lowc for k in ["count","length"]) or lowc.startswith("num_"):
            domains["intish"].add(c); domains["nonneg"].add(c)
        if any(k in lowc for k in [
            "count","length","digit","underscore","dash","dot","semicolon",
            "question_mark","hash_char","equal","percent_char","ampersand",
            "at_char","tilde_char","double_slash"
        ]):
            domains["nonneg"].add(c)
    typical_flags = {"ip_as_hostname","exe_in_url","https_in_url","ftp_used","js_used","css_used"}
    for f in typical_flags.intersection(feature_cols):
        domains["binary"].add(f)
    return domains

def enforce_domains(X_raw: np.ndarray, feature_cols: List[str], domains: Dict[str, set]) -> np.ndarray:
    col_idx = {c: i for i, c in enumerate(feature_cols)}
    for c in domains["ratio"]:
        i = col_idx[c]; X_raw[:, i] = np.clip(X_raw[:, i], 0.0, 1.0)
    for c in domains["nonneg"]:
        i = col_idx[c]; X_raw[:, i] = np.maximum(X_raw[:, i], 0.0)
    for c in domains["intish"]:
        i = col_idx[c]; X_raw[:, i] = np.rint(X_raw[:, i])
    for c in domains["binary"]:
        i = col_idx[c]; X_raw[:, i] = (X_raw[:, i] >= 0.5).astype(np.float32)
    return X_raw

# ===================== SURROGATES & ATTACKS =====================
def unwrap_calibrated(estimator):
    if isinstance(estimator, CalibratedClassifierCV):
        if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
            inner = estimator.calibrated_classifiers_[0]
            base = getattr(inner, "estimator", None) or getattr(inner, "base_estimator", None)
            if base is not None: return base
    return estimator

def linear_wb(model):
    base = unwrap_calibrated(model)
    assert hasattr(base, "coef_") and hasattr(base, "intercept_"), "Not a linear model with coef_/intercept_."
    w = np.array(base.coef_, dtype=np.float32).reshape(-1)
    b = float(np.array(base.intercept_, dtype=np.float32).reshape(-1)[0])
    return w, b

class MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 128, 64), p_drop=0.2):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.BatchNorm1d(h), nn.Dropout(p_drop)]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)
    def forward(self, x):  # returns logit
        return self.head(self.backbone(x)).squeeze(-1)

class SurrogateMLP(nn.Module):
    def __init__(self, in_dim, hidden=(256,128,64), p_drop=0.1):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(p_drop)]
            prev = h
        self.f = nn.Sequential(*layers, nn.Linear(prev, 1))
    def forward(self, x):  # logit
        return self.f(x).squeeze(-1)

def train_surrogate_base(in_dim, Xz_tr, y_tr, device, epochs=6, lr=3e-4, wd=1e-5, num_workers=2):
    model = SurrogateMLP(in_dim=in_dim).to(device).train()
    pos = float((y_tr == 1).sum()); neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)
    ds = TensorDataset(torch.from_numpy(Xz_tr).float(), torch.from_numpy(y_tr.astype(np.float32)))
    dl = DataLoader(ds, batch_size=8192, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_state, best_loss, patience, noimp = None, float("inf"), 2, 0
    for ep in range(1, epochs+1):
        run, n = 0.0, 0
        for xb, yb in tqdm(dl, desc=f"Surr-Base epoch {ep}/{epochs}", leave=False, ncols=CFG["tqdm_ncols"]):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_bce(logits, yb)
            loss.backward(); opt.step()
            run += loss.item() * xb.size(0); n += xb.size(0)
        avg = run / max(1, n)
        print(f"[Surr-Base] epoch {ep}/{epochs} loss={avg:.6f}")
        if avg < best_loss - 1e-6:
            best_loss, best_state, noimp = avg, {k:v.detach().cpu() for k,v in model.state_dict().items()}, 0
        else:
            noimp += 1
            if noimp >= patience: break
    if best_state is None: best_state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    model.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    model.eval()
    return model

def distill_from_base(base_model: SurrogateMLP, teacher, Xz_tr, device, tag, epochs=6, lr=3e-4, wd=1e-5, num_workers=2):
    if hasattr(teacher, "predict_proba"):
        soft = teacher.predict_proba(Xz_tr)
        soft = soft[:,1] if isinstance(soft, np.ndarray) and soft.ndim == 2 else np.asarray(soft).ravel()
    elif hasattr(teacher, "decision_function"):
        df = teacher.decision_function(Xz_tr)
        soft = 1.0/(1.0+np.exp(-np.asarray(df).ravel()))
    elif isinstance(teacher, nn.Module):
        tdev = next(teacher.parameters()).device
        with torch.no_grad():
            xb = torch.from_numpy(Xz_tr).float().to(tdev)
            soft = torch.sigmoid(teacher(xb)).detach().cpu().numpy()
    else:
        soft = teacher.predict(Xz_tr).astype(np.float32)
    mdl = SurrogateMLP(in_dim=Xz_tr.shape[1]).to(device)
    mdl.load_state_dict(base_model.state_dict()); mdl.train()
    ds = TensorDataset(torch.from_numpy(Xz_tr).float(), torch.from_numpy(soft.astype(np.float32)))
    dl = DataLoader(ds, batch_size=8192, shuffle=True, num_workers=num_workers, pin_memory=(device.type=="cuda"))
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    best_state, best_loss, patience, noimp = None, float("inf"), 2, 0
    for ep in range(1, epochs+1):
        run, n = 0.0, 0
        for xb, sb in tqdm(dl, desc=f"Distill {tag} epoch {ep}/{epochs}", leave=False, ncols=CFG["tqdm_ncols"]):
            xb, sb = xb.to(device), sb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = mdl(xb)
            loss = F.binary_cross_entropy_with_logits(logits, sb)
            loss.backward(); opt.step()
            run += loss.item() * xb.size(0); n += xb.size(0)
        avg = run / max(1, n)
        print(f"[Distill {tag}] epoch {ep}/{epochs} loss={avg:.6f}")
        if avg < best_loss - 1e-6:
            best_loss, best_state, noimp = avg, {k:v.detach().cpu() for k,v in mdl.state_dict().items()}, 0
        else:
            noimp += 1
            if noimp >= patience: break
    if best_state is None: best_state = {k:v.detach().cpu() for k,v in mdl.state_dict().items()}
    mdl.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    mdl.eval()
    return mdl

def torch_model_step_grad(model, xa, yb):
    xa.requires_grad_(True)
    logit = model(xa)
    loss = F.binary_cross_entropy_with_logits(logit, yb)
    grad = torch.autograd.grad(loss, xa, retain_graph=False)[0]
    return grad, logit

def attack_torch_pgd_restarts(model, Xz, y, eps, alpha, steps, device, z_min, z_max, batch_size, restarts=1):
    N, D = Xz.shape
    zmin_t = torch.from_numpy(z_min).to(device)
    zmax_t = torch.from_numpy(z_max).to(device)
    best_adv = np.empty_like(Xz, dtype=np.float32)
    bs = max(1, int(batch_size))
    ptr = 0
    pbar = tqdm(total=N, desc=f"PGD eps={eps} a={alpha} s={steps} r={restarts}", ncols=CFG["tqdm_ncols"])
    while ptr < N:
        end = min(N, ptr + bs)
        try:
            x0 = torch.from_numpy(Xz[ptr:end]).float().to(device)
            yb = torch.from_numpy(y[ptr:end].astype(np.float32)).to(device)
            best_chunk, best_loss = None, None
            for _ in range(max(1, int(restarts))):
                xa = x0.clone() if steps == 1 else x0 + (2*eps*torch.rand_like(x0) - eps)
                xa = torch.max(torch.min(xa, x0 + eps), x0 - eps)
                xa = torch.max(torch.min(xa, zmax_t), zmin_t).detach()
                for _ in range(max(1, int(steps))):
                    xa.requires_grad_(True)
                    grad, _ = torch_model_step_grad(model, xa, yb)
                    xa = (xa + alpha * torch.sign(grad)).detach()
                    xa = torch.max(torch.min(xa, x0 + eps), x0 - eps)
                    xa = torch.max(torch.min(xa, zmax_t), zmin_t).detach()
                xa.requires_grad_(True)
                logit = model(xa)
                loss = F.binary_cross_entropy_with_logits(logit, yb, reduction="none").sum().detach()
                if best_chunk is None or loss > best_loss:
                    best_chunk, best_loss = xa.detach(), loss
            best_adv[ptr:end] = best_chunk.cpu().numpy().astype(np.float32, copy=False)
            ptr = end
            pbar.update(end - (pbar.n))
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 1 and torch.cuda.is_available():
                cleanup_cuda(); bs //= 2
                print(f"[WARN] OOM in PGD; retry with batch_size={bs}")
                continue
            pbar.close(); raise
    pbar.close()
    return best_adv

def attack_torch_cw_l2(model, Xz, y, device, z_min, z_max, steps=50, lr=0.05, c=1.0, kappa=0.0, l2_clip=None, batch_size=4096):
    N, D = Xz.shape
    y_pm_np = (2.0 * y.astype(np.float32) - 1.0)
    zmin_t = torch.from_numpy(z_min).to(device)
    zmax_t = torch.from_numpy(z_max).to(device)
    adv = np.empty_like(Xz, dtype=np.float32)
    bs = max(1, int(batch_size))
    pbar = tqdm(total=N, desc=f"CW-L2 steps={steps}", ncols=CFG["tqdm_ncols"])
    ptr = 0
    while ptr < N:
        end = min(N, ptr + bs)
        x0 = torch.from_numpy(Xz[ptr:end]).float().to(device)
        y_pm = torch.from_numpy(y_pm_np[ptr:end]).float().to(device)
        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.SGD([delta], lr=lr)
        for _ in range(max(1, int(steps))):
            opt.zero_grad()
            xa = x0 + delta
            xa = torch.max(torch.min(xa, zmax_t), zmin_t)
            logit = model(xa)
            loss_margin = F.relu(kappa - y_pm * logit).mean()
            loss_l2 = (delta * delta).sum(dim=1).mean()
            loss = loss_l2 + c * loss_margin
            loss.backward(); opt.step()
            if l2_clip is not None and l2_clip > 0:
                with torch.no_grad():
                    d = delta
                    nrm = torch.norm(d.view(d.size(0), -1), dim=1, keepdim=True) + 1e-12
                    fac = torch.clamp(l2_clip / nrm, max=1.0)
                    delta.mul_(fac.view(-1, 1))
            with torch.no_grad():
                xa = torch.max(torch.min(x0 + delta, zmax_t), zmin_t)
                delta.copy_(xa - x0)
        adv[ptr:end] = (x0 + delta).detach().cpu().numpy().astype(np.float32, copy=False)
        ptr = end
        pbar.update(end - (pbar.n))
    pbar.close()
    return adv

def attack_linear_batched(estimator, Xz, y, steps, eps, alpha, *, loss_kind="logistic", batch=65536, random_start=False):
    w, b = linear_wb(estimator)
    X0 = Xz.astype(np.float32, copy=False)
    Xa = X0.copy()
    if random_start:
        Xa = np.clip(Xa + np.random.uniform(-eps, eps, size=Xa.shape).astype(np.float32), X0 - eps, X0 + eps)
    steps = max(1, int(steps)); alpha = float(alpha); eps = float(eps)
    y = y.astype(np.float32, copy=False)
    if loss_kind == "hinge":
        ypm = np.where(y > 0.5, 1.0, -1.0).astype(np.float32, copy=False)
    N, D = Xz.shape
    sign_w = np.sign(w).astype(np.float32, copy=False)
    pbar = tqdm(total=N, desc=f"Linear-{loss_kind} PGD eps={eps} a={alpha} s={steps}", ncols=CFG["tqdm_ncols"])
    for _ in range(steps):
        i = 0
        while i < N:
            j = min(N, i + batch)
            Z = Xa[i:j] @ w + b
            if loss_kind == "logistic":
                sig = 1.0 / (1.0 + np.exp(-Z))
                residual = sig - y[i:j]
                step_sign = np.sign(residual)[:, None] * sign_w[None, :]
            else:
                m = ypm[i:j] * Z
                active = (m < 1.0).astype(np.float32)
                step_sign = (active[:, None]) * ((-ypm[i:j])[:, None] * sign_w[None, :])
            Xa[i:j] = np.clip(Xa[i:j] + alpha * step_sign, X0[i:j] - eps, X0[i:j] + eps)
            i = j
        pbar.update(N - (pbar.n))
    pbar.close()
    return Xa

def deepfool_linear_flip(estimator, Xz):
    w, b = linear_wb(estimator)
    z = Xz @ w + b
    denom = float(np.dot(w, w)) + 1e-12
    r = (-z / denom)[:, None] * w[None, :]
    return (Xz + r.astype(np.float32))

# ===================== DATASET GENERATOR (Phase A) =====================
def _sanitize_indices(idx: np.ndarray, N: int, name: str) -> np.ndarray:
    arr = np.asarray(idx, dtype=np.int64).ravel()
    mask = (arr >= 0) & (arr < N)
    kept = np.unique(arr[mask])
    dropped = int(arr.size - kept.size)
    if dropped > 0:
        print(f"[WARN] {name}: dropped {dropped:,} invalid/dup indices (kept {kept.size:,}/{arr.size:,}; N={N:,}).")
    if kept.size == 0:
        print(f"[WARN] {name}: empty after sanitize; fallback to full range.")
        kept = np.arange(N, dtype=np.int64)
    return kept

def write_preproc_drift_report(global_dir: Path, Xz_full: np.ndarray, train_idx: np.ndarray):
    cur_mean = Xz_full[train_idx].mean(axis=0)
    cur_std  = Xz_full[train_idx].std(axis=0)
    report = {
        "z_train_mean_abs_max": float(np.max(np.abs(cur_mean))),
        "z_train_std_deviation_from_1_abs_max": float(np.max(np.abs(cur_std - 1.0))),
    }
    (global_dir / "preprocessing_drift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

def append_rows(out_path: Path, rows: List[dict], header_written: bool, feature_cols: List[str]):
    if not rows: return header_written
    cols = feature_cols + ["orig_label","is_adv","attack_type","source_model","parent_idx"]
    df = pd.DataFrame(rows, columns=cols)
    mode = "a" if (out_path.exists() or header_written) else "w"
    df.to_csv(out_path, mode=mode, header=(mode=="w"), index=False, encoding="utf-8")
    return True

def generate_defense_dataset(cfg: Dict[str, Any]) -> None:
    seed_everything(cfg["random_state"])
    rng_global = np.random.default_rng(cfg["random_state"])

    models_root = Path(cfg["models_dir"])
    global_dir  = Path(cfg["global_dir"])
    ensure_dir(global_dir)
    out_path = Path(cfg["defense_csv"])

    # Load base dataset
    print(f"[LOAD] {cfg['input_csv']}")
    df = pd.read_csv(cfg["input_csv"])
    assert "label" in df.columns, "Input must contain 'label' column."
    df["orig_label"] = df["label"].apply(map_label).astype(np.int64)

    # Ensure scaler + schema exist (create if missing)
    scaler, feature_cols = build_or_load_scaler_and_schema(df, global_dir, cfg["random_state"])

    # Build raw & z
    X_raw_full, Xz_full, feature_cols, scaler, (z_min, z_max) = load_tabular_scaled(df, global_dir)
    domains = infer_feature_domains(df, feature_cols)
    N = Xz_full.shape[0]
    y_all = df["orig_label"].to_numpy()

    # Create/Load base split for scaler provenance
    split_path = global_dir / "split_indices.json"
    if split_path.exists():
        info = json.loads(split_path.read_text(encoding="utf-8"))
        train_idx = _sanitize_indices(np.array(info["train_idx"], dtype=np.int64), N, "global train_idx")
        test_idx  = _sanitize_indices(np.array(info["test_idx"],  dtype=np.int64), N, "global test_idx")
        print(f"[INFO] Loaded global split: train={len(train_idx):,}, test={len(test_idx):,}")
    else:
        train_idx, test_idx = train_test_split(
            np.arange(N, dtype=np.int64),
            test_size=0.20, random_state=cfg["random_state"],
            stratify=y_all if (y_all.sum() and y_all.sum()!=len(y_all)) else None
        )
        save_json({"train_idx": train_idx.tolist(), "test_idx": test_idx.tolist()}, split_path)
        print(f"[INFO] Created global split: train={len(train_idx):,}, test={len(test_idx):,} -> {split_path}")

    # Drift sanity
    write_preproc_drift_report(global_dir, Xz_full, train_idx)

    # Remove old file if rebuilding
    if out_path.exists():
        out_path.unlink()

    # NAT write (with optional cap)
    if cfg["nat_cap"] is not None and cfg["nat_cap"] < N:
        nat_indices = np.sort(rng_global.choice(np.arange(N, dtype=np.int64), size=int(cfg["nat_cap"]), replace=False))
        print(f"[PHASE] NAT down-sampled: {len(nat_indices):,} from {N:,}")
    else:
        nat_indices = np.arange(N, dtype=np.int64)
        print(f"[PHASE] NAT write: ALL rows ({len(nat_indices):,})")

    header_written = False
    rows: List[dict] = []
    for j in tqdm(nat_indices, desc="Writing NAT rows → CSV", ncols=cfg["tqdm_ncols"]):
        feats = {c: float(X_raw_full[j, k]) for k, c in enumerate(feature_cols)}
        rows.append({
            **feats,
            "orig_label": int(y_all[j]),
            "is_adv": 0,
            "attack_type": "NAT",
            "source_model": "N/A",
            "parent_idx": int(j)
        })
        if len(rows) >= cfg["flush_every_rows"]:
            header_written = append_rows(out_path, rows, header_written, feature_cols); rows.clear()
    header_written = append_rows(out_path, rows, header_written, feature_cols); rows.clear()
    print("[OK] NAT write complete.")

    # ADV budget
    nat_total = int(len(nat_indices))
    adv_budget_total = int(cfg["target_adv_to_nat_ratio"] * nat_total)
    print(f"[BALANCE] NAT={nat_total:,} → ADV budget (is_adv=1)={adv_budget_total:,}")

    # Attack parent subset
    idx_parents = test_idx.copy() if cfg["use_test_split_for_attacks"] else np.arange(N, dtype=np.int64)
    if cfg["max_attack_parents"] is not None and len(idx_parents) > cfg["max_attack_parents"]:
        idx_parents = np.sort(rng_global.choice(idx_parents, size=int(cfg["max_attack_parents"]), replace=False))
    idx_parents = _sanitize_indices(idx_parents, N, "attack parents")
    print(f"[INFO] Attack parent size = {len(idx_parents):,} (src: {'test' if cfg['use_test_split_for_attacks'] else 'full'})")

    parents = len(idx_parents)
    per_parent_cap = cfg["max_adv_per_parent"] if cfg["max_adv_per_parent"] is not None else 1_000_000_000
    capacity = parents * per_parent_cap
    if capacity < adv_budget_total:
        need_k = math.ceil(adv_budget_total / max(1, parents))
        print(f"[WARN] ADV capacity too small: parents×per_parent={capacity:,} < budget {adv_budget_total:,}.")
        print(f"       Increase --max-attack-parents or --max-per-parent (need ≥ {need_k}).")

    # Surrogate base (train on *train* split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Torch device: {device}")
    print("[PHASE] Training surrogate base...")
    surr_base = train_surrogate_base(
        in_dim=Xz_full.shape[1],
        Xz_tr=Xz_full[train_idx], y_tr=y_all[train_idx],
        device=device,
        epochs=cfg["surr_base_epochs"], lr=cfg["surr_base_lr"], wd=cfg["surr_base_wd"]
    )
    base_path = global_dir / "surrogate_base.pt"
    torch.save(surr_base.state_dict(), base_path)
    print(f"[OK] Saved surrogate base -> {base_path}")

    def load_base_surrogate():
        m = SurrogateMLP(in_dim=Xz_full.shape[1])
        m.load_state_dict(torch.load(base_path, map_location=device))
        m.to(device).eval()
        return m

    # ---- Robust loader for teacher models ----
    def try_load_teacher_torch(model_dir: Path, in_dim: int, dev: torch.device) -> Optional[nn.Module]:
        pt = model_dir / "model.pt"
        if not pt.exists():
            return None
        try:
            obj = torch.load(pt, map_location=dev)
            if isinstance(obj, nn.Module):
                obj.to(dev).eval()
                print("[INFO] Loaded Torch teacher (full module).")
                return obj
            # else: assume state_dict
            sd = obj if isinstance(obj, dict) else {}
            mdl = MLPNet(in_dim=in_dim).to(dev)
            try:
                mdl.load_state_dict(sd)  # strict=True; will error on mismatched shapes
                mdl.eval()
                print("[INFO] Loaded Torch teacher into MLPNet.")
                return mdl
            except Exception as e:
                print(f"[WARN] State_dict not compatible with MLPNet ({e}). Will fall back to surrogate.")
                return None
        except Exception as e:
            print(f"[WARN] Could not torch.load() teacher ({e}). Falling back.")
            return None

    # Discover PRESENT teachers
    present_models: List[str] = []
    for name in cfg["source_models"]:
        mdir = Path(cfg["models_dir"]) / name
        if (mdir / "model.pt").exists() or (mdir / "model.joblib").exists():
            present_models.append(name)
        else:
            print(f"[SKIP] {name}: no model at {mdir}")
    if not present_models:
        raise RuntimeError("No source models found to attack. Place trained models under models/<Name>/")

    # Per-model budget split
    model_budget = {m: adv_budget_total // len(present_models) for m in present_models}
    for m in present_models[:(adv_budget_total - sum(model_budget.values()))]:
        model_budget[m] += 1
    print("[BALANCE] Per-model budgets: " + ", ".join(f"{m}={model_budget[m]:,}" for m in present_models))

    # Build attack order
    att_order: List[Tuple[str, Dict[str, Any]]] = []
    if "FGSM" in cfg["attacks"]:
        for eps in cfg["fgsm_eps_list"]:
            att_order.append(("FGSM", {"eps": float(eps)}))
    if "PGD" in cfg["attacks"]:
        for (eps, a, s, r) in cfg["pgd_recipes"]:
            att_order.append(("PGD", {"eps": float(eps), "alpha": float(a), "steps": int(s), "restarts": int(r)}))
    if "CW" in cfg["attacks"]:
        att_order.append(("CW", {}))
    if "NOISE" in cfg["attacks"]:
        for eps in cfg["noise_uniform_eps_list"]:
            att_order.append(("NOISE_UNIF", {"eps": float(eps)}))
        for sigma in cfg["noise_gauss_sigma_list"]:
            att_order.append(("NOISE_GAUSS", {"sigma": float(sigma)}))
        for p in cfg["noise_dropout_p_list"]:
            att_order.append(("NOISE_DROPOUT", {"p": float(p)}))

    # Helpers
    parent_adv_count: Dict[int, int] = {}
    def _salt(tag: str) -> int:
        return int(hashlib.blake2b(tag.encode("utf-8"), digest_size=8).hexdigest(), 16) & 0x7fffffff

    def _write_selected_rows(X_adv_raw: np.ndarray, selected_rows: List[int], atk_tag: str, model_name: str):
        nonlocal header_written  # MUST be at the top, once
        local_rows: List[dict] = []
        for j in selected_rows:
            feats = {c: float(X_adv_raw[j, k]) for k, c in enumerate(feature_cols)}
            local_rows.append({
                **feats,
                "orig_label": int(y_all[idx_parents[j]]),
                "is_adv": 1,
                "attack_type": atk_tag,
                "source_model": model_name,
                "parent_idx": int(idx_parents[j]),
            })
            if len(local_rows) >= cfg["flush_every_rows"]:
                header_written = append_rows(out_path, local_rows, header_written, feature_cols)
                local_rows.clear()
        header_written = append_rows(out_path, local_rows, header_written, feature_cols)

    # Craft per model
    for name in present_models:
        mdir = Path(cfg["models_dir"]) / name
        has_torch = (mdir / "model.pt").exists()
        has_sklearn = (mdir / "model.joblib").exists()
        print(f"\n[PHASE] Attacking model: {name}  (budget={model_budget[name]:,})")

        # Load teacher (robust)
        teacher = None
        if has_torch:
            teacher = try_load_teacher_torch(mdir, Xz_full.shape[1], device)
        elif has_sklearn:
            try:
                teacher = joblib.load(mdir / "model.joblib")
                print("[INFO] Loaded sklearn teacher.")
            except Exception as e:
                print(f"[WARN] Could not load sklearn teacher: {e}")

        # Determine family / surrogate
        is_linear = name in {"Logistic_Regression", "Calibrated_LinearSVC"}
        is_torch_teacher = isinstance(teacher, nn.Module)
        surrogate_for_attacks = None

        # If we have a teacher and it's not linear sklearn, consider distilling for blackbox trees etc.
        is_blackbox = name in {"Decision_Tree","Random_Forest","LightGBM","XGBoost","AdaBoost","Gaussian_Naive_Bayes"}
        if teacher is not None and is_blackbox and any(k in {"PGD","FGSM","CW"} for k,_ in att_order):
            print(f"[INFO] Distilling surrogate for {name}...")
            surrogate_for_attacks = distill_from_base(
                base_model=load_base_surrogate(), teacher=teacher, Xz_tr=Xz_full[train_idx], device=device,
                tag=f"{name}_Surr", epochs=cfg["surr_ft_epochs"], lr=cfg["surr_ft_lr"], wd=cfg["surr_ft_wd"]
            )
        # If no teacher loaded at all, fall back to the base surrogate for attacks.
        if teacher is None:
            surrogate_for_attacks = load_base_surrogate()
            print(f"[WARN] No compatible teacher loaded for {name}. Using surrogate for attack crafting.")

        # Per-attack sub budgets
        remaining = model_budget[name]
        if cfg["distribute_budget_by_attack"] and att_order:
            per_attack = {i: remaining // len(att_order) for i in range(len(att_order))}
            for i in range(remaining - sum(per_attack.values())):
                per_attack[i] += 1
        else:
            per_attack = {0: remaining}

        # Deterministic shuffle per (model,attack)
        shuffled = {}
        for i, (kind, params) in enumerate(att_order if att_order else [("NONE", {})]):
            rng = np.random.default_rng(cfg["random_state"] + _salt(f"{name}:{kind}:{json.dumps(params, sort_keys=True)}"))
            perm = np.arange(len(idx_parents), dtype=np.int64)
            rng.shuffle(perm)
            shuffled[i] = perm

        # Attack crafter
        def craft(kind, params):
            # prefer real teacher if available and torch; otherwise surrogate
            target_model = teacher if is_torch_teacher else surrogate_for_attacks

            if kind == "FGSM":
                eps = params["eps"]
                if is_torch_teacher:
                    X_adv_z = attack_torch_pgd_restarts(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                        eps=eps, alpha=eps, steps=1, restarts=1,
                                                        device=device, z_min=z_min, z_max=z_max,
                                                        batch_size=cfg["tab_attack_bs"])
                elif is_linear and teacher is not None:
                    loss_kind = "hinge" if name == "Calibrated_LinearSVC" else "logistic"
                    X_adv_z = attack_linear_batched(teacher, Xz_full[idx_parents], y_all[idx_parents],
                                                    steps=1, eps=eps, alpha=eps, loss_kind=loss_kind,
                                                    batch=cfg["lin_attack_bs"], random_start=False)
                else:
                    X_adv_z = attack_torch_pgd_restarts(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                        eps=eps, alpha=eps, steps=1, restarts=1,
                                                        device=device, z_min=z_min, z_max=z_max,
                                                        batch_size=cfg["tab_attack_bs"])
                return f"FGSM_eps{eps}", X_adv_z

            if kind == "PGD":
                eps, alpha, steps, restarts = params["eps"], params["alpha"], params["steps"], params["restarts"]
                if is_torch_teacher:
                    X_adv_z = attack_torch_pgd_restarts(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                        eps=eps, alpha=alpha, steps=steps, restarts=restarts,
                                                        device=device, z_min=z_min, z_max=z_max,
                                                        batch_size=cfg["tab_attack_bs"])
                elif is_linear and teacher is not None:
                    loss_kind = "hinge" if name == "Calibrated_LinearSVC" else "logistic"
                    X_adv_z = attack_linear_batched(teacher, Xz_full[idx_parents], y_all[idx_parents],
                                                    steps=steps, eps=eps, alpha=alpha, loss_kind=loss_kind,
                                                    batch=cfg["lin_attack_bs"], random_start=True)
                else:
                    X_adv_z = attack_torch_pgd_restarts(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                        eps=eps, alpha=alpha, steps=steps, restarts=restarts,
                                                        device=device, z_min=z_min, z_max=z_max,
                                                        batch_size=cfg["tab_attack_bs"])
                return f"PGD_eps{eps}_a{alpha}_s{steps}_r{restarts}", X_adv_z

            if kind == "CW":
                if is_torch_teacher:
                    X_adv_z = attack_torch_cw_l2(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                 device=device, z_min=z_min, z_max=z_max,
                                                 steps=cfg["cw_steps"], lr=cfg["cw_lr"], c=cfg["cw_c"],
                                                 kappa=cfg["cw_kappa"], l2_clip=cfg["cw_l2_clip"],
                                                 batch_size=cfg["tab_attack_bs"])
                elif is_linear and teacher is not None:
                    Xa = deepfool_linear_flip(teacher, Xz_full[idx_parents])
                    if cfg["cw_l2_clip"] is not None:
                        r = Xa - Xz_full[idx_parents]
                        nrm = np.linalg.norm(r, axis=1, keepdims=True) + 1e-12
                        fac = np.minimum(1.0, cfg["cw_l2_clip"] / nrm)
                        Xa = Xz_full[idx_parents] + r * fac
                    X_adv_z = Xa.astype(np.float32, copy=False)
                else:
                    X_adv_z = attack_torch_cw_l2(target_model, Xz_full[idx_parents], y_all[idx_parents],
                                                 device=device, z_min=z_min, z_max=z_max,
                                                 steps=cfg["cw_steps"], lr=cfg["cw_lr"], c=cfg["cw_c"],
                                                 kappa=cfg["cw_kappa"], l2_clip=cfg["cw_l2_clip"],
                                                 batch_size=cfg["tab_attack_bs"])
                return f"CW_L2_c{cfg['cw_c']}_k{cfg['cw_kappa']}_s{cfg['cw_steps']}", X_adv_z

            if kind == "NOISE_UNIF":
                eps = params["eps"]
                R = (np.random.rand(len(idx_parents), Xz_full.shape[1]).astype(np.float32) * 2.0 - 1.0) * float(eps)
                X_adv_z = np.clip(Xz_full[idx_parents] + R, Xz_full[idx_parents] - eps, Xz_full[idx_parents] + eps).astype(np.float32)
                return f"NOISE_UNIF_Linf_eps{eps}", X_adv_z

            if kind == "NOISE_GAUSS":
                sigma = params["sigma"]
                R = np.random.normal(loc=0.0, scale=float(sigma), size=(len(idx_parents), Xz_full.shape[1])).astype(np.float32)
                return f"NOISE_GAUSS_sigma{sigma}", (Xz_full[idx_parents] + R).astype(np.float32)

            if kind == "NOISE_DROPOUT":
                p = params["p"]
                mask = (np.random.rand(len(idx_parents), Xz_full.shape[1]) > float(p)).astype(np.float32)
                jitter = np.random.normal(0.0, 0.01, size=(len(idx_parents), Xz_full.shape[1])).astype(np.float32)
                return f"NOISE_DROPOUT_p{p}", (Xz_full[idx_parents] * mask + jitter).astype(np.float32)

            return "NONE", Xz_full[idx_parents].copy()

        # For each attack, craft and pick rows under quotas
        for i, (kind, params) in enumerate(att_order if att_order else [("NONE", {})]):
            need = per_attack.get(i, 0)
            if need <= 0: continue

            atk_tag, X_adv_z = craft(kind, params)
            # Back to raw, enforce feature domains
            X_adv_raw = enforce_domains(
                scaler.inverse_transform(X_adv_z).astype(np.float32, copy=False),
                feature_cols, domains
            )

            # Deterministic permutation, respect per-parent cap
            perm = shuffled[i]
            picked: List[int] = []
            for j in tqdm(perm, desc=f"Pick rows {name}:{atk_tag} (need {need})", leave=False, ncols=CFG["tqdm_ncols"]):
                if len(picked) >= need: break
                pidx = int(idx_parents[j])
                if cfg["max_adv_per_parent"] is not None and parent_adv_count.get(pidx, 0) >= cfg["max_adv_per_parent"]:
                    continue
                picked.append(j)
                parent_adv_count[pidx] = parent_adv_count.get(pidx, 0) + 1

            if not picked:
                print(f"[BALANCE] {name}:{atk_tag} → no candidates (per-parent cap/exhaustion).")
                continue

            _write_selected_rows(X_adv_raw, picked, atk_tag, name)
            print(f"[WRITE] {name}:{atk_tag} wrote {len(picked):,}/{need:,} rows.")

    print("\n[STATS] Wrote:", out_path)
    try:
        tmp = pd.read_csv(out_path, usecols=["attack_type","source_model","is_adv"])
        print("Counts by is_adv:\n", tmp["is_adv"].value_counts(dropna=False).to_string())
        if (tmp["is_adv"] == 1).any():
            print("\nADV rows by model:\n", tmp.loc[tmp["is_adv"]==1, "source_model"].value_counts().to_string())
            print("\nADV rows by attack (top 12):\n", tmp.loc[tmp["is_adv"]==1, "attack_type"].value_counts().head(12).to_string())
    except Exception as e:
        print(f"[WARN] Could not summarize counts: {e}")
    print("[OK] Defense dataset generation complete.")

# ===================== DETECTOR TRAINING (Phase B) =====================
def _is_probability_vector(scores: np.ndarray) -> bool:
    if scores is None: return False
    smin, smax = float(np.nanmin(scores)), float(np.nanmax(scores))
    return (0.0 <= smin) and (smax <= 1.0)

def expected_calibration_error(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).clip(1e-7, 1-1e-7)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0; total = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (y_prob >= lo) & ((y_prob < hi) if i < n_bins-1 else (y_prob <= hi))
        if not np.any(mask): continue
        acc = np.mean(y_true[mask]); conf = np.mean(y_prob[mask])
        ece += (np.sum(mask)/total) * abs(acc - conf)
    return float(ece)

def rich_metrics(y_true, used_score, y_pred, proba=None, ece_bins=15):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out = {}
    out["samples"] = int(len(y_true))
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    out["kappa"] = float(cohen_kappa_score(y_true, y_pred))
    try: out["roc_auc"] = float(roc_auc_score(y_true, used_score))
    except Exception: out["roc_auc"] = None
    try: out["pr_auc"] = float(average_precision_score(y_true, used_score))
    except Exception: out["pr_auc"] = None
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    out["specificity"] = float(tn / (tn + fp) if (tn + fp) else 0.0)
    out["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if proba is not None:
        out["brier"] = float(np.mean((proba - y_true)**2))
        try:
            out["log_loss_ce"] = float(log_loss(y_true, proba, labels=[0,1]))
        except Exception:
            out["log_loss_ce"] = None
        out["ece"] = float(expected_calibration_error(y_true, proba, n_bins=ece_bins))
    else:
        out["brier"] = None; out["log_loss_ce"] = None; out["ece"] = None
    return out

def plot_confusion(y_true, y_pred, out_path: Path, title: str):
    if len(y_true) == 0: return
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, labels=[0,1])
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)

def plot_roc(y_true, y_score, out_path: Path, title: str):
    if len(y_true) == 0 or len(np.unique(y_true)) < 2: return
    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
        ax.set_title(title)
        fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)
    except Exception:
        pass

def chunked_predict_scores(est, X: np.ndarray, chunk: int, desc: str):
    """Return class-1 scores (prob or margin)."""
    N = X.shape[0]
    out = np.empty((N,), dtype=np.float32)
    if isinstance(est, lgb.Booster):
        num_iter = est.best_iteration if getattr(est, "best_iteration", None) else est.current_iteration()
        for s in tqdm(range(0, N, chunk), desc=desc, unit="rows", ncols=CFG["tqdm_ncols"]):
            e = min(N, s + chunk)
            out[s:e] = est.predict(X[s:e], num_iteration=num_iter)
    else:
        has_proba = hasattr(est, "predict_proba")
        has_dec   = hasattr(est, "decision_function")
        for s in tqdm(range(0, N, chunk), desc=desc, unit="rows", ncols=CFG["tqdm_ncols"]):
            e = min(N, s + chunk)
            if has_proba:
                p = est.predict_proba(X[s:e])
                if isinstance(p, list): p = p[0]
                if getattr(p, "ndim", 1) == 2 and p.shape[1] == 2:
                    out[s:e] = p[:, 1]
                else:
                    out[s:e] = np.asarray(p).ravel()
            elif has_dec:
                out[s:e] = np.asarray(est.decision_function(X[s:e])).ravel()
            else:
                out[s:e] = np.asarray(est.predict(X[s:e])).astype(float).ravel()
    return out

def stratified_group_split(groups: np.ndarray, y: np.ndarray, *, train_ratio: float, val_ratio: float, test_ratio: float, random_state: int):
    assert math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6)
    df = pd.DataFrame({"g": groups, "y": y})
    grp = df.groupby("g")["y"].max()  # 1 if any ADV in the group
    pos_groups = grp.index[grp.values == 1].to_numpy()
    neg_groups = grp.index[grp.values == 0].to_numpy()
    rng = np.random.RandomState(random_state)

    def _alloc(gs):
        gs = gs.copy(); rng.shuffle(gs)
        n = len(gs); n_tr = int(round(train_ratio * n)); n_val = int(round(val_ratio * n))
        n_tr = min(n_tr, n); n_val = min(n_val, n - n_tr)
        n_te = n - n_tr - n_val
        return set(gs[:n_tr]), set(gs[n_tr:n_tr+n_val]), set(gs[n_tr+n_val:])

    for _ in range(32):
        tr_pos, val_pos, te_pos = _alloc(pos_groups)
        tr_neg, val_neg, te_neg = _alloc(neg_groups)
        tr_g = tr_pos | tr_neg; val_g = val_pos | val_neg; te_g = te_pos | te_neg
        tr_mask = np.isin(groups, list(tr_g)); val_mask = np.isin(groups, list(val_g)); te_mask = np.isin(groups, list(te_g))
        tr_idx = np.flatnonzero(tr_mask); val_idx = np.flatnonzero(val_mask); te_idx = np.flatnonzero(te_mask)
        ok = True
        for idx in [tr_idx, val_idx, te_idx]:
            if np.unique(y[idx]).size < 2: ok = False; break
        if ok: return np.sort(tr_idx), np.sort(val_idx), np.sort(te_idx)
    return np.sort(tr_idx), np.sort(val_idx), np.sort(te_idx)

def _safe_ap(y_true, y_score) -> float:
    try:
        if len(np.unique(y_true)) <= 1: return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")

def train_lgbm(X_tr, y_tr, X_val, y_val, feature_cols, rnd):
    p = CFG["lgbm"]
    pos = max(1, int(y_tr.sum())); neg = max(1, int(len(y_tr) - pos)); spw = neg / pos
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols, free_raw_data=False)
    dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=feature_cols, free_raw_data=False)
    params = {
        "objective": "binary", "metric": ["auc","binary_logloss"],
        "learning_rate": p["learning_rate"], "num_leaves": p["num_leaves"],
        "min_data_in_leaf": p["min_data_in_leaf"], "feature_fraction": p["feature_fraction"],
        "bagging_fraction": p["bagging_fraction"], "bagging_freq": p["bagging_freq"],
        "verbosity": -1, "scale_pos_weight": spw, "deterministic": True,
        "seed": rnd, "feature_fraction_seed": rnd+1, "bagging_seed": rnd+2, "data_random_seed": rnd+3,
    }
    cbs = [lgb.early_stopping(p["early_stopping_rounds"], verbose=False), lgb.log_evaluation(p["verbose_eval"])]
    used_device = "cpu"
    try:
        booster = lgb.train({**params, "device_type":"gpu"}, dtrain, num_boost_round=p["num_boost_round"],
                            valid_sets=[dtrain, dval], valid_names=["train","val"], callbacks=cbs)
        used_device = "gpu"
    except Exception as e1:
        try:
            booster = lgb.train({**params, "device":"gpu"}, dtrain, num_boost_round=p["num_boost_round"],
                                valid_sets=[dtrain, dval], valid_names=["train","val"], callbacks=cbs)
            used_device = "gpu"
        except Exception as e2:
            print(f"[WARN] LGBM GPU unavailable ({e1}); legacy key failed ({e2}). Using CPU.")
            booster = lgb.train({**params, "device_type":"cpu"}, dtrain, num_boost_round=p["num_boost_round"],
                                valid_sets=[dtrain, dval], valid_names=["train","val"], callbacks=cbs)
            used_device = "cpu"
    best_iter = booster.best_iteration if getattr(booster, "best_iteration", None) else booster.current_iteration()
    meta = {"name":"LightGBM", "device":used_device, "best_iteration":int(best_iter), "params": params}
    return booster, meta

def train_xgb(X_tr, y_tr, X_val, y_val, rnd):
    if not HAS_XGB:
        raise RuntimeError("XGBoost not installed")
    p = CFG["xgb"]
    pos = max(1, int(y_tr.sum())); neg = max(1, int(len(y_tr) - pos)); spw = neg / pos
    tree_method = "gpu_hist" if os.environ.get("XGB_USE_GPU","0") == "1" else "hist"
    clf = xgb.XGBClassifier(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
        subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
        reg_alpha=p["reg_alpha"], objective="binary:logistic", tree_method=tree_method, random_state=rnd,
        n_jobs=-1, eval_metric=["auc","logloss"], scale_pos_weight=spw, verbosity=0
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr),(X_val, y_val)], verbose=False, early_stopping_rounds=p["early_stopping_rounds"])
    meta = {"name":"XGBoost", "device":tree_method,
            "best_iteration": int(getattr(clf, "best_iteration_", clf.get_booster().best_ntree_limit)),
            "params": clf.get_params()}
    return clf, meta

def train_logreg(X_tr, y_tr, rnd):
    p = CFG["logreg"]
    clf = LogisticRegression(C=p["C"], max_iter=p["max_iter"], n_jobs=p["n_jobs"], solver=p["solver"],
                             class_weight=p["class_weight"], penalty=p["penalty"], random_state=rnd)
    clf.fit(X_tr, y_tr)
    meta = {"name":"LogisticRegression", "device":"cpu", "params": clf.get_params()}
    return clf, meta

def write_reports(result_dir: Path, tag: str, y, scores, ece_bins: int = 15):
    scores = np.asarray(scores).astype(float)
    is_proba = _is_probability_vector(scores)
    if is_proba:
        y_pred = (scores >= 0.5).astype(int); used_score = scores; proba = scores
    else:
        y_pred = (scores >= 0.0).astype(int) if np.unique(scores).size > 2 else scores.astype(int)
        used_score = scores; proba = None

    mb = rich_metrics(y, used_score, y_pred, proba, ece_bins=ece_bins)
    mb["split"] = tag; mb["timestamp"] = datetime.now(timezone.utc).isoformat()
    save_json(mb, result_dir / f"metrics_{tag}.json")

    (result_dir / f"classification_report_{tag}.txt").write_text(
        classification_report(y, y_pred, labels=[0,1], digits=4, zero_division=0), encoding="utf-8"
    )
    plot_confusion(y, y_pred, result_dir / f"confusion_matrix_{tag}.png", f"Confusion Matrix ({tag}, pos=adv)")
    plot_roc(y, used_score, result_dir / f"roc_curve_{tag}.png", f"ROC Curve ({tag}, pos=adv)")
    return mb

def train_adversarial_detector(cfg: Dict[str, Any]) -> None:
    models_root  = ensure_dir(Path(cfg["models_dir"]))
    results_root = ensure_dir(Path(cfg["results_dir"]))
    global_dir   = ensure_dir(models_root / "_global")
    model_dir    = ensure_dir(models_root / cfg["model_dir_name"])
    result_dir   = ensure_dir(results_root / cfg["model_dir_name"])

    # Load defense dataset (generated in Phase A)
    df = pd.read_csv(cfg["defense_csv"],
                     dtype={"orig_label":"int8","is_adv":"int8","attack_type":"category","source_model":"category","parent_idx":"int32"})
    # detect numeric features (exclude NON_FEATURE_COLS)
    feature_cols = [c for c in df.columns if (c not in NON_FEATURE_COLS) and pd.api.types.is_numeric_dtype(df[c])]
    save_json({"defense_feature_columns": feature_cols}, model_dir / "feature_columns.json")
    # Save base schema if missing
    global_schema = global_dir / "feature_columns.json"
    if not global_schema.exists():
        save_json({"feature_columns": feature_cols}, global_schema)

    X = df[feature_cols].to_numpy(np.float32)
    y = df["is_adv"].astype("int8").to_numpy()
    groups = df["parent_idx"].to_numpy()

    tr_idx, val_idx, te_idx = stratified_group_split(
        groups, y,
        train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"], test_ratio=cfg["test_ratio"],
        random_state=cfg["random_state"]
    )
    save_json({"train_idx": tr_idx.tolist(), "val_idx": val_idx.tolist(), "test_idx": te_idx.tolist()},
              model_dir / "defense_split_indices.json")
    def _stats(name, idx):
        ys = y[idx]; n = ys.size; pos = int(ys.sum()); neg = n - pos
        print(f"[SPLIT] {name:5s} rows={n:,}  pos={pos:,}  neg={neg:,}  pos_rate={pos/max(1,n):.3f}")
    print(f"[INFO] Detector splits: train={len(tr_idx):,}  val={len(val_idx):,}  test={len(te_idx):,}")
    _stats("TRAIN", tr_idx); _stats("VAL", val_idx); _stats("TEST", te_idx)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_te,  y_te  = X[te_idx],  y[te_idx]

    rnd = int(cfg["random_state"])
    candidates = []

    # LightGBM
    try:
        lgbm_model, lgbm_meta = train_lgbm(X_tr, y_tr, X_val, y_val, feature_cols, rnd)
        cand_scores = chunked_predict_scores(lgbm_model, X_val, cfg["pred_chunk_rows"], "VAL (LGBM)")
        cand_metrics = {
            "accuracy": float(accuracy_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "precision": float(precision_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int), zero_division=0)),
            "recall": float(recall_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "f1": float(f1_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "auroc": float(roc_auc_score(y_val, cand_scores)) if len(np.unique(y_val)) > 1 else float("nan"),
            "avg_precision": _safe_ap(y_val, cand_scores),
        }
        candidates.append({"name":"LightGBM", "model": lgbm_model, "meta": lgbm_meta, "val_metrics": cand_metrics})
        print(f"[VAL] LightGBM AUROC={cand_metrics['auroc']:.4f}  AP={cand_metrics['avg_precision']:.4f}  F1={cand_metrics['f1']:.4f}")
    except Exception as e:
        print(f"[WARN] LightGBM training failed: {e}")

    # XGBoost
    if HAS_XGB:
        try:
            xgb_model, xgb_meta = train_xgb(X_tr, y_tr, X_val, y_val, rnd)
            cand_scores = chunked_predict_scores(xgb_model, X_val, cfg["pred_chunk_rows"], "VAL (XGB)")
            cand_metrics = {
                "accuracy": float(accuracy_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
                "precision": float(precision_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int), zero_division=0)),
                "recall": float(recall_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
                "f1": float(f1_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
                "auroc": float(roc_auc_score(y_val, cand_scores)) if len(np.unique(y_val)) > 1 else float("nan"),
                "avg_precision": _safe_ap(y_val, cand_scores),
            }
            candidates.append({"name":"XGBoost", "model": xgb_model, "meta": xgb_meta, "val_metrics": cand_metrics})
            print(f"[VAL] XGBoost  AUROC={cand_metrics['auroc']:.4f}  AP={cand_metrics['avg_precision']:.4f}  F1={cand_metrics['f1']:.4f}")
        except Exception as e:
            print(f"[WARN] XGBoost training failed: {e}")
    else:
        print("[INFO] XGBoost not installed; skipping.")

    # Logistic Regression
    try:
        lr_model, lr_meta = train_logreg(X_tr, y_tr, rnd)
        cand_scores = chunked_predict_scores(lr_model, X_val, cfg["pred_chunk_rows"], "VAL (LogReg)")
        cand_metrics = {
            "accuracy": float(accuracy_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "precision": float(precision_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int), zero_division=0)),
            "recall": float(recall_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "f1": float(f1_score(y_val, (cand_scores >= (0.5 if _is_probability_vector(cand_scores) else 0.0)).astype(int))),
            "auroc": float(roc_auc_score(y_val, cand_scores)) if len(np.unique(y_val)) > 1 else float("nan"),
            "avg_precision": _safe_ap(y_val, cand_scores),
        }
        candidates.append({"name":"LogisticRegression", "model": lr_model, "meta": lr_meta, "val_metrics": cand_metrics})
        print(f"[VAL] LogReg   AUROC={cand_metrics['auroc']:.4f}  AP={cand_metrics['avg_precision']:.4f}  F1={cand_metrics['f1']:.4f}")
    except Exception as e:
        print(f"[WARN] LogisticRegression training failed: {e}")

    assert candidates, "No candidate models trained."

    # Select best by AUROC (tie-break AP then F1)
    def _key(c): m = c["val_metrics"]; return (m["auroc"], m["avg_precision"], m["f1"])
    best = max(candidates, key=_key)
    save_json(
        [{"name":c["name"], **c["val_metrics"], "meta":{"device":c["meta"].get("device",""), "best_iteration":c["meta"].get("best_iteration", None)}} for c in candidates],
        result_dir / "candidate_summary.json"
    )
    winner, winner_name, winner_meta = best["model"], best["name"], best["meta"]
    print(f"\n[SELECT] Best detector: {winner_name}  (VAL AUROC={best['val_metrics']['auroc']:.4f}, AP={best['val_metrics']['avg_precision']:.4f})")

    # Persist params & which trainer used
    save_json({"winner": winner_name, "meta": winner_meta, "trainer_used": winner_name}, result_dir / "params_used.json")
    print(f"[INFO] Trainer used: {winner_name}")

    # Evaluate on VAL/TEST
    val_scores = chunked_predict_scores(winner, X_val, cfg["pred_chunk_rows"], f"Predict VAL ({winner_name})")
    write_reports(result_dir, "val", y_val, val_scores, ece_bins=15)

    test_scores = chunked_predict_scores(winner, X_te, cfg["pred_chunk_rows"], f"Predict TEST ({winner_name})")
    mb_test = write_reports(result_dir, "test", y_te, test_scores, ece_bins=15)

    # Subgroups
    for flag, name in [(0,"NAT"), (1,"ADV")]:
        mask = (y_te == flag)
        if mask.sum() == 0: continue
        try: au = roc_auc_score(y_te[mask], test_scores[mask]) if len(np.unique(y_te[mask])) > 1 else float("nan")
        except Exception: au = float("nan")
        ap = _safe_ap(y_te[mask], test_scores[mask])
        print(f"[TEST subgroup {name}] n={mask.sum():,}  AUROC={au:.4f}  AP={ap:.4f}")

    # Save winner
    joblib.dump(winner, model_dir / "model.joblib")
    try:
        if isinstance(winner, lgb.Booster):
            winner.save_model(str(model_dir / "model.txt"))
        else:
            (model_dir / "model.txt").write_text(
                f"{winner_name} parameters:\n{json.dumps(winner_meta.get('params', {}), indent=2)}\n", encoding="utf-8"
            )
    except Exception as e:
        print(f"[WARN] Could not save model.txt: {e}")

    best_info = {
        "winner_name": winner_name,
        "val_metrics": best["val_metrics"],     # legacy keys retained
        "test_metrics": mb_test,                # rich schema
        "meta": winner_meta,
        "target": "is_adv (1=adversarial, 0=natural)"
    }
    save_json(best_info, model_dir / "best_model_info.json")
    print(f"[OK] Saved WINNER detector -> {model_dir} ({winner_name})")
    print("[DONE] Detector training complete.")

# ===================== CLI =====================
def parse_args():
    p = argparse.ArgumentParser(description="Generate defense dataset from features_extracted.csv and train best adversarial detector.")
    # IO
    p.add_argument("--input", default=None, help="Path to features_extracted.csv")
    p.add_argument("--out", dest="defense_csv", default=None, help="Output defense CSV path")
    p.add_argument("--models-dir", default=None)
    p.add_argument("--global-dir", default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--model-dir-name", default=None)

    # Gen controls
    p.add_argument("--ratio", type=float, default=None, help="ADV-to-NAT cap on is_adv (default 1.0)")
    p.add_argument("--max-per-parent", type=int, default=None, help="Max ADV per parent_idx across all attacks/models (default 5)")
    p.add_argument("--nat-cap", type=int, default=None, help="Downsample NAT to this many rows before balancing")
    p.add_argument("--attacks", default=None, help="Comma subset of FGSM,PGD,CW,NOISE")
    p.add_argument("--use-full-for-attacks", action="store_true", help="Use full dataset as parents (default: test split)")
    p.add_argument("--max-attack-parents", type=int, default=None, help="Limit number of parents for attacks")
    p.add_argument("--force-rebuild", action="store_true", help="Rebuild defense CSV even if it exists")

    # Phases
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--train-only", action="store_true")

    # Seed
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    if args.input: CFG["input_csv"] = args.input
    if args.defense_csv: CFG["defense_csv"] = args.defense_csv
    if args.models_dir: CFG["models_dir"] = args.models_dir
    if args.global_dir: CFG["global_dir"] = args.global_dir
    if args.results_dir: CFG["results_dir"] = args.results_dir
    if args.model_dir_name: CFG["model_dir_name"] = args.model_dir_name
    if args.ratio is not None: CFG["target_adv_to_nat_ratio"] = float(args.ratio)
    if args.max_per_parent is not None: CFG["max_adv_per_parent"] = int(args.max_per_parent)
    if args.nat_cap is not None: CFG["nat_cap"] = int(args.nat_cap)
    if args.attacks: CFG["attacks"] = [s.strip().upper() for s in args.attacks.split(",") if s.strip()]
    if args.use_full_for_attacks: CFG["use_test_split_for_attacks"] = False
    if args.max_attack_parents is not None: CFG["max_attack_parents"] = int(args.max_attack_parents)
    if args.seed is not None: CFG["random_state"] = int(args.seed)

    print("========== Phase A: Dataset Generation ==========")
    out_path = Path(CFG["defense_csv"])
    if args.force_rebuild or (not out_path.exists()):
        generate_defense_dataset(CFG)
    else:
        print(f"[SKIP] Defense dataset exists: {out_path} (use --force-rebuild to regenerate)")

    if args.generate_only:
        print("[EXIT] Generate-only mode.") ; return

    print("\n========== Phase B: Detector Training ==========")
    train_adversarial_detector(CFG)

if __name__ == "__main__":
    main()
