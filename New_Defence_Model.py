#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
adv_gate_mlp.py
---------------
ADV-Gate MLP++ with OOM-safe preprocessing, hashed fallback for high-cardinality
categoricals, tqdm logging (with running ACC/AUC), recursive gradient accumulation
on CUDA OOM, batched OOM-resilient evaluation (validation/predict/CRC), post-hoc
temperature scaling, NAT-only adversarial self-training + LightGBM teacher
distillation (epoch-level, silent), risk–coverage & JSR, gate ROC/PR, and
single-artifact export (TorchScript/ONNX) with scaler + tau* embedded.

Author: you
"""
from __future__ import annotations

import json
import math
import os
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --- Help CUDA allocator avoid fragmentation on small GPUs ---
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import logging
from tqdm.auto import tqdm

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import hashlib

# ------------------------- #
#   Logging setup           #
# ------------------------- #

def configure_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("adv_gate_mlp")
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger

LOGGER = configure_logging()

# ------------------------- #
#   Reproducibility bits    #
# ------------------------- #

def set_all_seeds(seed: int = 1337) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ------------------------- #
#   Data Preprocessor       #
# ------------------------- #

class TabularPreprocessor:
    """
    Numeric: StandardScaler
    Categorical: OneHotEncoder OR Hash buckets (auto fallback)

    OOM safety:
      - Estimates one-hot width during fit; if > max_onehot_dim → use hashing
      - During transform, if densifying the sparse one-hot would exceed dense_limit_elems,
        auto-fallback to hashing.
    """

    def __init__(
        self,
        categorical: Optional[List[str]] = None,
        numeric: Optional[List[str]] = None,
        cat_policy: str = "auto",
        max_onehot_dim: int = 200_000,
        hash_bins_per_col: int = 64,
        dense_limit_elems: int = 50_000_000,
    ):
        self.categorical_cols: Optional[List[str]] = categorical
        self.numeric_cols: Optional[List[str]] = numeric
        self.cat_policy: str = cat_policy.lower()
        self.max_onehot_dim: int = int(max_onehot_dim)
        self.hash_bins_per_col: int = int(hash_bins_per_col)
        self.dense_limit_elems: int = int(dense_limit_elems)

        self.scaler = StandardScaler(with_mean=True, with_std=True)
        self.encoder: Optional[OneHotEncoder] = None

        # Computed at fit
        self.feature_names_: List[str] = []
        self.numeric_mask_: Optional[NDArray[np.bool_]] = None
        self._effective_cat_policy: str = "drop"  # resolved during fit
        self._onehot_dim_: int = 0
        self._hash_offsets_: Dict[str, Tuple[int, int]] = {}  # col -> (start, width)

    @staticmethod
    def _md5_idx(s: str, mod: int) -> int:
        # stable hash -> bucket index
        h = hashlib.md5(s.encode("utf-8")).hexdigest()
        return int(h, 16) % mod

    def _hash_categoricals(self, df_cat: pd.DataFrame) -> NDArray[np.float32]:
        n = len(df_cat)
        total_bins = len(df_cat.columns) * self.hash_bins_per_col
        Xh = np.zeros((n, total_bins), dtype=np.float32)
        for j, col in enumerate(df_cat.columns):
            start = j * self.hash_bins_per_col
            vals = df_cat[col].astype(str).values
            idxs = np.fromiter(
                (self._md5_idx(f"{col}={v}", self.hash_bins_per_col) for v in vals),
                dtype=np.int64,
                count=n,
            )
            Xh[np.arange(n), start + idxs] = 1.0
            self._hash_offsets_.setdefault(col, (start, self.hash_bins_per_col))
        return Xh

    def fit(self, df: pd.DataFrame) -> None:
        LOGGER.info("Fitting preprocessor on dataframe of shape %s", df.shape)
        if self.numeric_cols is None or self.categorical_cols is None:
            all_cols = df.columns.tolist()
            numeric_guess = df.select_dtypes(include=[np.number]).columns.tolist()
            cat_guess = [c for c in all_cols if c not in numeric_guess]
            self.numeric_cols = numeric_guess
            self.categorical_cols = cat_guess

        X_num = df[self.numeric_cols].astype(float) if self.numeric_cols else None
        X_cat = df[self.categorical_cols].astype(str) if self.categorical_cols else None

        if X_num is not None and X_num.shape[1] > 0:
            self.scaler.fit(X_num.values)
            LOGGER.info("Scaled %d numeric features.", X_num.shape[1])

        # Resolve cat policy
        if not self.categorical_cols or len(self.categorical_cols) == 0 or self.cat_policy == "drop":
            self._effective_cat_policy = "drop"
            LOGGER.info("No categorical features or policy='drop' → skipping categorical encoding.")
        else:
            if self.cat_policy == "hash":
                self._effective_cat_policy = "hash"
            elif self.cat_policy == "onehot":
                self._effective_cat_policy = "onehot"
            else:  # auto
                est = int(sum(df[c].astype(str).nunique() for c in self.categorical_cols))
                self._onehot_dim_ = est
                self._effective_cat_policy = "onehot" if est <= self.max_onehot_dim else "hash"
                LOGGER.info("Auto cat policy: estimated one-hot dim=%d → using %s",
                            est, self._effective_cat_policy)

            if self._effective_cat_policy == "onehot":
                try:
                    self.encoder = OneHotEncoder(handle_unknown="ignore", sparse=True, dtype=np.float32)
                except TypeError:
                    self.encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
                self.encoder.fit(X_cat.values)
                try:
                    self._onehot_dim_ = int(sum(len(c) for c in self.encoder.categories_))
                except Exception:
                    pass
                LOGGER.info("One-hot encoder fitted with %d total categories.", self._onehot_dim_)
            else:
                self._hash_offsets_.clear()
                for j, col in enumerate(self.categorical_cols):
                    self._hash_offsets_[col] = (j * self.hash_bins_per_col, self.hash_bins_per_col)
                LOGGER.info("Hashing %d categorical cols with %d bins/col → %d cat dims.",
                            len(self.categorical_cols), self.hash_bins_per_col,
                            len(self.categorical_cols) * self.hash_bins_per_col)

        # Compose feature names and numeric mask
        feat_num = self.numeric_cols if self.numeric_cols else []
        feat_cat: List[str] = []
        if self._effective_cat_policy == "onehot" and self.encoder is not None:
            try:
                enc_feature_names = self.encoder.get_feature_names_out(self.categorical_cols).tolist()
            except Exception:
                enc_feature_names = self.encoder.get_feature_names(self.categorical_cols).tolist()
            feat_cat = enc_feature_names
        elif self._effective_cat_policy == "hash":
            for col in self.categorical_cols:
                start, width = self._hash_offsets_[col]
                feat_cat.extend([f"{col}#h{t}" for t in range(width)])

        self.feature_names_ = feat_num + feat_cat
        self.numeric_mask_ = np.zeros(len(self.feature_names_), dtype=bool)
        if feat_num:
            self.numeric_mask_[: len(feat_num)] = True
        LOGGER.info("Final feature dimension after preprocessing will be ≤ %d.", len(self.feature_names_))

    def transform(self, df: pd.DataFrame) -> NDArray[np.float32]:
        parts = []
        if self.numeric_cols:
            Xn = df[self.numeric_cols].astype(float).values
            Xn = self.scaler.transform(Xn).astype(np.float32)
            parts.append(Xn)

        if self.categorical_cols and self._effective_cat_policy != "drop":
            Xc_df = df[self.categorical_cols].astype(str)
            if self._effective_cat_policy == "onehot" and self.encoder is not None:
                Xc_sparse = self.encoder.transform(Xc_df.values)
                n_elems = int(Xc_sparse.shape[0]) * int(Xc_sparse.shape[1])
                if n_elems > self.dense_limit_elems:
                    LOGGER.warning(
                        "One-hot dense size (%dx%d=%d elems) exceeds limit (%d). "
                        "Falling back to hashing on-the-fly to avoid OOM.",
                        Xc_sparse.shape[0], Xc_sparse.shape[1], n_elems, self.dense_limit_elems,
                    )
                    Xc = self._hash_categoricals(Xc_df)
                else:
                    Xc = Xc_sparse.toarray().astype(np.float32)
                parts.append(Xc)
            else:
                Xc = self._hash_categoricals(Xc_df)
                parts.append(Xc)

        if not parts:
            raise ValueError("No features after preprocessing. Check your columns.")
        X = np.concatenate(parts, axis=1).astype(np.float32)
        return X

    def save_globals(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, out_dir / "scaler.joblib")
        with open(out_dir / "feature_columns.json", "w") as f:
            json.dump(self.feature_names_, f, indent=2)
        with open(out_dir / "feature_columns_numeric.json", "w") as f:
            json.dump(self.numeric_cols or [], f, indent=2)
        with open(out_dir / "categorical_columns.json", "w") as f:
            json.dump(self.categorical_cols or [], f, indent=2)
        with open(out_dir / "preprocessor_meta.json", "w") as f:
            json.dump(
                {
                    "cat_policy_requested": self.cat_policy,
                    "cat_policy_effective": self._effective_cat_policy,
                    "max_onehot_dim": self.max_onehot_dim,
                    "onehot_dim": self._onehot_dim_,
                    "hash_bins_per_col": self.hash_bins_per_col,
                    "dense_limit_elems": self.dense_limit_elems,
                },
                f,
                indent=2,
            )

    @staticmethod
    def load_globals(in_dir: Path) -> "TabularPreprocessor":
        pp = TabularPreprocessor([], [])
        pp.scaler = joblib.load(in_dir / "scaler.joblib")
        with open(in_dir / "feature_columns.json") as f:
            pp.feature_names_ = json.load(f)
        with open(in_dir / "feature_columns_numeric.json") as f:
            pp.numeric_cols = json.load(f)
        with open(in_dir / "categorical_columns.json") as f:
            pp.categorical_cols = json.load(f)
        meta_path = in_dir / "preprocessor_meta.json"
        if meta_path.exists():
            meta = json.load(open(meta_path))
            pp.cat_policy = meta.get("cat_policy_requested", "auto")
            pp._effective_cat_policy = meta.get("cat_policy_effective", "drop")
            pp.hash_bins_per_col = int(meta.get("hash_bins_per_col", 64))
        pp.numeric_mask_ = np.zeros(len(pp.feature_names_), dtype=bool)
        if pp.numeric_cols:
            pp.numeric_mask_[: len(pp.numeric_cols)] = True
        return pp

# ------------------------- #
#   MLP (Configurable)      #
# ------------------------- #

def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    if name in ("leaky_relu", "lrelu"):
        return nn.LeakyReLU(0.01)
    raise ValueError(f"Unsupported activation: {name}")

class _Block(nn.Module):
    """
    One MLP block with optional BN and residual. Uses projection if in/out dims differ.
    Layout: Linear -> (BN) -> Act -> Dropout ; + Residual
    """
    def __init__(self, in_dim: int, out_dim: int, activation: nn.Module, use_bn: bool, p_drop: float, use_residual: bool):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if use_bn else nn.Identity()
        self.act = activation
        self.drop = nn.Dropout(p_drop) if p_drop and p_drop > 0 else nn.Identity()
        self.use_residual = bool(use_residual)
        self.proj: Optional[nn.Module] = None
        if self.use_residual:
            self.proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)
        h = self.bn(h)
        h = self.act(h)
        h = self.drop(h)
        if self.use_residual:
            h = h + self.proj(x)
        return h

class MLP(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_hidden: List[int],
        d_out: int,
        p_drop: float = 0.2,
        activation: str = "relu",
        use_batchnorm: bool = True,
        use_residual: bool = False,
    ):
        super().__init__()
        act = _get_activation(activation)
        blocks: List[nn.Module] = []
        last = d_in
        for h in d_hidden:
            blocks.append(_Block(last, h, act, use_bn=use_batchnorm, p_drop=p_drop, use_residual=use_residual))
            last = h
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(last, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.blocks) > 0:
            x = self.blocks(x)
        return self.head(x)

# ------------------------- #
#   Gate Network            #
# ------------------------- #

class GateNet(nn.Module):
    """Small gate: outputs a scalar score s in (0,1)."""
    def __init__(self, d_in: int, d_hidden: List[int], p_drop: float = 0.1):
        super().__init__()
        layers: List[nn.Module] = []
        last = d_in
        for h in d_hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(p_drop)]
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)

class HybridModule(nn.Module):
    """Wraps Gate + Classifier; keeps τ* for hard gating during inference."""
    def __init__(self, gate: GateNet, clf: MLP, tau_star: float = 0.5):
        super().__init__()
        self.gate = gate
        self.clf = clf
        self.tau_star = nn.Parameter(torch.tensor(float(tau_star)), requires_grad=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.gate(x)                 # [B]
        logits = self.clf(x)             # [B, C]
        return s, logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        s, logits = self.forward(x)
        preds = torch.argmax(logits, dim=1)
        n_classes = logits.size(1)
        out = preds.clone()
        out[s >= self.tau_star] = n_classes  # ADV index = n_classes
        return out

    @torch.no_grad()
    def predict_proba_extended(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B, C+1] probs where last column = s (ADV prob), others = (1-s)*softmax."""
        s, logits = self.forward(x)
        p = F.softmax(logits, dim=1)
        p_nat = (1.0 - s).unsqueeze(-1) * p
        p_adv = s.unsqueeze(-1)
        return torch.cat([p_nat, p_adv], dim=1)

# ------------------------- #
#   Adversarial attackers   #
# ------------------------- #

def fgsm(
    model: HybridModule,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    numeric_mask: Optional[torch.Tensor] = None,
    kappa: float = 0.0,
) -> torch.Tensor:
    """Single-step FGSM on (loss = CE - kappa * gate_score)."""
    x = x.clone().detach().requires_grad_(True)
    s, logits = model(x)
    loss = F.cross_entropy(logits, y) - kappa * s.mean()
    loss.backward()
    grad = x.grad
    if numeric_mask is not None:
        grad = grad * numeric_mask  # (B,D) * (D,) broadcasts
    x_adv = x + eps * grad.sign()
    return x_adv.detach()

def pgd(
    model: HybridModule,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    numeric_mask: Optional[torch.Tensor] = None,
    kappa: float = 0.5,
) -> torch.Tensor:
    """Projected gradient ascent on (CE - kappa * gate_score) within Linf-ball."""
    x0 = x.detach()
    x_adv = x0 + 0.001 * torch.randn_like(x0)  # tiny init
    x_adv.requires_grad_(True)

    for _ in range(steps):
        s, logits = model(x_adv)
        loss = F.cross_entropy(logits, y) - kappa * s.mean()
        loss.backward()
        g = x_adv.grad
        if numeric_mask is not None:
            g = g * numeric_mask
        with torch.no_grad():
            x_adv = x_adv + alpha * g.sign()
            x_adv = torch.max(torch.min(x_adv, x0 + eps), x0 - eps)
        x_adv.requires_grad_(True)

    return x_adv.detach()

# ------------------------- #
#   Conformal Risk Control  #
# ------------------------- #

def wilson_ucb(p_hat: float, n: int, delta: float) -> float:
    """Wilson one-sided UCB for Bernoulli proportion with confidence 1-delta."""
    if n == 0:
        return 1.0
    # correct quantile: z = Phi^{-1}(1 - delta)
    z = abs(torch.distributions.Normal(0, 1).icdf(torch.tensor(1 - delta)).item())
    denom = 1 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    rad = (z * math.sqrt((p_hat * (1 - p_hat) + (z**2) / (4 * n)) / n)) / denom
    return min(1.0, center + rad)

def grid_select_tau(
    gate_scores: NDArray[np.float32],
    y_true: NDArray[np.int64],
    logits: NDArray[np.float32],
    alpha: float = 0.02,
    delta: float = 0.05,
    n_grid: int = 200,
) -> Tuple[float, pd.DataFrame]:
    """Return tau* with maximal coverage subject to UCB <= alpha."""
    taus = np.unique(np.quantile(gate_scores, np.linspace(0.0, 1.0, n_grid)))
    rows = []
    preds = logits.argmax(axis=1)
    N = len(y_true)
    for tau in taus:
        accept = gate_scores < tau
        m = int(accept.sum())
        if m == 0:
            rows.append((float(tau), 0.0, 1.0, 1.0))
            continue
        err = float((preds[accept] != y_true[accept]).mean())
        ucb = wilson_ucb(err, m, delta)
        cov = m / N
        rows.append((float(tau), cov, err, float(ucb)))
    df = pd.DataFrame(rows, columns=["tau", "coverage", "risk", "ucb"])
    ok = df[df["ucb"] <= alpha]
    if len(ok) == 0:
        warnings.warn("CRC found no tau with UCB <= alpha; picking min-risk tau.")
        idx = df["risk"].idxmin()
    else:
        idx = ok["coverage"].idxmax()
    tau_star = float(df.loc[idx, "tau"])
    return tau_star, df

# ------------------------- #
#   Metrics & Diagnostics   #
# ------------------------- #

def expected_calibration_error(y_true: NDArray[np.int64], probas: NDArray[np.float32], n_bins: int = 15) -> float:
    conf = probas.max(axis=1)
    preds = probas.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += np.abs(acc[m].mean() - conf[m].mean()) * (m.sum() / len(conf))
    return float(ece)

def brier_score_multiclass(y_true: NDArray[np.int64], probas: NDArray[np.float32]) -> float:
    K = probas.shape[1]
    y_onehot = np.eye(K, dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probas - y_onehot) ** 2, axis=1) / K))

def plot_calibration_curve(
    y_true: NDArray[np.int64], probas: NDArray[np.float32], out_png: Path, n_bins: int = 15
) -> Dict[str, float]:
    conf = probas.max(axis=1)
    preds = probas.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc, bin_conf, counts = [], [], []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            bin_acc.append(float(acc[m].mean()))
            bin_conf.append(float(conf[m].mean()))
            counts.append(int(m.sum()))
    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.xlabel("Confidence")
    plt.ylabel("Empirical accuracy")
    plt.title("Calibration curve")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
    if len(counts) > 0:
        plt.figure()
        plt.hist(conf, bins=bins, edgecolor="black")
        plt.xlabel("Confidence"); plt.ylabel("Count"); plt.title("Confidence histogram")
        plt.tight_layout(); plt.savefig(Path(out_png).with_name("calibration_hist.png"), dpi=160); plt.close()
    brier = brier_score_multiclass(y_true, probas)
    return {"ECE": expected_calibration_error(y_true, probas, n_bins=n_bins), "Brier": float(brier)}

def plot_roc_pr_ovr(
    y_true: NDArray[np.int64], probas: NDArray[np.float32], out_dir: Path
) -> Dict[str, float]:
    n_classes = probas.shape[1]
    y_bin = np.eye(n_classes)[y_true]
    prs, aucs = [], []
    # PR
    plt.figure()
    for k in range(n_classes):
        try:
            p, r, _ = precision_recall_curve(y_bin[:, k], probas[:, k])
            plt.plot(r, p, label=f"class {k}")
            prs.append(average_precision_score(y_bin[:, k], probas[:, k]))
        except ValueError:
            pass
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curves (OvR)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(out_dir / "pr_curve.png", dpi=160); plt.close()
    # ROC
    plt.figure()
    for k in range(n_classes):
        try:
            fpr, tpr, _ = roc_curve(y_bin[:, k], probas[:, k])
            plt.plot(fpr, tpr, label=f"class {k}")
            aucs.append(roc_auc_score(y_bin[:, k], probas[:, k]))
        except ValueError:
            pass
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curves (OvR)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(out_dir / "roc_curve.png", dpi=160); plt.close()
    return {"ROC_AUC_macro": float(np.mean(aucs)) if aucs else float("nan"),
            "PR_AUC_macro": float(np.mean(prs)) if prs else float("nan")}

def save_confusion(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    out_png_raw: Path,
    out_png_norm: Path,
    out_json: Path
) -> None:
    labels = sorted(list(set(int(v) for v in np.unique(np.concatenate([y_true, y_pred])))))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with open(out_json, "w") as f:
        json.dump(
            {
                "labels": labels,
                "confusion_matrix": cm.tolist(),
                "support_true": np.bincount(y_true, minlength=max(labels)+1).tolist(),
                "support_pred": np.bincount(y_pred, minlength=max(labels)+1).tolist(),
            },
            f,
            indent=2,
        )
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion matrix (counts)"); plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels); plt.yticks(ticks, labels)
    plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    plt.tight_layout(); plt.savefig(out_png_raw, dpi=160); plt.close()

    with np.errstate(divide="ignore", invalid="ignore"):
        cmn = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
        cmn[np.isnan(cmn)] = 0.0
    plt.figure(figsize=(6, 5))
    plt.imshow(cmn, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.title("Confusion matrix (row-normalized)"); plt.colorbar()
    plt.xticks(ticks, labels); plt.yticks(ticks, labels)
    plt.xlabel("Predicted"); plt.ylabel("True")
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            plt.text(j, i, f"{cmn[i, j]*100:.1f}%", ha="center", va="center", fontsize=7)
    plt.tight_layout(); plt.savefig(out_png_norm, dpi=160); plt.close()

def permutation_importance(
    predict_proba_fn,
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    feature_names: List[str],
    n_repeats: int = 5,
    seed: int = 1337,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_proba = predict_proba_fn(X)
    try:
        base_auc = roc_auc_score(np.eye(base_proba.shape[1])[y], base_proba, multi_class="ovr", average=None)
        base_macro = float(np.mean(base_auc))
    except Exception:
        preds = base_proba.argmax(axis=1)
        base_macro = float(accuracy_score(y, preds))
    rows = []
    for j, name in enumerate(feature_names):
        scores = []
        Xp = X.copy()
        for _ in range(n_repeats):
            rng.shuffle(Xp[:, j])
            proba = predict_proba_fn(Xp)
            try:
                auc = roc_auc_score(np.eye(proba.shape[1])[y], proba, multi_class="ovr", average=None)
                scores.append(float(np.mean(auc)))
            except Exception:
                scores.append(float(accuracy_score(y, proba.argmax(axis=1))))
            Xp[:, j] = X[:, j]
        rows.append((name, base_macro - float(np.mean(scores))))
    df = pd.DataFrame(rows, columns=["feature", "delta_macro_auc"])
    df.sort_values("delta_macro_auc", ascending=False, inplace=True)
    return df

def plot_gate_detection_curves(y_det: NDArray[np.int64], s_det: NDArray[np.float32], out_dir: Path) -> Dict[str, float]:
    """Gate vs NAT/ADV detection curves."""
    auroc = roc_auc_score(y_det, s_det) if len(np.unique(y_det)) == 2 else float("nan")
    auprc = average_precision_score(y_det, s_det) if len(np.unique(y_det)) == 2 else float("nan")
    try:
        p, r, _ = precision_recall_curve(y_det, s_det)
        plt.figure(); plt.plot(r, p); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Gate PR (ADV positive)")
        plt.tight_layout(); plt.savefig(out_dir / "gate_pr_curve.png", dpi=160); plt.close()
    except Exception:
        pass
    try:
        fpr, tpr, _ = roc_curve(y_det, s_det)
        plt.figure(); plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--'); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Gate ROC")
        plt.tight_layout(); plt.savefig(out_dir / "gate_roc_curve.png", dpi=160); plt.close()
    except Exception:
        pass
    with open(out_dir / "gate_detection.json", "w") as f:
        json.dump({"gate_auroc": float(auroc), "gate_auprc": float(auprc)}, f, indent=2)
    return {"gate_auroc": float(auroc), "gate_auprc": float(auprc)}

def plot_risk_coverage(df: pd.DataFrame, out_png: Path) -> None:
    plt.figure()
    plt.plot(df["coverage"], df["risk"], marker="o")
    plt.xlabel("Coverage"); plt.ylabel("Empirical risk")
    plt.title("Risk–Coverage")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

# ------------------------- #
#   Main Training Wrapper   #
# ------------------------- #

@dataclass
class TrainConfig:
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # Classifier
    mlp_hidden: Tuple[int, ...] = (256, 128)
    mlp_dropout: float = 0.2
    mlp_activation: str = "relu"
    mlp_use_batchnorm: bool = True
    mlp_use_residual: bool = False
    # Gate
    gate_hidden: Tuple[int, int] = (128, 64)
    gate_dropout: float = 0.1
    # Opt
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 20
    # Eval (OOM resilient)
    eval_batch_size: int = 16384
    # Loss weights
    lambda_adv: float = 1.0
    lambda_distill: float = 1.0
    lambda1: float = 2.0
    lambda2: float = 0.5
    kappa: float = 0.5
    # Attacks
    eps_small: float = 0.04
    eps_big: float = 0.08
    alpha: float = 0.02
    pgd_steps: int = 5
    fgsm_warmup_epochs: int = 2
    # CRC
    alpha_crc: float = 0.02
    delta_crc: float = 0.05
    # Distillation (teacher) controls
    use_distill: bool = True
    teacher_buffer_size: int = 50_000
    teacher_min_rows: int = 4_000
    teacher_refit_every: int = 1   # epochs
    teacher_num_leaves: int = 63
    teacher_max_depth: int = -1
    teacher_n_estimators: int = 200
    teacher_learning_rate: float = 0.1
    teacher_min_data_in_leaf: int = 20
    teacher_subsample: float = 0.8
    teacher_colsample_bytree: float = 0.8
    teacher_n_jobs: int = -1
    # tqdm probe (ACC/AUC live)
    probe_every: int = 10                # microbatches
    probe_val_size: int = 8192           # samples from X_val for the running metrics
    # Misc
    early_stop_patience: int = 5
    export_script: bool = True
    # Logging
    log_level: int = logging.INFO

def _count_params(module: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable

def _arch_str_mlp(d_in: int, hidden: List[int], d_out: int, act: str, bn: bool, resid: bool, pdrop: float) -> str:
    path = " -> ".join([str(d_in)] + [str(h) for h in hidden] + [str(d_out)])
    return f"[{path}] | act={act}, batchnorm={bn}, residual={resid}, dropout={pdrop}"

def _arch_str_gate(d_in: int, hidden: List[int], pdrop: float) -> str:
    path = " -> ".join([str(d_in)] + [str(h) for h in hidden] + ["1(sigmoid)"])
    return f"[{path}] | act=ReLU, batchnorm=True, dropout={pdrop}"

class ADVGateMLP:
    """
    ADV-Gate MLP++ trainer & inference.
    """
    def __init__(self, d_in: int, n_classes: int, config: Optional[TrainConfig] = None):
        self.cfg = config or TrainConfig()
        configure_logging(self.cfg.log_level)
        set_all_seeds(self.cfg.seed)
        self.device = torch.device(self.cfg.device)

        self.clf = MLP(
            d_in,
            list(self.cfg.mlp_hidden),
            n_classes,
            p_drop=self.cfg.mlp_dropout,
            activation=self.cfg.mlp_activation,
            use_batchnorm=self.cfg.mlp_use_batchnorm,
            use_residual=self.cfg.mlp_use_residual,
        ).to(self.device)

        self.gate = GateNet(d_in, list(self.cfg.gate_hidden), p_drop=self.cfg.gate_dropout).to(self.device)
        self.hybrid = HybridModule(self.gate, self.clf, tau_star=0.5).to(self.device)

        self.opt = torch.optim.AdamW(self.hybrid.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        self.n_classes = n_classes
        self.d_in = d_in
        self.tau_star: float = 0.5  # set after calibration
        self.temperature: float = 1.0  # post-hoc temperature scaling

        # LightGBM availability
        try:
            import lightgbm as lgb  # type: ignore
            self._has_lgb = True
            LOGGER.info("LightGBM detected — gate distillation ENABLED.")
        except Exception as e:
            self._has_lgb = False
            LOGGER.warning("LightGBM not available — gate distillation DISABLED: %s", e)

        # teacher state (epoch-level)
        self._teacher = None
        self._teacher_feature_names = [f"f{i}" for i in range(self.d_in)]
        self._teacher_buffer_X: Optional[np.ndarray] = None  # shape [N, D]
        self._teacher_buffer_y: Optional[np.ndarray] = None  # shape [N]
        self._teacher_rows_seen: int = 0
        self._epochs_trained: int = 0

        # ---- log architecture summary right away ----
        LOGGER.info("=== Model architecture ===")
        LOGGER.info("Input dim = %d | Num classes = %d", d_in, n_classes)
        LOGGER.info("Classifier: %s", _arch_str_mlp(d_in, list(self.cfg.mlp_hidden), n_classes,
                                                   self.cfg.mlp_activation, self.cfg.mlp_use_batchnorm,
                                                   self.cfg.mlp_use_residual, self.cfg.mlp_dropout))
        LOGGER.info("Gate:       %s", _arch_str_gate(d_in, list(self.cfg.gate_hidden), self.cfg.gate_dropout))
        t_all, t_tr = _count_params(self.hybrid)
        t_clf, t_clf_tr = _count_params(self.clf)
        t_gate, t_gate_tr = _count_params(self.gate)
        LOGGER.info("Params: total=%d (trainable=%d) | clf=%d/%d | gate=%d/%d",
                    t_all, t_tr, t_clf, t_clf_tr, t_gate, t_gate_tr)
        LOGGER.info("Optim: AdamW(lr=%.2e, wd=%.1e), batch_size=%d, epochs=%d, eval_bs=%d",
                    self.cfg.lr, self.cfg.weight_decay, self.cfg.batch_size, self.cfg.epochs, self.cfg.eval_batch_size)

    # --------- teacher helpers (LightGBM) --------- #

    def _teacher_buffer_append(self, X_nat: torch.Tensor, X_adv: torch.Tensor) -> None:
        if not (self.cfg.use_distill and self._has_lgb):
            return
        with torch.no_grad():
            Xc = torch.cat([X_nat, X_adv], dim=0).detach().cpu().numpy().astype(np.float32)
            yc = np.array([0] * X_nat.size(0) + [1] * X_adv.size(0), dtype=np.int32)
        if self._teacher_buffer_X is None:
            self._teacher_buffer_X = Xc
            self._teacher_buffer_y = yc
        else:
            self._teacher_buffer_X = np.vstack([self._teacher_buffer_X, Xc])
            self._teacher_buffer_y = np.concatenate([self._teacher_buffer_y, yc])
        # cap size with random downsample (reservoir-like)
        if self._teacher_buffer_y.shape[0] > self.cfg.teacher_buffer_size:
            idx = np.random.choice(self._teacher_buffer_y.shape[0], self.cfg.teacher_buffer_size, replace=False)
            self._teacher_buffer_X = self._teacher_buffer_X[idx]
            self._teacher_buffer_y = self._teacher_buffer_y[idx]

    def _teacher_fit_if_needed(self, force: bool = False) -> None:
        if not (self.cfg.use_distill and self._has_lgb):
            return
        if self._teacher_buffer_X is None or self._teacher_buffer_y is None:
            return
        enough = self._teacher_buffer_y.shape[0] >= self.cfg.teacher_min_rows
        epoch_due = (self._epochs_trained % max(1, self.cfg.teacher_refit_every) == 0)
        if not (force or (enough and epoch_due)):
            return
        try:
            import lightgbm as lgb  # type: ignore
        except Exception:
            return
        # fit on a DataFrame with stable feature names to avoid sklearn warnings
        dfX = pd.DataFrame(self._teacher_buffer_X, columns=self._teacher_feature_names)
        y = self._teacher_buffer_y
        self._teacher = lgb.LGBMClassifier(
            n_estimators=self.cfg.teacher_n_estimators,
            num_leaves=self.cfg.teacher_num_leaves,
            max_depth=self.cfg.teacher_max_depth,
            learning_rate=self.cfg.teacher_learning_rate,
            subsample=self.cfg.teacher_subsample,
            colsample_bytree=self.cfg.teacher_colsample_bytree,
            min_data_in_leaf=self.cfg.teacher_min_data_in_leaf,
            n_jobs=self.cfg.teacher_n_jobs,
            verbosity=-1,
            force_col_wise=True,
        )
        self._teacher.fit(dfX, y)
        LOGGER.info("LightGBM teacher fitted on %d rows (%d features).",
                    dfX.shape[0], dfX.shape[1])

    # --------- training internals with OOM handling --------- #

    def _batch_to_device(self, Xb: NDArray[np.float32], yb: NDArray[np.int64]) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(Xb).to(self.device)
        y = torch.from_numpy(yb).long().to(self.device)
        return x, y

    def _attack_batch(self, x: torch.Tensor, y: torch.Tensor, numeric_mask: Optional[torch.Tensor], epoch: int) -> torch.Tensor:
        if epoch < self.cfg.fgsm_warmup_epochs:
            return fgsm(self.hybrid, x, y, eps=self.cfg.eps_small, numeric_mask=numeric_mask, kappa=self.cfg.kappa)
        return pgd(
            self.hybrid, x, y, eps=self.cfg.eps_big, alpha=self.cfg.alpha,
            steps=self.cfg.pgd_steps, numeric_mask=numeric_mask, kappa=self.cfg.kappa,
        )

    def _forward_backward_recursive(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        numeric_mask: Optional[torch.Tensor],
        epoch: int,
        full_size: Optional[int] = None,
    ) -> float:
        """Try full batch; on CUDA OOM, split recursively and accumulate grads."""
        if full_size is None:
            full_size = x.size(0)
        try:
            x_adv = self._attack_batch(x, y, numeric_mask, epoch)
            # --- NAT/ADV passes
            s_nat, logits_nat = self.hybrid(x)
            s_adv, logits_adv = self.hybrid(x_adv)
            # --- loss terms
            loss_cls = F.cross_entropy(logits_nat, y) + self.cfg.lambda_adv * F.cross_entropy(logits_adv, y)
            loss_gate = F.binary_cross_entropy(s_nat, torch.zeros_like(s_nat)) + F.binary_cross_entropy(
                s_adv, torch.ones_like(s_adv)
            )
            # push ADV above tau*, NAT below tau_target
            tau_target = 0.4
            loss_couple = (
                self.cfg.lambda1 * F.relu(self.hybrid.tau_star.item() - s_adv).mean()
                + self.cfg.lambda2 * F.relu(s_nat - tau_target).mean()
            )
            # teacher distill (uses cached epoch-level teacher if available)
            loss_distill = self._distill_loss_optional(x, x_adv)
            loss = loss_cls + loss_gate + self.cfg.lambda_distill * loss_distill + loss_couple
            # accumulate gradients at correct scale
            scale = x.size(0) / full_size
            (loss * scale).backward()
            # add to teacher buffer (for next epoch fit)
            self._teacher_buffer_append(x.detach(), x_adv.detach())
            return float(loss.detach().item())
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                LOGGER.warning("CUDA OOM on batch of size %d — splitting...", x.size(0))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if x.size(0) <= 1:
                    LOGGER.error("Single-sample OOM — cannot split further.")
                    raise
                mid = x.size(0) // 2
                loss1 = self._forward_backward_recursive(x[:mid], y[:mid], numeric_mask, epoch, full_size=full_size)
                loss2 = self._forward_backward_recursive(x[mid:], y[mid:], numeric_mask, epoch, full_size=full_size)
                return (loss1 * mid + loss2 * (x.size(0) - mid)) / x.size(0)
            raise

    def _distill_loss_optional(self, X_nat: torch.Tensor, X_adv: torch.Tensor) -> torch.Tensor:
        if not (self.cfg.use_distill and self._has_lgb and self._teacher is not None):
            return torch.tensor(0.0, device=self.device)
        try:
            with torch.no_grad():
                Xc = torch.cat([X_nat, X_adv], dim=0).detach().cpu().numpy().astype(np.float32)
                dfX = pd.DataFrame(Xc, columns=self._teacher_feature_names)
                target_np = self._teacher.predict_proba(dfX)[:, 1].astype(np.float32)
            target = torch.from_numpy(target_np).to(self.device)
            pred = torch.cat([self.gate(X_nat), self.gate(X_adv)], dim=0)
            return F.binary_cross_entropy(pred, target)
        except Exception as e:
            LOGGER.warning("LightGBM teacher predict failed — skipping distill this step: %s", e)
            return torch.tensor(0.0, device=self.device)

    # ---- CUDA epoch cleanup ---- #
    def _cuda_epoch_cleanup(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            for p in self.hybrid.parameters():
                p.grad = None
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    # ---- Batched eval helpers (OOM-resilient) ---- #

    def _eval_batched_numpy(
        self,
        X: NDArray[np.float32],
        forward_fn,  # takes a torch.Tensor on self.device, returns torch.Tensor
        batch_size: Optional[int] = None,
    ) -> NDArray[np.float32]:
        bs = int(batch_size or self.cfg.eval_batch_size)
        n = len(X)
        outs: List[np.ndarray] = []
        i = 0
        with torch.no_grad():
            while i < n:
                end = min(i + bs, n)
                try:
                    xb = torch.from_numpy(X[i:end]).to(self.device, non_blocking=True)
                    yb = forward_fn(xb).detach().cpu().numpy()
                    outs.append(yb)
                    i = end
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and self.device.type == "cuda" and bs > 1:
                        new_bs = max(1, bs // 2)
                        LOGGER.warning("CUDA OOM during eval at bs=%d → retrying with bs=%d", bs, new_bs)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        bs = new_bs
                    else:
                        raise
        return np.concatenate(outs, axis=0)

    def _predict_logits_and_gates_batched(
        self,
        X: NDArray[np.float32],
        batch_size: Optional[int] = None,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        def fn(xb: torch.Tensor) -> torch.Tensor:
            s, logits = self.hybrid(xb)
            return torch.cat([s.unsqueeze(1), logits], dim=1)  # [B, 1+C]
        out = self._eval_batched_numpy(X, fn, batch_size)
        s = out[:, :1].squeeze(1).astype(np.float32)
        logits = out[:, 1:].astype(np.float32)
        return s, logits

    def _craft_adversarial_batched(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.int64],
        batch_size: Optional[int] = None,
        numeric_mask: Optional[NDArray[np.bool_]] = None,
        use_adaptive: bool = True,
    ) -> NDArray[np.float32]:
        """Create adversarial set for evaluation (PGD on CE - kappa*s)."""
        bs = int(batch_size or self.cfg.eval_batch_size // 8 or 1024)
        n = len(X)
        out = np.empty_like(X, dtype=np.float32)
        i = 0
        num_mask_t = None
        if numeric_mask is not None:
            num_mask_t = torch.from_numpy(numeric_mask.astype(np.float32)).to(self.device)
        while i < n:
            end = min(i + bs, n)
            xb = torch.from_numpy(X[i:end]).to(self.device)
            yb = torch.from_numpy(y[i:end]).long().to(self.device)
            try:
                kappa = self.cfg.kappa if use_adaptive else 0.0
                x_adv = pgd(self.hybrid, xb, yb, eps=self.cfg.eps_big, alpha=self.cfg.alpha,
                            steps=self.cfg.pgd_steps, numeric_mask=num_mask_t, kappa=kappa)
                out[i:end] = x_adv.detach().cpu().numpy().astype(np.float32)
                i = end
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and self.device.type == "cuda" and bs > 1:
                    new_bs = max(1, bs // 2)
                    LOGGER.warning("CUDA OOM during adv crafting at bs=%d → retrying with bs=%d", bs, new_bs)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    bs = new_bs
                else:
                    raise
        return out

    # -------- temperature scaling (post-hoc calibration) -------- #

    def _fit_temperature(self, logits: NDArray[np.float32], y: NDArray[np.int64]) -> Tuple[float, float, float]:
        """Fit scalar temperature T>0 by minimizing NLL on (logits/T)."""
        device = self.device
        L = torch.from_numpy(logits).to(device)
        Y = torch.from_numpy(y).long().to(device)

        with torch.no_grad():
            nll_before = F.cross_entropy(L, Y).item()

        log_T = torch.zeros(1, device=device, requires_grad=True)  # T = exp(log_T) > 0
        opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            T = torch.exp(log_T)
            loss = F.cross_entropy(L / T, Y)
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception:
            opt2 = torch.optim.Adam([log_T], lr=0.05)
            for _ in range(200):
                opt2.zero_grad(set_to_none=True)
                T = torch.exp(log_T)
                loss = F.cross_entropy(L / T, Y)
                loss.backward()
                opt2.step()

        with torch.no_grad():
            T = float(torch.exp(log_T).item())
            nll_after = F.cross_entropy(L / T, Y).item()
        return T, nll_before, nll_after

    # ----------------- public API ----------------- #

    def fit(
        self,
        X_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        X_cal: NDArray[np.float32],
        y_cal: NDArray[np.int64],
        numeric_mask: Optional[NDArray[np.bool_]] = None,
        X_val: Optional[NDArray[np.float32]] = None,
        y_val: Optional[NDArray[np.int64]] = None,
    ) -> Dict[str, float]:
        LOGGER.info("Starting training: train=%s, cal=%s, val=%s", X_train.shape, X_cal.shape,
                    None if X_val is None else X_val.shape)
        n_train = X_train.shape[0]
        bs = self.cfg.batch_size
        num_mask_t = None
        if numeric_mask is not None:
            num_mask_t = torch.from_numpy(numeric_mask.astype(np.float32)).to(self.device)

        # probe set for live tqdm metrics
        if X_val is not None and len(X_val) > 0:
            m = min(self.cfg.probe_val_size, len(X_val))
            probe_idx = np.random.choice(len(X_val), m, replace=False)
            X_probe = X_val[probe_idx]
            y_probe = y_val[probe_idx]
        else:
            X_probe, y_probe = None, None

        best_val = -np.inf
        bad_epochs = 0
        best_state = {k: v.cpu().clone() for k, v in self.hybrid.state_dict().items()}

        for epoch in range(self.cfg.epochs):
            self.hybrid.train()
            perm = np.random.permutation(n_train)
            epoch_loss_sum = 0.0
            pbar = tqdm(total=n_train, desc=f"Epoch {epoch+1}/{self.cfg.epochs}", leave=False, dynamic_ncols=True)
            steps = 0

            i = 0
            while i < n_train:
                end = min(i + bs, n_train)
                idx = perm[i:end]
                x, y = self._batch_to_device(X_train[idx], y_train[idx])
                self.opt.zero_grad(set_to_none=True)
                batch_loss = self._forward_backward_recursive(x, y, num_mask_t, epoch, full_size=x.size(0))
                torch.nn.utils.clip_grad_norm_(self.hybrid.parameters(), max_norm=2.0)
                try:
                    self.opt.step()
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        LOGGER.warning("CUDA OOM on optimizer step — skipping step for this microbatch.")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise
                epoch_loss_sum += batch_loss * (end - i)
                i = end
                steps += 1

                # live ACC/AUC snapshot on probe every few microbatches
                if X_probe is not None and (steps % max(1, self.cfg.probe_every) == 0):
                    self.hybrid.eval()
                    proba_probe = self.predict_proba(X_probe, batch_size=min(len(X_probe), 8192))
                    acc_probe = float(accuracy_score(y_probe, proba_probe.argmax(axis=1)))
                    try:
                        if self.n_classes == 2:
                            auc_probe = float(roc_auc_score(y_probe, proba_probe[:, 1]))
                        else:
                            auc_probe = float(roc_auc_score(np.eye(self.n_classes)[y_probe], proba_probe,
                                                            multi_class="ovr", average="macro"))
                    except Exception:
                        auc_probe = float("nan")
                    pbar.set_postfix(loss=f"{batch_loss:.4f}", ACC=f"{acc_probe:.4f}", AUC=f"{auc_probe:.4f}")
                    self.hybrid.train()

                pbar.update(end - (i - bs))  # incremental

            pbar.close()

            # fit/refresh teacher at epoch boundary
            self._epochs_trained += 1
            self._teacher_fit_if_needed(force=False)

            # cleanup before validation
            self._cuda_epoch_cleanup()

            # validation early stop on macro ROC (classifier only)
            if X_val is not None and y_val is not None and len(X_val) > 0:
                self.hybrid.eval()
                proba = self.predict_proba(X_val, batch_size=self.cfg.eval_batch_size)
                try:
                    val_score = float(
                        roc_auc_score(np.eye(self.n_classes)[y_val], proba, multi_class="ovr", average="macro")
                    )
                except Exception:
                    val_score = float(accuracy_score(y_val, proba.argmax(axis=1)))
            else:
                val_score = - (epoch_loss_sum / n_train)

            LOGGER.info("Epoch %d: val_score=%.5f | teacher_buf=%s",
                        epoch + 1, val_score,
                        None if self._teacher_buffer_y is None else int(self._teacher_buffer_y.shape[0]))
            if val_score > best_val:
                best_val = val_score
                bad_epochs = 0
                best_state = {k: v.cpu().clone() for k, v in self.hybrid.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.early_stop_patience:
                    LOGGER.info("Early stopping triggered at epoch %d.", epoch + 1)
                    self.hybrid.load_state_dict(best_state)
                    self._cuda_epoch_cleanup()
                    break

            self._cuda_epoch_cleanup()

        # CRC Calibration (batched)
        self.hybrid.eval()
        s_c, logits_c = self._predict_logits_and_gates_batched(X_cal, batch_size=self.cfg.eval_batch_size)
        tau_star, df_grid = grid_select_tau(
            s_c.astype(np.float32),
            y_cal.astype(np.int64),
            logits_c.astype(np.float32),
            alpha=self.cfg.alpha_crc,
            delta=self.cfg.delta_crc,
        )
        self.hybrid.tau_star.data.fill_(tau_star)
        self.tau_star = tau_star
        accept = s_c < self.tau_star
        cov = float(np.mean(accept))
        preds_c = logits_c.argmax(axis=1)
        err = float((preds_c[accept] != y_cal[accept]).mean()) if accept.any() else float("nan")
        LOGGER.info("Selected τ* = %.6f via CRC | coverage=%.3f | empirical_risk=%.4f", self.tau_star, cov, err)

        # Temperature scaling on calibration split
        T, nll_b, nll_a = self._fit_temperature(logits_c, y_cal.astype(np.int64))
        self.temperature = float(T)
        proba_before = F.softmax(torch.from_numpy(logits_c), dim=1).numpy()
        proba_after  = F.softmax(torch.from_numpy(logits_c) / T, dim=1).numpy()
        ece_b = expected_calibration_error(y_cal.astype(np.int64), proba_before, n_bins=15)
        ece_a = expected_calibration_error(y_cal.astype(np.int64), proba_after, n_bins=15)
        LOGGER.info("Temperature scaling: T=%.4f | NLL %.4f→%.4f | ECE %.4f→%.4f", T, nll_b, nll_a, ece_b, ece_a)

        # final cleanup
        self._cuda_epoch_cleanup()

        return {"best_val": float(best_val), "tau_star": float(self.tau_star), "temperature": float(self.temperature)}

    @torch.no_grad()
    def predict(self, X: NDArray[np.float32], batch_size: Optional[int] = None) -> NDArray[np.int64]:
        def fn(xb: torch.Tensor) -> torch.Tensor:
            return self.hybrid.predict(xb).unsqueeze(1).float()
        out = self._eval_batched_numpy(X, fn, batch_size)
        return out.squeeze(1).astype(np.int64)

    @torch.no_grad()
    def predict_proba(self, X: NDArray[np.float32], batch_size: Optional[int] = None) -> NDArray[np.float32]:
        def fn(xb: torch.Tensor) -> torch.Tensor:
            _, logits = self.hybrid(xb)
            T = max(self.temperature, 1e-8)
            return F.softmax(logits / T, dim=1)
        return self._eval_batched_numpy(X, fn, batch_size).astype(np.float32)

    @torch.no_grad()
    def gate_scores(self, X: NDArray[np.float32], batch_size: Optional[int] = None) -> NDArray[np.float32]:
        def fn(xb: torch.Tensor) -> torch.Tensor:
            s, _ = self.hybrid(xb)
            return s.unsqueeze(1)
        return self._eval_batched_numpy(X, fn, batch_size).squeeze(1).astype(np.float32)

    # -------- fused export: scaler + gate + clf + tau* in one file -------- #

    def export_torchscript_fused(self, preprocessor: TabularPreprocessor, out_file: Path) -> None:
        """
        Exports a single-file artifact with internal standardization.
        Forward(x_raw) -> (s, logits) using stored mu/sigma and tau*.
        """
        class HybridWithScaler(nn.Module):
            def __init__(self, hybrid: HybridModule, mu: np.ndarray, sigma: np.ndarray):
                super().__init__()
                self.hybrid = hybrid
                self.register_buffer("mu", torch.from_numpy(mu.astype(np.float32)))
                self.register_buffer("sigma", torch.from_numpy(np.where(sigma==0, 1.0, sigma).astype(np.float32)))

            def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                x = (x_raw - self.mu) / self.sigma
                return self.hybrid(x)

            @torch.no_grad()
            def predict(self, x_raw: torch.Tensor) -> torch.Tensor:
                s, logits = self.forward(x_raw)
                preds = torch.argmax(logits, dim=1)
                n_classes = logits.size(1)
                out = preds.clone()
                out[s >= self.hybrid.tau_star] = n_classes
                return out

            @torch.no_grad()
            def predict_proba_extended(self, x_raw: torch.Tensor) -> torch.Tensor:
                s, logits = self.forward(x_raw)
                p = F.softmax(logits, dim=1)
                p_nat = (1.0 - s).unsqueeze(-1) * p
                p_adv = s.unsqueeze(-1)
                return torch.cat([p_nat, p_adv], dim=1)

        mu = np.zeros((self.d_in,), dtype=np.float32)
        sigma = np.ones((self.d_in,), dtype=np.float32)
        try:
            if hasattr(preprocessor, "scaler") and hasattr(preprocessor.scaler, "mean_"):
                mu = preprocessor.scaler.mean_.astype(np.float32)
                sigma = preprocessor.scaler.scale_.astype(np.float32)
        except Exception:
            pass

        fused = HybridWithScaler(self.hybrid, mu, sigma).to(self.device)
        fused.eval()
        dummy = torch.zeros(1, self.d_in, device=self.device)
        scripted = torch.jit.trace(fused, dummy)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        scripted.save(str(out_file))
        LOGGER.info("Saved fused TorchScript artifact with scaler and τ* → %s", out_file)

    def export_onnx_fused(self, preprocessor: TabularPreprocessor, out_file: Path) -> None:
        """ONNX export that includes scaler normalization."""
        class HybridWithScalerForONNX(nn.Module):
            def __init__(self, hybrid: HybridModule, mu: np.ndarray, sigma: np.ndarray):
                super().__init__()
                self.hybrid = hybrid
                self.register_buffer("mu", torch.from_numpy(mu.astype(np.float32)))
                self.register_buffer("sigma", torch.from_numpy(np.where(sigma==0, 1.0, sigma).astype(np.float32)))
            def forward(self, x_raw: torch.Tensor):
                x = (x_raw - self.mu) / self.sigma
                s, logits = self.hybrid(x)
                return s, logits

        mu = np.zeros((self.d_in,), dtype=np.float32)
        sigma = np.ones((self.d_in,), dtype=np.float32)
        try:
            if hasattr(preprocessor, "scaler") and hasattr(preprocessor.scaler, "mean_"):
                mu = preprocessor.scaler.mean_.astype(np.float32)
                sigma = preprocessor.scaler.scale_.astype(np.float32)
        except Exception:
            pass

        fused = HybridWithScalerForONNX(self.hybrid, mu, sigma).to(self.device)
        fused.eval()
        dummy = torch.zeros(1, self.d_in, device=self.device)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            fused, dummy, str(out_file),
            input_names=["x_raw"], output_names=["s", "logits"],
            dynamic_axes={"x_raw": {0: "batch"}, "s": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13
        )
        LOGGER.info("Saved fused ONNX artifact with scaler and τ* → %s", out_file)

    def export_torchscript(self, out_file: Path) -> None:
        """(legacy) export without scaler; prefer export_torchscript_fused."""
        self.hybrid.eval()
        dummy = torch.zeros(1, self.d_in, device=self.device)
        scripted = torch.jit.trace(self.hybrid, dummy)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        scripted.save(str(out_file))

    def save_state(self, out_file: Path) -> None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.hybrid.state_dict(),
                "d_in": self.d_in,
                "n_classes": self.n_classes,
                "tau_star": self.tau_star,
                "temperature": self.temperature,
                "config": asdict(self.cfg),
            },
            out_file,
        )

    @staticmethod
    def load_state(in_file: Path) -> "ADVGateMLP":
        ckpt = torch.load(in_file, map_location="cpu")
        model = ADVGateMLP(ckpt["d_in"], ckpt["n_classes"], TrainConfig(**ckpt["config"]))
        model.hybrid.load_state_dict(ckpt["state_dict"])
        model.tau_star = float(ckpt.get("tau_star", 0.5))
        model.hybrid.tau_star.data.fill_(model.tau_star)
        model.temperature = float(ckpt.get("temperature", 1.0))
        return model

    # --------- reporting helpers --------- #

    def write_metrics_and_plots(
        self,
        out_dir_model: Path,
        out_dir_global: Path,
        preprocessor: TabularPreprocessor,
        splits: Dict[str, NDArray[np.int64]],
        X_train: NDArray[np.float32],
        y_train: NDArray[np.int64],
        X_val: NDArray[np.float32],
        y_val: NDArray[np.int64],
        X_test: NDArray[np.float32],
        y_test: NDArray[np.int64],
    ) -> None:
        out_dir_model.mkdir(parents=True, exist_ok=True)
        out_dir_global.mkdir(parents=True, exist_ok=True)

        with open(out_dir_global / "split_indices.json", "w") as f:
            json.dump({k: v.tolist() for k, v in splits.items()}, f, indent=2)

        self.hybrid.eval()

        def pack_metrics(X: NDArray[np.float32], y: NDArray[np.int64]) -> Dict[str, float]:
            proba = self.predict_proba(X, batch_size=self.cfg.eval_batch_size)
            preds = proba.argmax(axis=1)
            m = {
                "accuracy": float(accuracy_score(y, preds)),
                "mcc": float(matthews_corrcoef(y, preds)) if len(np.unique(y)) > 1 else float("nan"),
            }
            try:
                m["roc_auc_macro_ovr"] = float(
                    roc_auc_score(np.eye(self.n_classes)[y], proba, multi_class="ovr", average="macro")
                )
            except Exception:
                m["roc_auc_macro_ovr"] = float("nan")
            return m

        metrics_train = pack_metrics(X_train, y_train)
        metrics_val   = pack_metrics(X_val, y_val)
        metrics_test  = pack_metrics(X_test, y_test)

        with open(out_dir_model / "metrics_train.json", "w") as f:
            json.dump(metrics_train, f, indent=2)
        with open(out_dir_model / "metrics_val.json", "w") as f:
            json.dump(metrics_val, f, indent=2)
        with open(out_dir_model / "metrics_test.json", "w") as f:
            json.dump(metrics_test, f, indent=2)

        gen = {
            "acc_gap_train_val": metrics_train["accuracy"] - metrics_val["accuracy"],
            "acc_gap_train_test": metrics_train["accuracy"] - metrics_test["accuracy"],
            "auc_gap_train_val": metrics_train["roc_auc_macro_ovr"] - metrics_val["roc_auc_macro_ovr"],
            "auc_gap_train_test": metrics_train["roc_auc_macro_ovr"] - metrics_test["roc_auc_macro_ovr"],
        }
        with open(out_dir_model / "generalization_gap.json", "w") as f:
            json.dump(gen, f, indent=2)

        proba_test = self.predict_proba(X_test, batch_size=self.cfg.eval_batch_size)
        preds_test = proba_test.argmax(axis=1)
        with open(out_dir_model / "classification_report.txt", "w") as f:
            f.write(classification_report(y_test, preds_test, digits=4))

        # NAT-only confusion matrices
        save_confusion(
            y_test, preds_test,
            out_png_raw=out_dir_model / "confusion_matrix_nat.png",
            out_png_norm=out_dir_model / "confusion_matrix_nat_normalized.png",
            out_json=out_dir_model / "confusion_matrix_nat.json"
        )

        # acceptance-aware calibration on accepted subset
        s_test = self.gate_scores(X_test, batch_size=self.cfg.eval_batch_size)
        accept_mask = s_test < self.tau_star
        if accept_mask.any():
            calib_stats = plot_calibration_curve(
                y_test[accept_mask], proba_test[accept_mask], out_png=out_dir_model / "calibration.png", n_bins=15
            )
        else:
            calib_stats = {"ECE": float("nan"), "Brier": float("nan")}
        with open(out_dir_model / "calibration_stats.txt", "w") as f:
            for k, v in calib_stats.items():
                f.write(f"{k}: {v}\n")

        pr_roc = plot_roc_pr_ovr(y_test, proba_test, out_dir=out_dir_model)

        # Risk–coverage curve on test
        s_t, logits_t = self._predict_logits_and_gates_batched(X_test, batch_size=self.cfg.eval_batch_size)
        _, rc_grid_test = grid_select_tau(
            s_t.astype(np.float32), y_test.astype(np.int64), logits_t.astype(np.float32),
            alpha=self.cfg.alpha_crc, delta=self.cfg.delta_crc
        )
        rc_grid_test.to_csv(out_dir_model / "risk_coverage_test.csv", index=False)
        plot_risk_coverage(rc_grid_test, out_png=out_dir_model / "risk_coverage_test.png")

        # ADV set (adaptive PGD) for detection & JSR
        numeric_mask = preprocessor.numeric_mask_
        X_adv = self._craft_adversarial_batched(
            X_test, y_test, batch_size=max(256, self.cfg.eval_batch_size // 8), numeric_mask=numeric_mask, use_adaptive=True
        )

        # Gate detection curves (NAT vs ADV)
        s_nat = s_test
        s_adv = self.gate_scores(X_adv, batch_size=self.cfg.eval_batch_size)
        y_det = np.concatenate([np.zeros_like(y_test), np.ones_like(y_test)]).astype(np.int64)
        s_det = np.concatenate([s_nat, s_adv]).astype(np.float32)
        gate_det = plot_gate_detection_curves(y_det, s_det, out_dir=out_dir_model)

        # JSR at τ*
        _, logits_adv = self._predict_logits_and_gates_batched(X_adv, batch_size=self.cfg.eval_batch_size)
        preds_adv = logits_adv.argmax(axis=1)
        evade = (s_adv < self.tau_star)
        fooled = (preds_adv != y_test)
        jsr = float(np.mean(evade & fooled))
        adv_accept_rate = float(np.mean(evade))
        nat_false_reject = float(np.mean(s_nat >= self.tau_star))
        with open(out_dir_model / "adv_metrics.json", "w") as f:
            json.dump(
                {"JSR_adaptive": jsr, "adv_accept_rate": adv_accept_rate, "nat_false_reject_rate": nat_false_reject},
                f, indent=2
            )

        # (n+1) confusion on NAT∪ADV mixture
        y_mix_true = np.concatenate([y_test, np.full_like(y_test, self.n_classes, dtype=np.int64)])
        X_mix = np.concatenate([X_test, X_adv], axis=0).astype(np.float32)
        y_mix_pred = self.predict(X_mix, batch_size=self.cfg.eval_batch_size)
        save_confusion(
            y_mix_true, y_mix_pred,
            out_png_raw=out_dir_model / "confusion_matrix_n_plus_1.png",
            out_png_norm=out_dir_model / "confusion_matrix_n_plus_1_normalized.png",
            out_json=out_dir_model / "confusion_matrix_n_plus_1.json"
        )

        # CRC thresholds grid on validation (=cal) for record
        s_val, logits_val = self._predict_logits_and_gates_batched(X_val, batch_size=self.cfg.eval_batch_size)
        _, df_grid = grid_select_tau(s_val.astype(np.float32), y_val.astype(np.int64), logits_val.astype(np.float32))
        df_grid.to_csv(out_dir_model / "thresholds_val.csv", index=False)

        # Aggregate metrics
        merged = {}
        merged.update({f"train_{k}": v for k, v in metrics_train.items()})
        merged.update({f"val_{k}": v for k, v in metrics_val.items()})
        merged.update({f"test_{k}": v for k, v in metrics_test.items()})
        merged.update({f"{k}": v for k, v in pr_roc.items()})
        merged.update(gate_det)
        merged["tau_star"] = float(self.tau_star)
        merged["temperature"] = float(self.temperature)
        merged["JSR_adaptive"] = jsr
        with open(out_dir_model / "metrics.json", "w") as f:
            json.dump(merged, f, indent=2)

        # Permutation importance on validation
        def proba_fn(Xnp: NDArray[np.float32]) -> NDArray[np.float32]:
            return self.predict_proba(Xnp, batch_size=self.cfg.eval_batch_size)

        pimps = permutation_importance(proba_fn, X_val, y_val, preprocessor.feature_names_, n_repeats=5)
        pimps.to_csv(out_dir_model / "feature_importance.csv", index=False)
        plt.figure(figsize=(6, 0.22 * min(50, len(pimps))))
        top = pimps.head(min(50, len(pimps)))
        plt.barh(top["feature"][::-1], top["delta_macro_auc"][::-1])
        plt.tight_layout()
        plt.savefig(out_dir_model / "feature_importance.png", dpi=160)
        plt.close()

        # Model spec dump
        with open(out_dir_model / "model_spec.json", "w") as f:
            json.dump(
                {
                    "d_in": self.d_in,
                    "n_classes": self.n_classes,
                    "mlp_hidden": list(self.cfg.mlp_hidden),
                    "mlp_dropout": self.cfg.mlp_dropout,
                    "mlp_activation": self.cfg.mlp_activation,
                    "mlp_use_batchnorm": self.cfg.mlp_use_batchnorm,
                    "mlp_use_residual": self.cfg.mlp_use_residual,
                    "gate_hidden": self.cfg.gate_hidden,
                    "dropout": {"gate": self.cfg.gate_dropout},
                    "optimizer": "AdamW",
                    "lr": self.cfg.lr,
                    "weight_decay": self.cfg.weight_decay,
                    "attacks": {
                        "fgsm_warmup_epochs": self.cfg.fgsm_warmup_epochs,
                        "pgd_steps": self.cfg.pgd_steps,
                        "eps_small": self.cfg.eps_small,
                        "eps_big": self.cfg.eps_big,
                        "alpha": self.cfg.alpha,
                        "kappa": self.cfg.kappa,
                    },
                    "crc": {"alpha": self.cfg.alpha_crc, "delta": self.cfg.delta_crc},
                    "tau_star": float(self.tau_star),
                    "temperature": float(self.temperature),
                    "artifact": {
                        "torchscript_fused": "hybrid_fused.pt (mu,sigma,gate,clf,tau*)",
                        "onnx_fused": "hybrid_fused.onnx (mu,sigma,gate,clf,tau*)"
                    }
                },
                f,
                indent=2,
            )
        return

# ------------------------- #
#  Global diagnostics utils #
# ------------------------- #

def compute_label_stats(y: NDArray[np.int64]) -> Dict[str, float]:
    vals, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return {"counts": {int(v): int(c) for v, c in zip(vals, counts)},
            "proportions": {int(v): float(pi) for v, pi in zip(vals, p)}}

def detect_outliers_z(df_num: pd.DataFrame, z: float = 4.0) -> Dict[str, int]:
    out = {}
    for c in df_num.columns:
        x = df_num[c].astype(float).values
        zz = np.abs((x - x.mean()) / (x.std() + 1e-8))
        out[c] = int((zz > z).sum())
    return out

def drift_report_train_val(df_train_num: pd.DataFrame, df_val_num: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df_train_num.columns:
        a = df_train_num[c].astype(float).values
        b = df_val_num[c].astype(float).values
        rows.append(
            {
                "feature": c,
                "train_mean": float(a.mean()),
                "val_mean": float(b.mean()),
                "delta_mean": float(b.mean() - a.mean()),
                "train_std": float(a.std()),
                "val_std": float(b.std()),
                "delta_std": float(b.std() - a.std()),
            }
        )
    return pd.DataFrame(rows)
