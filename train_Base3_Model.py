#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attack_evuluate_base3.py

3-class robustness eval (labels {0,1,2}) with and without detector.
Adversarial examples are crafted in the 3-class z-space using a *linear surrogate*
trained on a separate binary dataset `features_extracted.csv`.

Key requirements satisfied
--------------------------
- Uses your existing 3-class model (DL-MLP) saved as a state_dict at:
      models_base3_mlp/DL-MLP/model.pt
  and its architecture spec at:
      results_base3_training/DL-MLP/model_spec.json
- No CLI. One config dict (CFG) controls everything.
- With/without detector evaluation for FGSM / IFGSM / PGD.
- Detector loaded from models/Defense-LGBM.
- Attacks crafted by a binary surrogate trained on features_extracted.csv.
- Saves flat JSON files:
      results_defence_base3/without_detector/{FGSM,IFGSM,PGD}.json
      results_defence_base3/with_detector/{FGSM,IFGSM,PGD}.json
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json, warnings, random, os

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# sklearn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# torch (required for DL-MLP forward pass)
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------- Config (no CLI) ---------------------------

CFG = {
    # datasets
    "dataset_3c": "features_base3_strict_cap.csv",   # 3-class data (labels {0,1,2})
    "dataset_surrogate": "features_extracted.csv",   # binary data (labels {0,1}) to train surrogate
    "label_col": "label",

    # 3-class artifacts (we use scaler/features/split here; weights in subfolder)
    "threeclass_models_root": "models_base3_mlp",                 # has _global + DL-MLP/model.pt
    "threeclass_results_root": "results_base3_training",          # has DL-MLP/model_spec.json
    "threeclass_name": "DL-MLP",

    # detector
    "detector": {
        "root": "models",
        "name": "Defense-LGBM",
    },

    # results (flat)
    "results_root": "results_defence_base3",

    # attack selection + budgets (in 3-class z-space)
    "attacks": ["FGSM", "IFGSM", "PGD"],
    "attack_classes": [0, 1],      # only craft for these labels; leave others (e.g., 2) unchanged

    "fgsm_eps": 0.40,

    "ifgsm_eps": 0.40,
    "ifgsm_steps": 20,             # alpha = eps/steps

    "pgd_eps": 0.60,
    "pgd_alpha": 0.10,
    "pgd_steps": 30,

    # surrogate training (binary, for attack crafting)
    "surrogate_sample_limit": 300_000,   # subsample for speed (if dataset is huge)
    "surrogate_C": 1.0,                  # LogisticRegression(C=...) inverse regularization
    "surrogate_max_iter": 500,

    # batching
    "eval_chunk": 200_000,    # detector scoring & sklearn/torch predict chunk size
    "seed": 42,

    # output options
    "save_adv_csv": False,            # writes RAW adversarial rows (only crafted subset)
    "dump_indices": False             # writes accepted index lists per OP
}

# --------------------------- Small utils ---------------------------

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def save_json(obj: dict, path: Path):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def now_utc_str() -> str:
    return datetime.now(timezone.utc).isoformat()

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def to_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

def confusion_dict_with_acc(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    total = int(len(y_true))
    acc_from_cm = float(np.trace(cm) / max(1, total))
    return {
        "labels": list(map(int, labels)),
        "matrix": cm.tolist(),
        "total": total,
        "accuracy_from_confusion": acc_from_cm
    }

# --------------------------- Load globals ---------------------------

def _load_feature_list(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("feature_columns", "columns", "features"):
            if k in raw:
                v = raw[k]
                return list(v) if isinstance(v, list) else list(v)
        acc = []
        for v in raw.values():
            if isinstance(v, list):
                acc.extend(v)
        return list(acc)
    return list(raw) if isinstance(raw, list) else []

def _pick_split_keys(obj: dict, train_keys=("train_idx","train","trainIndices","train_indices"),
                     test_keys=("test_idx","test","testIndices","test_indices")):
    tidx = next((obj[k] for k in train_keys if k in obj), None)
    teidx = next((obj[k] for k in test_keys if k in obj), None)
    return tidx, teidx

def load_global_schema_scaler(root: Path):
    g = root / "_global"
    scaler = joblib.load(g / "scaler.joblib")
    feat_json = _load_feature_list(g / "feature_columns.json")
    split_path = g / "split_indices.json"
    split = None
    if split_path.exists():
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        tr, te = _pick_split_keys(raw)
        split = {"train_idx": tr, "test_idx": te}
    return scaler, list(feat_json), split

# --------------------------- 3-class model reconstruction ---------------------------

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
                layers.append(ResidualBlock(prev, h, p_drop, activation, use_batchnorm)); prev = h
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

def load_threeclass_from_spec(models_root: Path, results_root: Path, name: str,
                              feature_cols: list[str], device: torch.device):
    """Rebuild the DL-MLP from model_spec.json and load state_dict from model.pt."""
    spec_path = results_root / name.replace(" ", "_") / "model_spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"[3C] Missing spec: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    hidden = tuple(int(h) for h in spec.get("hidden", []))
    activation = spec.get("activation", "relu")
    dropout = float(spec.get("dropout", 0.2))
    use_bn = bool(spec.get("use_batchnorm", True))
    use_res = bool(spec.get("use_residual", True))
    out_classes = int(len(spec.get("classes", [0,1,2])))
    in_dim_spec = int(spec.get("in_dim", len(feature_cols)))
    in_dim = len(feature_cols)
    if in_dim_spec != in_dim:
        print(f"[WARN] spec in_dim={in_dim_spec} but feature_cols={in_dim}; using feature_cols length.")

    model = MLPNetMulti(
        in_dim=in_dim, out_classes=out_classes,
        hidden=hidden, p_drop=dropout, activation=activation,
        use_batchnorm=use_bn, use_residual=use_res
    ).to(device)

    pt_path = models_root / name.replace(" ", "_") / "model.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"[3C] Missing weights: {pt_path}")

    state = torch.load(str(pt_path), map_location=device)
    if isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()):
        model.load_state_dict(state, strict=True)
        model.eval()
        print(f"[3C] Loaded state_dict into DL-MLP from {pt_path}")
        return model
    elif hasattr(state, "eval"):
        state.eval()
        print(f"[3C] Loaded full torch nn.Module from {pt_path}")
        return state.to(device)
    else:
        raise RuntimeError(f"[3C] Unsupported weights format at {pt_path}: {type(state)}")

# --------------------------- Inference helpers ---------------------------

@torch.no_grad()
def torch_predict_proba(model: nn.Module, X: np.ndarray, chunk=200_000, device="cpu"):
    N = X.shape[0]; outs=[]
    for i in range(0, N, chunk):
        xb = torch.from_numpy(X[i:min(N, i+chunk)].astype(np.float32, copy=False)).to(device)
        logits = model(xb)
        probs = F.softmax(logits, dim=1).cpu().numpy().astype(np.float32, copy=False)
        outs.append(probs)
    return np.concatenate(outs, axis=0)

@torch.no_grad()
def torch_predict_classes(model: nn.Module, X: np.ndarray, chunk=200_000, device="cpu"):
    P = torch_predict_proba(model, X, chunk=chunk, device=device)
    return P.argmax(axis=1).astype(int)

# --------------------------- Detector loader & scoring ---------------------------

def load_detector(models_root: Path, name: str):
    mdir = models_root / name
    model = joblib.load(mdir / "model.joblib")
    feat_json = json.loads((mdir / "feature_columns.json").read_text(encoding="utf-8"))
    det_feats = feat_json.get("defense_feature_columns") or feat_json.get("feature_columns") or []
    return model, list(det_feats)

def detector_scores(est, X_raw: np.ndarray, chunk: int = 200_000):
    """Return P(ADV) per sample. Uses predict_proba if available; else decision_function→sigmoid; else predict()."""
    N = X_raw.shape[0]
    out = np.empty((N,), dtype=np.float32)
    has_proba = hasattr(est, "predict_proba")
    has_dec = hasattr(est, "decision_function")
    i = 0
    while i < N:
        j = min(N, i + chunk)
        xb = X_raw[i:j]
        if has_proba:
            p = est.predict_proba(xb)
            if isinstance(p, list): p = p[0]
            p = np.asarray(p)
            if p.ndim == 2 and p.shape[1] == 2:
                out[i:j] = p[:, 1]
            else:
                out[i:j] = np.asarray(p).ravel()
        elif has_dec:
            z = np.asarray(est.decision_function(xb)).ravel()
            out[i:j] = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        else:
            out[i:j] = np.asarray(est.predict(xb)).astype(np.float32)
        i = j
    return out

def youden_j_threshold(scores_nat: np.ndarray, scores_adv: np.ndarray):
    # Positive=ADV; classify ADV if score >= tau
    s = np.concatenate([scores_nat, scores_adv])
    qs = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 501)))
    best_tau, best_j = 0.5, -1.0
    for t in qs:
        tp = (scores_adv >= t).mean()
        fp = (scores_nat >= t).mean()
        tn = 1.0 - fp
        j = tp + tn - 1.0
        if j > best_j:
            best_j, best_tau = j, float(t)
    return best_tau, float(best_j)

def eer_threshold(scores_nat: np.ndarray, scores_adv: np.ndarray):
    qs = np.unique(np.quantile(np.concatenate([scores_nat, scores_adv]), np.linspace(0.0, 1.0, 2001)))
    best_tau, best_gap = 0.5, 1e9
    for t in qs:
        fpr = (scores_nat >= t).mean()
        fnr = (scores_adv < t).mean()
        gap = abs(fpr - fnr)
        if gap < best_gap:
            best_gap, best_tau = gap, float(t)
    return best_tau, float(best_gap)

def fpr_control_threshold(scores_nat: np.ndarray, fpr_target: float):
    q = max(0.0, min(1.0, 1.0 - fpr_target))
    return float(np.quantile(scores_nat, q))

# --------------------------- Surrogate attack (linear) ---------------------------

def train_linear_surrogate(Xz: np.ndarray, y: np.ndarray, *, C=1.0, max_iter=500, seed=42):
    """Binary Logistic Regression on z-space. y in {0,1}."""
    lr = LogisticRegression(
        C=float(C), max_iter=int(max_iter), random_state=int(seed),
        solver="lbfgs", multi_class="auto"
    )
    lr.fit(Xz, y.astype(int))
    return lr

def linear_params(est):
    if hasattr(est, "coef_") and hasattr(est, "intercept_"):
        w = np.array(est.coef_, dtype=np.float32).reshape(1, -1)
        b = np.array(getattr(est, "intercept_", np.zeros(w.shape[1], dtype=np.float32)), dtype=np.float32).reshape(-1)
        w = (w[0] if w.shape[0] == 1 else np.mean(w, axis=0)).astype(np.float32, copy=False)
        b = np.float32(b[0] if b.size else 0.0)
        return w, b
    raise RuntimeError("Linear parameters not found for surrogate.")

def attack_linear_fgsm_pgd(estimator, Xz, y, *, steps, eps, alpha, z_min, z_max, batch=200_000):
    """
    White-box FGSM/IFGSM/PGD against a linear logistic surrogate in z-space.
    - steps=1, alpha=eps → FGSM
    - steps>1 → iterative PGD with step alpha
    """
    w, b = linear_params(estimator)
    sign_w = np.sign(w).astype(np.float32)
    X_adv = Xz.copy().astype(np.float32, copy=False)
    X0 = Xz.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)
    N = Xz.shape[0]; steps = max(1, int(steps))
    eps = np.float32(eps); alpha = np.float32(alpha)
    s = 0; bs = int(batch)
    while s < N:
        e = min(N, s + bs)
        Xa = X_adv[s:e]; Xb = X0[s:e]; yb = y[s:e]
        for _ in range(steps):
            z = Xa @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            residual = p - yb
            step = (np.sign(residual)[:, None] * sign_w[None, :]).astype(np.float32)
            Xa = Xa + alpha * step
            Xa = np.clip(Xa, Xb - eps, Xb + eps)
            Xa = np.minimum(np.maximum(Xa, z_min), z_max)
        X_adv[s:e] = Xa; s = e
    return X_adv

# --------------------------- Orchestration ---------------------------

def main():
    seed_everything(int(CFG["seed"]))
    device = torch.device("cpu")  # keep CPU for portability; change to "cuda" if desired

    results_root = ensure_dir(Path(CFG["results_root"]))
    out_wo = ensure_dir(results_root / "without_detector")
    out_wd = ensure_dir(results_root / "with_detector")

    # ---- Load 3-class globals & model
    models_root = Path(CFG["threeclass_models_root"])
    results_train_root = Path(CFG["threeclass_results_root"])
    model_name = CFG["threeclass_name"]

    scaler3, feat3, split = load_global_schema_scaler(models_root)
    clf3 = load_threeclass_from_spec(models_root, results_train_root, model_name, feat3, device=device)

    # ---- Load 3-class dataset (RAW → z)
    df3 = pd.read_csv(CFG["dataset_3c"])
    assert CFG["label_col"] in df3.columns, f"Missing label column '{CFG['label_col']}' in 3-class dataset."
    for c in feat3:
        if c not in df3.columns:
            raise ValueError(f"Feature '{c}' missing in 3-class dataset.")
    X3_raw = to_numeric_df(df3[feat3]).to_numpy(np.float32)
    y3_all = pd.to_numeric(df3[CFG["label_col"]], errors="coerce").fillna(0).astype(int).to_numpy()
    X3_z = scaler3.transform(X3_raw).astype(np.float32, copy=False)

    # ---- Train/test split (from file or 80/20 stratified as fallback)
    if split and split.get("train_idx") is not None and split.get("test_idx") is not None:
        idx_train = np.array(split["train_idx"], dtype=np.int64)
        idx_test  = np.array(split["test_idx"], dtype=np.int64)
    else:
        idx_all = np.arange(X3_z.shape[0])
        idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=CFG["seed"],
                                               shuffle=True, stratify=y3_all)

    # bounds in z-space from train
    z_min = X3_z[idx_train].min(axis=0).astype(np.float32)
    z_max = X3_z[idx_train].max(axis=0).astype(np.float32)

    # test slice
    Xz_te = X3_z[idx_test]
    Xraw_te = X3_raw[idx_test]
    y_te = y3_all[idx_test]

    # ---- Detector (RAW features)
    det_model, det_feats = load_detector(Path(CFG["detector"]["root"]), CFG["detector"]["name"])
    det_df_te = pd.DataFrame(Xraw_te, columns=feat3)
    D_nat = np.stack([
        (pd.to_numeric(det_df_te[c], errors="coerce").fillna(0.0).astype(np.float32).to_numpy()
         if c in det_df_te.columns else np.zeros(len(det_df_te), np.float32))
        for c in det_feats
    ], axis=1).astype(np.float32)

    # ---- Surrogate (binary, aligned to 3-class z-space)
    df_s = pd.read_csv(CFG["dataset_surrogate"])
    assert CFG["label_col"] in df_s.columns, f"Missing label column '{CFG['label_col']}' in surrogate dataset."
    S_raw = pd.DataFrame(index=df_s.index)
    for c in feat3:
        S_raw[c] = pd.to_numeric(df_s[c], errors="coerce").fillna(0.0).astype(np.float32) if c in df_s.columns else 0.0
    y_surr = pd.to_numeric(df_s[CFG["label_col"]], errors="coerce").fillna(0).astype(int).to_numpy()
    nat_mask_s = np.isin(y_surr, [0,1])
    S_raw = S_raw.loc[nat_mask_s]
    y_surr = y_surr[nat_mask_s]
    S_z = scaler3.transform(S_raw.to_numpy(np.float32)).astype(np.float32, copy=False)
    if CFG["surrogate_sample_limit"] and S_z.shape[0] > CFG["surrogate_sample_limit"]:
        rng = np.random.default_rng(CFG["seed"])
        pick = rng.choice(S_z.shape[0], size=int(CFG["surrogate_sample_limit"]), replace=False)
        S_z = S_z[pick]; y_surr = y_surr[pick]
    surrogate = train_linear_surrogate(S_z, y_surr, C=CFG["surrogate_C"],
                                       max_iter=CFG["surrogate_max_iter"], seed=CFG["seed"])

    # ---- Clean baseline
    try:
        P3_te = torch_predict_proba(clf3, Xz_te, chunk=CFG["eval_chunk"], device=device)
        yhat_clean = P3_te.argmax(axis=1)
    except Exception:
        yhat_clean = torch_predict_classes(clf3, Xz_te, chunk=CFG["eval_chunk"], device=device)

    def metrics_mc(y_true, y_pred):
        return {
            "samples": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        }

    clean_metrics = metrics_mc(y_te, yhat_clean)
    clean_cm = confusion_dict_with_acc(y_te, yhat_clean, labels=[0,1,2])

    # NAT indices (0/1) within test for detector/attack pairing
    nat_mask_te = np.isin(y_te, CFG["attack_classes"])
    idx_nat = np.nonzero(nat_mask_te)[0]

    # ---------------------- Per-attack loop ----------------------
    for atk in [a.strip().upper() for a in CFG["attacks"]]:
        Xz_adv_full = Xz_te.copy()
        if idx_nat.size:
            Xz_nat = Xz_te[idx_nat]
            y_nat = y_te[idx_nat].astype(int)

            if atk == "FGSM":
                steps = 1; eps = float(CFG["fgsm_eps"]); alpha = eps
            elif atk == "IFGSM":
                steps = int(CFG["ifgsm_steps"]); eps = float(CFG["ifgsm_eps"]); alpha = eps / max(1, steps)
            elif atk == "PGD":
                steps = int(CFG["pgd_steps"]); eps = float(CFG["pgd_eps"]); alpha = float(CFG["pgd_alpha"])
            else:
                print(f"[SKIP] Unknown attack: {atk}"); continue

            Xz_nat_adv = attack_linear_fgsm_pgd(
                surrogate, Xz_nat, (y_nat==1).astype(np.float32),
                steps=steps, eps=eps, alpha=alpha,
                z_min=z_min, z_max=z_max, batch=CFG["eval_chunk"]
            )
            Xz_adv_full[idx_nat] = Xz_nat_adv

        # ---- WITHOUT detector
        try:
            P3_adv = torch_predict_proba(clf3, Xz_adv_full, chunk=CFG["eval_chunk"], device=device)
            yhat_adv_full = P3_adv.argmax(axis=1)
        except Exception:
            yhat_adv_full = torch_predict_classes(clf3, Xz_adv_full, chunk=CFG["eval_chunk"], device=device)

        adv_metrics_full = metrics_mc(y_te, yhat_adv_full)
        adv_cm_full = confusion_dict_with_acc(y_te, yhat_adv_full, labels=[0,1,2])

        out_wo_path = out_wo / f"{atk}.json"
        save_json({
            "timestamp": now_utc_str(),
            "attack": atk,
            "attack_classes": list(map(int, CFG["attack_classes"])),
            "attack_params": (
                {"eps": float(CFG["fgsm_eps"]), "steps": 1, "alpha": float(CFG["fgsm_eps"])} if atk=="FGSM" else
                {"eps": float(CFG["ifgsm_eps"]), "steps": int(CFG["ifgsm_steps"]), "alpha": float(CFG["ifgsm_eps"]/max(1,CFG['ifgsm_steps']))} if atk=="IFGSM" else
                {"eps": float(CFG["pgd_eps"]), "steps": int(CFG["pgd_steps"]), "alpha": float(CFG["pgd_alpha"])}
            ),
            "rows_test": int(len(y_te)),
            "threeclass_model": {
                "root": CFG["threeclass_models_root"],
                "results": CFG["threeclass_results_root"],
                "name": CFG["threeclass_name"],
                "format": "torch_state_dict+spec"
            },
            "clean_baseline": {"metrics": clean_metrics, "confusion": clean_cm},
            "attacked": {"metrics": adv_metrics_full, "confusion": adv_cm_full},
            "notes": "Attacks crafted in 3-class z-space using a linear surrogate trained on features_extracted.csv; only labels in attack_classes were perturbed."
        }, out_wo_path)

        # Optional dump of crafted NAT subset
        if CFG["save_adv_csv"] and idx_nat.size:
            Xraw_nat_adv = scaler3.inverse_transform(Xz_adv_full[idx_nat]).astype(np.float32, copy=False)
            df_out = pd.DataFrame(Xraw_nat_adv, columns=feat3)
            df_out["true_label"] = y_te[idx_nat].astype(int)
            df_out["pred_clean"] = yhat_clean[idx_nat].astype(int)
            df_out["pred_adv"] = yhat_adv_full[idx_nat].astype(int)
            df_out["local_test_index"] = idx_nat.astype(int)
            df_out.to_csv(out_wo / f"{atk}_adv_samples.csv", index=False)

        # ---- WITH detector
        if idx_nat.size:
            D_nat_clean = D_nat[idx_nat]
            Xraw_adv_nat = scaler3.inverse_transform(Xz_adv_full[idx_nat]).astype(np.float32, copy=False)
            det_df_adv = pd.DataFrame(Xraw_adv_nat, columns=feat3)
            D_adv = np.stack([
                (pd.to_numeric(det_df_adv[c], errors="coerce").fillna(0.0).astype(np.float32).to_numpy()
                 if c in det_df_adv.columns else np.zeros(len(det_df_adv), np.float32))
                for c in det_feats
            ], axis=1).astype(np.float32)

            scores_nat = detector_scores(det_model, D_nat_clean, chunk=CFG["eval_chunk"])
            scores_adv = detector_scores(det_model, D_adv,       chunk=CFG["eval_chunk"])

            tau_maxJ, J = youden_j_threshold(scores_nat, scores_adv)
            tau_eer, gap = eer_threshold(scores_nat, scores_adv)
            tau_fpr01 = fpr_control_threshold(scores_nat, 0.01)
            tau_fpr05 = fpr_control_threshold(scores_nat, 0.05)

            ops = {
                "maxJ":   {"tau": tau_maxJ, "J": J},
                "EER":    {"tau": tau_eer,  "gap": gap},
                "FPR@1%": {"tau": tau_fpr01},
                "FPR@5%": {"tau": tau_fpr05},
            }

            op_results = {}
            for op_name, meta in ops.items():
                tau = float(meta["tau"])
                acc_nat_mask = (scores_nat < tau)
                acc_adv_mask = (scores_adv < tau)  # detector FN on adversarial

                pct_acc_adv = float(acc_adv_mask.mean())
                pct_rej_nat = float((~acc_nat_mask).mean())
                cov_nat = float(acc_nat_mask.mean())
                cov_adv = float(acc_adv_mask.mean())

                nat_idx_local = np.nonzero(acc_nat_mask)[0]
                adv_idx_local = np.nonzero(acc_adv_mask)[0]

                # NAT accepted → clean z
                if nat_idx_local.size:
                    Xz_nat_acc = Xz_te[idx_nat][nat_idx_local]
                    y_nat_acc  = y_te[idx_nat][nat_idx_local]
                    try:
                        P_nat_acc = torch_predict_proba(clf3, Xz_nat_acc, chunk=CFG["eval_chunk"], device=device)
                        yhat_nat_acc = P_nat_acc.argmax(axis=1)
                    except Exception:
                        yhat_nat_acc = torch_predict_classes(clf3, Xz_nat_acc, chunk=CFG["eval_chunk"], device=device)
                    acc_nat_acc = float((yhat_nat_acc == y_nat_acc).mean())
                    cm_nat_acc = confusion_dict_with_acc(y_nat_acc, yhat_nat_acc, labels=[0,1])
                else:
                    acc_nat_acc, cm_nat_acc = None, None

                # ADV accepted → attacked z
                if adv_idx_local.size:
                    Xz_adv_acc = Xz_adv_full[idx_nat][adv_idx_local]
                    y_adv_acc  = y_te[idx_nat][adv_idx_local]
                    try:
                        P_adv_acc = torch_predict_proba(clf3, Xz_adv_acc, chunk=CFG["eval_chunk"], device=device)
                        yhat_adv_acc = P_adv_acc.argmax(axis=1)
                    except Exception:
                        yhat_adv_acc = torch_predict_classes(clf3, Xz_adv_acc, chunk=CFG["eval_chunk"], device=device)
                    acc_adv_acc = float((yhat_adv_acc == y_adv_acc).mean())
                    cm_adv_acc = confusion_dict_with_acc(y_adv_acc, yhat_adv_acc, labels=[0,1,2])
                    adv_pred_nat_rate = float(np.isin(yhat_adv_acc, [0,1]).mean())
                else:
                    acc_adv_acc, cm_adv_acc, adv_pred_nat_rate = None, None, None

                # Combined accepted acc
                if nat_idx_local.size or adv_idx_local.size:
                    ys, yhs = [], []
                    if nat_idx_local.size:
                        ys.append(y_te[idx_nat][nat_idx_local]); yhs.append(yhat_nat_acc)
                    if adv_idx_local.size:
                        ys.append(y_te[idx_nat][adv_idx_local]); yhs.append(yhat_adv_acc)
                    y_comb = np.concatenate(ys) if ys else np.array([], int)
                    yhat_comb = np.concatenate(yhs) if yhs else np.array([], int)
                    acc_comb = float((yhat_comb == y_comb).mean()) if y_comb.size else None
                else:
                    acc_comb = None

                # Optional: dump accepted local indices
                if CFG["dump_indices"]:
                    dump = {
                        "accepted_nat_indices_local": nat_idx_local.tolist(),
                        "accepted_adv_indices_local": adv_idx_local.tolist()
                    }
                    dump_path = out_wd / f"accepted_indices__{atk}__{op_name}.json"
                    save_json(dump, dump_path)

                op_results[op_name] = {
                    "tau": tau,
                    "op_meta": {k:v for k,v in meta.items() if k != "tau"},
                    "detector": {
                        "pct_accepted_adv": pct_acc_adv,
                        "pct_rejected_natural": pct_rej_nat,
                        "coverage_natural": cov_nat,
                        "coverage_adv": cov_adv,
                        "counts": {
                            "nat_total": int(idx_nat.size),
                            "adv_total": int(idx_nat.size),
                            "nat_accepted": int(nat_idx_local.size),
                            "adv_accepted": int(adv_idx_local.size)
                        }
                    },
                    "downstream": {
                        "accepted_nat_accuracy": acc_nat_acc,
                        "accepted_adv_accuracy": acc_adv_acc,
                        "accepted_combined_accuracy": acc_comb,
                        "accepted_nat_confusion": cm_nat_acc,
                        "accepted_adv_confusion": cm_adv_acc,
                        "adv_pred_as_nat_rate_on_accepted": adv_pred_nat_rate
                    }
                }

            out_wd_path = out_wd / f"{atk}.json"
            save_json({
                "timestamp": now_utc_str(),
                "attack": atk,
                "attack_classes": list(map(int, CFG["attack_classes"])),
                "attack_params": (
                    {"eps": float(CFG["fgsm_eps"]), "steps": 1, "alpha": float(CFG["fgsm_eps"])} if atk=="FGSM" else
                    {"eps": float(CFG["ifgsm_eps"]), "steps": int(CFG["ifgsm_steps"]), "alpha": float(CFG["ifgsm_eps"]/max(1,CFG['ifgsm_steps']))} if atk=="IFGSM" else
                    {"eps": float(CFG["pgd_eps"]), "steps": int(CFG["pgd_steps"]), "alpha": float(CFG["pgd_alpha"])}
                ),
                "rows_test": int(len(y_te)),
                "nat_rows_for_detector": int(idx_nat.size),
                "threeclass_model": {
                    "root": CFG["threeclass_models_root"],
                    "results": CFG["threeclass_results_root"],
                    "name": CFG["threeclass_name"],
                    "format": "torch_state_dict+spec"
                },
                "thresholds": {
                    "maxJ": {"tau": float(tau_maxJ), "J": float(J)},
                    "EER":  {"tau": float(tau_eer),  "gap": float(gap)},
                    "FPR@1%": {"tau": float(tau_fpr01)},
                    "FPR@5%": {"tau": float(tau_fpr05)}
                },
                "ops": op_results,
                "clean_baseline": {"metrics": clean_metrics, "confusion": clean_cm},
                "attacked_fulltest": {"metrics": adv_metrics_full, "confusion": adv_cm_full},
                "notes": "Detector score=P(ADV). Accept if score < tau. NAT/ADV are paired on the same rows."
            }, out_wd_path)

        else:
            save_json({
                "timestamp": now_utc_str(),
                "attack": atk,
                "note": "No NAT rows (labels in attack_classes) present in test split; skipped detector stage.",
                "rows_test": int(len(y_te)),
                "threeclass_model": {
                    "root": CFG["threeclass_models_root"],
                    "results": CFG["threeclass_results_root"],
                    "name": CFG["threeclass_name"],
                    "format": "torch_state_dict+spec"
                }
            }, out_wd / f"{atk}.json")

    print("[DONE] Wrote results to", results_root)

if __name__ == "__main__":
    main()
