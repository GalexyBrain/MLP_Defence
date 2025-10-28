#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attack_evuluate_base3.py — 2-class attack eval on a 3-class model (0=benign,1=malicious,2=ADV)

We evaluate how well the 3-class model's ADV class (2) fires on adversarial inputs generated
from a *binary* dataset (benign/malicious). Detector results are optional and reported too.

Outputs:
  results_defence_base3/
    without_detector/{FGSM,IFGSM,PGD}.json
    with_detector/{FGSM,IFGSM,PGD}.json
"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json, warnings, random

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

# torch for 3-class model forward
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------- Config ---------------------------

CFG = {
    # Binary dataset (evaluation base). Must contain label in {0,1}.
    "dataset_bin": "features_extracted.csv",
    "label_col": "label",

    # 3-class artifacts (globals + weights + spec)
    "threeclass_models_root": "models_base3_mlp",        # has _global + DL-MLP/model.pt
    "threeclass_results_root": "results_base3_training", # has DL-MLP/model_spec.json
    "threeclass_name": "DL-MLP",

    # external detector (LightGBM or sklearn-compatible)
    "detector": {"root": "models", "name": "Defense-LGBM"},

    "results_root": "results_defence_base3",

    # attacks in z-space (standardized features)
    "attacks": ["FGSM", "IFGSM", "PGD"],

    "fgsm_eps": 0.40,
    "ifgsm_eps": 0.40, "ifgsm_steps": 20,     # alpha = eps/steps
    "pgd_eps": 0.60,  "pgd_alpha": 0.10, "pgd_steps": 30,

    # surrogate (LogisticRegression) for crafting in z-space
    "surrogate_C": 1.0,
    "surrogate_max_iter": 500,
    "surrogate_train_size": 0.8,              # fraction of binary data used for surrogate train

    # detector threshold policy (fancy math lives here)
    "detector_tau": {
        "policy": "fpr_budget",   # one of: "fpr_budget" | "min_fp_at_tpr" | "min_cost" | "maxJ" | "EER"
        "fpr_budget": 0.01,       # used by fpr_budget (e.g., 1% FPR cap)
        "tpr_min": 0.50,          # used by min_fp_at_tpr (require ≥50% TPR)
        "cost_fp": 10.0,          # used by min_cost
        "cost_fn": 1.0,           # used by min_cost
        "grid": "unique",         # "unique" (all unique scores) or "quantile"
        "n_grid": 4001            # used if grid == "quantile"
    },

    # batching
    "eval_chunk": 200_000,
    "seed": 42,

    # outputs
    "save_adv_csv": False
}

# --------------------------- Utilities ---------------------------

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
    return {"labels": list(map(int, labels)), "matrix": cm.tolist(), "total": total,
            "accuracy_from_confusion": acc_from_cm}

# --------------------------- Load globals ---------------------------

def _load_feature_list(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("feature_columns", "columns", "features"):
            if k in raw: v = raw[k]; return list(v) if isinstance(v, list) else list(v)
        acc = []
        for v in raw.values():
            if isinstance(v, list): acc.extend(v)
        return list(acc)
    return list(raw) if isinstance(raw, list) else []

def load_global_schema_scaler(root: Path):
    g = root / "_global"
    scaler = joblib.load(g / "scaler.joblib")
    feat_cols = _load_feature_list(g / "feature_columns.json")
    return scaler, list(feat_cols)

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

def _clean_state_dict_keys(state: dict):
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state

def load_threeclass_from_spec(models_root: Path, results_root: Path, name: str,
                              feature_cols: list[str], device: torch.device):
    spec_path = results_root / name.replace(" ", "_") / "model_spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"[3C] Missing model_spec.json at {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    hidden = tuple(int(h) for h in spec.get("hidden", []))
    activation = spec.get("activation", "relu")
    dropout = float(spec.get("dropout", 0.2))
    use_bn = bool(spec.get("use_batchnorm", True))
    use_res = bool(spec.get("use_residual", True))
    out_classes = int(len(spec.get("classes", [0,1,2])))
    in_dim = len(feature_cols)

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
        state = _clean_state_dict_keys(state)
        model.load_state_dict(state, strict=True)
        model.eval()
        print(f"[3C] Loaded DL-MLP state_dict from {pt_path}\n      using spec {spec_path}")
        return model
    elif hasattr(state, "eval"):
        state.eval().to(device)
        print(f"[3C] Loaded full torch nn.Module from {pt_path}")
        return state
    else:
        raise RuntimeError(f"[3C] Unsupported weights object at {pt_path}: {type(state)}")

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

# --------------------------- Detector ---------------------------

def load_detector(models_root: Path, name: str):
    mdir = models_root / name
    model = joblib.load(mdir / "model.joblib")
    feat_json = json.loads((mdir / "feature_columns.json").read_text(encoding="utf-8"))
    det_feats = feat_json.get("defense_feature_columns") or feat_json.get("feature_columns") or []
    return model, list(det_feats)

def detector_scores(est, X_raw: np.ndarray, chunk: int = 200_000):
    N = X_raw.shape[0]; out = np.empty((N,), dtype=np.float32)
    has_proba = hasattr(est, "predict_proba"); has_dec = hasattr(est, "decision_function")
    i = 0
    while i < N:
        j = min(N, i + chunk)
        xb = X_raw[i:j]
        if has_proba:
            p = est.predict_proba(xb); p = p[0] if isinstance(p, list) else p
            p = np.asarray(p)
            out[i:j] = p[:, 1] if (p.ndim == 2 and p.shape[1] == 2) else p.ravel()
        elif has_dec:
            z = np.asarray(est.decision_function(xb)).ravel()
            out[i:j] = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        else:
            out[i:j] = np.asarray(est.predict(xb)).astype(np.float32)
        i = j
    return out

def youden_j_threshold(scores_nat: np.ndarray, scores_adv: np.ndarray):
    s = np.concatenate([scores_nat, scores_adv])
    qs = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 501)))
    best_tau, best_j = 0.5, -1.0
    for t in qs:
        tp = (scores_adv >= t).mean(); fp = (scores_nat >= t).mean(); tn = 1.0 - fp
        j = tp + tn - 1.0
        if j > best_j: best_j, best_tau = j, float(t)
    return best_tau, float(best_j)

def eer_threshold(scores_nat: np.ndarray, scores_adv: np.ndarray):
    qs = np.unique(np.quantile(np.concatenate([scores_nat, scores_adv]), np.linspace(0.0, 1.0, 2001)))
    best_tau, best_gap = 0.5, 1e9
    for t in qs:
        fpr = (scores_nat >= t).mean()
        fnr = (scores_adv < t).mean()
        gap = abs(fpr - fnr)
        if gap < best_gap: best_gap, best_tau = gap, float(t)
    return best_tau, float(best_gap)

def fpr_control_threshold(scores_nat: np.ndarray, fpr_target: float):
    q = max(0.0, min(1.0, 1.0 - fpr_target))
    return float(np.quantile(scores_nat, q))

# ---------- Fancy math: ROC sweep + τ policies focused on minimizing FPs ----------

def _roc_sweep(scores_nat: np.ndarray, scores_adv: np.ndarray, grid="unique", n_grid=2001):
    """
    Fast ROC sweep. Classify ADV if score >= tau.
    Returns taus, fpr(tau), tpr(tau), fnr(tau) as float32 arrays.
    """
    nat = np.asarray(scores_nat, dtype=np.float64)
    adv = np.asarray(scores_adv, dtype=np.float64)
    nat.sort(); adv.sort()
    if grid == "unique":
        taus = np.unique(np.concatenate([nat, adv]))
    else:
        qs = np.linspace(0.0, 1.0, int(n_grid))
        taus = np.unique(np.quantile(np.concatenate([nat, adv]), qs))
    # counts >= tau via searchsorted on sorted arrays (left)
    idx_nat = np.searchsorted(nat, taus, side="left")
    idx_adv = np.searchsorted(adv, taus, side="left")
    fpr = (nat.size - idx_nat) / max(1, nat.size)
    tpr = (adv.size - idx_adv) / max(1, adv.size)
    fnr = 1.0 - tpr
    return taus.astype(np.float32), fpr.astype(np.float32), tpr.astype(np.float32), fnr.astype(np.float32)

def _choose_tau(scores_nat, scores_adv, cfg):
    policy = cfg.get("policy", "fpr_budget")
    taus, fpr, tpr, fnr = _roc_sweep(scores_nat, scores_adv, cfg.get("grid","unique"), cfg.get("n_grid",2001))

    def pack(i, reason):
        return {
            "tau": float(taus[i]),
            "fpr": float(fpr[i]),
            "tpr": float(tpr[i]),
            "fnr": float(fnr[i]),
            "policy": policy,
            "reason": reason
        }

    if policy == "fpr_budget":
        B = float(cfg.get("fpr_budget", 0.01))
        feasible = np.where(fpr <= B)[0]
        if feasible.size:
            # among feasible, pick highest TPR (tie-breaker: lowest FPR)
            best = feasible[np.argmax(tpr[feasible])]
            return pack(int(best), f"FPR<= {B}")
        # fallback: absolute minimum FPR
        best = int(np.argmin(fpr))
        return pack(best, "no tau meets budget; picked min-FPR")

    if policy == "min_fp_at_tpr":
        T = float(cfg.get("tpr_min", 0.5))
        feasible = np.where(tpr >= T)[0]
        if feasible.size:
            best = feasible[np.argmin(fpr[feasible])]
            return pack(int(best), f"TPR>= {T}, min FPR")
        # fallback: max TPR overall
        best = int(np.argmax(tpr))
        return pack(best, "no tau meets TPR min; picked max-TPR")

    if policy == "min_cost":
        c_fp = float(cfg.get("cost_fp", 10.0))
        c_fn = float(cfg.get("cost_fn", 1.0))
        cost = c_fp * fpr + c_fn * fnr
        best = int(np.argmin(cost))
        out = pack(best, f"min cost: {c_fp}*FPR + {c_fn}*FNR")
        out["cost"] = float(cost[best])
        return out

    if policy == "maxJ":
        J = tpr + (1.0 - fpr) - 1.0
        best = int(np.argmax(J))
        out = pack(best, "max Youden J")
        out["J"] = float(J[best])
        return out

    if policy == "EER":
        # pick tau with |FPR - FNR| minimized
        gap = np.abs(fpr - fnr)
        best = int(np.argmin(gap))
        out = pack(best, "equal error rate")
        out["gap"] = float(gap[best])
        return out

    # default fallback
    best = int(np.argmin(fpr))
    return pack(best, "default: min FPR")


# --------------------------- Surrogate attack (linear) ---------------------------

def train_linear_surrogate(Xz: np.ndarray, y: np.ndarray, *, C=1.0, max_iter=500, seed=42):
    lr = LogisticRegression(C=float(C), max_iter=int(max_iter), random_state=int(seed),
                            solver="lbfgs", multi_class="auto")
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
    device = torch.device("cpu")  # change to "cuda" if you want

    results_root = ensure_dir(Path(CFG["results_root"]))
    out_wo = ensure_dir(results_root / "without_detector")
    out_wd = ensure_dir(results_root / "with_detector")

    # ---- Load 3-class globals & model
    models_root = Path(CFG["threeclass_models_root"])
    results_train_root = Path(CFG["threeclass_results_root"])
    model_name = CFG["threeclass_name"]

    scaler3, feat3 = load_global_schema_scaler(models_root)
    clf3 = load_threeclass_from_spec(models_root, results_train_root, model_name, feat3, device=device)

    # ---- Load BINARY dataset (eval base) and align to 3-class feature order
    dfb = pd.read_csv(CFG["dataset_bin"])
    assert CFG["label_col"] in dfb.columns, f"Missing label column '{CFG['label_col']}' in binary dataset."
    y_all = pd.to_numeric(dfb[CFG["label_col"]], errors="coerce").fillna(0).astype(int).to_numpy()
    mask_bin = np.isin(y_all, [0,1])
    dfb = dfb.loc[mask_bin].reset_index(drop=True)
    y_all = y_all[mask_bin]

    Xb_raw = pd.DataFrame(index=dfb.index)
    for c in feat3:
        Xb_raw[c] = pd.to_numeric(dfb[c], errors="coerce").fillna(0.0).astype(np.float32) if c in dfb.columns else 0.0
    Xb_raw = Xb_raw.astype(np.float32)
    Xb_z = scaler3.transform(Xb_raw.to_numpy(np.float32)).astype(np.float32, copy=False)

    # ---- Index-based split so raw/z/labels align perfectly
    idx_all = np.arange(Xb_z.shape[0])
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=(1.0 - float(CFG["surrogate_train_size"])),
        random_state=CFG["seed"], stratify=y_all
    )

    Xz_tr, Xz_te = Xb_z[idx_tr], Xb_z[idx_te]
    y_tr,  y_te  = y_all[idx_tr], y_all[idx_te]
    Xraw_te = Xb_raw.to_numpy(np.float32)[idx_te]

    # z-bounds from surrogate train (for PGD box + eps box)
    z_min = Xz_tr.min(axis=0).astype(np.float32)
    z_max = Xz_tr.max(axis=0).astype(np.float32)

    # ---- Train linear surrogate (binary) on z-space
    surrogate = train_linear_surrogate(Xz_tr, y_tr, C=CFG["surrogate_C"],
                                       max_iter=CFG["surrogate_max_iter"], seed=CFG["seed"])

    # ---- Clean baseline on 3-class model (should predict 0/1; 2 here is false-ADV)
    P_clean = torch_predict_proba(clf3, Xz_te, chunk=CFG["eval_chunk"], device=device)
    yhat_clean = P_clean.argmax(axis=1)

    def metrics_nat(y_true, y_pred):
        return {
            "samples": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "false_ADV_rate_on_clean": float((yhat_clean == 2).mean())
        }

    clean_metrics = metrics_nat(y_te, np.clip(yhat_clean, 0, 1))
    clean_cm_full = confusion_dict_with_acc(y_te, yhat_clean, labels=[0,1,2])

    # ---------------------- Per-attack loop ----------------------
    for atk in [a.strip().upper() for a in CFG["attacks"]]:
        if atk == "FGSM":
            steps = 1; eps = float(CFG["fgsm_eps"]); alpha = eps
        elif atk == "IFGSM":
            steps = int(CFG["ifgsm_steps"]); eps = float(CFG["ifgsm_eps"]); alpha = eps / max(1, steps)
        elif atk == "PGD":
            steps = int(CFG["pgd_steps"]); eps = float(CFG["pgd_eps"]); alpha = float(CFG["pgd_alpha"])
        else:
            print(f"[SKIP] Unknown attack: {atk}"); continue

        # Craft adversarial in z-space against binary surrogate
        Xz_adv = attack_linear_fgsm_pgd(
            surrogate, Xz_te, (y_te==1).astype(np.float32),
            steps=steps, eps=eps, alpha=alpha,
            z_min=z_min, z_max=z_max, batch=CFG["eval_chunk"]
        )

        # 3-class model on adversarial
        P_adv = torch_predict_proba(clf3, Xz_adv, chunk=CFG["eval_chunk"], device=device)
        yhat_adv = P_adv.argmax(axis=1)

        # Core thing you care about:
        adv_detect_rate = float((yhat_adv == 2).mean())
        adv_detect_rate_by_true = {
            "true0": float((yhat_adv[(y_te==0)] == 2).mean()) if np.any(y_te==0) else None,
            "true1": float((yhat_adv[(y_te==1)] == 2).mean()) if np.any(y_te==1) else None,
        }

        # For reference, how often adversarial *slips* as {0,1}
        adv_pred_nat_rate = float(np.isin(yhat_adv, [0,1]).mean())

        out_wo_path = out_wo / f"{atk}.json"
        save_json({
            "timestamp": now_utc_str(),
            "attack": atk,
            "attack_params": {"eps": eps, "steps": steps, "alpha": alpha},
            "rows_test": int(len(y_te)),
            "threeclass_model": {
                "root": CFG["threeclass_models_root"],
                "results": CFG["threeclass_results_root"],
                "name": CFG["threeclass_name"],
                "format": "torch_state_dict+spec"
            },
            "clean_baseline": {
                "nat_metrics": clean_metrics,
                "nat_confusion_full": clean_cm_full
            },
            "adversarial_eval": {
                "adv_detection_rate_by_model_class2": adv_detect_rate,
                "adv_detection_rate_by_true_label": adv_detect_rate_by_true,
                "adv_pred_as_nat_rate": adv_pred_nat_rate,
                "adv_confusion_full": confusion_dict_with_acc(y_te, yhat_adv, labels=[0,1,2])
            },
            "notes": "Binary eval base. Model's class-2 (ADV) should fire on adversarial inputs."
        }, out_wo_path)

        # Optional raw dump
        if CFG["save_adv_csv"]:
            Xraw_adv = scaler3.inverse_transform(Xz_adv).astype(np.float32, copy=False)
            df_out = pd.DataFrame(Xraw_adv, columns=feat3)
            df_out["true_label"] = y_te.astype(int)
            df_out["pred_clean"] = yhat_clean.astype(int)
            df_out["pred_adv"] = yhat_adv.astype(int)
            df_out.to_csv(out_wo / f"{atk}_adv_samples.csv", index=False)

        # ---- WITH detector (Defense-LGBM)
        try:
            det_model, det_feats = load_detector(Path(CFG["detector"]["root"]), CFG["detector"]["name"])
            # Build detector feature matrices for clean and adv (on test set)
            det_df_clean = pd.DataFrame(scaler3.inverse_transform(Xz_te), columns=feat3)
            det_df_adv   = pd.DataFrame(scaler3.inverse_transform(Xz_adv), columns=feat3)

            def build_D(df_src):
                return np.stack([
                    (pd.to_numeric(df_src[c], errors="coerce").fillna(0.0).astype(np.float32).to_numpy()
                     if c in df_src.columns else np.zeros(len(df_src), np.float32))
                    for c in det_feats
                ], axis=1).astype(np.float32)

            D_nat = build_D(det_df_clean)
            D_adv = build_D(det_df_adv)

            scores_nat = detector_scores(det_model, D_nat, chunk=CFG["eval_chunk"])
            scores_adv = detector_scores(det_model, D_adv, chunk=CFG["eval_chunk"])

            # Reference thresholds
            tau_maxJ, J = youden_j_threshold(scores_nat, scores_adv)
            tau_eer, gap = eer_threshold(scores_nat, scores_adv)
            tau_fpr01 = fpr_control_threshold(scores_nat, 0.01)
            tau_fpr05 = fpr_control_threshold(scores_nat, 0.05)

            # Policy-driven τ (minimize FPs per your objective)
            tau_choice = _choose_tau(scores_nat, scores_adv, CFG["detector_tau"])
            tau_star = float(tau_choice["tau"])

            ops = {
                "maxJ":   {"tau": float(tau_maxJ), "J": float(J)},
                "EER":    {"tau": float(tau_eer),  "gap": float(gap)},
                "FPR@1%": {"tau": float(tau_fpr01)},
                "FPR@5%": {"tau": float(tau_fpr05)},
                "policy": tau_choice
            }

            op_results = {}
            mdl_flag_clean = (yhat_clean == 2)
            mdl_flag_adv   = (yhat_adv == 2)

            # Evaluate BOTH the policy τ and the references
            for op_name, meta in {**ops, "_policy_eval": {"tau": tau_star}}.items():
                tau = float(meta["tau"])
                det_flag_clean = (scores_nat >= tau)
                det_flag_adv   = (scores_adv >= tau)

                # detector-alone performance
                fpr_clean = float(det_flag_clean.mean())    # flag clean as ADV
                tpr_adv   = float(det_flag_adv.mean())      # flag adversarial as ADV

                # union with model's ADV class
                union_flag_clean = np.logical_or(det_flag_clean, mdl_flag_clean)
                union_flag_adv   = np.logical_or(det_flag_adv,   mdl_flag_adv)
                union_fpr_clean  = float(union_flag_clean.mean())
                union_tpr_adv    = float(union_flag_adv.mean())

                # how many detector *accepts* but model still catches as ADV
                accepted_adv_mask = ~det_flag_adv
                mdl_catch_on_accepted_adv = float(mdl_flag_adv[accepted_adv_mask].mean()) if accepted_adv_mask.any() else None

                op_results[op_name] = {
                    "tau": tau,
                    "detector": {"fpr_on_clean": fpr_clean, "tpr_on_adv": tpr_adv},
                    "threeclass_model": {
                        "adv_detection_rate_by_model_class2": float(mdl_flag_adv.mean()),
                        "false_ADV_rate_on_clean": float(mdl_flag_clean.mean())
                    },
                    "combined_union": {"fpr_on_clean": union_fpr_clean, "tpr_on_adv": union_tpr_adv},
                    "model_catch_rate_on_detector_accepted_adv": mdl_catch_on_accepted_adv
                }

            save_json({
                "timestamp": now_utc_str(),
                "attack": atk,
                "attack_params": {"eps": eps, "steps": steps, "alpha": alpha},
                "rows_test": int(len(y_te)),
                "threeclass_model": {
                    "root": CFG["threeclass_models_root"],
                    "results": CFG["threeclass_results_root"],
                    "name": CFG["threeclass_name"],
                    "format": "torch_state_dict+spec"
                },
                "clean_baseline": {
                    "nat_metrics": clean_metrics,
                    "nat_confusion_full": clean_cm_full
                },
                "adversarial_eval": {
                    "adv_detection_rate_by_model_class2": adv_detect_rate,
                    "adv_detection_rate_by_true_label": adv_detect_rate_by_true,
                    "adv_pred_as_nat_rate": adv_pred_nat_rate,
                    "adv_confusion_full": confusion_dict_with_acc(y_te, yhat_adv, labels=[0,1,2])
                },
                "thresholds": {
                    "maxJ": {"tau": float(tau_maxJ), "J": float(J)},
                    "EER":  {"tau": float(tau_eer),  "gap": float(gap)},
                    "FPR@1%": {"tau": float(tau_fpr01)},
                    "FPR@5%": {"tau": float(tau_fpr05)},
                    "tau_policy": tau_choice
                },
                "ops": op_results,
                "notes": "Detector score=P(ADV). τ chosen by policy prioritizing low FPR on clean; 'combined_union' is detector OR model class-2."
            }, out_wd / f"{atk}.json")

        except FileNotFoundError as e:
            # detector not present — write a small note for the with_detector slot
            save_json({
                "timestamp": now_utc_str(),
                "attack": atk,
                "note": f"Detector not evaluated: {e}"
            }, out_wd / f"{atk}.json")

    print("[DONE] Wrote results to", results_root)

if __name__ == "__main__":
    main()
