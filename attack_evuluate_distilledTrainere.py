#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attack_evaluate_distilled_student_binary.py — Evaluate a **binary** DistillTrainer v1 Student
(2-logit head: softmax over {0,1}) against adversarial examples crafted from a binary dataset.

- NO base-3 support. Strictly 2 classes.
- Loads scaler + feature order from:   models_advTranied/_global_dl/
- Reconstructs Student from model_spec: results_advTranied/DistillStudent-MLP/model_spec.json
- Loads weights from:                  models_advTranied/DistillStudent-MLP/model.pt
  Fallback (trainer bug):              models_advTranied/model.pt
- Attacks in standardized z-space (FGSM, IFGSM, PGD) using a LogisticRegression surrogate.
- Outputs JSON per attack with rich metrics + threshold sweep; optional CSV of adv samples.

Outputs
-------
results_distill_student_binary/
  FGSM.json
  IFGSM.json
  PGD.json
  (optional) FGSM_adv_samples.csv, etc. if save_adv_csv=True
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
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix, log_loss
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# torch
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================== Config ===========================
CFG = {
    # Binary dataset (must contain labels in {0,1})
    "dataset_bin": "features_extracted.csv",
    "label_col": "label",

    # DistillTrainer v1 artifacts (STUDENT ONLY)
    "student_models_root":  "models_advTranied",     # has _global_dl and weights (likely at root)
    "student_results_root": "results_advTranied",    # has DistillStudent-MLP/model_spec.json
    "student_name":         "DistillStudent-MLP",

    "results_root": "results_distill_student_binary",

    # Attacks in z-space (standardized features)
    "attacks": ["FGSM", "IFGSM", "PGD"],
    "fgsm_eps": 0.40,
    "ifgsm_eps": 0.40, "ifgsm_steps": 20,     # alpha = eps/steps
    "pgd_eps": 0.60,  "pgd_alpha": 0.10, "pgd_steps": 30,

    # Surrogate (LogisticRegression) for crafting in z-space
    "surrogate_C": 1.0,
    "surrogate_max_iter": 500,
    "surrogate_train_size": 0.8,              # fraction of binary data used for surrogate train

    # Runtime
    "device": "auto",             # "auto" | "cpu" | "cuda"
    "eval_chunk": 200_000,
    "seed": 42,

    # Outputs
    "save_adv_csv": False
}

# ======================== Utilities ===========================
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def save_json(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def now_utc_str() -> str:
    return datetime.now(timezone.utc).isoformat()

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def to_int01(y):
    y = pd.to_numeric(pd.Series(y), errors="coerce").fillna(0).astype(int).to_numpy()
    return np.clip(y, 0, 1)

def expected_calibration_error(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).clip(1e-7, 1-1e-7)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0; total = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (y_prob >= lo) & ((y_prob < hi) if i < n_bins-1 else (y_prob <= hi))
        if not np.any(mask): continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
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

def rich_metrics_binary(y_true, prob_pos, y_pred_bin, ece_bins=15) -> dict:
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

# ================== Load DistillTrainer v1 Globals ==================
def _load_feature_list(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("feature_columns", "columns", "features"):
            if k in raw:
                v = raw[k]
                return list(v) if isinstance(v, list) else list(v)
        acc = []
        for v in raw.values():
            if isinstance(v, list): acc.extend(v)
        return list(acc)
    return list(raw) if isinstance(raw, list) else []

def load_global_schema_scaler(root: Path):
    g = root / "_global_dl"
    scaler = joblib.load(g / "scaler.joblib")
    feat_cols = _load_feature_list(g / "feature_columns.json")
    bounds_p = g / "scaled_feature_bounds.json"
    z_lo, z_hi = None, None
    if bounds_p.exists():
        b = json.loads(bounds_p.read_text(encoding="utf-8"))
        z_lo = np.array(b["lo"], dtype=np.float32)
        z_hi = np.array(b["hi"], dtype=np.float32)
    return scaler, list(feat_cols), z_lo, z_hi

# ================== Student (2-logit) reconstruction ==================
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
    def __init__(self, in_dim: int, hidden=(), p_drop=0.2,
                 activation="relu", use_batchnorm=True, use_residual=True):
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
        self.head = nn.Linear(prev, 2)
    def forward(self, x):
        return self.head(self.backbone(x))

def _clean_state_dict_keys(state: dict):
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state

def _infer_out_dim_from_state(state: dict) -> int:
    for key in ["head.weight", "classifier.weight", "fc_out.weight"]:
        if key in state and isinstance(state[key], torch.Tensor):
            return int(state[key].shape[0])
    cand = [(k, v) for k, v in state.items() if k.endswith(".weight") and v.ndim == 2]
    if not cand:
        raise RuntimeError("Unable to infer head out-dim from state_dict.")
    cand.sort(key=lambda kv: kv[0])
    return int(cand[-1][1].shape[0])

def find_student_weights(models_root: Path, name: str) -> Path:
    p1 = models_root / name.replace(" ", "_") / "model.pt"
    p2 = models_root / "model.pt"
    if p1.exists(): return p1
    if p2.exists(): return p2
    matches = list(models_root.rglob("model.pt"))
    if len(matches) == 1: return matches[0]
    raise FileNotFoundError(
        f"[Student] Missing weights. Tried:\n  - {p1}\n  - {p2}\n"
        f"Also searched recursively; found {len(matches)} candidates."
    )

def load_student_from_spec(models_root: Path, results_root: Path, name: str,
                           feature_cols: list[str], device: torch.device):
    spec_path = results_root / name.replace(" ", "_") / "model_spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"[Student] Missing model_spec.json at {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    hidden = tuple(int(h) for h in spec.get("hidden", []))
    activation = spec.get("activation", "relu")
    dropout = float(spec.get("dropout", 0.2))
    use_bn = bool(spec.get("use_batchnorm", True))
    use_res = bool(spec.get("use_residual", True))
    in_dim = len(feature_cols)

    pt_path = find_student_weights(models_root, name)
    raw_state = torch.load(str(pt_path), map_location=device)

    if isinstance(raw_state, nn.Module):
        model = raw_state.eval().to(device)
        with torch.no_grad():
            probe = torch.zeros(1, in_dim, dtype=torch.float32, device=device)
            logits = model(probe)
            if logits.shape[-1] != 2:
                raise AssertionError(f"[Student] Expected 2-logit head, got {logits.shape[-1]}")
        print(f"[Student] Loaded nn.Module from {pt_path}")
        return model

    state = _clean_state_dict_keys(raw_state)
    out_dim = _infer_out_dim_from_state(state)
    if out_dim != 2:
        raise AssertionError(f"[Student] Expected 2-logit head, inferred out_dim={out_dim}")

    model = ResidualMLP2Logits(
        in_dim=in_dim, hidden=hidden, p_drop=dropout,
        activation=activation, use_batchnorm=use_bn, use_residual=use_res
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[Student] Loaded 2-logit DistillStudent-MLP | hidden={hidden} act={activation} res={use_res} bn={use_bn}")
    print(f"[Student] Weights: {pt_path}")
    return model

# ======================== Inference helpers ========================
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
def torch_prob_pos(model: nn.Module, X: np.ndarray, chunk=200_000, device="cpu"):
    P = torch_predict_proba(model, X, chunk=chunk, device=device)
    return P[:, 1].astype(np.float32, copy=False)

# ====================== Surrogate (linear) attack ======================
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
    Clamped to L_inf eps-box around X0 and to featurewise [z_min, z_max].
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

# ============================= Orchestration =============================
def main():
    seed_everything(int(CFG["seed"]))

    # Device
    if CFG["device"] == "cpu":
        device = torch.device("cpu")
    elif CFG["device"] == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device.type}")

    # Outputs
    results_root = ensure_dir(Path(CFG["results_root"]))
    print(f"[INFO] Results dir: {results_root.resolve()}")

    # ---- Load Student globals & model
    models_root = Path(CFG["student_models_root"])
    results_train_root = Path(CFG["student_results_root"])
    student_name = CFG["student_name"]

    scaler_s, feat_s, z_lo_global, z_hi_global = load_global_schema_scaler(models_root)
    student = load_student_from_spec(models_root, results_train_root, student_name, feat_s, device=device)

    # ---- Load BINARY dataset (eval base) and align to Student feature order
    dfb = pd.read_csv(CFG["dataset_bin"])
    assert CFG["label_col"] in dfb.columns, f"Missing label column '{CFG['label_col']}' in binary dataset."
    y_all = to_int01(dfb[CFG["label_col"]])

    # Safe column assembly (no scalar .astype())
    Xb_raw = pd.DataFrame(index=dfb.index)
    for c in feat_s:
        if c in dfb.columns:
            Xb_raw[c] = pd.to_numeric(dfb[c], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            Xb_raw[c] = pd.Series(0.0, index=dfb.index, dtype=np.float32)
    Xb_raw = Xb_raw.astype(np.float32)

    # Standardize (z-space)
    Xb_z = scaler_s.transform(Xb_raw.to_numpy(np.float32)).astype(np.float32, copy=False)

    # ---- Index-based split so raw/z/labels align perfectly
    idx_all = np.arange(Xb_z.shape[0])
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=(1.0 - float(CFG["surrogate_train_size"])),
        random_state=CFG["seed"], stratify=y_all
    )
    Xz_tr, Xz_te = Xb_z[idx_tr], Xb_z[idx_te]
    y_tr,  y_te  = y_all[idx_tr], y_all[idx_te]

    # z-bounds from surrogate train (fallback to global bounds if available)
    z_min = Xz_tr.min(axis=0).astype(np.float32)
    z_max = Xz_tr.max(axis=0).astype(np.float32)
    if z_lo_global is not None and z_hi_global is not None:
        z_min = np.minimum(z_min, z_lo_global.astype(np.float32))
        z_max = np.maximum(z_max, z_hi_global.astype(np.float32))

    # ---- Train linear surrogate (binary) on z-space
    print("[SURROGATE] Training LogisticRegression in z-space...")
    surrogate = train_linear_surrogate(Xz_tr, y_tr, C=CFG["surrogate_C"],
                                       max_iter=CFG["surrogate_max_iter"], seed=CFG["seed"])

    # ---- Clean baseline on Student
    print("[CLEAN] Inference on test split...")
    p_clean = torch_prob_pos(student, Xz_te, chunk=CFG["eval_chunk"], device=device)
    yhat_clean = (p_clean >= 0.5).astype(int)
    clean_metrics = rich_metrics_binary(y_te, p_clean, yhat_clean, ece_bins=15)
    sweep_clean, t_f1_clean, t_j_clean = sweep_thresholds(y_te, p_clean)
    print(f"[CLEAN] t_f1={t_f1_clean:.4f}  t_J={t_j_clean:.4f}  AUC={clean_metrics.get('roc_auc')}")

    # ---------------------- Per-attack loop ----------------------
    attacks = [a.strip().upper() for a in CFG["attacks"] if a and isinstance(a, str)]
    if not attacks:
        print("[WARN] CFG['attacks'] is empty. Nothing to do.")
    for atk in attacks:
        if atk == "FGSM":
            steps = 1; eps = float(CFG["fgsm_eps"]); alpha = eps
        elif atk == "IFGSM":
            steps = int(CFG["ifgsm_steps"]); eps = float(CFG["ifgsm_eps"]); alpha = eps / max(1, steps)
        elif atk == "PGD":
            steps = int(CFG["pgd_steps"]); eps = float(CFG["pgd_eps"]); alpha = float(CFG["pgd_alpha"])
        else:
            print(f"[SKIP] Unknown attack: {atk}"); continue

        print(f"[{atk}] Crafting adversarial z with steps={steps}, eps={eps}, alpha={alpha} ...")
        Xz_adv = attack_linear_fgsm_pgd(
            surrogate, Xz_te, y_te.astype(np.float32),
            steps=steps, eps=eps, alpha=alpha,
            z_min=z_min, z_max=z_max, batch=CFG["eval_chunk"]
        )

        print(f"[{atk}] Inference on adversarial...")
        p_adv = torch_prob_pos(student, Xz_adv, chunk=CFG["eval_chunk"], device=device)
        yhat_adv = (p_adv >= 0.5).astype(int)
        yhat_adv_f1 = (p_adv >= float(t_f1_clean)).astype(int)
        yhat_adv_j  = (p_adv >= float(t_j_clean)).astype(int)

        m_adv_default = rich_metrics_binary(y_te, p_adv, yhat_adv, ece_bins=15)
        m_adv_at_f1   = rich_metrics_binary(y_te, p_adv, yhat_adv_f1, ece_bins=15)
        m_adv_at_j    = rich_metrics_binary(y_te, p_adv, yhat_adv_j, ece_bins=15)

        out = {
            "timestamp": now_utc_str(),
            "attack": atk,
            "attack_params": {"eps": eps, "steps": steps, "alpha": alpha},
            "rows_test": int(len(y_te)),
            "student_model": {
                "root": str(models_root.resolve()),
                "results": str(results_train_root.resolve()),
                "name": student_name,
                "format": "torch_state_dict+spec_or_module",
                "weights_path_used": str(find_student_weights(models_root, student_name).resolve())
            },
            "clean_baseline": {
                "metrics": clean_metrics,
                "thresholds_from_clean": {
                    "t_f1": float(t_f1_clean),
                    "t_youdenJ": float(t_j_clean)
                }
            },
            "adversarial_eval": {
                "metrics@0.5": m_adv_default,
                "metrics@t_f1(clean)": m_adv_at_f1,
                "metrics@t_J(clean)": m_adv_at_j,
                "confusion@0.5": {
                    "labels": [0,1],
                    "matrix": confusion_matrix(y_te, yhat_adv, labels=[0,1]).tolist()
                }
            },
            "notes": "Binary evaluation in standardized space; surrogate-crafted adversarials with L_inf box + per-feature z-bounds."
        }

        # Optional raw dump
        if CFG["save_adv_csv"]:
            Xraw_adv = scaler_s.inverse_transform(Xz_adv).astype(np.float32, copy=False)
            df_out = pd.DataFrame(Xraw_adv, columns=feat_s)
            df_out["true_label"] = y_te.astype(int)
            df_out["prob_clean"] = p_clean.astype(np.float32)
            df_out["prob_adv"]   = p_adv.astype(np.float32)
            df_out["pred_clean@0.5"] = (p_clean >= 0.5).astype(int)
            df_out["pred_adv@0.5"]   = yhat_adv.astype(int)
            csv_path = results_root / f"{atk}_adv_samples.csv"
            df_out.to_csv(csv_path, index=False)
            print(f"[{atk}] Wrote samples CSV -> {csv_path.resolve()}")

        # Save JSON
        json_path = results_root / f"{atk}.json"
        save_json(out, json_path)
        print(f"[{atk}] Wrote JSON -> {json_path.resolve()}")

    print("[DONE] Wrote results to", results_root.resolve())

if __name__ == "__main__":
    main()
