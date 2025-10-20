#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attack.py (GPU-friendly, OOM-resilient, tqdm)
- CSV-only
- Attacks: fgsm, ifgsm, pgd (if omitted -> run all three)
- Uses GPU if requested and available, respects max-vram (MB) by starting with conservative batches
- Aggressively halves batch size on OOM for both crafting and eval
- Shows tqdm progress bars
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import logging
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

LOG = logging.getLogger("attack")
if not LOG.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S"))
    LOG.addHandler(h)
LOG.setLevel(logging.INFO)

# Try to import user's adv module (AGM)
AGM = None
for nm in ("New_Defence_Model", "new_defence_model", "adv_gate_mlp"):
    try:
        AGM = __import__(nm)
        LOG.info("Imported helper module '%s'.", nm)
        break
    except Exception:
        continue
HAS_AGM = AGM is not None

# ---------------- helpers ----------------
def _looks_like_torchscript(fp: Path) -> bool:
    try:
        if fp.suffix.lower() in {".ts", ".jit"}:
            return True
        if fp.name.lower() in {"hybrid.pt", "hybrid_fused.pt"}:
            return True
        with open(fp, "rb") as f:
            head = f.read(2)
        return head == b"PK"
    except Exception:
        return False

def _candidate_files(base: Path) -> List[Path]:
    if base.is_file():
        return [base]
    if base.is_dir():
        order = [
            "hybrid_fused.pt", "hybrid.pt", "model.pt", "model.pth",
            "*.pt", "*.pth", "*.ts", "*.jit"
        ]
        out = []
        for name in order:
            if "*" in name:
                out.extend(sorted(base.glob(name)))
            else:
                p = base / name
                if p.exists():
                    out.append(p)
        return out
    return []

def _sibling_dirs(p: Path) -> List[Path]:
    if p.is_file():
        root = p.parent
    else:
        root = p
    sibs = ["hybrid_model", "hybrid_NoTree"]
    return [root.parent / s for s in sibs if (root.parent / s).exists()]

# ---------------- TorchScript wrapper ----------------
class TorchScriptWrapper:
    def __init__(self, scripted: torch.jit.ScriptModule, device: torch.device):
        self.mod = scripted.to(device)
        self.device = device

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        outs = []
        n = len(X)
        i = 0
        bs = max(1, int(batch_size))
        while i < n:
            j = min(i + bs, n)
            tx = torch.from_numpy(X[i:j].astype(np.float32)).to(self.device)
            out = self.mod(tx)
            if isinstance(out, (tuple, list)):
                logits = out[1] if len(out) >= 2 else out[0]
            else:
                logits = out
            try:
                probs = torch.softmax(logits, dim=1)
            except Exception:
                probs = logits
            outs.append(probs.detach().cpu().numpy())
            i = j
        return np.concatenate(outs, axis=0).astype(np.float32)

    def predict(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        return self.predict_proba(X, batch_size=batch_size).argmax(axis=1).astype(np.int64)

# ---------------- model loader ----------------
def load_model_wrapper(path: str, device: torch.device):
    tried: List[str] = []

    def try_load_file(fp: Path):
        # 1) try python checkpoint (preferred) using AGM loader if available
        if HAS_AGM:
            try:
                obj = torch.load(str(fp), map_location="cpu")
                if isinstance(obj, dict) and "state_dict" in obj:
                    LOG.info("Loading ADVGateMLP state via ADVGateMLP.load_state(): %s", fp)
                    model = AGM.ADVGateMLP.load_state(fp)
                    try:
                        if hasattr(model, "hybrid") and isinstance(model.hybrid, torch.nn.Module):
                            model.hybrid.to(device)
                    except Exception:
                        pass
                    return model
                if isinstance(obj, AGM.ADVGateMLP):
                    LOG.info("Loaded ADVGateMLP instance from %s", fp)
                    try:
                        if hasattr(obj, "hybrid") and isinstance(obj.hybrid, torch.nn.Module):
                            obj.hybrid.to(device)
                    except Exception:
                        pass
                    return obj
            except Exception as e:
                tried.append(f"torch.load as checkpoint: {fp} -> {e}")

        # 2) TorchScript
        try:
            if _looks_like_torchscript(fp):
                ts = torch.jit.load(str(fp), map_location=device)
                LOG.info("Loaded TorchScript module: %s", fp)
                return TorchScriptWrapper(ts, device=device)
            ts = torch.jit.load(str(fp), map_location=device)
            LOG.info("Loaded TorchScript module (fallback): %s", fp)
            return TorchScriptWrapper(ts, device=device)
        except Exception as e:
            tried.append(f"torch.jit.load: {fp} -> {e}")

        return None

    base = Path(path)
    for cand in _candidate_files(base):
        m = try_load_file(cand)
        if m is not None:
            return m

    for d in _sibling_dirs(base):
        for cand in _candidate_files(d):
            m = try_load_file(cand)
            if m is not None:
                return m

    msg = "No loadable model artifact was found.\nTried:\n  - " + "\n  - ".join(tried or ["<no candidates>"])
    raise RuntimeError(msg)

# ---------------- CSV loader (AGM preproc-aware) ----------------
def load_csv_features(csv_path: str, label_col: Optional[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    df = pd.read_csv(csv_path)
    if label_col:
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not in CSV columns {list(df.columns)}")
        lbl = label_col
    else:
        lbl = df.columns[-1]

    y_raw = df[lbl].to_numpy()
    X_df = df.drop(columns=[lbl])

    # labels -> int
    if y_raw.dtype == object:
        uniq = pd.Series(y_raw).unique().tolist()
        lbl_map = {v: i for i, v in enumerate(uniq)}
        y = np.array([lbl_map[v] for v in y_raw], dtype=np.int64)
    else:
        y = y_raw.astype(np.int64)

    # If AGM preprocessor present, use it (robust hashing)
    if HAS_AGM:
        try:
            numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = [c for c in X_df.columns if c not in numeric_cols]
            pp = AGM.TabularPreprocessor(categorical=categorical_cols, numeric=numeric_cols, cat_policy="auto")
            if categorical_cols:
                df_pp = pd.concat([X_df[numeric_cols], X_df[categorical_cols]], axis=1)
            else:
                df_pp = X_df[numeric_cols]
            pp.fit(df_pp)
            X = pp.transform(X_df)
            meta = {
                "preprocessor_used": True,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "final_feature_count": int(X.shape[1]),
                "feature_names_len": int(len(pp.feature_names_)),
            }
            return X.astype(np.float32), y, meta
        except Exception as e:
            LOG.warning("AGM preprocessor failed (%s). Falling back to pandas encoding.", e)

    # fallback encoding / coercion
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    if cat_cols:
        LOG.info("One-hot encoding categorical columns: %s", cat_cols)
        X_enc = pd.get_dummies(X_df, columns=cat_cols, dummy_na=False)
    else:
        X_enc = X_df.copy()

    for col in X_enc.columns:
        if not np.issubdtype(X_enc[col].dtype, np.number):
            X_enc[col] = pd.to_numeric(X_enc[col], errors="coerce").fillna(0.0)
    X = X_enc.to_numpy(dtype=np.float32)
    meta = {
        "preprocessor_used": False,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "final_feature_count": int(X.shape[1]),
    }
    return X, y, meta

# ---------------- align features ----------------
def align_features(X: np.ndarray, target_dim: int) -> np.ndarray:
    D = X.shape[1]
    if D == target_dim:
        return X
    if D < target_dim:
        pad = np.zeros((X.shape[0], target_dim - D), dtype=X.dtype)
        return np.concatenate([X, pad], axis=1)
    return X[:, :target_dim]

# ---------------- heuristics for safe batch sizes ----------------
def estimate_safe_batch_from_vram(max_vram_mb: int, dtype_bytes: int, d_in: int, safety_factor: float = 0.25) -> int:
    # heuristic; cap to a sane maximum
    bytes_available = max_vram_mb * 1024 * 1024 * safety_factor
    per_sample = max(1.0, d_in * dtype_bytes * 8.0)  # multiplier for activations + overhead
    bs = max(1, int(bytes_available // per_sample))
    return min(bs, 8192)  # cap to avoid insane starting sizes

# ---------------- batched crafting w/ OOM handling and tqdm ----------------
def craft_fgsm_whitebox_batched(model_obj, X: np.ndarray, y: np.ndarray, eps: float, craft_bs: int, device: torch.device, pbar_desc: str = "FGSM"):
    N = len(X)
    outs = []
    bs = int(min(craft_bs, N))
    i = 0
    pbar = tqdm(total=N, desc=pbar_desc, leave=True)
    while i < N:
        prev_i = i
        j = min(i + bs, N)
        batch_X = X[i:j]
        batch_y = y[i:j]
        try:
            if HAS_AGM and hasattr(model_obj, "hybrid") and hasattr(AGM, "fgsm"):
                xt = torch.from_numpy(batch_X.astype(np.float32)).to(device)
                yt = torch.from_numpy(batch_y.astype(np.int64)).to(device)
                adv = AGM.fgsm(model_obj.hybrid, xt, yt, eps=eps)
                outs.append(adv.detach().cpu().numpy().astype(np.float32))
            else:
                mod = getattr(model_obj, "hybrid", None) or getattr(model_obj, "mod", None) or model_obj
                if not hasattr(mod, "forward"):
                    raise RuntimeError("No torch Module available for whitebox FGSM in this model object.")
                try:
                    if isinstance(mod, torch.nn.Module):
                        mod.to(device)
                except Exception:
                    pass
                xt = torch.from_numpy(batch_X.astype(np.float32)).to(device).requires_grad_(True)
                yt = torch.from_numpy(batch_y.astype(np.int64)).to(device)
                out = mod(xt)
                logits = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
                loss = F.cross_entropy(logits, yt)
                loss.backward()
                grad = xt.grad
                xt_adv = xt + eps * grad.sign()
                outs.append(xt_adv.detach().cpu().numpy().astype(np.float32))
            i = j
            processed = i - prev_i
            pbar.update(processed)
        except RuntimeError as e:
            msg = str(e).lower()
            if ("out of memory" in msg or "cannot allocate" in msg or "alloc" in msg) and bs > 1:
                old_bs = bs
                bs = max(1, bs // 2)
                LOG.warning("OOM during FGSM crafting (batch=%d) — reducing craft batch to %d and retrying.", old_bs, bs)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                continue
            pbar.close()
            raise
    pbar.close()
    return np.concatenate(outs, axis=0)

def craft_pgd_whitebox_batched(model_obj, X: np.ndarray, y: np.ndarray, eps: float, alpha: float, steps: int, random_init: bool, craft_bs: int, device: torch.device, pbar_desc: str = "PGD"):
    N = len(X)
    outs = []
    bs = int(min(craft_bs, N))
    i = 0
    pbar = tqdm(total=N, desc=pbar_desc, leave=True)
    while i < N:
        prev_i = i
        j = min(i + bs, N)
        batch_X = X[i:j]
        batch_y = y[i:j]
        try:
            if HAS_AGM and hasattr(model_obj, "hybrid") and hasattr(AGM, "pgd"):
                xt = torch.from_numpy(batch_X.astype(np.float32)).to(device)
                yt = torch.from_numpy(batch_y.astype(np.int64)).to(device)
                adv = AGM.pgd(model_obj.hybrid, xt, yt, eps=eps, alpha=alpha, steps=steps)
                outs.append(adv.detach().cpu().numpy().astype(np.float32))
            else:
                mod = getattr(model_obj, "hybrid", None) or getattr(model_obj, "mod", None) or model_obj
                if not hasattr(mod, "forward"):
                    raise RuntimeError("No torch Module available for whitebox PGD in this model object.")
                try:
                    if isinstance(mod, torch.nn.Module):
                        mod.to(device)
                except Exception:
                    pass
                X0 = torch.from_numpy(batch_X.astype(np.float32)).to(device)
                if random_init:
                    X_adv = X0 + 1e-3 * torch.randn_like(X0)
                else:
                    X_adv = X0.clone()
                for _ in range(steps):
                    X_adv.requires_grad_(True)
                    out = mod(X_adv)
                    logits = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
                    loss = F.cross_entropy(logits, torch.from_numpy(batch_y.astype(np.int64)).to(device))
                    loss.backward()
                    g = X_adv.grad
                    with torch.no_grad():
                        X_adv = X_adv + alpha * g.sign()
                        X_adv = torch.max(torch.min(X_adv, X0 + eps), X0 - eps)
                    X_adv = X_adv.detach()
                outs.append(X_adv.cpu().numpy().astype(np.float32))
            i = j
            processed = i - prev_i
            pbar.update(processed)
        except RuntimeError as e:
            msg = str(e).lower()
            if ("out of memory" in msg or "cannot allocate" in msg or "alloc" in msg) and bs > 1:
                old_bs = bs
                bs = max(1, bs // 2)
                LOG.warning("OOM during PGD crafting (batch=%d) — reducing craft batch to %d and retrying.", old_bs, bs)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                continue
            pbar.close()
            raise
    pbar.close()
    return np.concatenate(outs, axis=0)

# ---------------- evaluation with OOM handling ----------------
def predict_proba_with_oom(model_obj, X: np.ndarray, start_bs: int, device: torch.device, desc: str = "Predict") -> np.ndarray:
    """
    Calls model_obj.predict_proba in batches. If predict_proba itself OOMs (torchscript), halves the batch and retries.
    Returns full proba array.
    """
    N = len(X)
    bs = int(min(start_bs, N))
    while bs >= 1:
        outs: List[np.ndarray] = []
        i = 0
        try:
            pbar = tqdm(total=N, desc=desc, leave=True)
            while i < N:
                j = min(i + bs, N)
                chunk = X[i:j]
                try:
                    proba_chunk = model_obj.predict_proba(chunk, batch_size=bs) if hasattr(model_obj, "predict_proba") else model_obj.predict(chunk)
                except TypeError:
                    proba_chunk = model_obj.predict_proba(chunk)
                outs.append(np.asarray(proba_chunk, dtype=np.float32))
                processed = j - i
                i = j
                pbar.update(processed)
            pbar.close()
            return np.concatenate(outs, axis=0)
        except RuntimeError as e:
            pbar.close()
            msg = str(e).lower()
            if ("out of memory" in msg or "cannot allocate" in msg or "alloc" in msg) and bs > 1:
                old_bs = bs
                bs = max(1, bs // 2)
                LOG.warning("OOM during predict_proba (batch=%d) — reducing batch to %d and retrying.", old_bs, bs)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                continue
            raise

def evaluate_model(model_obj, X: np.ndarray, y: np.ndarray, eval_bs: int = 1024, device: torch.device = torch.device("cpu")) -> Dict[str, Any]:
    proba = predict_proba_with_oom(model_obj, X, start_bs=eval_bs, device=device, desc="Eval")
    preds = proba.argmax(axis=1)
    acc = float(accuracy_score(y, preds))
    report = classification_report(y, preds, output_dict=True, zero_division=0)
    labels = sorted(np.unique(np.concatenate([y, preds])))
    cm = confusion_matrix(y, preds, labels=labels)
    out = {"accuracy": acc, "classification_report": report, "confusion_matrix": cm.tolist()}
    try:
        if proba.shape[1] >= 2:
            y_onehot = np.eye(proba.shape[1])[y]
            out["roc_auc_macro_ovr"] = float(roc_auc_score(y_onehot, proba, multi_class="ovr", average="macro"))
    except Exception:
        out["roc_auc_macro_ovr"] = None
    return out

def try_plot_conf_hist(proba: np.ndarray, out_png: Path):
    try:
        plt.figure()
        plt.hist(proba.max(axis=1), bins=30, edgecolor="black")
        plt.xlabel("Max predicted probability"); plt.ylabel("Count"); plt.title("Confidence histogram")
        plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()
    except Exception as e:
        LOG.warning("Plot failed: %s", e)

# ---------------- infer input dim ----------------
def infer_input_dim(model_obj, fallback: int) -> int:
    if HAS_AGM and isinstance(model_obj, getattr(AGM, "ADVGateMLP", object)):
        return int(model_obj.d_in)
    if hasattr(model_obj, "hybrid") and hasattr(model_obj.hybrid, "clf"):
        try:
            return int(model_obj.hybrid.clf.head.in_features)
        except Exception:
            pass
    try:
        sample = np.zeros((1, fallback), dtype=np.float32)
        _ = model_obj.predict_proba(sample)
        return fallback
    except Exception:
        return fallback

# ---------------- orchestrator ----------------
def run_attacks(
    model_from_path: str,
    model_to_path: str,
    csv_path: str,
    label_col: Optional[str],
    attack: Optional[str],
    eps: float,
    alpha: float,
    steps: int,
    outroot: str = "results",
    device_str: str = "cuda",
    max_vram_mb: int = 3500,
    eval_bs: Optional[int] = None,
    craft_bs: Optional[int] = None,
):
    allowed = {"fgsm", "ifgsm", "pgd"}
    attacks = [attack.lower()] if attack else ["fgsm", "ifgsm", "pgd"]
    if any(a not in allowed for a in attacks):
        raise ValueError(f"Allowed attacks: {sorted(allowed)}")

    # device setup
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        try:
            name = torch.cuda.get_device_name(device.index)
        except Exception:
            name = "cuda"
        LOG.info("Using CUDA device: %s | max_vram_mb=%d", name, max_vram_mb)
    else:
        device = torch.device("cpu")
        LOG.info("Using CPU device")

    LOG.info("Loading CSV: %s", csv_path)
    X_raw, y, meta = load_csv_features(csv_path, label_col)
    LOG.info("Loaded X=%s, y=%s; meta=%s", X_raw.shape, y.shape, {k: meta.get(k) for k in ("final_feature_count","preprocessor_used")})

    LOG.info("Loading model-from: %s", model_from_path)
    mfrom = load_model_wrapper(model_from_path, device=device)
    LOG.info("Loading model-to: %s", model_to_path)
    mto = load_model_wrapper(model_to_path, device=device)

    din_from = infer_input_dim(mfrom, X_raw.shape[1])
    din_to = infer_input_dim(mto, X_raw.shape[1])
    LOG.info("Input dims -> from=%d, to=%d, raw=%d", din_from, din_to, X_raw.shape[1])

    X_from = align_features(X_raw, din_from)
    X_to   = align_features(X_raw, din_to)

    # heuristic initial batches from VRAM (conservative + capped)
    dtype_bytes = 4
    safe_bs = estimate_safe_batch_from_vram(max_vram_mb, dtype_bytes, max(din_from, din_to), safety_factor=0.25)
    # pick conservative starts and caps
    craft_start = int(craft_bs or min(max(16, safe_bs // 8), 1024))
    eval_start  = int(eval_bs or min(max(8, safe_bs // 16), 4096))
    LOG.info("Batch heuristics -> craft_start=%d, eval_start=%d", craft_start, eval_start)

    tstamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    base = f"{Path(model_from_path).stem}_TO_{Path(model_to_path).stem}_{tstamp}"
    root = Path(outroot) / base
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "dataset_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    summary: Dict[str, Any] = {"params": {"eps": eps, "alpha": alpha, "steps": steps, "device": str(device), "max_vram_mb": max_vram_mb}, "attacks": {}}

    for atk in attacks:
        LOG.info("=== Running %s ===", atk)
        if atk == "fgsm":
            X_adv_from = craft_fgsm_whitebox_batched(mfrom, X_from, y, eps=eps, craft_bs=craft_start, device=device, pbar_desc="FGSM")
        elif atk == "ifgsm":
            X_adv_from = craft_pgd_whitebox_batched(mfrom, X_from, y, eps=eps, alpha=alpha, steps=steps, random_init=False, craft_bs=craft_start, device=device, pbar_desc="IFGSM")
        else:  # pgd
            X_adv_from = craft_pgd_whitebox_batched(mfrom, X_from, y, eps=eps, alpha=alpha, steps=steps, random_init=True, craft_bs=craft_start, device=device, pbar_desc="PGD")

        X_adv_to = align_features(X_adv_from, din_to)

        LOG.info("Evaluating target on clean data")
        clean = evaluate_model(mto, X_to, y, eval_bs=eval_start, device=device)
        LOG.info("Evaluating target on adversarial data")
        adv   = evaluate_model(mto, X_adv_to, y, eval_bs=eval_start, device=device)

        atk_dir = root / atk
        atk_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(atk_dir / "X_adv.npz", X_adv_to.astype(np.float32))
        with open(atk_dir / "metrics.json", "w") as f:
            json.dump({"clean_metrics": clean, "adv_metrics": adv}, f, indent=2)

        try:
            proba_c = predict_proba_with_oom(mto, X_to, start_bs=eval_start, device=device, desc="ConfClean")
            try_plot_conf_hist(proba_c, atk_dir / "conf_hist_clean.png")
        except Exception:
            pass
        try:
            proba_a = predict_proba_with_oom(mto, X_adv_to, start_bs=eval_start, device=device, desc="ConfAdv")
            try_plot_conf_hist(proba_a, atk_dir / "conf_hist_adv.png")
        except Exception:
            pass

        summary["attacks"][atk] = {"clean": clean, "adv": adv}
        LOG.info("%s done. Artifacts -> %s", atk, atk_dir)

    with open(root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    LOG.info("All attacks completed. Summary -> %s", root)

# ---------------- CLI ----------------
def parse_args():
    p = argparse.ArgumentParser(description="CSV-only FGSM/IFGSM/PGD attack runner (from-model -> to-model) with GPU + tqdm.")
    p.add_argument("--model-from", required=True, help="File/dir for model used to craft attacks.")
    p.add_argument("--model-to", required=True, help="File/dir for model used to evaluate attacks.")
    p.add_argument("--X", required=True, help="CSV with features + label (label is last column by default).")
    p.add_argument("--label", required=False, default=None, help="Label column (defaults to last column).")
    p.add_argument("--attack", required=False, choices=["fgsm", "ifgsm", "pgd"], help="If omitted, runs all three.")
    p.add_argument("--eps", type=float, default=0.04, help="L-inf epsilon.")
    p.add_argument("--alpha", type=float, default=0.01, help="Step size for IFGSM/PGD.")
    p.add_argument("--steps", type=int, default=10, help="Number of steps for IFGSM/PGD.")
    p.add_argument("--out", default="results", help="Results root folder.")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="Device to use. 'cuda' falls back to cpu if unavailable.")
    p.add_argument("--max-vram-mb", type=int, default=3500, help="Approx VRAM (MB) to respect. Used to pick starting batch sizes.")
    p.add_argument("--eval-batch", type=int, default=None, help="Optional eval batch size override.")
    p.add_argument("--craft-batch", type=int, default=None, help="Optional craft batch size override.")
    return p.parse_args()

def main():
    args = parse_args()
    try:
        run_attacks(
            model_from_path=args.model_from,
            model_to_path=args.model_to,
            csv_path=args.X,
            label_col=args.label,
            attack=args.attack,
            eps=args.eps,
            alpha=args.alpha,
            steps=args.steps,
            outroot=args.out,
            device_str=args.device,
            max_vram_mb=args.max_vram_mb,
            eval_bs=args.eval_batch,
            craft_bs=args.craft_batch,
        )
    except Exception as e:
        LOG.exception("Error during run: %s", e)
        sys.exit(1)

if __name__ == "__main__":
    main()
