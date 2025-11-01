#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_attack_plots_q1.py — Q1-ready visualizations (PNG, 300 DPI, seaborn)

Inputs (directory structure):
  - results_distill_student_binary/{with_detector,without_detector}/{FGSM,IFGSM,PGD}.json
  - results_defence_base3/{with_detector,without_detector}/{FGSM,IFGSM,PGD}.json

Outputs:
  - Per-model plot folders:
      results_defence_base3/plots_q1/*.png
      results_distill_student_binary/plots_q1/*.png
  - Cross-model comparison & policy plots:
      <out_root>/*.png
  - Consolidated CSV:
      <out_root>/summary_metrics.csv

Highlights:
  - Seaborn styling, consistent palette, readable labels.
  - Confusion-matrix heatmaps (counts + row-normalized %).
  - Detector τ-policy trade-offs: scatter of (FPR_on_clean, TPR_on_adv) for Detector vs Union.
  - Summary dashboards (multi-panel grids) for Student and ThreeClass.
  - Defensive JSON parsing (schema drift tolerant).
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------- Config ---------------------------------------

ATTACKS = ["FGSM", "IFGSM", "PGD"]
TYPES = ["without_detector", "with_detector"]

# Aesthetic defaults (PNG only, 300 DPI)
mpl.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
sns.set_theme(context="notebook", style="whitegrid")

PALETTE = sns.color_palette("deep", 10)
C = {
    "primary":   PALETTE[0],  # blue
    "secondary": PALETTE[1],  # orange
    "tertiary":  PALETTE[2],  # green
    "red":       PALETTE[3],  # red
    "purple":    PALETTE[4],
    "brown":     PALETTE[5],
    "pink":      PALETTE[6],
    "gray":      PALETTE[7],
    "olive":     PALETTE[8],
    "cyan":      PALETTE[9],
}

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------- IO Utilities -----------------------------------

def _safe_get(d: Dict[str, Any], path: List[Any], default: Any = None) -> Any:
    cur = d
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur

def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        warnings.warn(f"Failed to read {p}: {e}")
        return None

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def discover_jsons(root_dir: Path) -> Dict[str, Dict[str, Path]]:
    """
    root/{with_detector,without_detector}/{FGSM,IFGSM,PGD}.json
    Returns: {type: {attack: Path}}
    """
    mapping: Dict[str, Dict[str, Path]] = {t: {} for t in TYPES}
    for typ in TYPES:
        sub = root_dir / typ
        if not sub.exists():
            continue
        for atk in ATTACKS:
            f = sub / f"{atk}.json"
            if f.exists():
                mapping[typ][atk] = f
    return mapping

# ----------------------------- Normalization ----------------------------------

def parse_threeclass_json(d: Dict[str, Any], attack: str, typ: str) -> Dict[str, Any]:
    row = dict(model="threeclass", type=typ, attack=attack)
    row["clean_accuracy"] = _safe_get(d, ["clean_baseline", "nat_metrics", "accuracy"], np.nan)
    row["clean_false_adv_rate"] = _safe_get(d, ["clean_baseline", "nat_metrics", "false_ADV_rate_on_clean"], np.nan)

    # Catch-rate by the 3-class model (class 2 == ADV)
    row["model_adv_tpr"] = _safe_get(d, ["adversarial_eval", "adv_detection_rate_by_model_class2"], np.nan)
    row["model_adv_nat_rate"] = _safe_get(d, ["adversarial_eval", "adv_pred_as_nat_rate"], np.nan)

    by_true = _safe_get(d, ["adversarial_eval", "adv_detection_rate_by_true_label"], {})
    row["adv_tpr_true0"] = by_true.get("true0", np.nan)
    row["adv_tpr_true1"] = by_true.get("true1", np.nan)

    if typ == "with_detector":
        row["det_fpr"] = _safe_get(d, ["ops", "policy", "detector", "fpr_on_clean"], np.nan)
        row["det_tpr"] = _safe_get(d, ["ops", "policy", "detector", "tpr_on_adv"], np.nan)
        row["union_fpr"] = _safe_get(d, ["ops", "policy", "combined_union", "fpr_on_clean"], np.nan)
        row["union_tpr"] = _safe_get(d, ["ops", "policy", "combined_union", "tpr_on_adv"], np.nan)
    else:
        row.update(dict(det_fpr=np.nan, det_tpr=np.nan, union_fpr=np.nan, union_tpr=np.nan))
    return row

def parse_student_json(d: Dict[str, Any], attack: str, typ: str) -> Dict[str, Any]:
    row = dict(model="student", type=typ, attack=attack)
    row["clean_accuracy"] = _safe_get(d, ["clean_baseline", "metrics", "accuracy"], np.nan)
    row["clean_auc"] = _safe_get(d, ["clean_baseline", "metrics", "roc_auc"], np.nan)

    row["flip_rate"] = _safe_get(d, ["attack_diagnostics", "flip_rate_vs_clean@0.5"], np.nan)
    row["linf_mean"] = _safe_get(d, ["attack_diagnostics", "l_inf_mean"], np.nan)
    row["linf_max"] = _safe_get(d, ["attack_diagnostics", "l_inf_max"], np.nan)

    if typ == "without_detector":
        row["adv_accuracy"] = _safe_get(d, ["adversarial_eval", "metrics@0.5", "accuracy"], np.nan)
        row["adv_auc"] = _safe_get(d, ["adversarial_eval", "metrics@0.5", "roc_auc"], np.nan)
        row.update(dict(det_fpr=np.nan, det_tpr=np.nan, union_fpr=np.nan, union_tpr=np.nan))
    else:
        row["adv_accuracy"] = _safe_get(d, ["student_only@0.5", "metrics", "accuracy"], np.nan)
        row["adv_auc"] = _safe_get(d, ["student_only@0.5", "metrics", "roc_auc"], np.nan)
        row["det_fpr"] = _safe_get(d, ["detector", "detector_alone", "fpr_on_clean"], np.nan)
        row["det_tpr"] = _safe_get(d, ["detector", "detector_alone", "tpr_on_adv"], np.nan)
        # union key can vary
        union_node = _safe_get(d, ["detector", "combined_union"], None) or _safe_get(d, ["detector", "combined_union(student OR detector)"], None)
        row["union_fpr"] = union_node.get("fpr_on_clean", np.nan) if isinstance(union_node, dict) else np.nan
        row["union_tpr"] = union_node.get("tpr_on_adv", np.nan) if isinstance(union_node, dict) else np.nan
    return row

def rows_from_dir(root: Path, model: str) -> List[Dict[str, Any]]:
    mapping = discover_jsons(root)
    rows: List[Dict[str, Any]] = []
    for typ, atk_map in mapping.items():
        for atk, path in atk_map.items():
            data = _load_json(path)
            if data is None:
                continue
            rows.append(parse_threeclass_json(data, atk, typ) if model == "threeclass"
                        else parse_student_json(data, atk, typ))
    return rows

# --------------------------- Confusion Extraction -----------------------------

def get_threeclass_confusions(data: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Optional[List[int]], Optional[np.ndarray], Optional[List[int]]]:
    c_labels = _safe_get(data, ["clean_baseline", "nat_confusion_full", "labels"], [])
    c_mat = _safe_get(data, ["clean_baseline", "nat_confusion_full", "matrix"], [])
    clean = (np.array(c_mat, dtype=float) if c_mat else None,
             list(c_labels) if c_labels else None)

    a_labels = _safe_get(data, ["adversarial_eval", "adv_confusion_full", "labels"], [])
    a_mat = _safe_get(data, ["adversarial_eval", "adv_confusion_full", "matrix"], [])
    adv = (np.array(a_mat, dtype=float) if a_mat else None,
           list(a_labels) if a_labels else None)
    return clean[0], clean[1], adv[0], adv[1]

def get_student_confusions(data: Dict[str, Any], with_detector: bool) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    c = _safe_get(data, ["clean_baseline", "metrics", "confusion"], {})
    if not c:
        clean = None
    else:
        tn, fp, fn, tp = c.get("tn", np.nan), c.get("fp", np.nan), c.get("fn", np.nan), c.get("tp", np.nan)
        clean = np.array([[tn, fp], [fn, tp]], dtype=float)

    if with_detector:
        a = _safe_get(data, ["student_only@0.5", "confusion", "matrix"], None)
    else:
        a = _safe_get(data, ["adversarial_eval", "confusion@0.5", "matrix"], None)
    adv = np.array(a, dtype=float) if a is not None else None
    return clean, adv

# ---------------------------- Plot Helpers ------------------------------------

def _save_png(out_path: Path, fig: mpl.figure.Figure) -> None:
    ensure_dir(out_path.parent)
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)

def _annot_bars(ax: mpl.axes.Axes, container, fmt="{:.3f}", dy=0.01):
    for bar in container:
        val = bar.get_height()
        if isinstance(val, (int, float)) and not (math.isnan(val) or math.isinf(val)):
            ax.text(bar.get_x() + bar.get_width()/2, val + dy, fmt.format(val),
                    ha="center", va="bottom", fontsize=9)

def cm_row_norm(cm: np.ndarray) -> np.ndarray:
    s = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.divide(cm, s, out=np.zeros_like(cm, dtype=float), where=(s != 0))
    return norm

def plot_confusion_heatmap(out: Path, cm: np.ndarray, labels: List[str], title: str, cmap="Blues"):
    if cm is None:
        return
    cm = np.array(cm, dtype=float)
    norm = cm_row_norm(cm)
    fig, ax = plt.subplots(figsize=(6.4, 5.6) if cm.shape[0]==3 else (5.6, 4.6))
    sns.heatmap(norm, annot=False, cmap=cmap, vmin=0, vmax=1, cbar_kws={"label":"Row-normalized"})
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(labels)) + 0.5)
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    # Annotate counts + %
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{int(cm[i,j]):,}\n{norm[i,j]*100:.1f}%"
            ax.text(j+0.5, i+0.5, txt, ha="center", va="center", fontsize=9, color="black")
    _save_png(out, fig)

# ---------------------------- Per-Attack Plots --------------------------------

def bar_plot(out: Path, title: str, ylabel: str, x_labels: List[str],
             values: List[float], color=C["primary"], ylim01: bool=True):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(x_labels))
    vals = np.nan_to_num(np.array(values, dtype=float), nan=0.0)
    bars = ax.bar(x, vals, color=color, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim01:
        ax.set_ylim(0, 1.0)
    _annot_bars(ax, bars, "{:.3f}", dy=0.015 if ylim01 else 0.02)
    _save_png(out, fig)

def grouped_bar(out: Path, title: str, ylabel: str, groups: List[str],
                series: Dict[str, List[float]], ylim01: bool=True):
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    names = list(series.keys())
    x = np.arange(len(groups))
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = np.nan_to_num(np.array(series[name], dtype=float), nan=0.0)
        bars = ax.bar(x + i*width - (len(names)-1)*width/2,
                      vals, width, label=name,
                      color=PALETTE[i % len(PALETTE)],
                      edgecolor="black", linewidth=0.4)
        _annot_bars(ax, bars, "{:.3f}", dy=0.015 if ylim01 else 0.02)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim01:
        ax.set_ylim(0, 1.0)
    ax.legend(ncol=min(3, len(names)), frameon=False)
    _save_png(out, fig)

def per_attack_threeclass_plots(df: pd.DataFrame, root: Path) -> None:
    sub = df[df["model"] == "threeclass"]
    for typ in TYPES:
        s = sub[sub["type"] == typ]
        for atk in ATTACKS:
            row = s[s["attack"] == atk]
            if row.empty:
                continue
            r = row.iloc[0]
            # TPR
            labels = ["model_TPR"] + (["det_TPR", "union_TPR"] if typ=="with_detector" else [])
            vals   = [r.get("model_adv_tpr", np.nan)] + ([r.get("det_tpr", np.nan), r.get("union_tpr", np.nan)] if typ=="with_detector" else [])
            bar_plot(root / f"threeclass_{typ}_{atk}_TPR", f"ThreeClass — {atk} — ADV Catch-Rate (TPR) [{typ}]",
                     "TPR", labels, vals, color=C["primary"], ylim01=True)

            # FPR on clean
            labels_f = ["model_clean_as_ADV"] + (["det_FPR", "union_FPR"] if typ=="with_detector" else [])
            vals_f   = [r.get("clean_false_adv_rate", np.nan)] + ([r.get("det_fpr", np.nan), r.get("union_fpr", np.nan)] if typ=="with_detector" else [])
            bar_plot(root / f"threeclass_{typ}_{atk}_FPR", f"ThreeClass — {atk} — Clean FPR [{typ}]",
                     "FPR", labels_f, vals_f, color=C["secondary"], ylim01=True)

            # Breakdown: TPR by original label
            t0, t1 = r.get("adv_tpr_true0", np.nan), r.get("adv_tpr_true1", np.nan)
            if not (math.isnan(t0) and math.isnan(t1)):
                grouped_bar(root / f"threeclass_{typ}_{atk}_TPR_by_true",
                            f"ThreeClass — {atk} — ADV Catch by Original Label [{typ}]",
                            "TPR", ["true=0", "true=1"], {"model": [t0, t1]}, ylim01=True)

def combined_threeclass_plots(df: pd.DataFrame, root: Path) -> None:
    for typ in TYPES:
        s = df[(df["model"]=="threeclass") & (df["type"]==typ)]
        if s.empty:
            continue
        grouped_bar(root / f"threeclass_{typ}_TPR_all",
                    f"ThreeClass — ADV Catch-Rate by Attack [{typ}]",
                    "TPR", ATTACKS,
                    {"model": [s.loc[s['attack']==a, 'model_adv_tpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        if typ == "with_detector":
            grouped_bar(root / f"threeclass_{typ}_TPR_detector_union_all",
                        f"ThreeClass — Detector vs Union TPR by Attack [{typ}]",
                        "TPR", ATTACKS,
                        {"detector": [s.loc[s['attack']==a, 'det_tpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                         "union":    [s.loc[s['attack']==a, 'union_tpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                        ylim01=True)
            grouped_bar(root / f"threeclass_{typ}_FPR_detector_union_all",
                        f"ThreeClass — Detector vs Union FPR by Attack [{typ}]",
                        "FPR", ATTACKS,
                        {"detector": [s.loc[s['attack']==a, 'det_fpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                         "union":    [s.loc[s['attack']==a, 'union_fpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                        ylim01=True)

def per_attack_student_plots(df: pd.DataFrame, root: Path) -> None:
    sub = df[df["model"] == "student"]
    for typ in TYPES:
        s = sub[sub["type"] == typ]
        for atk in ATTACKS:
            row = s[s["attack"] == atk]
            if row.empty: 
                continue
            r = row.iloc[0]

            grouped_bar(root / f"student_{typ}_{atk}_ACC",
                        f"Student — {atk} — Accuracy [{typ}]",
                        "Accuracy", ["clean", "adv"],
                        {"accuracy": [r.get("clean_accuracy", np.nan), r.get("adv_accuracy", np.nan)]},
                        ylim01=True)

            grouped_bar(root / f"student_{typ}_{atk}_AUC",
                        f"Student — {atk} — ROC AUC [{typ}]",
                        "ROC AUC", ["clean", "adv"],
                        {"AUC": [r.get("clean_auc", np.nan), r.get("adv_auc", np.nan)]},
                        ylim01=True)

            bar_plot(root / f"student_{typ}_{atk}_ATTACK_DIAG",
                     f"Student — {atk} — Attack Diagnostics [{typ}]",
                     "Value", ["flip_rate", "L∞ mean", "L∞ max"],
                     [r.get("flip_rate", np.nan), r.get("linf_mean", np.nan), r.get("linf_max", np.nan)],
                     color=C["gray"], ylim01=False)

            if typ == "with_detector":
                grouped_bar(root / f"student_{typ}_{atk}_DET_UNION",
                            f"Student — {atk} — Detector vs Union [{typ}]",
                            "Rate", ["TPR (adv)", "FPR (clean)"],
                            {"Detector": [r.get("det_tpr", np.nan), r.get("det_fpr", np.nan)],
                             "Union":    [r.get("union_tpr", np.nan), r.get("union_fpr", np.nan)]},
                            ylim01=True)

def combined_student_plots(df: pd.DataFrame, root: Path) -> None:
    for typ in TYPES:
        s = df[(df["model"]=="student") & (df["type"]==typ)]
        if s.empty:
            continue
        grouped_bar(root / f"student_{typ}_ACC_all",
                    f"Student — Accuracy by Attack [{typ}]",
                    "Accuracy", ATTACKS,
                    {"clean": [s.loc[s['attack']==a, 'clean_accuracy'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                     "adv":   [s.loc[s['attack']==a, 'adv_accuracy'].iloc[0]   if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        grouped_bar(root / f"student_{typ}_AUC_all",
                    f"Student — ROC AUC by Attack [{typ}]",
                    "ROC AUC", ATTACKS,
                    {"clean": [s.loc[s['attack']==a, 'clean_auc'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                     "adv":   [s.loc[s['attack']==a, 'adv_auc'].iloc[0]   if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        # ΔAUC
        deltas = []
        for a in ATTACKS:
            if s.loc[s['attack']==a].empty:
                deltas.append(np.nan)
            else:
                deltas.append(s.loc[s['attack']==a, 'adv_auc'].iloc[0] - s.loc[s['attack']==a, 'clean_auc'].iloc[0])
        bar_plot(root / f"student_{typ}_DELTA_AUC",
                 f"Student — ΔAUC (Adv − Clean) by Attack [{typ}]",
                 "ΔAUC", ATTACKS, deltas, color=C["red"], ylim01=False)

# --------------------------- Confusion Plots ----------------------------------

def plot_all_confusions_threeclass(model_root: Path) -> None:
    mapping = discover_jsons(model_root)
    for typ, atk_map in mapping.items():
        for atk, path in atk_map.items():
            data = _load_json(path)
            if not data:
                continue
            clean_cm, clean_labels, adv_cm, adv_labels = get_threeclass_confusions(data)
            lbls_c = [str(l) for l in (clean_labels or [0,1,2])]
            if clean_cm is not None:
                plot_confusion_heatmap(
                    model_root / "plots_q1" / f"threeclass_{typ}_{atk}_CONF_clean",
                    clean_cm, lbls_c, f"ThreeClass — Clean Confusion [{typ} / {atk}]", cmap="Blues"
                )
            if adv_cm is not None:
                lbls_a = [str(l) for l in (adv_labels or [0,1,2])]
                plot_confusion_heatmap(
                    model_root / "plots_q1" / f"threeclass_{typ}_{atk}_CONF_adv",
                    adv_cm, lbls_a, f"ThreeClass — ADV Confusion [{typ} / {atk}]", cmap="Oranges"
                )

def plot_all_confusions_student(model_root: Path) -> None:
    mapping = discover_jsons(model_root)
    for typ, atk_map in mapping.items():
        for atk, path in atk_map.items():
            data = _load_json(path)
            if not data:
                continue
            clean, adv = get_student_confusions(data, with_detector=(typ=="with_detector"))
            lbls = ["0","1"]
            if clean is not None:
                plot_confusion_heatmap(
                    model_root / "plots_q1" / f"student_{typ}_{atk}_CONF_clean",
                    clean, lbls, f"Student — Clean Confusion [{typ} / {atk}]", cmap="Greens"
                )
            if adv is not None:
                plot_confusion_heatmap(
                    model_root / "plots_q1" / f"student_{typ}_{atk}_CONF_adv",
                    adv, lbls, f"Student — ADV Confusion [{typ} / {atk}]", cmap="Reds"
                )

# --------------------- Detector Policy Trade-off (ThreeClass) -----------------

def policy_tradeoff_plots_threeclass(base3_root: Path, out_root: Path) -> None:
    with_det = base3_root / "with_detector"
    if not with_det.exists():
        return
    for atk in ATTACKS:
        f = with_det / f"{atk}.json"
        d = _load_json(f)
        if not d:
            continue
        ops = _safe_get(d, ["ops"], {})
        det_pts, uni_pts = [], []
        for name, node in ops.items():
            if not isinstance(node, dict) or name.startswith("_"):
                continue
            det = node.get("detector", {})
            uni = node.get("combined_union", {})
            if isinstance(det, dict) and {"fpr_on_clean","tpr_on_adv"} <= set(det.keys()):
                det_pts.append((float(det["fpr_on_clean"]), float(det["tpr_on_adv"]), name))
            if isinstance(uni, dict) and {"fpr_on_clean","tpr_on_adv"} <= set(uni.keys()):
                uni_pts.append((float(uni["fpr_on_clean"]), float(uni["tpr_on_adv"]), name))

        if det_pts or uni_pts:
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            if det_pts:
                df_det = pd.DataFrame(det_pts, columns=["FPR","TPR","τ"])
                sns.scatterplot(data=df_det, x="FPR", y="TPR", hue="τ", palette="deep", s=55, marker="o", ax=ax, legend=False)
                for _, r in df_det.iterrows():
                    ax.annotate(str(r["τ"]), (r["FPR"], r["TPR"]), textcoords="offset points", xytext=(5,4), fontsize=8)
            if uni_pts:
                df_uni = pd.DataFrame(uni_pts, columns=["FPR","TPR","τ"])
                sns.scatterplot(data=df_uni, x="FPR", y="TPR", hue="τ", palette="muted", s=65, marker="^", ax=ax, legend=False)
                for _, r in df_uni.iterrows():
                    ax.annotate(str(r["τ"]), (r["FPR"], r["TPR"]), textcoords="offset points", xytext=(5,-10), fontsize=8)
            ax.plot([0,1],[0,1], linestyle=":", color=C["gray"], linewidth=1)
            ax.set_title(f"ThreeClass — Detector Policy Trade-off ({atk})")
            ax.set_xlabel("FPR on clean")
            ax.set_ylabel("TPR on adversarial")
            ax.set_xlim(-0.002, 0.25)
            ax.set_ylim(0.0, 1.01)
            _save_png(out_root / f"threeclass_policy_tradeoff_{atk}", fig)

# ------------------------------ Dashboards ------------------------------------

def threeclass_dashboard(df: pd.DataFrame, out_path: Path) -> None:
    """Multi-panel summary for ThreeClass (with/without detector)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0))
    fig.suptitle("ThreeClass Summary Dashboard", y=0.98)

    for idx, typ in enumerate(TYPES):
        s = df[(df["model"]=="threeclass") & (df["type"]==typ)]
        if s.empty:
            continue
        # TPR by attack
        ax = axes[idx,0]
        vals = [s.loc[s['attack']==a, 'model_adv_tpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
        sns.barplot(x=ATTACKS, y=vals, ax=ax, color=C["primary"], edgecolor="black")
        ax.set_title(f"ADV Catch-Rate (TPR) — {typ}")
        ax.set_ylim(0,1)
        for p, v in zip(ax.patches, vals):
            if not (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                ax.text(p.get_x()+p.get_width()/2, p.get_height()+0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

        # FPRs (detector/union) if with_detector
        ax2 = axes[idx,1]
        if typ == "with_detector":
            det = [s.loc[s['attack']==a, 'det_fpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
            uni = [s.loc[s['attack']==a, 'union_fpr'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
            dfp = pd.DataFrame({"attack":ATTACKS, "Detector":det, "Union":uni}).melt("attack", var_name="policy", value_name="FPR")
            sns.barplot(data=dfp, x="attack", y="FPR", hue="policy", ax=ax2, palette=[C["secondary"], C["olive"]], edgecolor="black")
            ax2.set_ylim(0,1); ax2.legend(frameon=False)
            ax2.set_title("Clean FPR — Detector vs Union")
        else:
            vals_f = [s.loc[s['attack']==a, 'clean_false_adv_rate'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
            sns.barplot(x=ATTACKS, y=vals_f, ax=ax2, color=C["secondary"], edgecolor="black")
            ax2.set_title("Clean FPR (model ADV)")
            ax2.set_ylim(0,1)

    plt.tight_layout()
    _save_png(out_path, fig)

def student_dashboard(df: pd.DataFrame, out_path: Path) -> None:
    """Multi-panel summary for Student (clean vs adv Acc/AUC + ΔAUC + diagnostics)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0))
    fig.suptitle("Student Summary Dashboard", y=0.98)

    for idx, typ in enumerate(TYPES):
        s = df[(df["model"]=="student") & (df["type"]==typ)]
        if s.empty:
            continue

        # Accuracy bars
        ax = axes[idx,0]
        clean = [s.loc[s['attack']==a, 'clean_accuracy'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
        adv   = [s.loc[s['attack']==a, 'adv_accuracy'].iloc[0]   if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
        df_acc = pd.DataFrame({"attack": ATTACKS, "clean": clean, "adv": adv}) \
                   .melt(id_vars="attack", value_vars=["clean","adv"], var_name="split", value_name="acc")
        sns.barplot(data=df_acc, x="attack", y="acc", hue="split", ax=ax,
                    palette=[C["tertiary"], C["primary"]], edgecolor="black")
        ax.set_ylim(0,1); ax.legend(frameon=False); ax.set_title(f"Accuracy — {typ}")

        # AUC bars + ΔAUC overlay
        ax2 = axes[idx,1]
        clean_auc = [s.loc[s['attack']==a, 'clean_auc'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
        adv_auc   = [s.loc[s['attack']==a, 'adv_auc'].iloc[0]   if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]
        df_auc = pd.DataFrame({"attack": ATTACKS, "clean": clean_auc, "adv": adv_auc}) \
                   .melt(id_vars="attack", value_vars=["clean","adv"], var_name="split", value_name="auc")
        sns.barplot(data=df_auc, x="attack", y="auc", hue="split", ax=ax2,
                    palette=[C["purple"], C["secondary"]], edgecolor="black")
        ax2.set_ylim(0,1); ax2.legend(frameon=False); ax2.set_title("ROC AUC")

        # ΔAUC (adv − clean) overlayed as a line with markers
        deltas = [a - c if (not (math.isnan(a) or math.isnan(c))) else np.nan for a, c in zip(adv_auc, clean_auc)]
        ax3 = ax2.twinx()
        df_delta = pd.DataFrame({"attack": ATTACKS, "delta": deltas})
        sns.pointplot(data=df_delta, x="attack", y="delta", ax=ax3,
                      markers="D", linestyles="-", linewidth=1.8, color=C["red"], errorbar=None)
        # sensible y-range even if all NaN
        finite_d = [d for d in deltas if not math.isnan(d)]
        low = min(finite_d) if finite_d else 0.0
        ax3.set_ylabel("ΔAUC (adv − clean)")
        ax3.set_ylim(min(-0.2, low) - 0.02, 0.05)

    plt.tight_layout()
    _save_png(out_path, fig)


# ------------------------------ Summaries -------------------------------------

def write_summary_csv(df: pd.DataFrame, out_root: Path) -> None:
    ensure_dir(out_root)
    cols = [
        "model","type","attack",
        "clean_accuracy","clean_auc","clean_false_adv_rate",
        "adv_accuracy","adv_auc",
        "flip_rate","linf_mean","linf_max",
        "model_adv_tpr","model_adv_nat_rate",
        "adv_tpr_true0","adv_tpr_true1",
        "det_tpr","det_fpr","union_tpr","union_fpr"
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    # numeric coercion
    for c in cols:
        if c not in ("model","type","attack"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.sort_values(by=["model","type","attack"]).to_csv(out_root / "summary_metrics.csv", index=False)

def cross_model_plots(df: pd.DataFrame, out_root: Path) -> None:
    ensure_dir(out_root)
    # ThreeClass — TPR and FPR across attacks (with_detector)
    three_w = df[(df["model"]=="threeclass") & (df["type"]=="with_detector")]
    if not three_w.empty:
        grouped_bar(out_root / "threeclass_TPR_all_attacks",
                    "ThreeClass — TPR on ADV (by Attack)",
                    "TPR", ATTACKS,
                    {"model":   [three_w.loc[three_w['attack']==a, 'model_adv_tpr'].iloc[0] if not three_w.loc[three_w['attack']==a].empty else np.nan for a in ATTACKS],
                     "detector":[three_w.loc[three_w['attack']==a, 'det_tpr'].iloc[0] if not three_w.loc[three_w['attack']==a].empty else np.nan for a in ATTACKS],
                     "union":   [three_w.loc[three_w['attack']==a, 'union_tpr'].iloc[0] if not three_w.loc[three_w['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        grouped_bar(out_root / "threeclass_FPR_all_attacks",
                    "ThreeClass — FPR on Clean (by Attack)",
                    "FPR", ATTACKS,
                    {"detector":[three_w.loc[three_w['attack']==a, 'det_fpr'].iloc[0] if not three_w.loc[three_w['attack']==a].empty else np.nan for a in ATTACKS],
                     "union":   [three_w.loc[three_w['attack']==a, 'union_fpr'].iloc[0] if not three_w.loc[three_w['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        # Union benefit vs detector alone
        gain_tpr = []
        gain_fpr = []
        for a in ATTACKS:
            sub = three_w[three_w['attack']==a]
            if sub.empty:
                gain_tpr.append(np.nan); gain_fpr.append(np.nan)
            else:
                gain_tpr.append(sub['union_tpr'].iloc[0] - sub['det_tpr'].iloc[0])
                gain_fpr.append(sub['union_fpr'].iloc[0] - sub['det_fpr'].iloc[0])
        grouped_bar(out_root / "threeclass_union_gain",
                    "ThreeClass — Union Gain vs Detector (ΔTPR / ΔFPR)",
                    "Δ (Union − Detector)", ATTACKS,
                    {"ΔTPR": gain_tpr, "ΔFPR": gain_fpr}, ylim01=False)

    # Student — clean/adv Acc & AUC across attacks
    for typ in TYPES:
        s = df[(df["model"]=="student") & (df["type"]==typ)]
        if s.empty:
            continue
        grouped_bar(out_root / f"student_{typ}_ACC_all_attacks",
                    f"Student — Accuracy by Attack [{typ}]",
                    "Accuracy", ATTACKS,
                    {"clean": [s.loc[s['attack']==a, 'clean_accuracy'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                     "adv":   [s.loc[s['attack']==a, 'adv_accuracy'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)
        grouped_bar(out_root / f"student_{typ}_AUC_all_attacks",
                    f"Student — ROC AUC by Attack [{typ}]",
                    "ROC AUC", ATTACKS,
                    {"clean": [s.loc[s['attack']==a, 'clean_auc'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS],
                     "adv":   [s.loc[s['attack']==a, 'adv_auc'].iloc[0] if not s.loc[s['attack']==a].empty else np.nan for a in ATTACKS]},
                    ylim01=True)

# ------------------------------ Main ------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill-dir", type=str, required=True, help="Path to results_distill_student_binary")
    ap.add_argument("--base3-dir",   type=str, required=True, help="Path to results_defence_base3")
    ap.add_argument("--out-root",    type=str, default="plots_overall_q1", help="Combined outputs + CSV")
    args = ap.parse_args()

    distill_root = Path(args.distill_dir).resolve()
    base3_root   = Path(args.base3_dir).resolve()
    out_root     = Path(args.out_root).resolve()

    if not distill_root.exists():
        raise FileNotFoundError(f"Missing distill dir: {distill_root}")
    if not base3_root.exists():
        raise FileNotFoundError(f"Missing base3 dir: {base3_root}")

    # Collect normalized rows
    rows: List[Dict[str, Any]] = []
    rows += rows_from_dir(base3_root, model="threeclass")
    rows += rows_from_dir(distill_root, model="student")
    if not rows:
        raise RuntimeError("No JSON results found. Check directory structure and file names.")

    df = pd.DataFrame(rows)

    # Per-model plot roots
    base3_plots   = base3_root / "plots_q1"
    distill_plots = distill_root / "plots_q1"
    ensure_dir(base3_plots); ensure_dir(distill_plots); ensure_dir(out_root)

    # ThreeClass: per-attack + combined + confusions + policy tradeoffs + dashboard
    per_attack_threeclass_plots(df, base3_plots)
    combined_threeclass_plots(df, base3_plots)
    plot_all_confusions_threeclass(base3_root)
    policy_tradeoff_plots_threeclass(base3_root, out_root)
    threeclass_dashboard(df, out_root / "threeclass_dashboard")

    # Student: per-attack + combined + confusions + dashboard
    per_attack_student_plots(df, distill_plots)
    combined_student_plots(df, distill_plots)
    plot_all_confusions_student(distill_root)
    student_dashboard(df, out_root / "student_dashboard")

    # Cross-model big-picture + summary CSV
    cross_model_plots(df, out_root)
    write_summary_csv(df, out_root)

    print(
        f"[OK] Wrote plots to:\n"
        f"  - {base3_plots}\n"
        f"  - {distill_plots}\n"
        f"  - {out_root}\n"
        f"[OK] Summary CSV: {out_root / 'summary_metrics.csv'}"
    )

if __name__ == "__main__":
    main()
