#!/usr/bin/env python3
"""Generuje wykresy ilościowe i jakościowe (Blind Hold-Out 9/9 + 3-Fold Cross-Scene LOSO) dla PI-RefineNet (Hailo-8)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from evimo2.detector import label_cc

CACHE_DIR = REPO / "data_cache" / "refine_v1"
EVAL_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_eval.json"
ONNX_PATH = REPO / "models" / "pi_refinenet_dev10_hailo.onnx"
OUT_SUMMARY = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_eval_summary.png"
OUT_QUAL = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_qualitative.png"


def _filter_cc(bw: np.ndarray, min_cells: int = 8) -> np.ndarray:
    if not np.any(bw):
        return bw
    lab, areas = label_cc(bw)
    keep = np.where(areas >= min_cells)[0]
    keep = keep[keep > 0]
    return np.isin(lab, keep) if len(keep) else np.zeros_like(bw, dtype=bool)


def plot_summary(rep: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    pa = rep["protocol_a_blind_holdout_9"]
    pb = rep["protocol_b_cross_scene_loso"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax1, ax2, ax3 = axes

    # --- Panel A: Protokół A — Blind Hold-Out 9/9 (ALL-9) ---
    m_keys = ["f1", "fiou", "f1_all_mov", "rec_slow_only", "cell_miou_all"]
    m_lbls = ["Std F1", "ev-fIoU", "AllMov F1", "SlowRec", "Gęste mIoU"]
    x = np.arange(len(m_keys))
    w = 0.26

    v_base = [pa["baseline_all9"][k] * 100.0 for k in m_keys]
    v_fp32 = [pa["fp32_all9"][k] * 100.0 for k in m_keys]
    v_qat  = [pa["qat_int8_all9"][k] * 100.0 for k in m_keys]

    ax1.bar(x - w, v_base, width=w, color="#64748B", edgecolor="#334155", lw=0.7, label="0 NN CPU (M1+M2+M3)")
    ax1.bar(x,     v_fp32, width=w, color="#3B82F6", edgecolor="#1D4ED8", lw=0.7, label="PI-RefineNet FP32")
    ax1.bar(x + w, v_qat,  width=w, color="#059669", edgecolor="#047857", lw=0.7, label="PI-RefineNet QAT-INT8 (Hailo-8)")

    for xi, vb, vq in zip(x, v_base, v_qat):
        ax1.text(xi - w, vb + 1.0, f"{vb:.1f}", ha="center", va="bottom", fontsize=6.6, color="#334155", fontweight="bold")
        ax1.text(xi + w, vq + 1.0, f"{vq:.1f}", ha="center", va="bottom", fontsize=6.8, color="#065F46", fontweight="bold")
        diff = vq - vb
        sgn = "+" if diff >= 0 else ""
        col = "#047857" if diff >= 0 else "#DC2626"
        ax1.text(xi, max(vb, vq) + 6.0, f"{sgn}{diff:.1f} pp", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.12", fc="#ECFDF5" if diff >= 0 else "#FEF2F2", ec=col, lw=0.55))

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_lbls, fontsize=8.0)
    ax1.set_ylabel("Wynik [%] (więcej = lepiej)", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Protokół A: Blind Hold-Out 9/9 (ALL-9)\n(Train DEV-10 → Test 9 nietkniętych sekw.)",
                  fontsize=9.2, fontweight="bold", pad=8)
    ax1.set_ylim(0, 102)
    ax1.grid(axis="y", zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # --- Panel B: Protokół B — 3-Fold Cross-Scene LOSO (ZERO wspólnego pokoju!) ---
    v_lb = [pb["all18_baseline"][k] * 100.0 for k in m_keys]
    v_lq = [pb["all18_qat_int8"][k] * 100.0 for k in m_keys]
    w2 = 0.34
    ax2.bar(x - w2 / 2, v_lb, width=w2, color="#64748B", edgecolor="#334155", lw=0.7, label="0 NN CPU (M1+M2+M3)")
    ax2.bar(x + w2 / 2, v_lq, width=w2, color="#7C3AED", edgecolor="#5B21B6", lw=0.7, label="PI-RefineNet QAT-INT8 (LOSO)")

    for xi, vb, vq in zip(x, v_lb, v_lq):
        ax2.text(xi - w2 / 2, vb + 1.0, f"{vb:.1f}", ha="center", va="bottom", fontsize=6.7, color="#334155", fontweight="bold")
        ax2.text(xi + w2 / 2, vq + 1.0, f"{vq:.1f}", ha="center", va="bottom", fontsize=6.8, color="#5B21B6", fontweight="bold")
        diff = vq - vb
        sgn = "+" if diff >= 0 else ""
        col = "#5B21B6" if diff >= 0 else "#DC2626"
        ax2.text(xi, max(vb, vq) + 6.0, f"{sgn}{diff:.1f} pp", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.12", fc="#F5F3FF" if diff >= 0 else "#FEF2F2", ec=col, lw=0.55))

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_lbls, fontsize=8.0)
    ax2.set_ylabel("Wynik [%] (więcej = lepiej)", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Protokół B: 3-Fold Cross-Scene LOSO\n(ZERO wspólnych pokoi i obiektów — 18 sekw.)",
                  fontsize=9.2, fontweight="bold", pad=8)
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # --- Panel C: Redukcja fałszywych alarmów (FPR i Empty P=0 FPR — mniej = lepiej!) ---
    f_lbls = ["Hold-Out\nALL-9 FPR", "Hold-Out\nMOV-5 FPR", "Hold-Out\nP=0 EmpFPR", "LOSO 18\nALL FPR", "LOSO 18\nP=0 EmpFPR"]
    fb = [
        pa["baseline_all9"]["fpr"] * 100.0,
        pa["baseline_mov5"]["fpr"] * 100.0,
        pa["baseline_all9"]["empty_fpr"] * 100.0,
        pb["all18_baseline"]["fpr"] * 100.0,
        pb["all18_baseline"]["empty_fpr"] * 100.0,
    ]
    fq = [
        pa["qat_int8_all9"]["fpr"] * 100.0,
        pa["qat_int8_mov5"]["fpr"] * 100.0,
        pa["qat_int8_all9"]["empty_fpr"] * 100.0,
        pb["all18_qat_int8"]["fpr"] * 100.0,
        pb["all18_qat_int8"]["empty_fpr"] * 100.0,
    ]
    xf = np.arange(len(f_lbls))
    ax3.bar(xf - w2 / 2, fb, width=w2, color="#EF4444", edgecolor="#B91C1C", alpha=0.82, lw=0.7, label="0 NN CPU")
    ax3.bar(xf + w2 / 2, fq, width=w2, color="#10B981", edgecolor="#047857", lw=0.7, label="PI-RefineNet QAT-INT8")

    ymax_f = max(max(fb), max(fq), 5.0) * 1.35
    for xi, vb, vq in zip(xf, fb, fq):
        ax3.text(xi - w2 / 2, vb + ymax_f * 0.02, f"{vb:.2f}%", ha="center", va="bottom", fontsize=6.6, color="#991B1B", fontweight="bold")
        ax3.text(xi + w2 / 2, vq + ymax_f * 0.02, f"{vq:.2f}%", ha="center", va="bottom", fontsize=6.6, color="#065F46", fontweight="bold")

    ax3.set_xticks(xf)
    ax3.set_xticklabels(f_lbls, fontsize=7.6)
    ax3.set_ylabel("FPR [%] (mniej = lepiej)", fontsize=8.8, fontweight="bold")
    ax3.set_title("C. Redukcja fałszywych alarmów (FPR i puste klatki P=0)",
                  fontsize=9.2, fontweight="bold", pad=8)
    ax3.set_ylim(0, ymax_f)
    ax3.grid(axis="y", zorder=0)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    m_info = rep["model"]
    o_info = rep["onnx_hailo"]
    fig.suptitle(
        f"PI-RefineNet (Hailo-8 INT8, {m_info['params']/1e3:.0f}k param., {m_info['gops']:.2f} GOPS, "
        f"ONNX {o_info['onnx_size_kb']:.0f} KB, ORT PC 2T = {o_info['ort_pc_2t_mean_ms']:.2f} ms) — Bezwyciekowa walidacja",
        fontsize=10.3, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_SUMMARY, dpi=220)
    plt.close(fig)
    print(f"Zapisano: {OUT_SUMMARY}")


def plot_qualitative(rep: dict) -> None:
    thr = float(rep["protocol_a_blind_holdout_9"]["thr_tuned_on_dev10_val"])
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    # Wybierz 4 reprezentatywne niewidziane sekwencje z Blind Hold-Out (różne reżimy ruchu i rozmiary obiektów)
    picks: List[Tuple[str, str]] = [
        ("scene13_dyn_test_03_000000", "scene13_03 (6-DoF Hold-Out)"),
        ("scene14_dyn_test_02_000000", "scene14_02 (statyczna Hold-Out)"),
        ("scene15_dyn_test_01_000000", "scene15_01 (6-DoF Hold-Out)"),
        ("scene15_dyn_test_03_000000", "scene15_03 (6-DoF Hold-Out)"),
    ]

    fig, axes = plt.subplots(len(picks), 4, figsize=(13.6, 9.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    col_titles = [
        "1. Wejście fizyczne (D_pol + M2)",
        "2. Bazowy 0 NN (M1+M2+M3 CPU)",
        f"3. PI-RefineNet QAT-INT8 (thr={thr:.2f})",
        "4. Ground Truth (Vicon AllMov)",
    ]

    for row, (seq_name, title) in enumerate(picks):
        z = np.load(CACHE_DIR / f"{seq_name}.npz")
        X = z["X"].astype(np.float32)
        Y = z["Y_all"] > 0.5
        M3 = z["m3_base"] > 0

        # Wybierz klatkę z wyraźnym obiektem GT (blisko 65. percentyla pola GT)
        areas = Y.sum(axis=(1, 2))
        pos_idx = np.where(areas >= 120)[0]
        if len(pos_idx) == 0:
            pos_idx = np.where(areas > 0)[0]
        idx = int(pos_idx[len(pos_idx) // 2]) if len(pos_idx) else 0

        x_i = X[idx]
        prob = sess.run(["imo_prob"], {"physics_features": x_i[None, ...]})[0][0, 0]
        pred = _filter_cc(prob >= thr, min_cells=8)
        gt = Y[idx]
        m3 = M3[idx]

        iou_b = float((m3 & gt).sum()) / max(int((m3 | gt).sum()), 1)
        iou_q = float((pred & gt).sum()) / max(int((pred | gt).sum()), 1)

        # Panel 1: D_pol_max (R), log_S (G), M2 mask (B)
        rgb_in = np.stack([
            np.clip(x_i[1], 0, 1),
            np.clip(x_i[2] * 0.75, 0, 1),
            np.clip(x_i[8] * 0.9, 0, 1),
        ], axis=-1)

        def _overlay(mask: np.ndarray, color_rgb: Tuple[float, float, float]) -> np.ndarray:
            bg = np.repeat(np.clip(x_i[2] * 0.65, 0, 1)[..., None], 3, axis=-1)
            out = bg.copy()
            # Prawdziwe pozytywy (zielony), FP (czerwony), FN (niebieski kontur)
            tp = mask & gt
            fp = mask & (~gt)
            fn = (~mask) & gt
            out[fn] = np.array([0.22, 0.45, 0.90]) * 0.55 + bg[fn] * 0.45
            out[fp] = np.array([0.92, 0.22, 0.22])
            out[tp] = np.array(color_rgb)
            return out

        axes[row, 0].imshow(rgb_in)
        axes[row, 1].imshow(_overlay(m3, (0.10, 0.75, 0.45)))
        axes[row, 2].imshow(_overlay(pred, (0.06, 0.80, 0.48)))
        axes[row, 3].imshow(gt, cmap="viridis", vmin=0, vmax=1)

        axes[row, 0].set_ylabel(title, fontsize=8.3, fontweight="bold", color="#0F172A")
        axes[row, 1].set_xlabel(f"cell-mIoU = {iou_b*100:.1f}%", fontsize=7.8, fontweight="bold", color="#475569")
        axes[row, 2].set_xlabel(f"cell-mIoU = {iou_q*100:.1f}% ({(iou_q-iou_b)*100:+.1f} pp)",
                                fontsize=7.8, fontweight="bold", color="#047857" if iou_q >= iou_b else "#DC2626")

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=8.8, fontweight="bold", color="#0F172A", pad=6)

    fig.suptitle(
        "Wizualizacja jakościowa na niewidzianym zbiorze Blind Hold-Out (zielony=TP, czerwony=FP, niebieski=FN)",
        fontsize=10.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.955])
    fig.savefig(OUT_QUAL, dpi=200)
    plt.close(fig)
    print(f"Zapisano: {OUT_QUAL}")


def main() -> None:
    with EVAL_JSON.open("r", encoding="utf-8") as f:
        rep = json.load(f)
    plot_summary(rep)
    plot_qualitative(rep)


if __name__ == "__main__":
    main()
