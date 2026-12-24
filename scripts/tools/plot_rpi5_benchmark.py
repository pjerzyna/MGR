#!/usr/bin/env python3
"""Generuje dwupanelowy wykres benchmarku na fizycznym Raspberry Pi 5 (ARM64 Cortex-A76, 640x480 VGA).

Dane pochodzą bezpośrednio z pomiarów pełnych sekwencji EVIMO2v2 po 4 ulepszeniach SOTA
(Skog MV+ARE + Benosman OLS/R^2 + Yuan L2-SVM + Ray-Space KF; --max-windows 0, 882 okna,
69,21 mln zdarzeń, -DEVIMO2_NATIVE_ARCH=ON, 1T/2T/3T/4T, 45,0->54,3°C, throttled=0x0, 1T==2T==4T).
Zapisuje: results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT_PNG = REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hardware_benchmark.png"


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    seqs = [
        "scene13_00\n(78 ok., 5,0M)",
        "scene14_03\n(244 ok., 16,4M)",
        "scene13_05\n(133 ok., 10,9M)",
        "scene13_01\n(427 ok., 36,9M)",
    ]

    # Zmierzone średnie czasy per okno [ms] — pełne sekwencje na fizycznym Raspberry Pi 5 (po 4 ulepszeniach SOTA)
    t_1t = np.array([19.34, 19.54, 21.18, 21.73])
    t_2t = np.array([13.12, 12.94, 14.27, 14.22])
    t_3t = np.array([13.38, 12.81, 14.10, 14.05])
    t_4t = np.array([11.51, 11.17, 12.24, 12.13])
    p95_4t = np.array([13.50, 13.98, 14.61, 14.08])
    rt_4t = [1.74, 1.99, 1.34, 1.24]
    mev_4t = [5.59, 6.02, 6.67, 7.13]
    ok_pct_4t = [100.0, 99.6, 97.7, 100.0]

    # Rozbicie 4T per etap [ms] (pełne sekwencje na fizycznym RPi 5)
    undist_4t = np.array([1.55, 1.58, 1.91, 2.09])
    warp_4t   = np.array([0.57, 0.59, 0.71, 0.77])
    detect_4t = np.array([5.54, 5.36, 5.43, 5.46])
    epi_4t    = np.array([1.75, 2.47, 2.95, 2.67])
    track_4t  = np.array([2.10, 1.16, 1.24, 1.15])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.30), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    x = np.arange(len(seqs))
    w = 0.195

    # --- Panel A: Skalowanie 1T / 2T / 3T / 4T + p95 + próg RT 15 ms ---
    b1 = ax1.bar(x - 1.5 * w, t_1t, width=w, color="#94A3B8", edgecolor="#64748B", linewidth=0.7, label="1T")
    b2 = ax1.bar(x - 0.5 * w, t_2t, width=w, color="#3B82F6", edgecolor="#1D4ED8", linewidth=0.7, label="2T")
    b3 = ax1.bar(x + 0.5 * w, t_3t, width=w, color="#8B5CF6", edgecolor="#6D28D9", linewidth=0.7, label="3T")
    b4 = ax1.bar(x + 1.5 * w, t_4t, width=w, color="#059669", edgecolor="#047857", linewidth=0.8, label="4T")

    # Marker p95 dla 4T
    ax1.scatter(x + 1.5 * w, p95_4t, color="#DC2626", marker="D", s=32, zorder=6, label="4T: 95. percentyl (p95)")
    for xi, t4, p95 in zip(x, t_4t, p95_4t):
        ax1.plot([xi + 1.5 * w, xi + 1.5 * w], [t4, p95], color="#DC2626", linewidth=1.1, linestyle="-", zorder=5)

    # Linia budżetu dt_min = 15 ms (najkrótsze okno 67 FPS)
    ax1.axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.45, zorder=4,
                label="Budżet dt_min = 15,0 ms (67 FPS)")

    # Etykiety wartości
    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#475569")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h - 0.70, f"{h:.1f}",
                 ha="center", va="top", fontsize=6.7, fontweight="bold", color="#FFFFFF")
    for rect in b3:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h - 0.70, f"{h:.1f}",
                 ha="center", va="top", fontsize=6.7, fontweight="bold", color="#FFFFFF")
    for idx_b, (rect, rt, mev, okp) in enumerate(zip(b4, rt_4t, mev_4t, ok_pct_4t)):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h - 0.70, f"{h:.1f}",
                 ha="center", va="top", fontsize=6.8, fontweight="bold", color="#FFFFFF")
        badge_y = max(15.75, p95_4t[idx_b] + 1.15)
        ax1.text(rect.get_x() + rect.get_width() / 2, badge_y,
                 f"{rt:.2f}× RT\n{mev:.2f} Mev/s\n{okp:.1f}% ≤w",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec="#10B981", lw=0.65), zorder=7)

    ax1.set_xticks(x)
    ax1.set_xticklabels(seqs, fontsize=8.4)
    ax1.set_ylabel("Czas przetwarzania okna [ms] (mniej = lepiej)", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax1.set_title("A. Skalowanie 1T → 2T → 3T → 4T na fizycznym Raspberry Pi 5 (VGA)",
                  fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_ylim(0, 31.2)
    ax1.grid(axis="y", zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=2)

    # --- Panel B: Rozbicie etapów 4T na RPi 5 ---
    w2 = 0.50
    c_undist = "#0284C7"
    c_warp   = "#38BDF8"
    c_det    = "#F59E0B"
    c_epi    = "#10B981"
    c_track  = "#7C3AED"

    b_u = ax2.bar(x, undist_4t, width=w2, color=c_undist, label="Undistort (LUT 16 B)")
    b_w = ax2.bar(x, warp_4t,   width=w2, bottom=undist_4t, color=c_warp, label="Warp SO(3) (Rodrigues)")
    bot_d = undist_4t + warp_4t
    b_d = ax2.bar(x, detect_4t, width=w2, bottom=bot_d, color=c_det, label="Moduł I (L1 double_box_blur + cell_mask)")
    bot_e = bot_d + detect_4t
    b_e = ax2.bar(x, epi_4t,    width=w2, bottom=bot_e, color=c_epi, label="Moduł II (SAE + Benosman OLS + Yuan L2-SVM)")
    bot_t = bot_e + epi_4t
    b_t = ax2.bar(x, track_4t,  width=w2, bottom=bot_t, color=c_track, label="Moduł III (Ray-Space DVS-SORT + refine ROI)")

    ax2.axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.35, zorder=4)
    ax2.text(3.38, 15.25, "15,0 ms (dt_min)", color="#DC2626", fontsize=7.9, fontweight="bold", ha="right", va="bottom")

    for i in range(len(seqs)):
        tot = t_4t[i]
        ax2.text(x[i], tot + 0.35, f"{tot:.2f} ms", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#0F172A")
        ax2.text(x[i], bot_d[i] + detect_4t[i] / 2, f"{detect_4t[i]:.1f}", ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color="#FFFFFF")
        ax2.text(x[i], bot_e[i] + epi_4t[i] / 2, f"{epi_4t[i]:.1f}", ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color="#FFFFFF")

    ax2.set_xticks(x)
    ax2.set_xticklabels(seqs, fontsize=8.4)
    ax2.set_ylabel("Udział etapów w 4T [ms/okno]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax2.set_title("B. Profil czasowy potoku 4T (łącznie: 882 okna, 69,21 mln zdarzeń)",
                  fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylim(0, 18.8)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.suptitle(
        "Fizyczne Raspberry Pi 5 (4× ARM Cortex-A76 2,4 GHz, C++17 STL) — 4T: 1,50× RT (99,5% ≤ wlen; 100% na s13_01) • 2T/3T: 1,28–1,30× RT • 54,3°C • 0x0",
        fontsize=8.9, fontweight="bold", color="#1E293B", y=0.995,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Zapisano wykres: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
