#!/usr/bin/env python3
"""Generuje wykres porównawczy Opcji B: HUA-5 (5 sekwencji EVIMO2v2) — klasyczne CPU vs sieć GPU Hua '25.

Czyta bezpośrednio `results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json`
(surowy protokół event-level fIoU d=0, v>0,05 — bez dylatacji i bez pasa wykluczenia)
i zestawia per sekwencja z wynikami Hua, Yuan & Fermüller (arXiv:2507.14500, 2025, GPU VecKM Flow).

Zapisuje: `results/v2_epipolar_foe/sota_eval/hua5_comparison.png` (300 DPI).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
IN_JSON = REPO / "results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json"
OUT_PNG = REPO / "results/v2_epipolar_foe/sota_eval/hua5_comparison.png"

# Wyniki per sekwencja z publikacji Hua, Yuan & Fermüller (arXiv:2507.14500, 2025)
HUA_ORDER = [
    ("scene13_00", "13-00\n(ZUPT)",  82.2),
    ("scene14_05", "14-05\n(Rot.)",  75.7),
    ("scene14_04", "14-04\n(Rot.)",  73.4),
    ("scene14_03", "14-03\n(6-DoF)", 79.6),
    ("scene13_05", "13-05\n(6-DoF)", 76.2),
]


def main() -> None:
    data = json.loads(IN_JSON.read_text())
    by_short = {r["short"]: r["methods"] for r in data["per_sequence"]}
    agg_h5 = data["aggregates"]["HUA_5"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, ax = plt.subplots(figsize=(12.2, 3.70), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    labels = [lbl for _, lbl, _ in HUA_ORDER] + ["Średnia\nHUA-5"]
    x = np.arange(len(labels), dtype=float)
    x[-1] += 0.28  # subtelny odstęp przed kolumną średniej

    def get_vals(mk: str):
        seq_v = [by_short[s][mk]["metrics"]["fiou_raw"] * 100.0 for s, _, _ in HUA_ORDER]
        return seq_v + [agg_h5[mk]["fiou_raw"] * 100.0]

    hua_vals = [v for _, _, v in HUA_ORDER] + [float(np.mean([v for _, _, v in HUA_ORDER]))]

    def _pl(val: float, dec: int = 1) -> str:
        return f"{val:.{dec}f}".replace(".", ",")

    ems_s = agg_h5["emsgc_unsupervised"]["mean_ms"] / 1000.0
    series = [
        (f"VCMax-IMU (CPU, {_pl(agg_h5['vcmax_imu']['mean_ms'])} ms)",        get_vals("vcmax_imu"),          "#D97706", None),
        (f"EMSGC unsup (CPU, {_pl(ems_s)} s)",                               get_vals("emsgc_unsupervised"), "#DC2626", None),
        (f"Ours adapt (CPU, {_pl(agg_h5['ours_adaptive_tau03']['mean_ms'])} ms, 0 NN)", get_vals("ours_adaptive_tau03"), "#1D4ED8", None),
        (f"EMSGC oracle ID (CPU, {_pl(ems_s)} s)",                           get_vals("emsgc_oracle_match"), "#7C3AED", None),
        ("Hua '25 (GPU VecKM Flow, brak RT)",                                hua_vals,                       "#64748B", "///"),
    ]

    n_s = len(series)
    bw = 0.155
    offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * bw

    # Strefa średniego pasma metod klasycznych (25.9% - 39.7%) jako delikatne tło referencyjne
    ax.axhspan(25.9, 39.7, color="#DBEAFE", alpha=0.35, zorder=0)
    ax.axhline(39.7, color="#3B82F6", linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax.axhline(77.4, color="#475569", linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)

    # Pionowy separator przed średnią
    ax.axvline(4.64, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)

    for si, (lbl, vals, col, hatch) in enumerate(series):
        is_ours = (si == 2)
        is_hua = (si == 4)
        bars = ax.bar(
            x + offsets[si], vals, width=bw * 0.92, label=lbl,
            color=col, edgecolor="white" if not is_hua else "#1E293B",
            linewidth=0.7 if not is_hua else 0.85,
            hatch=hatch, alpha=0.92 if not is_hua else 0.78,
            zorder=3,
        )
        for bi, (b, v) in enumerate(zip(bars, vals)):
            ax.text(
                b.get_x() + b.get_width() / 2.0, v + 1.3, f"{v:.1f}",
                ha="center", va="bottom",
                fontsize=7.3 if (is_ours or is_hua or bi == 5) else 6.8,
                fontweight="bold" if (is_ours or is_hua or bi == 5) else "normal",
                color="#1D4ED8" if is_ours else ("#0F172A" if is_hua else "#334155"),
            )

    # Czytelne etykiety obu reżimów w 100% wolnym górnym pasie (zero zakrywania słupków!)
    ax.text(
        2.62, 91.5,
        "Pasmo wszystkich metod klasycznych bez NN/GPU: śr. 25,9–39,7%  →  luka do 77,4% to koszt braku sieci GPU VecKM Flow",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
        zorder=6,
    )
    ax.text(
        0.55, 84.3, "Linia przerywana: średnia Hua et al. (arXiv:2507.14500) = 77,4% (GPU VecKM Flow)",
        ha="left", va="center", fontsize=7.6, style="italic", color="#334155",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 99.5)
    ax.set_xlim(-0.55, 5.85)
    ax.set_ylabel("Surowe fIoU [%] (d=0, v>0,05 — zero dylatacji)", fontsize=8.7, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Zestawienie 1:1 na 5 sekwencjach EVIMO2v2 (HUA-5): Klasyczne algorytmy CPU (0 NN) vs Sieć GPU Hua '25",
        fontsize=10.2, fontweight="bold", color="#0F172A", pad=26,
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.55, color="#94A3B8")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005),
        ncol=5, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        handlelength=1.4, columnspacing=1.0,
    )
    ax.tick_params(colors="#334155", labelsize=8.4)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.835, bottom=0.145)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
