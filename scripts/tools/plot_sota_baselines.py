#!/usr/bin/env python3
"""Generuje 2-panelowy wykres porównawczy SOTA na EVIMO2v2 (do prezentacji i pracy mgr).

Czyta bezpośrednio `results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json`
i zapisuje `results/v2_epipolar_foe/sota_eval/sota_baselines_summary.png` (300 DPI):
  - Panel A: Wykres Pareto — Czas obliczeń CPU [ms/okno, skala log] vs F1 [%] (MOVING 7),
             z wyraźną granicą czasu rzeczywistego 40 ms (1× RT).
  - Panel B: Zestawienie jakości fIoU (d=6, excl) w 3 kategoriach (STATIC 3, MOVING 7, HUA-5).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
IN_JSON = REPO / "results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json"
OUT_PNG = REPO / "results/v2_epipolar_foe/sota_eval/sota_baselines_summary.png"


def main() -> None:
    data = json.loads(IN_JSON.read_text())
    agg = data["aggregates"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 3.65), dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.22},
    )
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: Pareto Czas CPU [ms, log] vs F1 [%] na MOVING 7 (70 okien)
    # =========================================================================
    ax1.set_facecolor("#F8FAFC")
    m7 = agg["MOVING_7"]

    # Strefa Real-Time (<= 40 ms)
    ax1.axvspan(3.0, 40.0, color="#ECFDF5", alpha=0.88, zorder=0)
    ax1.axvline(40.0, color="#059669", linestyle="--", linewidth=1.5, zorder=2)
    ax1.text(
        34.0, 15.2, "Strefa Real-Time\n(≤ 40 ms)",
        color="#047857", fontsize=8.0, fontweight="bold", ha="right", va="bottom",
    )
    ax1.text(
        52.0, 18.8, "Offline (> 1× RT)",
        color="#991B1B", fontsize=8.0, style="italic", ha="left", va="bottom",
    )

    def _pl(val: float, dec: int = 1) -> str:
        return f"{val:.{dec}f}".replace(".", ",")

    ems_s = m7["emsgc_unsupervised"]["mean_ms"] / 1000.0
    sp_fix = int(round(m7["emsgc_unsupervised"]["mean_ms"] / m7["ours_fixed_tau03"]["mean_ms"] / 10.0) * 10)
    sp_adp = int(round(m7["emsgc_unsupervised"]["mean_ms"] / m7["ours_adaptive_tau03"]["mean_ms"] / 10.0) * 10)

    # Jawne, precyzyjne pozycje etykiet (100% dynamiczne z JSON, zero nakładania)
    specs = [
        ("ours_adaptive_tau03", f"Ours adapt*\n({_pl(m7['ours_adaptive_tau03']['mean_ms'])} ms | {_pl(m7['ours_adaptive_tau03']['f1']*100)}%)", "#059669", "*", 175, (4.3, 66.8), "left"),
        ("ours_fixed_tau03",    f"Ours fix τ=0,30\n({_pl(m7['ours_fixed_tau03']['mean_ms'])} ms | {_pl(m7['ours_fixed_tau03']['f1']*100)}%)", "#1D4ED8", "o", 110, (120.0, 66.5), "left"),
        ("ours_fixed_tau05",    f"Ours fix τ=0,50\n({_pl(m7['ours_fixed_tau05']['mean_ms'])} ms | FPR {_pl(m7['ours_fixed_tau05']['fpr']*100, 2)}%)", "#0284C7", "s", 85, (3.85, 46.2), "left"),
        ("vcmax_imu",           f"VCMax-IMU\n({_pl(m7['vcmax_imu']['mean_ms'])} ms | {_pl(m7['vcmax_imu']['f1']*100)}%)", "#D97706", "^", 100, (14.5, 35.8), "center"),
        ("vcmax_cmax",          f"VCMax-CMax\n({int(round(m7['vcmax_cmax']['mean_ms']))} ms | {_pl(m7['vcmax_cmax']['f1']*100)}%)", "#EA580C", "D", 92, (381.0, 35.2), "center"),
        ("emsgc_unsupervised",  f"EMSGC unsup\n({_pl(ems_s)} s | {_pl(m7['emsgc_unsupervised']['f1']*100)}%)", "#DC2626", "v", 100, (11500.0, 31.0), "center"),
        ("emsgc_oracle_match",  f"EMSGC oracle\n({_pl(ems_s)} s | {_pl(m7['emsgc_oracle_match']['f1']*100)}%)", "#7C3AED", "P", 112, (11500.0, 52.8), "center"),
    ]

    for key, label, col, mk, sz, (tx, ty), ha in specs:
        ms = m7[key]["mean_ms"]
        f1 = m7[key]["f1"] * 100.0
        ax1.scatter(ms, f1, s=sz, c=col, marker=mk, edgecolors="white", linewidths=1.0, zorder=5)
        ax1.annotate(
            label, xy=(ms, f1), xytext=(tx, ty), textcoords="data",
            fontsize=7.7, fontweight="bold" if key.startswith("ours") else "normal",
            color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    # Adnotacja przyspieszenia (w czystym wolnym pasie y ~ 58.5)
    ax1.annotate(
        "", xy=(25000.0, 58.5), xytext=(65.0, 58.5),
        arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.1, ls=":"),
        zorder=4,
    )
    ax1.text(
        1300.0, 58.5, f"~{sp_fix:,}× szybciej (fixed) / ~{sp_adp:,}× (adapt)".replace(",", " "),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
        zorder=7,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(3.5, 58000)
    ax1.set_ylim(14.0, 72.5)
    ax1.set_xlabel("Średni czas obliczeń CPU [ms / okno] — skala logarytmiczna (i5-13500H)", fontsize=8.6, color="#1E293B", fontweight="bold")
    ax1.set_ylabel("Miara F1 [%] (MOVING 7, d=6)", fontsize=8.6, color="#1E293B", fontweight="bold")
    ax1.set_title("A. Kompromis Jakość ↔ Czas rzeczywisty (MOVING 7)", fontsize=10.1, fontweight="bold", color="#0F172A", pad=7)
    ax1.grid(True, which="major", linestyle=":", alpha=0.55, color="#94A3B8")
    ax1.tick_params(colors="#334155", labelsize=8.3)
    ax1.text(
        0.985, 0.03, "* Ours adapt 15–40 ms: wynik kontrolny dla pełnego odcinka 2,4 s",
        transform=ax1.transAxes, fontsize=7.0, color="#475569", style="italic", ha="right",
    )

    # =========================================================================
    # PANEL B: Słupki fIoU (d=6, excl) dla STATIC 3, MOVING 7 i HUA-5
    # =========================================================================
    ax2.set_facecolor("#F8FAFC")
    groups = [("STATIC 3\n(ZUPT)", "STATIC_3"), ("MOVING 7\n(ruch kamery)", "MOVING_7"), ("HUA-5\n(EVIMO2v2)", "HUA_5")]
    bar_methods = [
        ("ours_fixed_tau03",   "Ours fix (τ=0,30)", "#1D4ED8"),
        ("emsgc_unsupervised", "EMSGC (unsup)",     "#DC2626"),
        ("emsgc_oracle_match", "EMSGC (oracle ID)", "#7C3AED"),
        ("vcmax_cmax",         "VCMax-CMax",        "#EA580C"),
        ("vcmax_imu",          "VCMax-IMU",         "#D97706"),
    ]
    x = np.arange(len(groups))
    n_m = len(bar_methods)
    bw = 0.155
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bw

    for mi, (mk, lbl, col) in enumerate(bar_methods):
        vals = [agg[gkey][mk]["fiou"] * 100.0 for _, gkey in groups]
        bars = ax2.bar(
            x + offsets[mi], vals, width=bw * 0.92, label=lbl,
            color=col, edgecolor="white", linewidth=0.6, zorder=3,
        )
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold" if mi == 0 else "normal",
                color="#1E293B", rotation=90 if v > 65 else 0,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.6, fontweight="bold", color="#0F172A")
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("fIoU [%] (protokół d=6, excl)", fontsize=8.6, color="#1E293B", fontweight="bold")
    ax2.set_title("B. Porównanie fIoU wg kategorii (te same 100 okien)", fontsize=10.1, fontweight="bold", color="#0F172A", pad=7)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55, color="#94A3B8")
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2)
    ax2.tick_params(colors="#334155", labelsize=8.3)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.89, bottom=0.17)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
