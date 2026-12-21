#!/usr/bin/env python3
"""Generuje wykresy weryfikacji HIL (Real-Time Dataset Replay 1.0x RT) na fizycznym Raspberry Pi 5.

Wejście:
    results/v2_epipolar_foe/sota_eval/rpi5_hil_summary.json

Wyjścia:
    1. results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png
       Czteropanelowe zestawienie profili VGA (640x480) vs Prophesee GenX320 (320x320):
         A. Czas obliczeń (śr., p95) oraz Latencja End-to-End (p50, p95) [ms] vs budżet 15 ms
         B. Pobór mocy elektrycznej PMIC SoC [W] (Idle 1,63 W + ΔW, temp. max, throttled=0x0)
         C. Obciążenie CPU [% całego SoC] vs czysta pamięć sterty RAM (RssAnon [MB])
         D. Wpływ poprawki sprzętowej std::vector -> std::deque na VGA 2T (scene13_01)
    2. results/v2_epipolar_foe/sota_eval/rpi5_hil_timeseries.png
       Zsynchronizowane szeregi czasowe telemetrii 2 Hz na scene13_01 (do 20 s, 1.0x RT):
         CPU%(t), RssAnon(t) [MB], PMIC(t) [W] oraz Temp(t) [°C].
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
IN_JSON = REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hil_summary.json"
OUT_PROFILES = REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hil_profiles.png"
OUT_TIMESERIES = REPO / "results/v2_epipolar_foe/sota_eval/rpi5_hil_timeseries.png"


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })


def plot_profiles(data: dict) -> None:
    idle_w = float(data["idle_pmic_w"])
    cases = data["cases"]

    order = [
        ("vga_s13_01_2t",           "VGA 2T\ns13_01\n(5,73M)",     "#64748B"),
        ("vga_s13_01_4t",           "VGA 4T\ns13_01\n(5,73M)",     "#3B82F6"),
        ("vga_s14_03_4t",           "VGA 4T\ns14_03\n(2,87M)",     "#0284C7"),
        ("genx320_scale_s13_01_2t", "GenX320*\n2T Stres\n(5,73M)", "#F59E0B"),
        ("genx320_crop_s13_01_1t",  "GenX320\n1T s13_01\n(2,14M)", "#8B5CF6"),
        ("genx320_crop_s13_01_2t",  "GenX320\n2T s13_01\n(2,14M)", "#059669"),
        ("genx320_crop_s14_03_2t",  "GenX320\n2T s14_03\n(1,17M)", "#10B981"),
    ]

    labels = [lbl for _, lbl, _ in order]
    colors = [col for _, _, col in order]
    x = np.arange(len(order))

    comp_mean = np.array([cases[k]["hil"]["compute_ms"]["mean"] for k, _, _ in order])
    comp_p95  = np.array([cases[k]["hil"]["compute_ms"]["p95"]  for k, _, _ in order])
    e2e_p50   = np.array([cases[k]["hil"]["e2e_ms"]["p50"]      for k, _, _ in order])
    e2e_p95   = np.array([cases[k]["hil"]["e2e_ms"]["p95"]      for k, _, _ in order])
    ok_pct    = np.array([cases[k]["hil"]["within_wlen_pct_ss"] for k, _, _ in order])
    drops     = np.array([cases[k]["hil"]["health"]["events_dropped"] for k, _, _ in order])

    pmic_mean = np.array([cases[k]["telemetry"]["pmic_w"]["mean"] for k, _, _ in order])
    temp_max  = np.array([cases[k]["telemetry"]["temp_c"]["max"]  for k, _, _ in order])
    cpu_soc   = np.array([cases[k]["hil"]["cpu"]["pct_soc"]       for k, _, _ in order])
    heap_mb   = np.array([cases[k]["hil"]["memory_mb"]["peak_rss_anon"] for k, _, _ in order])

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: Compute vs End-to-End latency [ms]
    # =========================================================================
    w = 0.36
    b_comp = axA.bar(x - w / 2, comp_mean, width=w, color="#059669", edgecolor="#047857",
                     linewidth=0.8, label="Compute śr. [ms]", zorder=3)
    b_e2e  = axA.bar(x + w / 2, e2e_p50,   width=w, color="#3B82F6", edgecolor="#1D4ED8",
                     linewidth=0.8, label="End-to-End mediana p50 [ms]", zorder=3)

    # Markery p95
    axA.scatter(x - w / 2, comp_p95, color="#065F46", marker="D", s=24, zorder=6, label="Compute p95")
    axA.scatter(x + w / 2, e2e_p95,  color="#DC2626", marker="^", s=28, zorder=6, label="End-to-End p95")
    for xi, cm, cp, em, ep in zip(x, comp_mean, comp_p95, e2e_p50, e2e_p95):
        axA.plot([xi - w / 2, xi - w / 2], [cm, cp], color="#065F46", lw=1.0, zorder=5)
        axA.plot([xi + w / 2, xi + w / 2], [em, ep], color="#DC2626", lw=1.0, zorder=5)

    axA.axhline(15.0, color="#DC2626", linestyle="--", lw=1.35, zorder=4,
                label="Budżet dt_min = 15,0 ms (67 FPS)")

    for xi, cm, cp, em, ep, okp, dr in zip(x, comp_mean, comp_p95, e2e_p50, e2e_p95, ok_pct, drops):
        y_cm = cp + 1.6 if cp > 13.0 else max(cp + 1.4, cm + 2.5)
        y_em = ep + 1.6 if ep > 13.0 else max(ep + 1.2, em + 2.4)
        # Unikaj nachodzenia małych etykiet na czerwoną linię 15,0 ms
        if 12.5 <= y_cm <= 16.0:
            y_cm = 16.4
        if 11.0 <= y_em <= 16.0:
            y_em = 16.4
        axA.text(xi - w / 2, y_cm, f"{cm:.1f}", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color="#065F46")
        axA.text(xi + w / 2, y_em, f"{em:.1f}", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color="#1D4ED8")
        badge_col = "#047857" if (okp >= 99.9 and dr == 0) else ("#0369A1" if dr == 0 else "#B45309")
        badge_bg  = "#ECFDF5" if (okp >= 99.9 and dr == 0) else ("#F0F9FF" if dr == 0 else "#FFFBEB")
        badge_ec  = "#10B981" if (okp >= 99.9 and dr == 0) else ("#38BDF8" if dr == 0 else "#F59E0B")
        tag = f"{okp:.0f}% ≤w\n0 drop" if dr == 0 else f"{okp:.0f}% ≤w\n{dr/1e6:.1f}M dr"
        y_badge = max(y_cm, y_em) + 6.8
        axA.text(xi, y_badge, tag, ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                 color=badge_col,
                 bbox=dict(boxstyle="round,pad=0.14", fc=badge_bg, ec=badge_ec, lw=0.65), zorder=7)

    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=7.5)
    axA.set_ylabel("Czas / Latencja [ms] (mniej = lepiej)", fontsize=8.8, fontweight="bold", color="#0F172A")
    axA.set_title("A. Czas obliczeń i latencja End-to-End w strumieniu HIL 1.0× RT",
                  fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    axA.set_ylim(0, 118)
    axA.grid(axis="y", zorder=0)
    axA.set_axisbelow(True)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=2)

    # =========================================================================
    # Panel B: PMIC Power [W] (Idle + Dynamic ΔW) + Temp_max
    # =========================================================================
    w_p = 0.54
    idle_arr = np.full(len(order), idle_w)
    dyn_w = np.maximum(0.0, pmic_mean - idle_w)

    axB.bar(x, idle_arr, width=w_p, color="#CBD5E1", edgecolor="#94A3B8", lw=0.8,
            label=f"Spoczynek PMIC SoC (Idle = {idle_w:.2f} W)", zorder=3)
    axB.bar(x, dyn_w, width=w_p, bottom=idle_arr, color=colors, edgecolor="#334155", lw=0.75,
            label="Dynamiczny przyrost mocy algorytmu (ΔW)", zorder=3)
    axB.axhline(idle_w, color="#475569", linestyle=":", lw=1.2, zorder=4)

    for xi, tot, dw, tmax in zip(x, pmic_mean, dyn_w, temp_max):
        axB.text(xi, tot + 0.12, f"{tot:.2f} W\n(+{dw:.2f} W)\n{tmax:.1f}°C",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")

    axB.set_xticks(x)
    axB.set_xticklabels(labels, fontsize=7.5)
    axB.set_ylabel("Średnia moc SoC PMIC [W] (vcgencmd)", fontsize=8.8, fontweight="bold", color="#0F172A")
    axB.set_title("B. Pobór mocy elektrycznej PMIC SoC i szczytowa temp. (throttled = 0x0)",
                  fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    axB.set_ylim(0, 6.05)
    axB.grid(axis="y", zorder=0)
    axB.set_axisbelow(True)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel C: CPU% całego SoC (4 rdzenie) vs Czysta sterta RAM RssAnon [MB]
    # =========================================================================
    w_c = 0.36
    b_cpu = axC.bar(x - w_c / 2, cpu_soc, width=w_c, color="#7C3AED", edgecolor="#5B21B6",
                    lw=0.8, label="Obciążenie CPU [% całego SoC, 4 rdzenie]", zorder=3)
    axC2 = axC.twinx()
    b_ram = axC2.bar(x + w_c / 2, heap_mb, width=w_c, color="#0EA5E9", edgecolor="#0369A1",
                     lw=0.8, alpha=0.88, label="Szczytowa sterta RAM RssAnon [MB]", zorder=3)

    for xi, c_val in zip(x, cpu_soc):
        axC.text(xi - w_c / 2, c_val + 1.6, f"{c_val:.1f}%", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color="#5B21B6")
    for xi, r_val in zip(x, heap_mb):
        axC2.text(xi + w_c / 2, r_val + 0.9, f"{r_val:.1f}", ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color="#0369A1")

    axC.axhline(50.0, color="#94A3B8", linestyle="--", lw=1.0, zorder=2)
    axC.text(3.85, 52.0, "50% SoC (2 wolne rdzenie)", ha="center", va="bottom",
             fontsize=6.9, color="#475569", style="italic",
             bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.88), zorder=6)

    axC.set_xticks(x)
    axC.set_xticklabels(labels, fontsize=7.5)
    axC.set_ylabel("Obciążenie CPU [% całego SoC]", fontsize=8.8, fontweight="bold", color="#5B21B6")
    axC2.set_ylabel("Czysta sterta RAM RssAnon [MB]", fontsize=8.8, fontweight="bold", color="#0369A1")
    axC.set_title("C. Zapas rdzeni CPU i niski ślad pamięciowy RAM (bez mmap .npy)",
                  fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    axC.set_ylim(0, 98)
    axC2.set_ylim(0, 49)
    axC.grid(axis="y", zorder=0)
    axC.set_axisbelow(True)
    axC.spines["top"].set_visible(False)
    axC2.spines["top"].set_visible(False)

    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0,
               frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel D: Przed vs Po poprawce sprzętowej std::vector -> std::deque (VGA 2T s13_01)
    # =========================================================================
    metrics_d = [
        "Compute śr.\n[ms]",
        "Compute p95\n[ms]",
        "Latencja E2E\np50 [ms / 10]",
        "CPU rdzeni\n[% / 10]",
        "Dropy zdarzeń\n[% strumienia]",
    ]
    # Wartości zmierzone na fizycznym RPi 5 przed (std::vector + memmove 3.9 GB/s) vs po (std::deque)
    before_d = np.array([31.06, 35.92, 31.88, 26.79, 53.59])
    after_d  = np.array([
        cases["vga_s13_01_2t"]["hil"]["compute_ms"]["mean"],
        cases["vga_s13_01_2t"]["hil"]["compute_ms"]["p95"],
        cases["vga_s13_01_2t"]["hil"]["e2e_ms"]["p50"] / 10.0,
        cases["vga_s13_01_2t"]["hil"]["cpu"]["pct_cores"] / 10.0,
        100.0 * cases["vga_s13_01_2t"]["hil"]["health"]["events_dropped"]
        / cases["vga_s13_01_2t"]["hil"]["pushed_events"],
    ])
    raw_before = ["31,1 ms", "35,9 ms", "318,8 ms", "267,9%", "53,6%"]
    raw_after  = [
        f"{after_d[0]:.1f} ms",
        f"{after_d[1]:.1f} ms",
        f"{after_d[2]*10:.1f} ms",
        f"{after_d[3]*10:.1f}%",
        f"{after_d[4]:.2f}%",
    ]
    gains = ["2,11×", "2,07×", "4,34×", "−70 pp", "16,9×"]

    xd = np.arange(len(metrics_d))
    wd = 0.35
    axD.bar(xd - wd / 2, before_d, width=wd, color="#EF4444", edgecolor="#B91C1C",
            alpha=0.85, lw=0.8, label="Przed: std::vector + compact (memmove 3,9 GB/s)", zorder=3)
    axD.bar(xd + wd / 2, after_d,  width=wd, color="#10B981", edgecolor="#047857",
            lw=0.8, label="Po: std::deque FIFO (O(k), zero memmove)", zorder=3)

    for xi, bv, av, rb, ra, gn in zip(xd, before_d, after_d, raw_before, raw_after, gains):
        axD.text(xi - wd / 2, bv + 1.0, rb, ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color="#991B1B")
        axD.text(xi + wd / 2, av + 1.0, ra, ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color="#065F46")
        axD.text(xi, max(bv, av) + 6.5, gn, ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec="#10B981", lw=0.65), zorder=7)

    axD.set_xticks(xd)
    axD.set_xticklabels(metrics_d, fontsize=7.6)
    axD.set_ylabel("Wartość wskaźnika (skala podpisana nad słupkiem)", fontsize=8.3, fontweight="bold", color="#0F172A")
    axD.set_title("D. Diagnostyka HIL: usunięcie sztormu LPDDR4X na VGA 2T (scene13_01)",
                  fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    axD.set_ylim(0, 68)
    axD.grid(axis="y", zorder=0)
    axD.set_axisbelow(True)
    axD.spines["top"].set_visible(False)
    axD.spines["right"].set_visible(False)
    axD.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.suptitle(
        "Weryfikacja strumieniowa HIL (1.0× RT, MIPI 2 ms + IMU 1 kHz) na fizycznym Raspberry Pi 5 "
        "(4× Cortex-A76, ondemand, Active Cooler)",
        fontsize=11.0, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "*GenX320 Stres (genx320_scale): 100% zdarzeń VGA (5,73 Mev/s) przeskalowane 0,5× do 320×320 "
        "— 100,0% okien ≤ wlen, 0 dropów, 12,44 Mev/s mocy obliczeniowej. "
        "We wszystkich 8 przebiegach: throttled=0x0, Online Auto-Sync ASYNC (GenX320 2T) OK.",
        ha="center", fontsize=7.8, color="#475569", style="italic",
    )

    plt.tight_layout(rect=[0, 0.028, 1, 0.955], h_pad=2.1, w_pad=1.8)
    OUT_PROFILES.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PROFILES, dpi=220)
    plt.close(fig)
    print(f"Zapisano: {OUT_PROFILES}")


def plot_timeseries(data: dict) -> None:
    idle_w = float(data["idle_pmic_w"])
    cases = data["cases"]

    series_cfg = [
        ("vga_s13_01_4t",           "VGA 640×480 — 4T (5,73 Mev/s)",              "#2563EB", "-",  1.8),
        ("vga_s13_01_2t",           "VGA 640×480 — 2T (5,73 Mev/s)",              "#64748B", "--", 1.7),
        ("genx320_scale_s13_01_2t", "GenX320 320×320 — 2T Stres (5,73 Mev/s)",    "#D97706", "-.", 1.7),
        ("genx320_crop_s13_01_2t",  "GenX320 320×320 — 2T docelowy (2,14 Mev/s)", "#059669", "-",  2.2),
        ("genx320_crop_s13_01_1t",  "GenX320 320×320 — 1T (1 rdzeń, 2,14 Mev/s)", "#7C3AED", ":",  1.9),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(13.0, 9.2), dpi=220, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")
    ax_cpu, ax_ram, ax_pwr, ax_tmp = axes

    for key, label, col, ls, lw in series_cfg:
        samples = cases[key]["telemetry"]["samples"]
        t_all = np.array([s["t"] for s in samples])
        ram   = np.array([s["rss_anon_mb"] for s in samples])
        pwr   = np.array([s["pmic_w"] for s in samples])
        tmp   = np.array([s["temp_c"] for s in samples])

        t_cpu = np.array([s["t"] for s in samples if "cpu_pct_soc" in s])
        cpu   = np.array([s["cpu_pct_soc"] for s in samples if "cpu_pct_soc" in s])

        ax_cpu.plot(t_cpu, cpu, color=col, linestyle=ls, linewidth=lw, label=label, alpha=0.95)
        ax_ram.plot(t_all, ram, color=col, linestyle=ls, linewidth=lw, label=label, alpha=0.95)
        ax_pwr.plot(t_all, pwr, color=col, linestyle=ls, linewidth=lw, label=label, alpha=0.92)
        ax_tmp.plot(t_all, tmp, color=col, linestyle=ls, linewidth=lw, label=label, alpha=0.95)

    # Panel 1: CPU% SoC
    ax_cpu.set_ylabel("CPU [% SoC]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_cpu.set_title("A. Obciążenie CPU całego SoC (4 rdzenie ARM Cortex-A76 = 100%)",
                     fontsize=9.3, fontweight="bold", color="#0F172A", loc="left", pad=4)
    ax_cpu.set_ylim(0, 95)
    ax_cpu.axhline(25.0, color="#10B981", linestyle=":", lw=1.0, alpha=0.8)
    ax_cpu.text(19.6, 26.5, "1 z 4 rdzeni (25% SoC)", ha="right", va="bottom",
                fontsize=7.3, color="#047857", style="italic")
    ax_cpu.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#F8FAFC",
                  edgecolor="#CBD5E1", ncol=2)

    # Panel 2: Heap RAM (RssAnon)
    ax_ram.set_ylabel("Sterta RAM [MB]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_ram.set_title("B. Czysta pamięć sterty procesu (RssAnon z /proc/PID/status — płaska linia, 0 wycieków)",
                     fontsize=9.3, fontweight="bold", color="#0F172A", loc="left", pad=4)
    ax_ram.set_ylim(0, 42)
    ax_ram.annotate(
        "Płaska sterta po inicjalizacji:\nGenX320 1T = 11,4 MB | 2T = 21,2 MB | VGA = 35,1–35,5 MB",
        xy=(11.0, 21.2), xytext=(12.2, 27.5),
        fontsize=7.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )

    # Panel 3: PMIC Power [W]
    ax_pwr.axhline(idle_w, color="#475569", linestyle="--", lw=1.3, label=f"Spoczynek PMIC (Idle = {idle_w:.2f} W)")
    ax_pwr.set_ylabel("Moc PMIC [W]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_pwr.set_title("C. Chwilowy pobór mocy elektrycznej SoC (vcgencmd pmic_read_adc @ 2 Hz)",
                     fontsize=9.3, fontweight="bold", color="#0F172A", loc="left", pad=4)
    ax_pwr.set_ylim(1.0, 7.0)
    ax_pwr.text(19.65, 6.55, f"Spoczynek PMIC (Idle) = {idle_w:.2f} W (linia przerywana)", ha="right", va="top",
                fontsize=7.4, color="#334155", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.65))

    # Panel 4: Temperature [°C]
    ax_tmp.set_ylabel("Temp. SoC [°C]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_tmp.set_xlabel("Czas ciągłej pracy strumienia HIL [s] (sekwencja scene13_01, tempo 1.0× RT, do 3 pętli = 20 s)",
                      fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_tmp.set_title("D. Temperatura procesora BCM2712 (Active Cooler — brak throttlingu, throttled = 0x0)",
                     fontsize=9.3, fontweight="bold", color="#0F172A", loc="left", pad=4)
    ax_tmp.set_ylim(46, 62)
    ax_tmp.set_xlim(0, 20.0)
    ax_tmp.text(19.6, 59.8, "Próg throttlingu RPi 5 = 80°C (zapas > 21°C)",
                ha="right", va="top", fontsize=7.6, fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#10B981", lw=0.7))

    for ax in axes:
        ax.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Szeregi czasowe telemetrii HIL (CPU / RAM / PMIC / Temp) na fizycznym Raspberry Pi 5 — scene13_01",
        fontsize=11.0, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.005, 1, 0.962], h_pad=1.15)
    fig.savefig(OUT_TIMESERIES, dpi=220)
    plt.close(fig)
    print(f"Zapisano: {OUT_TIMESERIES}")


def main() -> None:
    _set_style()
    with IN_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)
    plot_profiles(data)
    plot_timeseries(data)


if __name__ == "__main__":
    main()
