#!/usr/bin/env python3
"""Generuje 4-panelowy wykres fizycznego benchmarku Raspberry Pi 5 (ARM64 CPU) vs Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS).

Odczytuje w 100% fizyczne pomiary z:
  - results/v2_epipolar_foe/hailo_refine/rpi5_preliminary_cpu_vs_hailo8.json (CPU ARM64 1T/2T/4T + ref. yolov5n_seg)
  - results/v2_epipolar_foe/hailo_refine/rpi5_hailo8_benchmark.json (fizyczny Hailo-8 .hef 120x160 & 80x80 + parytet)
  - wyniki fizyczne ImoPipeline HIL z rpi5_hil_profiles (scene13_01: VGA 4T = 12.57 ms, GenX320 2T = 5.12 ms)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DIR = REPO / "results" / "v2_epipolar_foe" / "hailo_refine"
PRELIM_JSON = DIR / "rpi5_preliminary_cpu_vs_hailo8.json"
HAILO_JSON = DIR / "rpi5_hailo8_benchmark.json"
OUT_PNG = DIR / "rpi5_hailo8_hw_benchmark.png"


def main() -> None:
    prelim = json.loads(PRELIM_JSON.read_text())
    hailo = json.loads(HAILO_JSON.read_text())

    cpu_vga = prelim["cpu_onnx_benchmarks"]["pi_refinenet_vga_120x160"]["by_threads"]
    cpu_genx = prelim["cpu_onnx_benchmarks"]["pi_refinenet_genx320_80x80"]["by_threads"]
    h_vga = hailo["benchmarks"]["evimo2_vga_120x160"]
    h_genx = hailo["benchmarks"]["genx320_80x80"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    axA, axB = axes[0]
    axC, axD = axes[1]

    # =========================================================================
    # Panel A: Latencja samej sieci PI-RefineNet (log-scale): CPU RPi 5 vs Hailo-8
    # =========================================================================
    modes = ["CPU 1T\n(ORT)", "CPU 2T\n(ORT)", "CPU 4T\n(ORT)", "Hailo-8\nFP32 API", "Hailo-8\nUINT8 b=1", "Hailo-8\nHW (CLI)"]
    vga_ms = [
        cpu_vga["1T"]["latency"]["mean_ms"],
        cpu_vga["2T"]["latency"]["mean_ms"],
        cpu_vga["4T"]["latency"]["mean_ms"],
        h_vga["single_frame_float32"]["infer_only"]["mean_ms"],
        h_vga["single_frame_uint8"]["infer_only"]["mean_ms"],
        h_vga["hailortcli_benchmark"]["latency_hw_ms"],
    ]
    genx_ms = [
        cpu_genx["1T"]["latency"]["mean_ms"],
        cpu_genx["2T"]["latency"]["mean_ms"],
        cpu_genx["4T"]["latency"]["mean_ms"],
        h_genx["single_frame_float32"]["infer_only"]["mean_ms"],
        h_genx["single_frame_uint8"]["infer_only"]["mean_ms"],
        h_genx["hailortcli_benchmark"]["latency_hw_ms"],
    ]

    x = np.arange(len(modes))
    w = 0.36
    b1 = axA.bar(x - w / 2, vga_ms, width=w, color="#2563EB", edgecolor="#1E3A8A", lw=0.7, label="EVIMO2 VGA 120×160 (0,667 GMAC)")
    b2 = axA.bar(x + w / 2, genx_ms, width=w, color="#10B981", edgecolor="#065F46", lw=0.7, label="GenX320 MIPI 80×80 (0,222 GMAC)")

    axA.set_yscale("log")
    axA.set_ylim(0.18, 320.0)
    axA.axhline(15.0, color="#DC2626", ls="--", lw=1.2, alpha=0.85, label="Limit okna adaptacyjnego (15 ms)")
    axA.axvspan(2.5, 5.5, color="#ECFDF5", alpha=0.55, zorder=0)
    axA.set_axisbelow(True)
    axA.grid(True, axis="y", which="major")
    axA.set_xticks(x)
    axA.set_xticklabels(modes, fontsize=8.0)
    axA.set_ylabel("Latencja pojedynczej ramki [ms] (skala log)", fontweight="bold")
    axA.set_title("A. Czas inferencji PI-RefineNet: CPU RPi 5 vs fizyczny Hailo-8", fontweight="bold", pad=8)

    for rect in b1:
        val = rect.get_height()
        lbl = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
        axA.text(rect.get_x() + rect.get_width() / 2, val * 1.14, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E3A8A")
    for rect in b2:
        val = rect.get_height()
        lbl = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
        axA.text(rect.get_x() + rect.get_width() / 2, val * 1.14, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065F46")

    # Adnotacje przyspieszenia (czysto w strefie Hailo-8)
    sp_vga_4t = cpu_vga["4T"]["latency"]["mean_ms"] / h_vga["single_frame_uint8"]["infer_only"]["mean_ms"]
    sp_vga_1t = cpu_vga["1T"]["latency"]["mean_ms"] / h_vga["single_frame_uint8"]["infer_only"]["mean_ms"]
    sp_genx_4t = cpu_genx["4T"]["latency"]["mean_ms"] / h_genx["single_frame_uint8"]["infer_only"]["mean_ms"]
    axA.text(
        4.05, 6.2,
        f"Hailo-8 UINT8 vs CPU:\nVGA: {sp_vga_4t:.1f}× (vs 4T) | {sp_vga_1t:.1f}× (vs 1T)\nGenX320: {sp_genx_4t:.1f}× (vs 4T)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#10B981", lw=1.0),
    )
    axA.legend(loc="upper right", fontsize=7.3, framealpha=0.96)

    # =========================================================================
    # Panel B: Cały system End-to-End (ImoPipeline C++17 + PI-RefineNet) vs 15 ms
    # =========================================================================
    # Fizyczne pomiary RPi 5 dla najcięższej sekwencji scene13_01 (5.73 Mev/s):
    # - VGA 640x480 4T full-seq: 12.57 ms
    # - GenX320 320x320 2T HIL:  5.12 ms
    sys_labels = [
        "VGA 640×480\nCPU 4T + CNN CPU 4T",
        "VGA 640×480\nCPU 4T + Hailo-8 NPU",
        "GenX320 320×320\nCPU 2T + CNN CPU 2T",
        "GenX320 320×320\nCPU 2T + Hailo-8 NPU",
    ]
    imo_ms = [12.57, 12.57, 5.12, 5.12]
    cnn_ms = [
        cpu_vga["4T"]["latency"]["mean_ms"],
        h_vga["single_frame_uint8"]["infer_only"]["mean_ms"],
        cpu_genx["2T"]["latency"]["mean_ms"],
        h_genx["single_frame_uint8"]["infer_only"]["mean_ms"],
    ]
    cnn_colors = ["#EF4444", "#10B981", "#F59E0B", "#10B981"]
    status_txt = [
        "31,4 ms — 2,1× ZA WOLNO (100% CPU)",
        "13,7 ms — REAL-TIME (1,10× RT)",
        "15,5 ms — NA STYK / PRZEKROCZENIE",
        "5,66 ms — 2,65× REAL-TIME (~80% CPU wolne)",
    ]

    y = np.arange(len(sys_labels))
    axB.barh(y, imo_ms, height=0.48, color="#475569", edgecolor="#1E293B", lw=0.7, label="ImoPipeline C++17 (M1+M2+M3, s13_01)")
    axB.barh(y, cnn_ms, left=imo_ms, height=0.48, color=cnn_colors, edgecolor="#1E293B", lw=0.7, label="PI-RefineNet (czerw./pom.=CPU, ziel.=Hailo-8)")
    axB.axvline(15.0, color="#DC2626", ls="--", lw=1.4, label="Budżet okna adaptacyjnego (15,0 ms)")

    axB.set_yticks(y)
    axB.set_yticklabels(sys_labels, fontsize=8.0)
    axB.set_ylim(-0.55, 4.35)
    axB.invert_yaxis()
    axB.set_xlim(0, 52.0)
    axB.set_xlabel("Łączny czas przetwarzania jednego okna [ms]", fontweight="bold")
    axB.set_title("B. Budżet czasu rzeczywistego całego systemu (M1+M2 + PI-RefineNet + M3)", fontweight="bold", pad=8)
    axB.set_axisbelow(True)
    axB.grid(True, axis="x")

    for i, (t_imo, t_cnn, st) in enumerate(zip(imo_ms, cnn_ms, status_txt)):
        tot = t_imo + t_cnn
        col = "#047857" if tot <= 15.0 else "#B91C1C"
        x_txt = max(tot + 0.7, 15.8) if i == 1 else (tot + 0.7)
        axB.text(
            x_txt, i, st, va="center", ha="left", fontsize=7.6, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
        if t_imo >= 4.5:
            axB.text(t_imo / 2, i, f"{t_imo:.1f}", va="center", ha="center", fontsize=7.5, color="#FFFFFF", fontweight="bold")
        if t_cnn >= 4.5:
            axB.text(t_imo + t_cnn / 2, i, f"+{t_cnn:.1f}", va="center", ha="center", fontsize=7.5, color="#FFFFFF", fontweight="bold")
    axB.legend(loc="lower center", ncol=1, fontsize=7.2, framealpha=0.96)

    # =========================================================================
    # Panel C: Moc PMIC SoC RPi 5 [W] oraz obciążenie CPU SoC [%]
    # =========================================================================
    c_labels = [
        "IDLE\nRPi 5",
        "VGA CPU\n1T (17 FPS)",
        "VGA CPU\n2T (33 FPS)",
        "VGA CPU\n4T (53 FPS)",
        "VGA Hailo-8\n(899 FPS!)",
        "GenX Hailo-8\n(1858 FPS!)",
    ]
    pmic_w = [
        hailo["idle_baseline"]["pmic_w"]["mean"],
        cpu_vga["1T"]["telemetry_during_load"]["pmic_w"]["mean"],
        cpu_vga["2T"]["telemetry_during_load"]["pmic_w"]["mean"],
        cpu_vga["4T"]["telemetry_during_load"]["pmic_w"]["mean"],
        h_vga["single_frame_uint8"]["telemetry_during_load"]["pmic_w"]["mean"],
        h_genx["single_frame_uint8"]["telemetry_during_load"]["pmic_w"]["mean"],
    ]
    cpu_soc = [
        0.0,
        cpu_vga["1T"]["host_cpu_pct_soc"],
        cpu_vga["2T"]["host_cpu_pct_soc"],
        cpu_vga["4T"]["host_cpu_pct_soc"],
        h_vga["single_frame_uint8"]["host_cpu_pct_soc"],
        h_genx["single_frame_uint8"]["host_cpu_pct_soc"],
    ]
    bar_cols = ["#94A3B8", "#60A5FA", "#3B82F6", "#DC2626", "#10B981", "#059669"]

    xc = np.arange(len(c_labels))
    bars_w = axC.bar(xc - 0.18, pmic_w, width=0.35, color=bar_cols, edgecolor="#1E293B", lw=0.7, label="Moc PMIC SoC RPi 5 [W]")
    axC2 = axC.twinx()
    bars_cpu = axC2.bar(xc + 0.18, cpu_soc, width=0.35, color="#F59E0B", alpha=0.82, edgecolor="#92400E", lw=0.7, hatch="//", label="Obciążenie CPU SoC [%]")

    axC.set_xticks(xc)
    axC.set_xticklabels(c_labels, fontsize=7.6)
    axC.set_ylim(0, 9.2)
    axC2.set_ylim(0, 122)
    axC.set_ylabel("Moc PMIC SoC RPi 5 [W]", fontweight="bold", color="#1E293B")
    axC2.set_ylabel("Obciążenie CPU SoC RPi 5 [%]", fontweight="bold", color="#B45309")
    axC.set_title("C. Koszt energetyczny PMIC SoC i obciążenie CPU (PCIe Gen 3, throttled=0x0)", fontweight="bold", pad=8)
    axC.set_axisbelow(True)
    axC.grid(True, axis="y")

    for r, v in zip(bars_w, pmic_w):
        axC.text(r.get_x() + r.get_width() / 2, v + 0.16, f"{v:.2f}W", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E293B")
    for r, v in zip(bars_cpu, cpu_soc):
        if v > 0.5:
            axC2.text(r.get_x() + r.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E")

    axC.text(
        4.5, 6.9,
        "Przy docelowych 67 Hz (15 ms):\nCPU Hailo-8 < 0,8% SoC!\nT_SoC = 35 °C | T_H8 = 38–42 °C\n(chip H8 zasilany z szyny 5V HAT)",
        ha="center", va="center", fontsize=7.2, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", lw=0.9),
    )
    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, framealpha=0.95)

    # =========================================================================
    # Panel D: Fizyczny parytet krzemu Hailo-8 INT8 vs ONNX FP32 (64 Hold-Out)
    # =========================================================================
    p_vga = h_vga["silicon_parity_vs_onnx"]
    p_genx = h_genx["silicon_parity_vs_onnx"]

    groups = ["EVIMO2 VGA 120×160\n(64 okna, 9/9 Hold-Out)", "GenX320 MIPI 80×80\n(64 okna, 9/9 Hold-Out)"]
    m2_f1 = [p_vga["cell_metrics_m2_baseline"]["f1_pct"], p_genx["cell_metrics_m2_baseline"]["f1_pct"]]
    onnx_f1 = [p_vga["cell_metrics_onnx_fp32"]["f1_pct"], p_genx["cell_metrics_onnx_fp32"]["f1_pct"]]
    h8_f1 = [p_vga["cell_metrics_hailo8_silicon_int8"]["f1_pct"], p_genx["cell_metrics_hailo8_silicon_int8"]["f1_pct"]]

    xd = np.arange(len(groups))
    wd = 0.24
    bm2 = axD.bar(xd - wd, m2_f1, width=wd, color="#64748B", edgecolor="#334155", lw=0.7, label="Bazowy M2 (0 NN)")
    bon = axD.bar(xd, onnx_f1, width=wd, color="#3B82F6", edgecolor="#1D4ED8", lw=0.7, label="PI-RefineNet ONNX FP32 (CPU)")
    bh8 = axD.bar(xd + wd, h8_f1, width=wd, color="#10B981", edgecolor="#065F46", lw=0.7, label="PI-RefineNet FIZYCZNY Hailo-8 INT8")

    axD.set_xticks(xd)
    axD.set_xticklabels(groups, fontsize=8.2, fontweight="bold")
    axD.set_ylim(0, 88)
    axD.set_ylabel("Gęste cell-F1 (próg τ = 0,35) [%]", fontweight="bold")
    axD.set_title("D. Weryfikacja parytetu fizycznego krzemu Hailo-8 INT8 vs ONNX FP32", fontweight="bold", pad=8)
    axD.set_axisbelow(True)
    axD.grid(True, axis="y")

    for bars, col in [(bm2, "#334155"), (bon, "#1D4ED8"), (bh8, "#065F46")]:
        for r in bars:
            v = r.get_height()
            axD.text(r.get_x() + r.get_width() / 2, v + 1.1, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    # Box z metrykami parytetu krzemu
    axD.text(
        0.0, 62.5,
        f"MAE = {p_vga['mae_vs_onnx_fp32']:.5f} | r = {p_vga['pearson_r']:.5f}\n"
        f"Zgodność maski: {p_vga['binary_mask_agreement_pct']:.3f}%\n"
        f"ΔF1 = {p_vga['delta_cell_f1_silicon_vs_onnx_pp']:+.3f} pp | P=0 ZFA: {p_vga['empty_win_zero_fp_hailo8_pct']:.1f}%",
        ha="center", va="center", fontsize=7.3, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", lw=0.9),
    )
    axD.text(
        1.0, 69.5,
        f"MAE = {p_genx['mae_vs_onnx_fp32']:.5f} | r = {p_genx['pearson_r']:.5f}\n"
        f"Zgodność maski: {p_genx['binary_mask_agreement_pct']:.3f}%\n"
        f"ΔF1 = {p_genx['delta_cell_f1_silicon_vs_onnx_pp']:+.3f} pp | P=0 ZFA: {p_genx['empty_win_zero_fp_hailo8_pct']:.1f}%",
        ha="center", va="center", fontsize=7.3, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", lw=0.9),
    )
    axD.legend(loc="upper center", ncol=3, fontsize=6.9, framealpha=0.96)

    fig.suptitle(
        "Raspberry Pi 5 + AI HAT+ (Hailo-8, 26 TOPS, HailoRT 4.23.0, DFC 3.34.0) — Fizyczny benchmark PI-RefineNet (Single-Context INT8)",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Zapisano wykres: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
