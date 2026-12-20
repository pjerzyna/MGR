#!/usr/bin/env python3
"""Generuje aktualny schemat blokowy architektury potoku SOTA (Moduł I + II + III, ZERO GT).

Zapisuje wysokiej rozdzielczości PNG do `results/v2_epipolar_foe/sota_eval/pipeline_block_diagram_sota.png`.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = Path(__file__).resolve().parents[2] / "results/v2_epipolar_foe/sota_eval/pipeline_block_diagram_sota.png"
DOCS_OUT_PATH = Path(__file__).resolve().parents[2] / "docs/pipeline_block_diagram_sota.png"


def draw_box(
    ax, x, y, w, h, title, body, fc, ec,
    title_color="#111827", badge=None, badge_fc="#1d4ed8",
    lw=1.6, title_fs=10.2, body_fs=8.2,
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)

    if badge:
        bw = max(1.12, 0.088 * len(badge) + 0.32)
        bh = 0.25
        bx = x + w - bw - 0.12
        by = y + h - bh - 0.08
        bp = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=badge_fc, edgecolor="none", zorder=4,
        )
        ax.add_patch(bp)
        ax.text(
            bx + bw / 2, by + bh / 2, badge,
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5,
        )
        ty = y + h - 0.49
        body_y = y + (ty - y) * 0.42
    else:
        ty = y + h - 0.34
        body_y = y + (ty - y) * 0.45

    ax.text(
        x + w / 2, ty, title,
        ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=5,
    )
    ax.text(
        x + w / 2, body_y, body,
        ha="center", va="center", fontsize=body_fs, color="#374151", linespacing=1.32, zorder=5,
    )


def draw_group(ax, x, y, w, h, label, ec, label_color, fc="none", label_x=None):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=1.6, linestyle="--", zorder=1,
    )
    ax.add_patch(patch)
    lx = (x + 0.24) if label_x is None else label_x
    ax.text(
        lx, y + h - 0.14, label,
        ha="left", va="top", fontsize=9.0, fontweight="bold", color=label_color, zorder=4,
    )


def arrow(ax, pts, color="#334155", ls="-", lw=1.6, ms=12, label=None, label_pos=None, label_rot=0, label_bg="white"):
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        is_last = (i == len(pts) - 2)
        if is_last:
            a = FancyArrowPatch(
                p0, p1,
                arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.35}",
                color=color, linestyle=ls, linewidth=lw,
                shrinkA=0, shrinkB=0, zorder=6,
            )
            ax.add_patch(a)
        else:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linestyle=ls, linewidth=lw, zorder=6)
    if label and label_pos:
        ax.text(
            label_pos[0], label_pos[1], label,
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=color,
            rotation=label_rot, zorder=7,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=label_bg, edgecolor="none", alpha=0.94),
        )


def build_diagram():
    fig, ax = plt.subplots(figsize=(18.5, 14.9), dpi=210)
    ax.set_xlim(0.0, 18.5)
    ax.set_ylim(0.0, 14.9)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Tytuł główny
    ax.text(
        9.25, 14.54,
        "Architektura finalnego potoku detekcji i śledzenia IMO (Moduł I + Moduł II + Moduł III — ZERO GT)",
        ha="center", va="center", fontsize=15.4, fontweight="bold", color="#0f172a",
    )
    ax.text(
        9.25, 14.16,
        "W pełni autonomiczna fuzja DVS + IMU (parytet Python ↔ C++17: 100,000%, 0 diff; 1T == 2T == 4T)  |  Ground Truth wyłącznie offline",
        ha="center", va="center", fontsize=9.6, color="#475569",
    )

    # =========================================================================
    # TOR WSPÓLNY (y = 10.22 .. 13.84)
    # =========================================================================
    draw_group(
        ax, 0.72, 10.22, 17.35, 3.62,
        "TOR WSPÓLNY — WEJŚCIA SENSOROWE, SYNCHRONIZACJA I KOMPENSACJA ROTACJI SO(3) (ZERO GT)",
        ec="#64748b", label_color="#334155", fc="#f8fafc",
    )

    # Rząd 1 Toru Wspólnego (y = 12.20 .. 13.36, h = 1.16)
    draw_box(
        ax, 0.98, 12.20, 3.65, 1.16,
        "0. Strumień zdarzeń DVS + IMU",
        "Zdarzenia (x, y, t, p) oraz surowy\nżyroskop ω_raw i akcelerometr a_raw",
        fc="#e0f2fe", ec="#0284c7", title_color="#0c4a6e",
    )
    draw_box(
        ax, 5.15, 12.20, 4.00, 1.16,
        "0b. Inicjalizacja: LUT O(1) + Auto-Sync",
        "UndistortLUT (16 B/px) + auto_gyro_bias_online\nMAP-CMax ON/OFF (d_sync, prior d_0 = −19,3 ms)",
        fc="#dbeafe", ec="#2563eb", title_color="#1e3a8a",
        badge="AUTORSKIE", badge_fc="#1d4ed8", title_fs=9.6, body_fs=7.9,
    )
    draw_box(
        ax, 9.65, 12.20, 3.90, 1.16,
        "1. Okienkowanie hybrydowe",
        "Dual-Trigger Adaptive (15–40 ms, N = 60k)\nlub stałe 40 ms (GenX320: N = 20k)",
        fc="#f1f5f9", ec="#64748b", title_color="#1e293b",
    )
    draw_box(
        ax, 14.05, 12.20, 3.80, 1.16,
        "2. Korekcja dystorsji RadTan",
        "Odczyt O(1) z tablicy UndistortLUT\n→ wyprostowane promienie b_i = (x, y, 1)",
        fc="#f1f5f9", ec="#64748b", title_color="#1e293b",
    )

    # Rząd 2 Toru Wspólnego (y = 10.44 .. 11.56, h = 1.12)
    draw_box(
        ax, 9.65, 10.44, 3.90, 1.12,
        "4. Warping rotacją SO(3)",
        "Rzutowanie promieni b_i → (x_w, y_w)\ndo chwili środkowej t_c (fuzja Taylor-4)",
        fc="#f1f5f9", ec="#64748b", title_color="#1e293b",
    )
    draw_box(
        ax, 14.05, 10.44, 3.80, 1.12,
        "3. Całkowanie IMU w SO(3)",
        "R_imu2cam(ω_raw(t + d_sync) − b_g)\nRodrigues (krok 1 ms) → M_i = R_ref^T R_i",
        fc="#f1f5f9", ec="#64748b", title_color="#1e293b",
    )

    # Strzałki Tor Wspólny
    arrow(ax, [(4.63, 12.78), (5.15, 12.78)], color="#334155")
    arrow(ax, [(9.15, 12.78), (9.65, 12.78)], color="#334155")
    arrow(ax, [(13.55, 12.78), (14.05, 12.78)], color="#334155")
    arrow(ax, [(15.95, 12.20), (15.95, 11.56)], color="#334155")
    arrow(ax, [(14.05, 11.00), (13.55, 11.00)], color="#334155")
    arrow(
        ax, [(7.15, 12.20), (7.15, 11.88), (15.30, 11.88), (15.30, 11.56)],
        color="#2563eb", ls="--", lw=1.35, label="d_sync [s] (jednorazowo / tło)", label_pos=(11.2, 11.88), label_bg="#f8fafc",
    )

    # =========================================================================
    # MODUŁ I (lewa środkowa: x = 0.72 .. 8.70, y = 5.00 .. 9.64)
    # =========================================================================
    draw_group(
        ax, 0.72, 5.00, 7.98, 4.64,
        "MODUŁ I — DETEKCJA KANDYDATÓW IMO (ON/OFF)",
        ec="#d97706", label_color="#b45309", fc="#fffbeb", label_x=3.15,
    )

    draw_box(
        ax, 0.98, 8.06, 3.55, 1.18,
        "5. Akumulacja biliniowa ON/OFF",
        "Rozdzielne obrazy połówek (Bilinear)\n(t < t_c): E+, E−  |  (t ≥ t_c): L+, L−",
        fc="#fef3c7", ec="#d97706", title_color="#92400e",
        badge="AUTORSKIE", badge_fc="#d97706", title_fs=9.6,
    )
    draw_box(
        ax, 4.92, 8.06, 3.55, 1.18,
        "6. Normalizacja + 2× Box Blur",
        "Wspólna normalizacja n_E, n_L + fuzja L1D\n2× Box Blur (r=3; adapt. r=2 dla wlen<25 ms)",
        fc="#fef3c7", ec="#d97706", title_color="#92400e", title_fs=9.5, body_fs=7.8,
    )
    draw_box(
        ax, 4.92, 6.52, 3.55, 1.18,
        "7. Mapa niespójności D_pol i S",
        "D_pol = (|E+ − L+| + |E− − L−|) / (S + ε)\nWsparcie S = E+ + E− + L+ + L−",
        fc="#fef3c7", ec="#d97706", title_color="#92400e",
        badge="AUTORSKIE", badge_fc="#d97706", title_fs=9.6,
    )
    draw_box(
        ax, 0.98, 5.18, 7.49, 1.04,
        "8. Progowanie, siatka komórek 4×4 px i klasteryzacja CCL (8-sąsiedztwo)",
        "D_pol ≥ τ (0,30 / 0,50),  S ≥ support·mean(S),  min_cells = 8 (GenX320: 6)\n→ Kandydaci IMO (etykiety klastrów + dokładna maska komórek lab)",
        fc="#fde68a", ec="#b45309", title_color="#78350f", title_fs=9.8,
    )

    arrow(ax, [(4.53, 8.65), (4.92, 8.65)], color="#b45309")
    arrow(ax, [(6.70, 8.06), (6.70, 7.70)], color="#b45309")
    arrow(ax, [(6.70, 6.52), (6.70, 6.22)], color="#b45309")

    # =========================================================================
    # MODUŁ II (prawa środkowa: x = 9.28 .. 18.07, y = 5.00 .. 9.64)
    # =========================================================================
    draw_group(
        ax, 9.28, 5.00, 8.79, 4.64,
        "MODUŁ II — FILTR PARALAKSY: NORMAL FLOW FOE + CHEIRALNOŚĆ",
        ec="#059669", label_color="#047857", fc="#ecfdf5",
    )

    draw_box(
        ax, 9.54, 8.08, 3.85, 1.16,
        "9. Visual-Inertial GLRT ZUPT",
        "Skog '10 3D GLRT (MV+ARE, γ=2,5) + v=const\nSpoczynek → bypass M2 + reset FOE S²",
        fc="#d1fae5", ec="#059669", title_color="#065f46",
        badge="SOTA TBME '10 + W1", badge_fc="#047857", title_fs=9.3, body_fs=7.7,
    )
    draw_box(
        ax, 13.85, 8.08, 3.96, 1.16,
        "10. Znormalizowane SAE ON/OFF",
        "Rozdzielne powierzchnie czasu T+, T−\nSkalowanie T_norm = (t − t_c)/wlen (320×240)",
        fc="#d1fae5", ec="#059669", title_color="#065f46",
        badge="AUTORSKIE", badge_fc="#047857", title_fs=9.5,
    )
    draw_box(
        ax, 9.54, 6.50, 4.00, 1.24,
        "12. Autonomiczne FOE: L2-SVM + S²",
        "48 kafelków + Primal L2-SVM 3×3 Newton (Yuan '25)\n+ Cauchy-IRLS + W3 + SLERP S² z IMU ΔR (reset >55°)\n+ statystyki tła BackgroundFlowStats (μ, σ, p_bg)",
        fc="#a7f3d0", ec="#047857", title_color="#064e3b",
        badge="SOTA ICCV '25 + S²", badge_fc="#0f766e", title_fs=9.1, body_fs=7.3,
    )
    draw_box(
        ax, 13.95, 6.50, 3.86, 1.24,
        "11. Normal Flow: Benosman 3×3 OLS",
        "Pełne wsparcie 3×3 + dokładna płaszczyzna OLS\nBezpierwiastkowy test planarności R² ≥ 0,80 / 0,65\n(Benosman et al., IEEE TNNLS 2014)",
        fc="#d1fae5", ec="#059669", title_color="#065f46",
        badge="SOTA TNNLS '14", badge_fc="#047857", title_fs=9.1, body_fs=7.4,
    )
    draw_box(
        ax, 9.54, 5.14, 8.27, 1.14,
        "13. Adaptacyjna filtracja Cheirality + Strefa FOE + JointSeg",
        "Test adaptacyjny (z=1,5 / 2,0; n_ind) + strefa niepewności FOE (w_i = cos Δφ)\nPass 2 JointSeg (≥120 silnych kom.) + ekskluzywny ratunek 1-do-1 M3 (5 bezpieczników)",
        fc="#6ee7b7", ec="#047857", title_color="#064e3b",
        badge="AUTORSKIE + M3→M2", badge_fc="#065f46", title_fs=9.5, body_fs=7.8,
    )

    arrow(ax, [(13.39, 8.66), (13.85, 8.66)], color="#047857", label="ruch", label_pos=(13.62, 8.85), label_bg="#ecfdf5")
    arrow(ax, [(11.88, 8.08), (11.88, 7.74)], color="#047857", ls="--", lw=1.2, ms=9, label="reset", label_pos=(12.26, 7.91), label_bg="#ecfdf5")
    arrow(ax, [(15.88, 8.08), (15.88, 7.74)], color="#047857")
    arrow(ax, [(13.95, 7.12), (13.54, 7.12)], color="#047857")
    arrow(ax, [(11.54, 6.50), (11.54, 6.28)], color="#047857")

    # Pętla Pass 2 JointSeg (z 13 -> 12)
    arrow(
        ax, [(9.54, 5.92), (9.00, 5.92), (9.00, 7.06), (9.54, 7.06)],
        color="#047857", ls="--", lw=1.35, label="Pass 2\nJointSeg", label_pos=(8.99, 6.48), label_bg="white",
    )

    # Połączenie Tor Wspólny (4. Warping) -> Moduł I (5) oraz Moduł II (10)
    arrow(
        ax, [(11.60, 10.44), (11.60, 9.93), (2.75, 9.93), (2.75, 9.24)],
        color="#b45309", lw=1.65, label="Zdarzenia po kompensacji rotacji (x_w, y_w, t, p)", label_pos=(5.85, 9.93),
    )
    arrow(
        ax, [(11.60, 9.93), (16.45, 9.93), (16.45, 9.24)],
        color="#047857", lw=1.65, label="(x_w, y_w, t, p)", label_pos=(14.05, 9.93),
    )

    # Połączenie Moduł I (8) -> Moduł II (13)
    arrow(
        ax, [(8.47, 5.55), (9.54, 5.55)],
        color="#b45309", lw=1.65, label="Kandydaci M1", label_pos=(9.00, 5.30),
    )

    # Szyna IMU z Box 0 do Modułu II: Box 9 (ZUPT) oraz Box 12 (ΔR dla wygładzania S²)
    arrow(
        ax, [(2.80, 12.20), (2.80, 10.98), (8.99, 10.98), (8.99, 8.66), (9.54, 8.66)],
        color="#0284c7", ls=":", lw=1.5,
        label="ω_raw, a_raw, d_sync (ZUPT + ΔR S²)", label_pos=(5.90, 10.98), label_bg="#f8fafc",
    )
    arrow(
        ax, [(8.99, 8.66), (8.99, 7.91), (10.55, 7.91), (10.55, 7.74)],
        color="#0284c7", ls=":", lw=1.45, ms=10,
        label="ΔR (S²)", label_pos=(9.92, 7.91), label_bg="#ecfdf5",
    )

    # =========================================================================
    # MODUŁ III (dolna środkowa: x = 0.72 .. 18.07, y = 2.16 .. 4.18)
    # =========================================================================
    draw_group(
        ax, 0.72, 2.16, 17.35, 2.02,
        "MODUŁ III — LEKKI TRACKER DVS-SORT (KALMAN 6D + WĘGIERSKI + IMU-CMC)",
        ec="#7c3aed", label_color="#6d28d9", fc="#f5f3ff", label_x=3.95,
    )

    draw_box(
        ax, 0.98, 2.34, 5.05, 1.48,
        "14. Konsolidacja (M2) + Centroid + IMU-CMC",
        "Scalanie fragmentów po M2 (gap=2 kom., 0 dodanych px)\nEkstrakcja O(N) → promienie z=1: (x_n, y_n, w_n, h_n)\nCałkowanie ΔR → obrót pozycji i Jacobian prędkości SO(3)",
        fc="#ede9fe", ec="#7c3aed", title_color="#4c1d95",
        badge="SOTA + SO(3) CMC", badge_fc="#6d28d9", title_fs=9.2, body_fs=7.5,
    )
    draw_box(
        ax, 6.55, 2.34, 5.45, 1.48,
        "15. Kalman 6D (Ray-Space) + Węgierski",
        "Stan [x_n, v_xn, y_n, v_yn, w_n, h_n] [rad, rad/s] (niezm. na f)\nKuhn–Munkres O(R²C) / O(M³) na koszcie (IoU + d_rad)\n+ niemutujący podgląd predykcji dla pętli M3→M2",
        fc="#ede9fe", ec="#7c3aed", title_color="#4c1d95",
        badge="SOTA RAY-KF", badge_fc="#6d28d9", title_fs=9.3, body_fs=7.6,
    )
    draw_box(
        ax, 12.52, 2.34, 5.30, 1.48,
        "16. Aktualizacja (Joseph) + Domknięcie M3",
        "min_hits = 2, max_age = 3, instant ≥ 3500 zd., rescues ≤ 2\nDomknięcie close=1 + fill_holes (ROI) TYLKO na potwierdzonych\n(wycina migotania 1-klatkowe; frg 1,52→1,04; fIoU +9 pp)",
        fc="#ede9fe", ec="#7c3aed", title_color="#4c1d95",
        badge="AUTORSKIE + M3", badge_fc="#6d28d9", title_fs=9.2, body_fs=7.5,
    )

    arrow(ax, [(6.03, 3.08), (6.55, 3.08)], color="#6d28d9")
    arrow(ax, [(12.00, 3.08), (12.52, 3.08)], color="#6d28d9")

    # Połączenie Moduł II (13) -> Moduł III (14) + ZUPT bypass z Modułu I (8)
    arrow(
        ax, [(10.65, 5.14), (10.65, 4.60), (3.50, 4.60), (3.50, 3.82)],
        color="#047857", lw=1.65, label="Przefiltrowane IMO + flagi strong/rescued (Moduł II)", label_pos=(7.08, 4.60),
    )
    arrow(
        ax, [(2.55, 5.18), (2.55, 3.82)],
        color="#b45309", ls="--", lw=1.35, label="ZUPT bypass\n(spoczynek)", label_pos=(1.72, 4.58),
    )

    # PĘTLA ZWROTNA M3 -> M2 (Track-Assisted Epipolar Gating): 15 -> 13 (bez przecięć!)
    arrow(
        ax, [(11.82, 3.82), (11.82, 4.60), (16.95, 4.60), (16.95, 5.14)],
        color="#7c3aed", ls="--", lw=1.75,
        label="Pętla zwrotna M3 → M2: Track-Assisted Gating (silne ścieżki)",
        label_pos=(14.38, 4.60),
    )

    # Lewa szyna IMU (ω_raw, d_sync) z bloku 0 do 14 (IMU-CMC)
    arrow(
        ax, [(0.98, 12.78), (0.36, 12.78), (0.36, 3.08), (0.98, 3.08)],
        color="#0284c7", ls=":", lw=1.55,
        label="ω_raw, d_sync (IMU-CMC)", label_pos=(0.36, 7.90), label_rot=90,
    )

    # =========================================================================
    # DOLNY RZĄD — WYNIK RUNTIME vs TOR WALIDACJI OFFLINE (y = 0.24 .. 1.62)
    # =========================================================================
    draw_box(
        ax, 0.72, 0.24, 8.35, 1.38,
        "WYNIK RUNTIME (100% ZERO GT): Śledzone IMO (ID, maska, v_x, v_y) + Health",
        "Potwierdzone zdarzenia IMO + stabilne ścieżki (id, x_n, y_n, v_xn, v_yn, cx, cy) + telemetria PipelineHealth\n"
        "C++17 (PersistentThreadPool): 4,5–7,6 ms (PC) | RPi 5 VGA: 4T 11,2–12,2 ms (1,24–1,99× RT, 99,5% ≤w) • 2T/3T 12,8–14,3 ms (1,06–1,74×)\n"
        "Parytet bitowy: 100,000% (Python == C++ 1T == 2T == 4T)  |  Testy: 40/40 C++17 (35 fn) + 41/41 Python  |  GenX320: threads=2",
        fc="#dcfce7", ec="#15803d", title_color="#14532d", lw=1.8, title_fs=9.8, body_fs=7.6,
    )
    draw_box(
        ax, 9.72, 0.24, 8.35, 1.38,
        "TOR WALIDACJI OFFLINE (WYŁĄCZNIE EWALUACJA — IZOLOWANY OD DETEKCJI)",
        "Maski i pozy Vicon GT (dataset_mask.npz, dataset_cam_velocity.npy)\n"
        "otwierane wyłącznie w skryptach metryk / przy fladze --foe-source oracle\n"
        "Obliczanie: FPR, Precyzja, Czułość, F1, IoU, błąd 2D/3D FOE, jitter i czystość M3",
        fc="#fef2f2", ec="#dc2626", title_color="#991b1b",
        badge="TYLKO OCENA", badge_fc="#dc2626", lw=1.8, title_fs=9.8, body_fs=8.0,
    )

    arrow(
        ax, [(15.17, 2.34), (15.17, 1.90), (4.90, 1.90), (4.90, 1.62)],
        color="#6d28d9", lw=1.7, label="Potwierdzone ścieżki IMO i odfiltrowana maska zdarzeń (Moduł III)", label_pos=(10.0, 1.90),
    )
    arrow(
        ax, [(9.07, 0.93), (9.72, 0.93)],
        color="#dc2626", ls="--", lw=1.5, label="ocena", label_pos=(9.39, 1.11),
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT_PATH, dpi=210, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(DOCS_OUT_PATH, dpi=210, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved updated block diagram -> {OUT_PATH} & {DOCS_OUT_PATH}")


if __name__ == "__main__":
    build_diagram()
