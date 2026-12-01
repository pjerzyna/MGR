#!/usr/bin/env python3
"""Kompleksowa ewaluacja i wizualizacja porównawcza (Pakiet 1 + 2 + 3):
  - Ref A: Brak kompensacji (R(t) = I) + detektor spójności czasowej D
  - Ref B: Pomysł promotora — kompensacja SO(3) + klasyfikator kontrastowy / pik IWE
  - Moduł I: Nasz docelowy algorytm — kompensacja SO(3) + mapa spójności czasowej D = |E-L|/(E+L)

Dodatkowo mierzy zysk kontrastu/ostrości IWE (Var_comp / Var_raw oraz Max Peak)
i weryfikuje tryb --no-comp / --detector iwe_peak w silniku C++.
"""
import sys
import csv
import json
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import evimo2 as ev
from evimo2.kinematics import dilate

SEQUENCES = [
    ("scene6_dyn_train_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene6_dyn_train_03_000000", "Spoczynek (czyste IMO)", "Kat. I", 14.3),
    ("scene14_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000", "Czysta rotacja (wzorzec)", "Kat. II", -15.6),
    ("scene14_dyn_test_04_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000", "Czysta rotacja (mały ruch)", "Kat. II", -15.7),
    ("scene13_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_02_000000", "Szybka rotacja (stress FPR)", "Kat. II", -21.3),
    ("scene13_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "Ruch złożony (paralaksa)", "Kat. III", -30.9),
    ("scene15_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_02_000000", "Ruch złożony (duże IMO)", "Kat. III", -5.6),
    ("scene15_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_05_000000", "Ruch złożony (wysokie IMO)", "Kat. III", -5.6),
]

OUT_DIR = Path("results/v1_rotcomp/reference_comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CPP_BIN = Path("./cpp/bin/imo_detect")


def ec_find_series(info):
    for key in ("meta/frames", "frames", "meta"):
        if key in info and isinstance(info[key], (list, dict)):
            val = info[key]
            if isinstance(val, list):
                return {"frames": val}
            if isinstance(val, dict) and "frames" in val:
                return val
    return {}


def mask_outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    if not mask.any():
        return mask
    return dilate(mask, width) & ~mask


def compute_metrics(tp: int, fp: int, p_tot: int, n_tot: int):
    rec = tp / max(p_tot, 1)
    fpr = fp / max(n_tot, 1)
    prec = tp / max(tp + fp, 1)
    iou = tp / max(p_tot + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"recall": rec, "fpr": fpr, "precision": prec, "iou": iou, "f1": f1, "youden_j": rec - fpr}


def evaluate_sequence(seq_name, seq_path, desc, cat, lag_ms, max_frames=35, blur=3, tau=0.5, peak_ratio=1.5):
    seq_p = Path(seq_path)
    with open(seq_p / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(seq_p)
    t_ev, xy_ev, _ = ev.load_events(seq_p)
    raw_imu = np.load(seq_p / "dataset_imu.npy")
    cal_ts = raw_imu[:, 0]
    cal_w = ev.calibrated_gyro(raw_imu[:, 1:4])

    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(seq_p / "dataset_mask.npz")

    valid_fids = sorted(
        f for f in fts
        if f"mask_{f:010d}" in z_mask and t_ev[0] + 0.08 <= fts[f] <= t_ev[-1] - 0.08
    )
    if len(valid_fids) > max_frames:
        idx_sel = np.linspace(0, len(valid_fids) - 1, max_frames).astype(int)
        valid_fids = [valid_fids[i] for i in idx_sel]

    lag_s = lag_ms * 1e-3
    acc = {k: {"tp": 0, "fp": 0, "p": 0, "n": 0, "cl": 0} for k in ("ref_a", "ref_b", "mod1")}
    var_raw_list, var_comp_list = [], []
    peak_raw_list, peak_comp_list = [], []
    eval_frames = 0

    for fid in valid_fids:
        tsf = fts[fid]
        win = ev.prep_window(tsf, 0.040, t_ev, xy_ev, intr)
        if len(win["te"]) < 5000:
            continue

        te = win["te"]
        xs_raw, ys_raw = ev.warp(win, cal_ts, cal_w, None)
        xs_comp, ys_comp = ev.warp(win, cal_ts, cal_w, lag_s)

        st_raw = ev.iwe_contrast_stats(xs_raw, ys_raw)
        st_comp = ev.iwe_contrast_stats(xs_comp, ys_comp)
        var_raw_list.append(st_raw["variance"])
        var_comp_list.append(st_comp["variance"])
        peak_raw_list.append(st_raw["max_peak"])
        peak_comp_list.append(st_comp["max_peak"])

        pred_a, nc_a = ev.detect_imo(xs_raw, ys_raw, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=8)
        pred_b, nc_b = ev.detect_imo_iwe_peak(xs_comp, ys_comp, blur=blur, peak_ratio=peak_ratio, support=1.0, min_cells=8)
        pred_1, nc_1 = ev.detect_imo(xs_comp, ys_comp, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=8)

        excl, fmask = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
        px = np.clip(win["pix"][:, 0].astype(int), 0, 639)
        py = np.clip(win["pix"][:, 1].astype(int), 0, 479)
        posm = fmask[py, px]
        negm = ~excl[py, px]

        p_cnt = int(posm.sum())
        n_cnt = int(negm.sum())
        for key, pred, nc in (("ref_a", pred_a, nc_a), ("ref_b", pred_b, nc_b), ("mod1", pred_1, nc_1)):
            acc[key]["tp"] += int((pred & posm).sum())
            acc[key]["fp"] += int((pred & negm).sum())
            acc[key]["p"] += p_cnt
            acc[key]["n"] += n_cnt
            acc[key]["cl"] += nc
        eval_frames += 1

    m_a = compute_metrics(acc["ref_a"]["tp"], acc["ref_a"]["fp"], acc["ref_a"]["p"], acc["ref_a"]["n"])
    m_b = compute_metrics(acc["ref_b"]["tp"], acc["ref_b"]["fp"], acc["ref_b"]["p"], acc["ref_b"]["n"])
    m_1 = compute_metrics(acc["mod1"]["tp"], acc["mod1"]["fp"], acc["mod1"]["p"], acc["mod1"]["n"])

    mean_var_raw = float(np.mean(var_raw_list)) if var_raw_list else 0.0
    mean_var_comp = float(np.mean(var_comp_list)) if var_comp_list else 0.0
    mean_peak_raw = float(np.mean(peak_raw_list)) if peak_raw_list else 0.0
    mean_peak_comp = float(np.mean(peak_comp_list)) if peak_comp_list else 0.0

    return {
        "sequence": seq_name,
        "category": cat,
        "description": desc,
        "frames": eval_frames,
        "iwe_var_raw": mean_var_raw,
        "iwe_var_comp": mean_var_comp,
        "iwe_var_gain": mean_var_comp / max(mean_var_raw, 1e-12),
        "iwe_peak_raw": mean_peak_raw,
        "iwe_peak_comp": mean_peak_comp,
        "iwe_peak_gain": mean_peak_comp / max(mean_peak_raw, 1e-12),
        "ref_a": m_a,
        "ref_b": m_b,
        "mod1": m_1,
        "delta_fpr_pp": (m_1["fpr"] - m_a["fpr"]) * 100.0,
        "delta_prec_pp": (m_1["precision"] - m_a["precision"]) * 100.0,
        "delta_iou_pp": (m_1["iou"] - m_a["iou"]) * 100.0,
        "fpr_reduction_x": m_a["fpr"] / max(m_1["fpr"], 1e-6),
    }


def render_ab_panel(seq_path, seq_label, fid, lag_ms, save_path, blur=3, tau=0.5, peak_ratio=1.5, min_cells=12):
    """Renderuje planszę 3-kolumnową: Ref A (Brak comp) | Ref B (Kontrast/Pik IWE) | Moduł I (SO(3) + D)."""
    H, W = 480, 640
    seq_p = Path(seq_path)
    with open(seq_p / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(seq_p)
    t_ev, xy_ev, _ = ev.load_events(seq_p)
    raw_imu = np.load(seq_p / "dataset_imu.npy")
    cal_ts, cal_w = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4])
    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(seq_p / "dataset_mask.npz")

    tsf = fts[fid]
    win = ev.prep_window(tsf, 0.040, t_ev, xy_ev, intr)
    te = win["te"]

    xs_raw, ys_raw = ev.warp(win, cal_ts, cal_w, None)
    xs_comp, ys_comp = ev.warp(win, cal_ts, cal_w, lag_ms * 1e-3)

    st_raw = ev.iwe_contrast_stats(xs_raw, ys_raw)
    st_comp = ev.iwe_contrast_stats(xs_comp, ys_comp)
    var_gain = st_comp["variance"] / max(st_raw["variance"], 1e-12)
    peak_gain = st_comp["max_peak"] / max(st_raw["max_peak"], 1e-12)

    pred_a, nc_a = ev.detect_imo(xs_raw, ys_raw, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=min_cells)
    pred_b, nc_b = ev.detect_imo_iwe_peak(xs_comp, ys_comp, blur=blur, peak_ratio=peak_ratio, support=1.0, min_cells=min_cells)
    pred_1, nc_1 = ev.detect_imo(xs_comp, ys_comp, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=min_cells)

    excl, fmask = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
    px = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
    py = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
    posm, negm = fmask[py, px], ~excl[py, px]

    raw_mask = z_mask[f"mask_{fid:010d}"]
    imo_contour = np.zeros((H, W), bool)
    for uid in np.unique(raw_mask):
        if uid == 0:
            continue
        k = str(int(uid // 1000))
        if k in kin:
            idx = np.clip(np.searchsorted(kin[k]["ts"], tsf), 0, len(kin[k]["v"]) - 1)
            if float(kin[k]["v"][idx]) > 0.3:
                imo_contour |= mask_outline(raw_mask == uid, width=2)

    def make_panel_rgb(xs, ys, pred):
        xi = np.clip(xs.astype(int), 0, W - 1)
        yi = np.clip(ys.astype(int), 0, H - 1)
        bg = np.zeros((H, W), np.float32)
        tp_img = np.zeros((H, W), np.float32)
        fp_img = np.zeros((H, W), np.float32)

        is_bg = ~pred
        is_tp = pred & posm
        is_fp = pred & negm
        is_other = pred & (~posm) & (~negm)

        if is_bg.any():
            np.add.at(bg, (yi[is_bg], xi[is_bg]), 1)
        if is_tp.any():
            np.add.at(tp_img, (yi[is_tp], xi[is_tp]), 1)
        if (is_fp | is_other).any():
            np.add.at(fp_img, (yi[is_fp | is_other], xi[is_fp | is_other]), 1)

        bg_v = np.clip(bg / 4.0, 0, 1)
        tp_v = np.clip(tp_img / 3.0, 0, 1)
        fp_v = np.clip(fp_img / 3.0, 0, 1)

        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[..., 0] = bg_v * 0.30
        rgb[..., 1] = bg_v * 0.38
        rgb[..., 2] = bg_v * 0.50

        m_fp = fp_v > 0.05
        rgb[m_fp, 0] = 0.72 + 0.28 * fp_v[m_fp]
        rgb[m_fp, 1] = 0.14 + 0.14 * fp_v[m_fp]
        rgb[m_fp, 2] = 0.18 + 0.10 * fp_v[m_fp]

        m_tp = tp_v > 0.05
        rgb[m_tp, 0] = 0.10 + 0.12 * tp_v[m_tp]
        rgb[m_tp, 1] = 0.62 + 0.38 * tp_v[m_tp]
        rgb[m_tp, 2] = 0.20 + 0.15 * tp_v[m_tp]

        rgb[imo_contour] = [0.98, 0.80, 0.08]
        return rgb

    ma = compute_metrics(int((pred_a & posm).sum()), int((pred_a & negm).sum()), int(posm.sum()), int(negm.sum()))
    mb = compute_metrics(int((pred_b & posm).sum()), int((pred_b & negm).sum()), int(posm.sum()), int(negm.sum()))
    m1 = compute_metrics(int((pred_1 & posm).sum()), int((pred_1 & negm).sum()), int(posm.sum()), int(negm.sum()))

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 7.6), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.05, left=0.025, right=0.975, top=0.80, bottom=0.11)

    fig.suptitle(
        f"Porównanie Referencyjne: Brak kompensacji vs Pik IWE vs Moduł I — {seq_label} (Klatka {fid:03d})",
        color="#f8fafc", fontsize=16, fontweight="bold", y=0.955
    )
    dfpr = (m1["fpr"] - ma["fpr"]) * 100.0
    dprec = (m1["precision"] - ma["precision"]) * 100.0
    fig.text(
        0.5, 0.895,
        f"Zysk kontrastu po SO(3): Var(IWE) {st_raw['variance']:.3f} → {st_comp['variance']:.3f} ({var_gain:.2f}×)  |  "
        f"Max Peak: {st_raw['max_peak']:.1f} → {st_comp['max_peak']:.1f} ev/px ({peak_gain:.2f}×)  |  "
        f"Moduł I vs Brak comp: ΔFPR = {dfpr:+.1f} p.p., ΔPrecyzja = {dprec:+.1f} p.p.",
        color="#93c5fd", fontsize=11, ha="center", fontweight="bold"
    )

    panels = [
        (
            axes[0],
            make_panel_rgb(xs_raw, ys_raw, pred_a),
            f"[Ref A] Brak kompensacji (R = I)\n"
            f"FPR: {ma['fpr']:.1%}  |  Precyzja: {ma['precision']:.1%}  |  Czułość: {ma['recall']:.1%}\n"
            f"Klastry: {nc_a}  |  Var(IWE): {st_raw['variance']:.3f}",
            "#f87171",
        ),
        (
            axes[1],
            make_panel_rgb(xs_comp, ys_comp, pred_b),
            f"[Ref B] SO(3) + Pik/Kontrast IWE (pomysł promotora)\n"
            f"FPR: {mb['fpr']:.1%}  |  Precyzja: {mb['precision']:.1%}  |  Czułość: {mb['recall']:.1%}\n"
            f"Klastry: {nc_b}  |  Słabe krawędzie tła → fałszywe IMO",
            "#c084fc",
        ),
        (
            axes[2],
            make_panel_rgb(xs_comp, ys_comp, pred_1),
            f"[Moduł I] SO(3) + Spójność czasowa D = |E-L|/(E+L)\n"
            f"FPR: {m1['fpr']:.1%} ({dfpr:+.1f} p.p.)  |  Precyzja: {m1['precision']:.1%} ({dprec:+.1f} p.p.)\n"
            f"Klastry: {nc_1}  |  Var(IWE): {st_comp['variance']:.3f} ({var_gain:.2f}×)",
            "#4ade80",
        ),
    ]

    for ax, img, title, accent in panels:
        ax.imshow(img)
        ax.set_title(title, color="#e2e8f0", fontsize=10.5, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(accent)
            spine.set_linewidth(1.8)

    legend_elements = [
        Line2D([0], [0], color="#64748b", lw=4, label="Tło / Ego-motion (poprawnie odrzucone — TN)"),
        Line2D([0], [0], color="#22c55e", lw=4, label="Poprawna detekcja IMO (True Positive — TP)"),
        Line2D([0], [0], color="#ef4444", lw=4, label="Fałszywy alarm na tle (False Positive — FP)"),
        Line2D([0], [0], color="#facc15", lw=2.5, linestyle="--", label="Kontur obiektu IMO Ground Truth (Vicon)"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#111827",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=10,
        bbox_to_anchor=(0.5, 0.015),
    )

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def render_summary_chart(rows, save_path):
    """Zbiorczy wykres słupkowy na 7 sekwencjach EVIMO2: FPR, Precyzja i Zysk Kontrastu IWE."""
    labels = [r["sequence"].replace("_dyn_test_", "_").replace("_dyn_train_", "_").replace("_000000", "") for r in rows]
    x = np.arange(len(rows))
    w = 0.26

    fpr_a = [r["ref_a"]["fpr"] * 100 for r in rows]
    fpr_b = [r["ref_b"]["fpr"] * 100 for r in rows]
    fpr_1 = [r["mod1"]["fpr"] * 100 for r in rows]

    prec_a = [r["ref_a"]["precision"] * 100 for r in rows]
    prec_b = [r["ref_b"]["precision"] * 100 for r in rows]
    prec_1 = [r["mod1"]["precision"] * 100 for r in rows]

    vgain = [r["iwe_var_gain"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.22, left=0.05, right=0.98, top=0.82, bottom=0.20)
    fig.suptitle(
        "Porównanie Referencyjne na 7 Sekwencjach EVIMO2: Brak kompensacji vs Pik IWE vs Moduł I (τ=0.5, blur=3)",
        color="#f8fafc", fontsize=14.5, fontweight="bold", y=0.95
    )

    # 1. FPR (mniej = lepiej)
    ax = axes[0]
    ax.set_facecolor("#111827")
    ax.bar(x - w, fpr_a, width=w, color="#ef4444", label="Ref A: Brak comp (R=I)")
    ax.bar(x,     fpr_b, width=w, color="#a855f7", label="Ref B: SO(3) + Pik IWE")
    ax.bar(x + w, fpr_1, width=w, color="#22c55e", label="Moduł I: SO(3) + mapa D")
    ax.set_title("False Positive Rate (FPR) [%] — mniej = lepiej", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("FPR [%]", color="#cbd5e1")

    # 2. Precyzja (więcej = lepiej)
    ax = axes[1]
    ax.set_facecolor("#111827")
    ax.bar(x - w, prec_a, width=w, color="#ef4444", label="Ref A: Brak comp (R=I)")
    ax.bar(x,     prec_b, width=w, color="#a855f7", label="Ref B: SO(3) + Pik IWE")
    ax.bar(x + w, prec_1, width=w, color="#22c55e", label="Moduł I: SO(3) + mapa D")
    ax.set_title("Precyzja detekcji IMO [%] — więcej = lepiej", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Precyzja [%]", color="#cbd5e1")

    # 3. Zysk kontrastu IWE (Var_comp / Var_raw)
    ax = axes[2]
    ax.set_facecolor("#111827")
    colors_g = ["#38bdf8" if v >= 1.05 else "#64748b" for v in vgain]
    bars = ax.bar(x, vgain, width=0.55, color=colors_g)
    ax.axhline(1.0, color="#facc15", linestyle="--", lw=1.2, label="Brak zmiany (1.0×)")
    for b, v in zip(bars, vgain):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")
    ax.set_title("Zysk kontrastu IWE po SO(3): Var(comp) / Var(raw)", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Mnożnik kontrastu [×]", color="#cbd5e1")
    ax.set_ylim(0, max(vgain) * 1.2)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#cbd5e1")
        ax.grid(axis="y", color="#1f2937", linestyle="--", alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def verify_cpp_modes():
    """Uruchamia binarny silnik C++ w 3 trybach (--no-comp, --detector iwe_peak, Moduł I) na 2 sekwencjach."""
    cpp_results = []
    if not CPP_BIN.exists():
        return cpp_results

    test_seqs = [
        ("scene14_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000", -15.6),
        ("scene13_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", -30.9),
    ]
    modes = [
        ("Ref A (--no-comp)", ["--no-comp"]),
        ("Ref B (--detector iwe_peak)", ["--detector", "iwe_peak", "--peak-ratio", "1.5"]),
        ("Moduł I (SO(3) + D)", []),
    ]

    for seq_name, seq_path, lag_ms in test_seqs:
        for mode_label, extra_flags in modes:
            jf = OUT_DIR / f"cpp_{seq_name}_{mode_label.split()[0].lower()}_{mode_label.split()[1].lower()}.json"
            cmd = [
                str(CPP_BIN), seq_path,
                "--window-ms", "40", "--step-ms", "40", "--max-windows", "25",
                "--warmup", "2", "--blur", "3", "--tau", "0.5", "--lag-ms", str(lag_ms),
                "--json", str(jf),
            ] + extra_flags
            ret = subprocess.run(cmd, capture_output=True, text=True)
            if ret.returncode == 0 and jf.exists():
                with open(jf) as f:
                    d = json.load(f)
                d["mode_label"] = mode_label
                cpp_results.append(d)
    return cpp_results


def main():
    print("=== EWALUACJA PORÓWNAWCZA: REF A (NO-COMP) vs REF B (PIK IWE) vs MODUŁ I (SO3+D) ===")
    rows = []
    for seq_name, seq_path, desc, cat, lag_ms in SEQUENCES:
        r = evaluate_sequence(seq_name, seq_path, desc, cat, lag_ms)
        rows.append(r)
        print(
            f"{seq_name[:26]:26s} | VarGain={r['iwe_var_gain']:4.2f}x | "
            f"FPR: A={r['ref_a']['fpr']:5.1%} B={r['ref_b']['fpr']:5.1%} M1={r['mod1']['fpr']:5.1%} ({r['delta_fpr_pp']:+5.1f} pp) | "
            f"Prec: A={r['ref_a']['precision']:5.1%} B={r['ref_b']['precision']:5.1%} M1={r['mod1']['precision']:5.1%}"
        )

    # Zapis JSON i CSV
    with open(OUT_DIR / "reference_comparison_7seqs.json", "w") as f:
        json.dump(rows, f, indent=2)

    csv_path = OUT_DIR / "reference_comparison_7seqs.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "sequence", "category", "description", "frames",
            "iwe_var_raw", "iwe_var_comp", "iwe_var_gain", "iwe_peak_raw", "iwe_peak_comp",
            "ref_a_rec", "ref_a_fpr", "ref_a_prec", "ref_a_iou",
            "ref_b_rec", "ref_b_fpr", "ref_b_prec", "ref_b_iou",
            "mod1_rec", "mod1_fpr", "mod1_prec", "mod1_iou",
            "delta_fpr_pp", "delta_prec_pp", "fpr_reduction_x",
        ])
        for r in rows:
            w.writerow([
                r["sequence"], r["category"], r["description"], r["frames"],
                round(r["iwe_var_raw"], 4), round(r["iwe_var_comp"], 4), round(r["iwe_var_gain"], 3),
                round(r["iwe_peak_raw"], 2), round(r["iwe_peak_comp"], 2),
                round(r["ref_a"]["recall"], 4), round(r["ref_a"]["fpr"], 4), round(r["ref_a"]["precision"], 4), round(r["ref_a"]["iou"], 4),
                round(r["ref_b"]["recall"], 4), round(r["ref_b"]["fpr"], 4), round(r["ref_b"]["precision"], 4), round(r["ref_b"]["iou"], 4),
                round(r["mod1"]["recall"], 4), round(r["mod1"]["fpr"], 4), round(r["mod1"]["precision"], 4), round(r["mod1"]["iou"], 4),
                round(r["delta_fpr_pp"], 2), round(r["delta_prec_pp"], 2), round(r["fpr_reduction_x"], 2),
            ])

    # Zbiorczy wykres 7 sekwencji
    render_summary_chart(rows, OUT_DIR / "summary_chart_3methods.png")
    print(f"Zapisano wykres zbiorczy: {OUT_DIR / 'summary_chart_3methods.png'}")

    # Plansze A/B/C side-by-side
    panel_specs = [
        ("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000", "scene14_04 (dominująca rotacja)", 58, -15.7, "ab_comparison_scene14_04_frame58.png", 12),
        ("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000", "scene14_04 (dominująca rotacja)", 60, -15.7, "ab_comparison_scene14_04_frame60.png", 12),
        ("data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "scene13_01 (rotacja + translacja)", 55, -30.9, "ab_comparison_scene13_01_frame55.png", 16),
        ("data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "scene13_01 (rotacja + translacja)", 60, -30.9, "ab_comparison_scene13_01_frame60.png", 16),
    ]
    for sp, lbl, fid, lag_ms, fname, mc in panel_specs:
        out_p = OUT_DIR / fname
        render_ab_panel(sp, lbl, fid, lag_ms, out_p, min_cells=mc)
        print(f"Zapisano planszę A/B/C: {out_p}")

    # Weryfikacja silnika C++
    print("\n=== WERYFIKACJA SILNIKA C++ (3 TRYBY) ===")
    cpp_res = verify_cpp_modes()
    with open(OUT_DIR / "cpp_3modes_summary.json", "w") as f:
        json.dump(cpp_res, f, indent=2)
    for d in cpp_res:
        print(
            f"{d['sequence'][:26]:26s} | {d['mode_label']:28s} | "
            f"Var(IWE)={d['avg_iwe_var']:6.3f} | MaxPeak={d['avg_iwe_max_peak']:5.1f} | "
            f"IMO_ev={d['total_imo_events']:7d} | {d['avg_window_ms']:5.2f} ms/okno | RT={d['rt_factor']:4.2f}x"
        )

    print("\nZakończono pomyślnie!")


if __name__ == "__main__":
    main()
