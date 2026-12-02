#!/usr/bin/env python3
"""Kompleksowa ewaluacja finalnego potoku SOTA i diagnostyka wizualna FOE (ZERO GT).

Finalny stos SOTA (100% parytetu Python <-> C++17, zero Vicona / Ground Truth w detekcji):
  - Auto-Sync IMU-DVS: automatyczna synchronizacja czasowa MAP-CMax (Gallego 2018/2022)
  - Polaryzacja ON/OFF: dwukanałowa mapa residuów D_pol i rozdzielne Time Surfaces
  - Sobel 3x3 + Hesjan: filtr płaskości/krzywizny płaszczyzny czasowej (Ren ECCV 2024)
  - Cauchy-IRLS + JointSeg: odporna estymacja FOE i segmentacja łączna (Hua CVPR 2025)
  - Maska klastra: dokładny kontur klastra (dylatacja 1 kom.) zamiast prostokąta bbox

Porównuje w spójnych warunkach (punkty pracy tau=0.30 oraz tau=0.50, blur=3):
  1. Ref A   — Brak kompensacji (R = I)
  2. Moduł I — Kompensacja rotacji SO(3) (żyroskop IMU + Auto-Sync)
  3. Moduł II (Autonomiczny SOTA) — Pełny stos SOTA (ZERO GT!)
  4. Moduł II (Oracle) — Górna granica referencyjna z prędkością kamery z Vicona

Generuje w `results/v2_epipolar_foe/sota_eval/`:
  - Tabele CSV/JSON dla 7 sekwencji EVIMO2 (tau=0.30 oraz tau=0.50 + wyniki Auto-Sync),
  - Benchmarki wydajności C++17 (Moduł I vs Moduł II fixed 40ms vs Moduł II adaptive Dual-Trigger z --auto-lag),
  - 4-panelowe plansze diagnostyczne FOE & Normal Flow Cheirality (bez kolizji napisów),
  - Zbiorczy wykres 3-panelowy (FPR, F1, Wydajność C++),
  - Animację diagnostyczną GIF/WebP dla `scene13_01`.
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
from PIL import Image

import evimo2 as ev
from evimo2.kinematics import dilate

SEQUENCES = [
    ("scene6_dyn_train_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene6_dyn_train_03_000000", "Spoczynek", "Kat. I", 14.3),
    ("scene14_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000", "Czysta rotacja", "Kat. II", -15.6),
    ("scene14_dyn_test_04_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000", "Rotacja (mały ruch)", "Kat. II", -15.7),
    ("scene13_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_02_000000", "Szybka rotacja", "Kat. II", -21.3),
    ("scene13_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "Ruch złożony (paralaksa)", "Kat. III", -30.9),
    ("scene15_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_02_000000", "Ruch złożony (duże IMO)", "Kat. III", -5.6),
    ("scene15_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_05_000000", "Gigant IMO (spoczynek)", "Kat. III", -5.6),
]

OUT_DIR = Path("results/v2_epipolar_foe/sota_eval")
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
    return {"recall": rec, "fpr": fpr, "precision": prec, "iou": iou, "f1": f1}


def eval_sequence_both_taus(seq_name, seq_path, desc, cat, vicon_lag_ms, max_frames=30, blur=3, lag_ms_override=None):
    """Ocenia wszystkie 4 warianty jednocześnie dla tau=0.30 oraz tau=0.50 z automatyczną synchronizacją IMU-DVS."""
    H, W = 480, 640
    sp = Path(seq_path)
    with open(sp / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(sp)
    t_ev, xy_ev, p_ev = ev.load_events(sp)
    lut = ev.UndistortLUT(intr)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts, cal_w, raw_acc = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4]), raw_imu[:, 4:7]
    vel_gt = np.load(sp / "dataset_cam_velocity.npy")

    # Automatyczna synchronizacja czasowa IMU-DVS (MAP-CMax, ZERO GT!)
    if lag_ms_override is not None:
        sync_res = {
            "valid": False, "lag_s": lag_ms_override * 1e-3, "lag_ms": float(lag_ms_override),
            "n_windows": 0, "contrast_swing": 0.0, "reason": "manual",
        }
    else:
        sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut)
    lag_s = float(sync_res["lag_s"])

    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")

    valid_fids = sorted(
        f for f in fts
        if f"mask_{f:010d}" in z_mask and t_ev[0] + 0.08 <= fts[f] <= t_ev[-1] - 0.08
    )
    if len(valid_fids) > max_frames:
        idx_sel = np.linspace(0, len(valid_fids) - 1, max_frames).astype(int)
        valid_fids = [valid_fids[i] for i in idx_sel]

    taus = (0.3, 0.5)
    acc = {tau: {k: {"tp": 0, "fp": 0, "p": 0, "n": 0} for k in ("ref_a", "mod1", "mod2_self", "mod2_oracle")} for tau in taus}
    err_2d_list = []
    foe_active = 0
    total_frames = 0

    for fid in valid_fids:
        tsf = fts[fid]
        wlen = 0.040
        win = ev.prep_window(tsf, wlen, t_ev, xy_ev, intr, lut=lut, p=p_ev)
        if len(win["te"]) < 5000:
            continue
        te = win["te"]
        pe = win["pe"]
        xs_raw, ys_raw = ev.warp(win, cal_ts, cal_w, None)
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

        excl, fmask = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
        px = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        posm, negm = fmask[py, px], ~excl[py, px]
        p_cnt, n_cnt = int(posm.sum()), int(negm.sum())

        idx_v = np.clip(np.searchsorted(vel_gt[:, 0], tsf), 0, len(vel_gt) - 1)
        v_gt = vel_gt[idx_v, 1:4]
        spd_gt = float(np.linalg.norm(v_gt))

        counted_foe = False
        for tau in taus:
            pred_a, _ = ev.detect_imo(xs_raw, ys_raw, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=8, pe=pe)
            res_self = ev.detect_imo_v2(
                xs_c, ys_c, te, tsf, intr, wlen=wlen, blur=blur, tau=tau,
                imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            )
            res_orc = ev.detect_imo_v2(
                xs_c, ys_c, te, tsf, intr, wlen=wlen, blur=blur, tau=tau,
                v_cam_override=v_gt, pe=pe,
            )

            if not counted_foe:
                counted_foe = True
                if res_self["foe"]["valid"]:
                    foe_active += 1
                    if spd_gt >= 0.08:
                        v_gt_u = v_gt / spd_gt
                        a2 = [
                            np.degrees(np.arccos(np.clip(np.dot(
                                ev.epipolar_direction(uu, vv, v_gt_u, intr)[0],
                                ev.epipolar_direction(uu, vv, res_self["foe"]["v_dir"], intr)[0]
                            ), -1.0, 1.0)))
                            for uu in (160, 320, 480) for vv in (120, 240, 360)
                        ]
                        err_2d_list.append(float(np.mean(a2)))

            for key, pr in (
                ("ref_a", pred_a),
                ("mod1", res_self["pred_v1"]),
                ("mod2_self", res_self["pred_v2"]),
                ("mod2_oracle", res_orc["pred_v2"]),
            ):
                acc[tau][key]["tp"] += int((pr & posm).sum())
                acc[tau][key]["fp"] += int((pr & negm).sum())
                acc[tau][key]["p"] += p_cnt
                acc[tau][key]["n"] += n_cnt
        total_frames += 1

    out = {
        "sequence": seq_name,
        "category": cat,
        "description": desc,
        "frames": total_frames,
        "vicon_lag_ms": float(vicon_lag_ms),
        "auto_lag_ms": float(sync_res["lag_ms"]),
        "auto_lag_valid": bool(sync_res["valid"]),
        "auto_lag_reason": str(sync_res["reason"]),
        "auto_lag_swing": float(sync_res["contrast_swing"]),
        "foe_active_pct": 100.0 * foe_active / max(total_frames, 1),
        "med_2d_epi_err_deg": float(np.median(err_2d_list)) if err_2d_list else None,
        "by_tau": {},
    }
    for tau in taus:
        d = {}
        for k in ("ref_a", "mod1", "mod2_self", "mod2_oracle"):
            d[k] = compute_metrics(acc[tau][k]["tp"], acc[tau][k]["fp"], acc[tau][k]["p"], acc[tau][k]["n"])
        d["fpr_red_vs_m1"] = d["mod1"]["fpr"] / max(d["mod2_self"]["fpr"], 1e-6)
        d["fpr_red_vs_raw"] = d["ref_a"]["fpr"] / max(d["mod2_self"]["fpr"], 1e-6)
        out["by_tau"][f"{tau:.1f}"] = d
    return out


def benchmark_cpp_suite():
    """Uruchamia binarny silnik C++17 na 7 sekwencjach w 3 konfiguracjach: Moduł I, Moduł II fixed, Moduł II adaptive."""
    rows = []
    if not CPP_BIN.exists():
        return rows
    configs = [
        ("mod1_fixed", ["--slice-mode", "fixed"]),
        ("mod2_fixed", ["--epipolar", "--foe-source", "events", "--slice-mode", "fixed"]),
        ("mod2_adaptive", ["--epipolar", "--foe-source", "events", "--slice-mode", "adaptive"]),
    ]
    for seq_name, seq_path, desc, cat, _vicon_lag_ms in SEQUENCES:
        entry = {"sequence": seq_name, "category": cat, "description": desc}
        for cname, flags in configs:
            jf = OUT_DIR / f"cpp_{seq_name}_{cname}.json"
            cmd = [
                str(CPP_BIN), seq_path,
                "--window-ms", "40", "--step-ms", "40", "--max-windows", "25",
                "--warmup", "2", "--blur", "3", "--tau", "0.3", "--auto-lag",
                "--json", str(jf),
            ] + flags
            ret = subprocess.run(cmd, capture_output=True, text=True)
            if ret.returncode == 0 and jf.exists():
                with open(jf) as f:
                    entry[cname] = json.load(f)
        rows.append(entry)
    return rows


def render_foe_diagnostic_quad(seq_path, seq_label, fid, lag_ms, save_path, tau=0.3, blur=3):
    """Renderuje 4-panelową planszę diagnostyczną FOE & Normal Flow Cheirality (bez kolizji napisów)."""
    H, W = 480, 640
    sp = Path(seq_path)
    with open(sp / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(sp)
    t_ev, xy_ev, p_ev = ev.load_events(sp)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts, cal_w, raw_acc = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4]), raw_imu[:, 4:7]
    vel_gt = np.load(sp / "dataset_cam_velocity.npy")

    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")

    tsf = fts[fid]
    wlen = 0.040
    win = ev.prep_window(tsf, wlen, t_ev, xy_ev, intr, p=p_ev)
    te = win["te"]
    pe = win["pe"]
    xs_raw, ys_raw = ev.warp(win, cal_ts, cal_w, None)
    xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_ms * 1e-3)

    pred_a, nc_a = ev.detect_imo(xs_raw, ys_raw, te, tsf, blur=blur, tau=tau, support=1.0, min_cells=8, pe=pe)
    res_v2 = ev.detect_imo_v2(
        xs_c, ys_c, te, tsf, intr, wlen=wlen, blur=blur, tau=tau,
        imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
    )
    pred_v1 = res_v2["pred_v1"]
    pred_v2 = res_v2["pred_v2"]
    foe = res_v2["foe"]
    ts_res = res_v2["time_surface"]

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

    idx_v = np.clip(np.searchsorted(vel_gt[:, 0], tsf), 0, len(vel_gt) - 1)
    v_gt = vel_gt[idx_v, 1:4]
    spd_gt = float(np.linalg.norm(v_gt))
    err_2d = None
    if foe["valid"] and spd_gt >= 0.05:
        v_gt_u = v_gt / spd_gt
        a2 = [
            np.degrees(np.arccos(np.clip(np.dot(
                ev.epipolar_direction(uu, vv, v_gt_u, intr)[0],
                ev.epipolar_direction(uu, vv, foe["v_dir"], intr)[0]
            ), -1.0, 1.0)))
            for uu in (160, 320, 480) for vv in (120, 240, 360)
        ]
        err_2d = float(np.mean(a2))

    ma = compute_metrics(int((pred_a & posm).sum()), int((pred_a & negm).sum()), int(posm.sum()), int(negm.sum()))
    m1 = compute_metrics(int((pred_v1 & posm).sum()), int((pred_v1 & negm).sum()), int(posm.sum()), int(negm.sum()))
    m2 = compute_metrics(int((pred_v2 & posm).sum()), int((pred_v2 & negm).sum()), int(posm.sum()), int(negm.sum()))

    def render_ev_panel(xs, ys, pred, rejected_mask=None):
        xi = np.clip(xs.astype(int), 0, W - 1)
        yi = np.clip(ys.astype(int), 0, H - 1)
        bg = np.zeros((H, W), np.float32)
        tp_i = np.zeros((H, W), np.float32)
        fp_i = np.zeros((H, W), np.float32)
        rej_i = np.zeros((H, W), np.float32)

        is_rej = rejected_mask if rejected_mask is not None else np.zeros(len(xs), bool)
        is_bg = (~pred) & (~is_rej)
        is_tp = pred & posm
        is_fp = pred & (~posm)

        if is_bg.any(): np.add.at(bg, (yi[is_bg], xi[is_bg]), 1)
        if is_rej.any(): np.add.at(rej_i, (yi[is_rej], xi[is_rej]), 1)
        if is_tp.any(): np.add.at(tp_i, (yi[is_tp], xi[is_tp]), 1)
        if is_fp.any(): np.add.at(fp_i, (yi[is_fp], xi[is_fp]), 1)

        bg_v = np.clip(bg / 4.0, 0, 1)
        rej_v = np.clip(rej_i / 3.0, 0, 1)
        tp_v = np.clip(tp_i / 3.0, 0, 1)
        fp_v = np.clip(fp_i / 3.0, 0, 1)

        rgb = np.zeros((H, W, 3), np.float32)
        rgb[..., 0] = bg_v * 0.28
        rgb[..., 1] = bg_v * 0.35
        rgb[..., 2] = bg_v * 0.48

        mr = rej_v > 0.05
        rgb[mr, 0] = 0.55 + 0.25 * rej_v[mr]
        rgb[mr, 1] = 0.22 + 0.15 * rej_v[mr]
        rgb[mr, 2] = 0.78 + 0.22 * rej_v[mr]

        mf = fp_v > 0.05
        rgb[mf, 0] = 0.76 + 0.24 * fp_v[mf]
        rgb[mf, 1] = 0.14 + 0.12 * fp_v[mf]
        rgb[mf, 2] = 0.18 + 0.10 * fp_v[mf]

        mt = tp_v > 0.05
        rgb[mt, 0] = 0.08 + 0.12 * tp_v[mt]
        rgb[mt, 1] = 0.65 + 0.35 * tp_v[mt]
        rgb[mt, 2] = 0.20 + 0.15 * tp_v[mt]

        rgb[imo_contour] = [0.98, 0.80, 0.08]
        return rgb

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 13.6), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.06, hspace=0.23, left=0.035, right=0.965, top=0.875, bottom=0.07)

    err_str = f"Błąd 2D pola FOE: {err_2d:.1f}°" if err_2d is not None else "Kamera statyczna / brak translacji"
    fig.suptitle(
        f"Diagnostyka Finalnego Potoku SOTA (Auto-Sync + ON/OFF + Sobel/Hesjan + IRLS/JointSeg) — {seq_label}",
        color="#f8fafc", fontsize=14.5, fontweight="bold", y=0.968
    )
    fig.text(
        0.5, 0.933,
        f"Klatka: {fid:03d}  |  t = {tsf:.3f} s  |  Auto-Sync d = {lag_ms:+.1f} ms  |  τ = {tau:.2f}  |  "
        f"FOE: {'TAK' if foe['valid'] else 'ZUPT'}  |  "
        f"Inliers: {foe['inlier_frac']:.1%}  |  Pokrycie: {foe['tile_coverage']:.0%}  |  {err_str}",
        color="#93c5fd", fontsize=10.2, ha="center", fontweight="bold"
    )

    # ==========================================================
    # Panel [1]: Powierzchnia czasu T_norm + Wektory Normal Flow + Pole FOE
    # ==========================================================
    ax1 = axes[0, 0]
    ax1.set_facecolor("#030712")
    if ts_res is not None:
        T_norm, valid_T = ts_res
        # Rozciągnięcie 320x240 -> 640x480 do spójnej osi współrzędnych
        T_vis = np.ma.masked_where(~valid_T, T_norm)
        cmap = plt.cm.coolwarm.copy()
        cmap.set_bad(color="#050811")
        ax1.imshow(T_vis, cmap=cmap, vmin=-0.35, vmax=0.35, extent=[0, W, H, 0], interpolation="nearest")

        # Wektory Normal Flow na rzadkiej siatce co 12 px pół-rozdzielczości (24 px pełnej)
        Hs, Ws = T_norm.shape
        gy, gx = np.meshgrid(np.arange(8, Hs - 8, 12), np.arange(8, Ws - 8, 12), indexing="ij")
        gy, gx = gy.ravel(), gx.ravel()
        vok = valid_T[gy, gx] & valid_T[gy, gx - 1] & valid_T[gy, gx + 1] & valid_T[gy - 1, gx] & valid_T[gy + 1, gx]
        gy, gx = gy[vok], gx[vok]
        dTx = 0.5 * (T_norm[gy, gx + 1] - T_norm[gy, gx - 1])
        dTy = 0.5 * (T_norm[gy + 1, gx] - T_norm[gy - 1, gx])
        gn = np.hypot(dTx, dTy)
        km = gn > 0.0125
        if km.any():
            uf = (gx[km] + 0.5) * 2.0
            vf = (gy[km] + 0.5) * 2.0
            nx = dTx[km] / gn[km]
            ny = dTy[km] / gn[km]
            if foe["valid"]:
                v_d = foe["v_dir"]
                fx, fy, cx_i, cy_i = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
                ud = fx * (-v_d[0] + ((uf - cx_i) / fx) * v_d[2])
                vd = fy * (-v_d[1] + ((vf - cy_i) / fy) * v_d[2])
                en = np.hypot(ud, vd) + 1e-9
                dots = (ud / en) * nx + (vd / en) * ny
                inlier_m = dots >= -0.05
                # Zgodne z cheiralnością (cyjan) vs naruszenia (pomarańczowy — kandydaci IMO!)
                if inlier_m.any():
                    ax1.quiver(uf[inlier_m], vf[inlier_m], nx[inlier_m], ny[inlier_m],
                               angles="xy", scale_units="xy", scale=0.065, color="#38bdf8", width=0.0032, alpha=0.85, zorder=5)
                if (~inlier_m).any():
                    ax1.quiver(uf[~inlier_m], vf[~inlier_m], nx[~inlier_m], ny[~inlier_m],
                               angles="xy", scale_units="xy", scale=0.055, color="#fb923c", width=0.0042, alpha=0.95, zorder=6)

                # Rysuj teoretyczne pole linii epipolarnych (rzadka siatka białych strzałek)
                ey, ex = np.meshgrid(np.linspace(60, H - 60, 5), np.linspace(80, W - 80, 6), indexing="ij")
                ex, ey = ex.ravel(), ey.ravel()
                eud = fx * (-v_d[0] + ((ex - cx_i) / fx) * v_d[2])
                evd = fy * (-v_d[1] + ((ey - cy_i) / fy) * v_d[2])
                een = np.hypot(eud, evd) + 1e-9
                ax1.quiver(ex, ey, eud / een, evd / een,
                           angles="xy", scale_units="xy", scale=0.032, color="#f8fafc", width=0.0025, alpha=0.45, zorder=4)

                # Rysuj punkt FOE jeśli leży w okolicach kadru
                if abs(v_d[2]) > 0.15:
                    fu = fx * (v_d[0] / v_d[2]) + cx_i
                    fv = fy * (v_d[1] / v_d[2]) + cy_i
                    if -20 <= fu <= W + 20 and -20 <= fv <= H + 20:
                        ax1.plot(np.clip(fu, 8, W - 8), np.clip(fv, 8, H - 8), "*", color="#ef4444",
                                 markersize=15, markeredgecolor="white", markeredgewidth=1.0, zorder=9)
            else:
                ax1.quiver(uf, vf, nx, ny, angles="xy", scale_units="xy", scale=0.065, color="#94a3b8", width=0.003, alpha=0.7)

    # Kontur GT IMO dla kontekstu na Panelu 1
    if imo_contour.any():
        ov = np.zeros((H, W, 4), np.float32)
        ov[imo_contour] = [0.98, 0.80, 0.08, 0.9]
        ax1.imshow(ov, extent=[0, W, H, 0], zorder=7)

    ax1.set_xlim(0, W)
    ax1.set_ylim(H, 0)
    ax1.set_title(
        "[1] Diagnostyka FOE: Znormalizowane SAE T/wlen + Normal Flow\n"
        "Cyjan: Normal Flow zgodny z FOE (tło) | Pomarańcz: naruszenie cheiralności (IMO)",
        color="#e2e8f0", fontsize=10.5, pad=8
    )

    # ==========================================================
    # Panel [2]: Ref A — Brak kompensacji (R = I)
    # ==========================================================
    ax2 = axes[0, 1]
    ax2.imshow(render_ev_panel(xs_raw, ys_raw, pred_a))
    ax2.set_title(
        f"[2] Ref A: Brak kompensacji (R = I) — {nc_a} klastrów\n"
        f"FPR: {ma['fpr']:.1%}  |  Precyzja: {ma['precision']:.1%}  |  Czułość: {ma['recall']:.1%}  |  F1: {ma['f1']:.1%}",
        color="#fca5a5", fontsize=10.5, pad=8
    )

    # ==========================================================
    # Panel [3]: Moduł I — Kompensacja SO(3)
    # ==========================================================
    ax3 = axes[1, 0]
    ax3.imshow(render_ev_panel(xs_c, ys_c, pred_v1))
    ax3.set_title(
        f"[3] Moduł I: Kompensacja rotacji SO(3) — {res_v2['n_clusters_v1']} klastrów\n"
        f"FPR: {m1['fpr']:.1%}  |  Precyzja: {m1['precision']:.1%}  |  Czułość: {m1['recall']:.1%}  |  F1: {m1['f1']:.1%}",
        color="#fcd34d", fontsize=10.5, pad=8
    )

    # ==========================================================
    # Panel [4]: Moduł II — Autonomiczny Normal Flow Cheirality FOE (ZERO GT!)
    # ==========================================================
    ax4 = axes[1, 1]
    rejected_bg = pred_v1 & (~pred_v2)
    ax4.imshow(render_ev_panel(xs_c, ys_c, pred_v2, rejected_mask=rejected_bg))
    dfpr = (m2["fpr"] - m1["fpr"]) * 100.0
    dprec = (m2["precision"] - m1["precision"]) * 100.0
    df1 = (m2["f1"] - m1["f1"]) * 100.0
    ax4.set_title(
        f"[4] Moduł II: Autonomiczny Normal Flow FOE ({res_v2['n_clusters_v1']}→{res_v2['n_clusters_v2']} klastrów, ZERO GT)\n"
        f"FPR: {m2['fpr']:.1%} ({dfpr:+.1f} p.p.)  |  Precyzja: {m2['precision']:.1%} ({dprec:+.1f} p.p.)  |  F1: {m2['f1']:.1%} ({df1:+.1f} p.p.)",
        color="#86efac", fontsize=10.5, pad=8
    )

    legend_elements = [
        Line2D([0], [0], color="#64748b", lw=4, label="Tło / Ego-motion (TN)"),
        Line2D([0], [0], color="#a855f7", lw=4, label="Paralaksa odrzucona przez FOE Cheirality"),
        Line2D([0], [0], color="#22c55e", lw=4, label="Poprawna detekcja IMO (TP)"),
        Line2D([0], [0], color="#ef4444", lw=4, label="Fałszywy alarm (FP)"),
        Line2D([0], [0], color="#facc15", lw=2.5, linestyle="--", label="Kontur GT IMO (Vicon)"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=5, frameon=True,
        facecolor="#111827", edgecolor="#334155", labelcolor="#e2e8f0",
        fontsize=9.5, bbox_to_anchor=(0.5, 0.012),
    )

    for ax, col in zip(axes.flat, ("#38bdf8", "#f87171", "#fbbf24", "#22c55e")):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_b in ax.spines.values():
            sp_b.set_color(col)
            sp_b.set_linewidth(1.5)

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def render_summary_chart(qual_rows, cpp_rows, save_path, tau_key="0.3"):
    """Zbiorczy wykres 3-panelowy: FPR, F1 oraz Wydajność C++ (fixed vs adaptive)."""
    labels = [r["sequence"].replace("_dyn_test_", "_").replace("_dyn_train_", "_").replace("_000000", "") for r in qual_rows]
    x = np.arange(len(qual_rows))
    w = 0.21

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4), facecolor="#0b0f19")
    fig.subplots_adjust(wspace=0.22, left=0.045, right=0.985, top=0.82, bottom=0.20)
    fig.suptitle(
        f"Finalny Potok SOTA (Auto-Sync + ON/OFF + Sobel/Hesjan + IRLS/JointSeg + Maska, ZERO GT) — 7 Sekwencji EVIMO2 (τ={tau_key})",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.95
    )

    # Panel 1: FPR
    ax = axes[0]
    ax.set_facecolor("#111827")
    ax.bar(x - 1.5*w, [r["by_tau"][tau_key]["ref_a"]["fpr"]*100 for r in qual_rows], width=w, color="#ef4444", label="Ref A (Brak comp)")
    ax.bar(x - 0.5*w, [r["by_tau"][tau_key]["mod1"]["fpr"]*100 for r in qual_rows], width=w, color="#f59e0b", label="Moduł I (SO(3))")
    ax.bar(x + 0.5*w, [r["by_tau"][tau_key]["mod2_self"]["fpr"]*100 for r in qual_rows], width=w, color="#22c55e", label="Moduł II Auto FOE (bez GT)")
    ax.bar(x + 1.5*w, [r["by_tau"][tau_key]["mod2_oracle"]["fpr"]*100 for r in qual_rows], width=w, color="#38bdf8", label="Moduł II Oracle (Vicon)")
    ax.set_title("False Positive Rate (FPR) [%] — mniej = lepiej", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("FPR [%]", color="#cbd5e1")

    # Panel 2: F1
    ax = axes[1]
    ax.set_facecolor("#111827")
    ax.bar(x - 1.5*w, [r["by_tau"][tau_key]["ref_a"]["f1"]*100 for r in qual_rows], width=w, color="#ef4444", label="Ref A (Brak comp)")
    ax.bar(x - 0.5*w, [r["by_tau"][tau_key]["mod1"]["f1"]*100 for r in qual_rows], width=w, color="#f59e0b", label="Moduł I (SO(3))")
    ax.bar(x + 0.5*w, [r["by_tau"][tau_key]["mod2_self"]["f1"]*100 for r in qual_rows], width=w, color="#22c55e", label="Moduł II Auto FOE (bez GT)")
    ax.bar(x + 1.5*w, [r["by_tau"][tau_key]["mod2_oracle"]["f1"]*100 for r in qual_rows], width=w, color="#38bdf8", label="Moduł II Oracle (Vicon)")
    ax.set_title("Miara F1 detekcji IMO [%] — więcej = lepiej", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("F1 [%]", color="#cbd5e1")

    # Panel 3: C++ średni czas per okno [ms]
    ax = axes[2]
    ax.set_facecolor("#111827")
    w3 = 0.26
    t_m1 = [c.get("mod1_fixed", {}).get("avg_window_ms", 0) for c in cpp_rows]
    t_m2f = [c.get("mod2_fixed", {}).get("avg_window_ms", 0) for c in cpp_rows]
    t_m2a = [c.get("mod2_adaptive", {}).get("avg_window_ms", 0) for c in cpp_rows]
    ax.bar(x - w3, t_m1, width=w3, color="#f59e0b", label="Moduł I (fixed 40ms)")
    ax.bar(x,      t_m2f, width=w3, color="#22c55e", label="Moduł II Auto FOE (fixed 40ms)")
    ax.bar(x + w3, t_m2a, width=w3, color="#a855f7", label="Moduł II Auto FOE (adaptive 10-40ms)")
    ax.axhline(40.0, color="#facc15", linestyle="--", lw=1.2, label="Budżet RT dla okna 40 ms")
    ax.set_title("Średni czas obliczeń C++17 [ms/okno] — mniej = lepiej", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Czas na okno [ms]", color="#cbd5e1")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#cbd5e1")
        ax.grid(axis="y", color="#1f2937", linestyle="--", alpha=0.8)
        for sp_b in ax.spines.values():
            sp_b.set_color("#334155")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2)

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def main():
    print("=== EWALUACJA FINALNEGO POTOKU SOTA (AUTO-SYNC + ON/OFF + SOBEL/HESJAN + IRLS/JOINTSEG + MASKA, ZERO GT) ===")
    qual_rows = []
    auto_lags_by_seq = {}
    for seq_name, seq_path, desc, cat, vicon_lag_ms in SEQUENCES:
        r = eval_sequence_both_taus(seq_name, seq_path, desc, cat, vicon_lag_ms)
        qual_rows.append(r)
        auto_lags_by_seq[seq_name] = r["auto_lag_ms"]
        d3 = r["by_tau"]["0.3"]
        d5 = r["by_tau"]["0.5"]
        e2 = f"{r['med_2d_epi_err_deg']:4.1f}°" if r["med_2d_epi_err_deg"] is not None else "  n/a"
        lag_tag = f"{r['auto_lag_ms']:+5.1f}ms({'OK' if r['auto_lag_valid'] else 'FB'})"
        print(
            f"{seq_name[:26]:26s} | lag={lag_tag:12s} | err2D={e2} | "
            f"[τ=0.3] FPR: {d3['ref_a']['fpr']:4.1%}->{d3['mod1']['fpr']:4.1%}->{d3['mod2_self']['fpr']:4.1%} "
            f"F1: {d3['mod1']['f1']:4.1%}->{d3['mod2_self']['f1']:4.1%} | "
            f"[τ=0.5] FPR: {d5['ref_a']['fpr']:4.1%}->{d5['mod1']['fpr']:4.1%}->{d5['mod2_self']['fpr']:4.1%} "
            f"Prec: {d5['mod1']['precision']:4.1%}->{d5['mod2_self']['precision']:4.1%}"
        )

    with open(OUT_DIR / "sota_quality_7seqs.json", "w") as f:
        json.dump(qual_rows, f, indent=2)

    # Zapis CSV zbiorczego (oba punkty pracy tau=0.3 i tau=0.5 + Auto-Sync)
    with open(OUT_DIR / "sota_quality_7seqs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "sequence", "category", "tau", "vicon_lag_ms", "auto_lag_ms", "auto_lag_valid",
            "med_2d_epi_err_deg",
            "ref_a_fpr", "mod1_fpr", "mod2_self_fpr", "mod2_oracle_fpr",
            "ref_a_prec", "mod1_prec", "mod2_self_prec", "mod2_oracle_prec",
            "ref_a_rec", "mod1_rec", "mod2_self_rec",
            "mod1_f1", "mod2_self_f1", "mod2_oracle_f1", "fpr_red_vs_m1",
        ])
        for r in qual_rows:
            for tk in ("0.3", "0.5"):
                d = r["by_tau"][tk]
                w.writerow([
                    r["sequence"], r["category"], tk,
                    round(r["vicon_lag_ms"], 2), round(r["auto_lag_ms"], 2), int(r["auto_lag_valid"]),
                    round(r["med_2d_epi_err_deg"], 2) if r["med_2d_epi_err_deg"] is not None else "",
                    round(d["ref_a"]["fpr"], 4), round(d["mod1"]["fpr"], 4), round(d["mod2_self"]["fpr"], 4), round(d["mod2_oracle"]["fpr"], 4),
                    round(d["ref_a"]["precision"], 4), round(d["mod1"]["precision"], 4), round(d["mod2_self"]["precision"], 4), round(d["mod2_oracle"]["precision"], 4),
                    round(d["ref_a"]["recall"], 4), round(d["mod1"]["recall"], 4), round(d["mod2_self"]["recall"], 4),
                    round(d["mod1"]["f1"], 4), round(d["mod2_self"]["f1"], 4), round(d["mod2_oracle"]["f1"], 4),
                    round(d["fpr_red_vs_m1"], 2),
                ])

    print("\n=== BENCHMARK C++17 (--auto-lag): Moduł I vs Moduł II fixed (40ms) vs Moduł II adaptive (10-40ms) ===")
    cpp_rows = benchmark_cpp_suite()
    with open(OUT_DIR / "sota_cpp_7seqs.json", "w") as f:
        json.dump(cpp_rows, f, indent=2)
    for c in cpp_rows:
        m1 = c.get("mod1_fixed", {})
        m2f = c.get("mod2_fixed", {})
        m2a = c.get("mod2_adaptive", {})
        print(
            f"{c['sequence'][:26]:26s} | "
            f"sync={m2f.get('lag_ms',0):+5.1f}ms ({m2f.get('lag_sync_time_ms',0):5.1f}ms) | "
            f"M1={m1.get('avg_window_ms',0):5.2f}ms ({m1.get('rt_factor',0):4.2f}x) | "
            f"M2_fix={m2f.get('avg_window_ms',0):5.2f}ms ({m2f.get('rt_factor',0):4.2f}x, epi={m2f.get('avg_epipolar_ms',0):4.2f}ms) | "
            f"M2_adp={m2a.get('avg_window_ms',0):5.2f}ms ({m2a.get('rt_factor',0):4.2f}x, epi={m2a.get('avg_epipolar_ms',0):4.2f}ms)"
        )

    # Wykres zbiorczy
    render_summary_chart(qual_rows, cpp_rows, OUT_DIR / "summary_sota_v1_vs_v2_tau03.png", tau_key="0.3")
    render_summary_chart(qual_rows, cpp_rows, OUT_DIR / "summary_sota_v1_vs_v2_tau05.png", tau_key="0.5")
    print(f"Zapisano wykresy zbiorcze w {OUT_DIR}/")

    # 4-panelowe plansze diagnostyczne FOE (z automatycznie wyznaczonym lag_ms — ZERO GT!)
    lag_13_01 = auto_lags_by_seq["scene13_dyn_test_01_000000"]
    lag_14_05 = auto_lags_by_seq["scene14_dyn_test_05_000000"]
    lag_14_04 = auto_lags_by_seq["scene14_dyn_test_04_000000"]
    diag_specs = [
        ("data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "scene13_01 (silna paralaksa translacyjna)", 55, lag_13_01, "foe_diag_scene13_01_f55.png", 0.3),
        ("data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "scene13_01 (silna paralaksa translacyjna)", 60, lag_13_01, "foe_diag_scene13_01_f60.png", 0.3),
        ("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000", "scene14_05 (dominująca rotacja)", 85, lag_14_05, "foe_diag_scene14_05_f85.png", 0.3),
        ("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000", "scene14_04 (rotacja + mały ruch)", 60, lag_14_04, "foe_diag_scene14_04_f60.png", 0.5),
    ]
    for sp, lbl, fid, lag_ms, fname, tau in diag_specs:
        out_p = OUT_DIR / fname
        render_foe_diagnostic_quad(sp, lbl, fid, lag_ms, out_p, tau=tau)
        print(f"Zapisano planszę diagnostyczną FOE: {out_p}")

    # Animacja diagnostyczna GIF/WebP dla scene13_01 (klatki 48..60)
    print("\nGenerowanie animacji diagnostycznej FOE dla scene13_01 (klatki 48..60)...")
    anim_dir = OUT_DIR / "anim_scene13_01"
    anim_dir.mkdir(parents=True, exist_ok=True)
    anim_pngs = []
    for fid in range(48, 61):
        p = anim_dir / f"frame_{fid:04d}.png"
        render_foe_diagnostic_quad(
            "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000",
            "scene13_01 (silna paralaksa translacyjna)", fid, lag_13_01, p, tau=0.3
        )
        anim_pngs.append(p)
    frames = [Image.open(p).convert("RGB") for p in anim_pngs]
    w_im, h_im = frames[0].size
    sc = 1280 / w_im
    frames_sc = [im.resize((int(w_im * sc), int(h_im * sc)), Image.Resampling.LANCZOS) for im in frames]
    gif_p = OUT_DIR / "foe_diagnostics_scene13_01.gif"
    webp_p = OUT_DIR / "foe_diagnostics_scene13_01.webp"
    frames_sc[0].save(gif_p, save_all=True, append_images=frames_sc[1:], duration=140, loop=0, optimize=True)
    frames_sc[0].save(webp_p, format="WEBP", save_all=True, append_images=frames_sc[1:], duration=140, loop=0, quality=90)
    print(f"  -> Animacja GIF:  {gif_p} ({gif_p.stat().st_size / 1e6:.1f} MB)")
    print(f"  -> Animacja WebP: {webp_p} ({webp_p.stat().st_size / 1e6:.1f} MB)")
    print("\nZakończono pomyślnie!")


if __name__ == "__main__":
    main()
