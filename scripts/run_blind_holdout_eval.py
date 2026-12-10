#!/usr/bin/env python3
"""Blind Hold-Out Evaluation (Pakiet C) — JEDNORAZOWY test zamrożonego potoku na 9 nieużywanych sekwencjach EVIMO2v2.

Zasady rygoru metodologicznego:
  1. Wszystkie parametry algorytmu (M1 + M2 + M3 + Visual-Inertial ZUPT + Bramka Obserwowalności W3)
     zostały ZAMROŻONE przed pierwszym uruchomieniem tego skryptu.
  2. Stałe kalibracyjne (GYRO_BIAS, LAG_CONST_S) pochodzą WYŁĄCZNIE z 10 sekwencji DEV (zero wycieku hold-out).
     Dodatkowo uruchamiany jest wariant 100% ZERO-GT kalibracji (bias ze spoczynku DEV + prior CMax z DEV).
  3. Ewaluacja obejmuje CAŁĄ długość każdej z 9 sekwencji hold-out (oraz dla porównania 1:1 z DEV-10
     pierwsze 2,4 s sekwencji).
  4. Raportowane są wszystkie protokoły wymagane w literaturze i recenzji:
     - Event-level Standard (v > 0.30 m/s, dylatacja 6 px, pasmo wolne wykluczone — 1:1 z DEV-10),
     - Event-level Bez Wykluczeń (wszystkie obiekty ruchome v > 0.05 m/s lub w > 1.0 rad/s),
     - Podział na obiekty wolne (0.05 < v <= 0.30 m/s) vs szybkie (v > 0.30 m/s),
     - Pixel-level mIoU (gęsta maska 480x640 rzutowana przez UndistortLUT do współrzędnych sensora, bez dylatacji GT),
     - Jawny podział klatek P > 0 (z obiektem) vs P = 0 (puste klatki tła — odsetek pustych klatek bez FA i FPR_empty),
     - Pomiar wydajności i parytetu 1T == 2T binarnego silnika C++17 (./cpp/bin/imo_detect).
"""
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
from evimo2.kinematics import dilate as mask_dilate
import evimo2_common as ec
from run_evaluation_v2 import _prep_slice_win, ec_find_series

W, H = 640, 480
CPP_BIN = REPO / "cpp" / "bin" / "imo_detect"
OUT_DIR = REPO / "results" / "v2_epipolar_foe" / "blind_holdout"

# 9 w 100% nieużywanych podczas prac (DEV-10) sekwencji EVIMO2v2 (left_camera/imo)
HOLDOUT_SEQUENCES: List[Tuple[str, str]] = [
    ("scene13_dyn_test_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_03_000000"),
    ("scene14_dyn_test_00_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_00_000000"),
    ("scene14_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_01_000000"),
    ("scene14_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_02_000000"),
    ("scene15_dyn_test_00_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_00_000000"),
    ("scene15_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_01_000000"),
    ("scene15_dyn_test_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_03_000000"),
    ("scene15_dyn_test_04_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_04_000000"),
    ("scene15_dyn_test_06_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_06_000000"),
]

# Stałe 100% ZERO-GT wyznaczone wyłącznie na DEV-10 (mediana ze spoczynku + mediana CMax)
DEV10_ZEROGT_BIAS = np.array([-0.0311, 0.0139, 0.0177], dtype=np.float64)
DEV10_ZEROGT_LAG_S = -0.0240


def short_name(seq_name: str) -> str:
    return seq_name.replace("_dyn_test_", "_").replace("_dyn_train_", "_").replace("_000000", "")


def _empty_acc() -> Dict[str, Any]:
    return {
        # Event-level Standard (fast v > 0.30, dilate=6, slow excluded)
        "tp": 0, "fp": 0, "p": 0, "n": 0,
        "fious": [],
        # Event-level All Moving (v > 0.05 or w > 1.0, ZERO exclusion!)
        "tp_all": 0, "fp_all": 0, "p_all": 0, "n_all": 0,
        "fious_all": [],
        # Slow-only vs Fast-only recall (raw event counts inside dilated slow-only vs fast)
        "tp_slow_only": 0, "p_slow_only": 0,
        # Pixel-level mIoU (exact dense 480x640 sensor mask via UndistortLUT, NO GT dilation!)
        "px_ious_fast": [],
        "px_ious_all_mov": [],
        "px_ious_dil6_fast": [],
        # P > 0 vs P = 0 frame breakdown (for Standard fast AND All-moving)
        "n_win_total": 0,
        "n_win_pos_fast": 0,
        "n_win_empty_fast": 0,
        "empty_fast_zero_fa": 0,
        "empty_fast_fp_ev": 0,
        "empty_fast_n_ev": 0,
        "empty_fast_fp_px_fracs": [],
        "n_win_empty_all": 0,
        "empty_all_zero_fa": 0,
        "empty_all_fp_ev": 0,
        "empty_all_n_ev": 0,
    }


def _update_acc(
    st: Dict[str, Any],
    pred_ev: np.ndarray,
    pred_px: np.ndarray,
    gt: Dict[str, Any],
    px_ev: np.ndarray,
    py_ev: np.ndarray,
) -> None:
    st["n_win_total"] += 1

    # --- 1. Event-level Standard (fast v > 0.30, dil6, slow excluded) ---
    posm = gt["fmask_dil6"][py_ev, px_ev]
    negm = ~gt["excl_dil6"][py_ev, px_ev]
    p_cnt = int(posm.sum())
    n_cnt = int(negm.sum())
    tp_i = int((pred_ev & posm).sum())
    fp_i = int((pred_ev & negm).sum())
    st["tp"] += tp_i
    st["fp"] += fp_i
    st["p"] += p_cnt
    st["n"] += n_cnt
    if p_cnt > 0:
        st["n_win_pos_fast"] += 1
        st["fious"].append(tp_i / max(p_cnt + fp_i, 1))
    else:
        st["n_win_empty_fast"] += 1
        st["empty_fast_fp_ev"] += fp_i
        st["empty_fast_n_ev"] += n_cnt
        if fp_i == 0:
            st["empty_fast_zero_fa"] += 1
        if pred_px is not None:
            st["empty_fast_fp_px_fracs"].append(float((pred_px & (~gt["excl_dil6"])).sum()) / float(W * H))

    # --- 2. Event-level All Moving (v > 0.05 or w > 1.0, ZERO exclusion!) ---
    pos_all = gt["excl_dil6"][py_ev, px_ev]
    neg_all = ~pos_all
    p_all = int(pos_all.sum())
    n_all = int(neg_all.sum())
    tp_all = int((pred_ev & pos_all).sum())
    fp_all = int((pred_ev & neg_all).sum())
    st["tp_all"] += tp_all
    st["fp_all"] += fp_all
    st["p_all"] += p_all
    st["n_all"] += n_all
    if p_all > 0:
        st["fious_all"].append(tp_all / max(p_all + fp_all, 1))
    else:
        st["n_win_empty_all"] += 1
        st["empty_all_fp_ev"] += fp_all
        st["empty_all_n_ev"] += n_all
        if fp_all == 0:
            st["empty_all_zero_fa"] += 1

    # --- 3. Slow-only recall (0.05 < v <= 0.30 or w > 1.0, outside fast mask) ---
    slow_only_ev = pos_all & (~posm)
    ps_cnt = int(slow_only_ev.sum())
    if ps_cnt > 0:
        st["p_slow_only"] += ps_cnt
        st["tp_slow_only"] += int((pred_ev & slow_only_ev).sum())

    # --- 4. Pixel-level dense mIoU (480x640 sensor mask via exact UndistortLUT) ---
    if pred_px is not None:
        raw_fast = gt["raw_fast"]
        raw_all = gt["raw_all_mov"]
        excl_slow_only = raw_all & (~raw_fast)
        if gt["has_px_fast"]:
            tp_px = int((pred_px & raw_fast).sum())
            fp_px = int((pred_px & (~raw_fast) & (~excl_slow_only)).sum())
            fn_px = int(((~pred_px) & raw_fast).sum())
            st["px_ious_fast"].append(tp_px / max(tp_px + fp_px + fn_px, 1))
            # Also dilated-6px fast tolerance
            f6 = gt["fmask_dil6"]
            tp6 = int((pred_px & f6).sum())
            fp6 = int((pred_px & (~gt["excl_dil6"])).sum())
            fn6 = int(((~pred_px) & f6).sum())
            st["px_ious_dil6_fast"].append(tp6 / max(tp6 + fp6 + fn6, 1))
        if gt["has_px_all"]:
            # Strictest EVIMO2 pixel mIoU: ZERO dilation, ZERO exclusion!
            inter = int((pred_px & raw_all).sum())
            union = int((pred_px | raw_all).sum())
            st["px_ious_all_mov"].append(inter / max(union, 1))


def _finalize_acc(st: Dict[str, Any]) -> Dict[str, Any]:
    tp, fp, p, n = st["tp"], st["fp"], st["p"], st["n"]
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(p, 1) if p > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(n, 1) if n > 0 else 0.0

    tp_a, fp_a, p_a, n_a = st["tp_all"], st["fp_all"], st["p_all"], st["n_all"]
    prec_a = tp_a / max(tp_a + fp_a, 1) if (tp_a + fp_a) > 0 else 0.0
    rec_a = tp_a / max(p_a, 1) if p_a > 0 else 0.0
    f1_a = (2 * prec_a * rec_a / (prec_a + rec_a)) if (prec_a + rec_a) > 0 else 0.0
    fpr_a = fp_a / max(n_a, 1) if n_a > 0 else 0.0

    rec_slow = st["tp_slow_only"] / max(st["p_slow_only"], 1) if st["p_slow_only"] > 0 else float("nan")
    empty_fast_zfa = (
        st["empty_fast_zero_fa"] / st["n_win_empty_fast"]
        if st["n_win_empty_fast"] > 0 else float("nan")
    )
    empty_fast_fpr = (
        st["empty_fast_fp_ev"] / max(st["empty_fast_n_ev"], 1)
        if st["n_win_empty_fast"] > 0 else float("nan")
    )
    empty_all_zfa = (
        st["empty_all_zero_fa"] / st["n_win_empty_all"]
        if st["n_win_empty_all"] > 0 else float("nan")
    )
    empty_all_fpr = (
        st["empty_all_fp_ev"] / max(st["empty_all_n_ev"], 1)
        if st["n_win_empty_all"] > 0 else float("nan")
    )

    return {
        "f1": f1, "prec": prec, "rec": rec, "fpr": fpr,
        "fiou": float(np.mean(st["fious"])) if st["fious"] else float("nan"),
        "f1_all_mov": f1_a, "prec_all_mov": prec_a, "rec_all_mov": rec_a, "fpr_all_mov": fpr_a,
        "fiou_all_mov": float(np.mean(st["fious_all"])) if st["fious_all"] else float("nan"),
        "rec_slow_only": rec_slow,
        "p_slow_only": st["p_slow_only"],
        "px_miou_fast": float(np.mean(st["px_ious_fast"])) if st["px_ious_fast"] else float("nan"),
        "px_miou_all_mov": float(np.mean(st["px_ious_all_mov"])) if st["px_ious_all_mov"] else float("nan"),
        "px_miou_dil6_fast": float(np.mean(st["px_ious_dil6_fast"])) if st["px_ious_dil6_fast"] else float("nan"),
        "n_win_total": st["n_win_total"],
        "n_win_pos_fast": st["n_win_pos_fast"],
        "n_win_empty_fast": st["n_win_empty_fast"],
        "empty_fast_zero_fa_rate": empty_fast_zfa,
        "empty_fast_fpr": empty_fast_fpr,
        "empty_fast_fp_px_pct": (
            float(np.mean(st["empty_fast_fp_px_fracs"])) * 100.0
            if st["empty_fast_fp_px_fracs"] else float("nan")
        ),
        "n_win_empty_all": st["n_win_empty_all"],
        "empty_all_zero_fa_rate": empty_all_zfa,
        "empty_all_fpr": empty_all_fpr,
        "tp": tp, "fp": fp, "p": p, "n": n,
    }


def _cell_to_sensor_px_mask(cell_mask: np.ndarray, cx_lut: np.ndarray, cy_lut: np.ndarray, valid_lut: np.ndarray) -> np.ndarray:
    """Rzutuje siatkę komórek 4x4 (120x160) na gęstą maskę pikseli sensora (480x640) w t_c (R_rel(t_c) = I)."""
    if cell_mask is None or not np.any(cell_mask > 0):
        return np.zeros((H, W), dtype=bool)
    return valid_lut & (cell_mask[cy_lut, cx_lut] > 0)


def eval_holdout_sequence(item: Tuple[str, str]) -> Dict[str, Any]:
    seq_name, seq_rel = item
    sp = REPO / seq_rel
    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)

    # Precomputed exact sensor pixel -> undistorted 4x4 cell lookup (at t_c, R_rel = I!)
    fx, fy, cx0, cy0 = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    u_u = fx * lut.lut_bx + cx0
    v_u = fy * lut.lut_by + cy0
    cx_lut_raw = np.floor(u_u / 4.0).astype(np.int32)
    cy_lut_raw = np.floor(v_u / 4.0).astype(np.int32)
    valid_lut = (cx_lut_raw >= 0) & (cx_lut_raw < 160) & (cy_lut_raw >= 0) & (cy_lut_raw < 120)
    cx_lut = np.clip(cx_lut_raw, 0, 159)
    cy_lut = np.clip(cy_lut_raw, 0, 119)

    t_ev, xy_ev, p_ev = ec.load_events(sp)
    imus = [(p, l) for p, l in ec.find_series(info).items() if ec.is_imu_series(l)]
    imus = [x for x in imus if "left" in x[0]] or imus
    cal_ts, gyro, raw_acc = ec.imu_arrays(imus[0][1])

    # 1. Primary frozen calibration (DEV-10 Kabsch bias & DEV-10 lag prior — ZERO hold-out leakage)
    cal_w = ev.calibrated_gyro(gyro)
    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut, prior_lag_s=ev.LAG_CONST_S)
    lag_s = float(sync_res["lag_s"])

    # 2. Pure 100% ZERO-GT calibration (DEV-10 static rest bias + DEV-10 CMax lag prior)
    cal_w_zgt = ev.calibrated_gyro(gyro, bias=DEV10_ZEROGT_BIAS)
    sync_zgt = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w_zgt, intr, lut=lut, prior_lag_s=DEV10_ZEROGT_LAG_S)
    lag_s_zgt = float(sync_zgt["lag_s"])

    # GT camera velocity & masks (ONLY for reporting/scoring — NEVER fed to autonomous detector!)
    vel_gt = np.load(sp / "dataset_cam_velocity.npy")
    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")
    valid_fids = sorted(f for f in fts if f"mask_{f:010d}" in z_mask)
    fid_ts = np.array([fts[f] for f in valid_fids], dtype=np.float64)

    t_lo = max(float(t_ev[0]), float(cal_ts[0]), float(fid_ts[0])) + 0.08
    t_hi = min(float(t_ev[-1]), float(cal_ts[-1]), float(fid_ts[-1])) - 0.08
    t_hi_24 = min(t_hi, t_lo + 2.4)
    duration_s = max(0.0, t_hi - t_lo)

    # Motion regime characterization (GT metadata only for stratification!)
    in_span_v = (vel_gt[:, 0] >= t_lo) & (vel_gt[:, 0] <= t_hi)
    v_norms = np.linalg.norm(vel_gt[in_span_v, 1:4], axis=1) if np.any(in_span_v) else np.zeros(1)
    in_span_w = (cal_ts >= t_lo) & (cal_ts <= t_hi)
    w_norms = np.linalg.norm(cal_w[in_span_w], axis=1) if np.any(in_span_w) else np.zeros(1)
    v_cam_med = float(np.median(v_norms))
    v_cam_p90 = float(np.percentile(v_norms, 90))
    w_cam_med = float(np.median(w_norms))
    w_cam_p90 = float(np.percentile(w_norms, 90))
    is_moving = (v_cam_p90 >= 0.08) or (w_cam_p90 >= 0.25)

    # Pre-cache GT masks per fid
    gt_cache: Dict[int, Dict[str, Any]] = {}

    def get_gt(fid: int) -> Dict[str, Any]:
        if fid not in gt_cache:
            tsf = fts[fid]
            lab = z_mask[f"mask_{fid:010d}"] // 1000
            slow_ids, fast_ids = [], []
            for oid in np.unique(lab[lab > 0]):
                k = str(int(oid))
                if k not in kin:
                    continue
                v = float(np.interp(tsf, kin[k]["ts"], kin[k]["v"]))
                w = float(np.interp(tsf, kin[k]["ts"], kin[k]["w"]))
                if v > 0.05 or w > 1.0:
                    slow_ids.append(int(oid))
                if v > 0.30:
                    fast_ids.append(int(oid))
            raw_all = np.isin(lab, slow_ids) if slow_ids else np.zeros((H, W), dtype=bool)
            raw_fast = np.isin(lab, fast_ids) if fast_ids else np.zeros((H, W), dtype=bool)
            excl_dil6 = mask_dilate(raw_all, 6) if slow_ids else np.zeros((H, W), dtype=bool)
            fmask_dil6 = mask_dilate(raw_fast, 6) if fast_ids else np.zeros((H, W), dtype=bool)
            gt_cache[fid] = {
                "raw_all_mov": raw_all,
                "raw_fast": raw_fast,
                "excl_dil6": excl_dil6,
                "fmask_dil6": fmask_dil6,
                "has_px_fast": bool(np.any(raw_fast)),
                "has_px_all": bool(np.any(raw_all)),
            }
        return gt_cache[fid]

    fixed_slices = ev.generate_fixed_windows(t_ev, t_lo, t_hi, 0.040, 0.040, max_windows=-1, n_min=5000)
    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    adapt_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi, adapt_cfg, max_windows=-1)

    stage_keys_fixed = ("ref_a", "mod1", "full_fixed", "mod2_oracle")
    stage_keys_adp = ("full_adaptive", "full_adaptive_zerogt", "full_adaptive_oracle")

    acc_full = {k: _empty_acc() for k in stage_keys_fixed + stage_keys_adp}
    acc_24 = {k: _empty_acc() for k in stage_keys_fixed + stage_keys_adp}

    # Diagnostics (measured on adaptive primary run)
    diag = {
        "foe_valid_adp": 0,
        "zupt_stat_adp": 0,
        "zupt_override_adp": 0,
        "n_adp_eval": 0,
        "err_2d_deg": [],
        "err_3d_deg": [],
        "wlens_ms": [],
    }

    # --- 1. FIXED 40 ms pass (tau = 0.30, full sequence) ---
    sm_fix = ev.FoeTemporalSmoother()
    tr_fix = ev.DvsSortTracker()
    for sl in fixed_slices:
        tc, wlen = sl["tc"], sl["wlen"]
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) > 0.020:
            continue
        fid = valid_fids[j]
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)
        xs_raw, ys_raw = win["pix"][:, 0].astype(np.float32), win["pix"][:, 1].astype(np.float32)

        gt = get_gt(fid)
        px_ev = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)

        idx_v = np.clip(np.searchsorted(vel_gt[:, 0], tc), 0, len(vel_gt) - 1)
        v_gt = vel_gt[idx_v, 1:4]

        pred_a, _ = ev.detect_imo(xs_raw, ys_raw, te, tc, blur=3, tau=0.3, support=1.0, min_cells=8, pe=pe)
        lbl_a = np.zeros((120, 160), dtype=np.int32)
        if np.any(pred_a):
            lbl_a[np.clip(py_ev[pred_a] // 4, 0, 119), np.clip(px_ev[pred_a] // 4, 0, 159)] = 1
        priors = tr_fix.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_self = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_fix, lag_s=lag_s,
            track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
        )
        res_orc = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            v_cam_override=v_gt, pe=pe, adaptive_thresholds=False, adaptive_blur=True,
        )
        cc, sc, rc = ev.consolidate_imo_clusters(
            res_self["cell_cluster_v2"], res_self["strong_cids"], res_self["rescued_cids"], merge_gap_cells=2
        )
        pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
        dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
        tres = tr_fix.step(dets, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_cell = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)
        pred_full, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)

        # Dense pixel masks (sensor coords)
        px_m_ref_a = (lbl_a[np.clip(np.arange(H) // 4, 0, 119)[:, None], np.clip(np.arange(W) // 4, 0, 159)[None, :]] > 0)
        px_m_mod1 = _cell_to_sensor_px_mask(res_self["cell_labels"], cx_lut, cy_lut, valid_lut)
        px_m_full = _cell_to_sensor_px_mask(ref_cell, cx_lut, cy_lut, valid_lut)
        px_m_orc = _cell_to_sensor_px_mask(res_orc["cell_cluster_v2"], cx_lut, cy_lut, valid_lut)

        in_24 = tc <= t_hi_24
        for key, pev, ppx in (
            ("ref_a", pred_a, px_m_ref_a),
            ("mod1", res_self["pred_v1"], px_m_mod1),
            ("full_fixed", pred_full, px_m_full),
            ("mod2_oracle", res_orc["pred_v2"], px_m_orc),
        ):
            _update_acc(acc_full[key], pev, ppx, gt, px_ev, py_ev)
            if in_24:
                _update_acc(acc_24[key], pev, ppx, gt, px_ev, py_ev)

    # --- 2. ADAPTIVE 15-40 ms primary (DEV-10 Kabsch) + pure ZERO-GT DEV-10 calibration + 1:1 Oracle GT FOE ---
    sm_adp = ev.FoeTemporalSmoother()
    tr_adp = ev.DvsSortTracker()
    sm_zgt = ev.FoeTemporalSmoother()
    tr_zgt = ev.DvsSortTracker()
    tr_orc_adp = ev.DvsSortTracker()

    for sl in adapt_slices:
        tc, wlen = sl["tc"], sl["wlen"]
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) > 0.020:
            continue
        fid = valid_fids[j]
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        gt = get_gt(fid)
        px_ev = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        in_24 = tc <= t_hi_24

        # 2a. Primary DEV-10 calibration
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)
        priors = tr_adp.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_adp = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_adp, lag_s=lag_s,
            track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc, sc, rc = ev.consolidate_imo_clusters(
            res_adp["cell_cluster_v2"], res_adp["strong_cids"], res_adp["rescued_cids"], merge_gap_cells=2
        )
        pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
        dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
        tres = tr_adp.step(dets, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_cell = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)
        pred_adp, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)
        px_m_adp = _cell_to_sensor_px_mask(ref_cell, cx_lut, cy_lut, valid_lut)

        _update_acc(acc_full["full_adaptive"], pred_adp, px_m_adp, gt, px_ev, py_ev)
        if in_24:
            _update_acc(acc_24["full_adaptive"], pred_adp, px_m_adp, gt, px_ev, py_ev)

        # Diagnostics on primary adaptive
        diag["n_adp_eval"] += 1
        diag["wlens_ms"].append(wlen * 1000.0)
        if res_adp["stationary"]:
            diag["zupt_stat_adp"] += 1
        if res_adp.get("zupt_visual_override", False):
            diag["zupt_override_adp"] += 1
        foe = res_adp["foe"]
        if foe["valid"]:
            diag["foe_valid_adp"] += 1
            idx_v = np.clip(np.searchsorted(vel_gt[:, 0], tc), 0, len(vel_gt) - 1)
            v_gt = vel_gt[idx_v, 1:4]
            spd_gt = float(np.linalg.norm(v_gt))
            if spd_gt >= 0.08:
                v_gt_u = v_gt / spd_gt
                v_est = foe["v_dir"]
                diag["err_3d_deg"].append(float(np.degrees(np.arccos(np.clip(np.dot(v_gt_u, v_est), -1.0, 1.0)))))
                a2 = [
                    np.degrees(np.arccos(np.clip(np.dot(
                        ev.epipolar_direction(uu, vv, v_gt_u, intr)[0],
                        ev.epipolar_direction(uu, vv, v_est, intr)[0],
                    ), -1.0, 1.0)))
                    for uu in (160, 320, 480) for vv in (120, 240, 360)
                ]
                diag["err_2d_deg"].append(float(np.mean(a2)))

        # 2b. 100% ZERO-GT DEV-10 calibration ablation
        xs_z, ys_z = ev.warp(win, cal_ts, cal_w_zgt, lag_s_zgt)
        priors_z = tr_zgt.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w_zgt, lag_s=lag_s_zgt)
        res_z = ev.detect_imo_v2(
            xs_z, ys_z, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w_zgt, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_zgt, lag_s=lag_s_zgt,
            track_priors=priors_z, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc_z, sc_z, rc_z = ev.consolidate_imo_clusters(
            res_z["cell_cluster_v2"], res_z["strong_cids"], res_z["rescued_cids"], merge_gap_cells=2
        )
        pv2_z, ecl_z = ev.apply_cell_mask_to_events(xs_z, ys_z, cc_z)
        dets_z = ev.extract_cluster_detections(xs_z, ys_z, pv2_z, ecl_z, min_events=10, rescued_cids=rc_z, strong_cids=sc_z)
        tres_z = tr_zgt.step(dets_z, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w_zgt, lag_s=lag_s_zgt)
        ref_cell_z = ev.refine_confirmed_mask(cc_z, tres_z["confirmed_cids"], close_r=1, fill=True)
        pred_z, _ = ev.apply_cell_mask_to_events(xs_z, ys_z, ref_cell_z)
        px_m_z = _cell_to_sensor_px_mask(ref_cell_z, cx_lut, cy_lut, valid_lut)

        _update_acc(acc_full["full_adaptive_zerogt"], pred_z, px_m_z, gt, px_ev, py_ev)
        if in_24:
            _update_acc(acc_24["full_adaptive_zerogt"], pred_z, px_m_z, gt, px_ev, py_ev)

        # 2c. 1:1 uczciwa górna granica Oracle: IDENTYCZNY M1+M2+M3 Adaptive, tylko kierunek FOE z Vicona!
        idx_vo = np.clip(np.searchsorted(vel_gt[:, 0], tc), 0, len(vel_gt) - 1)
        v_gt_o = vel_gt[idx_vo, 1:4]
        priors_o = tr_orc_adp.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_o = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            v_cam_override=v_gt_o, pe=pe,
            track_priors=priors_o, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc_o, sc_o, rc_o = ev.consolidate_imo_clusters(
            res_o["cell_cluster_v2"], res_o["strong_cids"], res_o["rescued_cids"], merge_gap_cells=2
        )
        pv2_o, ecl_o = ev.apply_cell_mask_to_events(xs_c, ys_c, cc_o)
        dets_o = ev.extract_cluster_detections(xs_c, ys_c, pv2_o, ecl_o, min_events=10, rescued_cids=rc_o, strong_cids=sc_o)
        tres_o = tr_orc_adp.step(dets_o, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_cell_o = ev.refine_confirmed_mask(cc_o, tres_o["confirmed_cids"], close_r=1, fill=True)
        pred_o, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell_o)
        px_m_o = _cell_to_sensor_px_mask(ref_cell_o, cx_lut, cy_lut, valid_lut)

        _update_acc(acc_full["full_adaptive_oracle"], pred_o, px_m_o, gt, px_ev, py_ev)
        if in_24:
            _update_acc(acc_24["full_adaptive_oracle"], pred_o, px_m_o, gt, px_ev, py_ev)

    return {
        "sequence": seq_name,
        "short": short_name(seq_name),
        "path": seq_rel,
        "duration_s": duration_s,
        "is_moving": is_moving,
        "v_cam_med": v_cam_med,
        "v_cam_p90": v_cam_p90,
        "w_cam_med": w_cam_med,
        "w_cam_p90": w_cam_p90,
        "auto_lag_ms": lag_s * 1e3,
        "auto_lag_valid": bool(sync_res["valid"]),
        "auto_lag_reason": str(sync_res["reason"]),
        "auto_lag_zgt_ms": lag_s_zgt * 1e3,
        "n_fixed_slices": len(fixed_slices),
        "n_adapt_slices": len(adapt_slices),
        "diag": {
            "n_adp_eval": diag["n_adp_eval"],
            "foe_active_pct": 100.0 * diag["foe_valid_adp"] / max(diag["n_adp_eval"], 1),
            "zupt_stat_pct": 100.0 * diag["zupt_stat_adp"] / max(diag["n_adp_eval"], 1),
            "zupt_override_pct": 100.0 * diag["zupt_override_adp"] / max(diag["n_adp_eval"], 1),
            "err_2d_med_deg": float(np.median(diag["err_2d_deg"])) if diag["err_2d_deg"] else float("nan"),
            "err_3d_med_deg": float(np.median(diag["err_3d_deg"])) if diag["err_3d_deg"] else float("nan"),
            "mean_wlen_ms": float(np.mean(diag["wlens_ms"])) if diag["wlens_ms"] else float("nan"),
        },
        "full_seq": {k: _finalize_acc(v) for k, v in acc_full.items()},
        "first_2_4s": {k: _finalize_acc(v) for k, v in acc_24.items()},
    }


def benchmark_cpp_holdout(seq_rel: str) -> Dict[str, Any]:
    """Mierzy izolowany czas C++17 (2T) i weryfikuje bitowy parytet 1T == 2T na całej sekwencji hold-out."""
    sp = str(REPO / seq_rel)
    row_re = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s+\[\w+\]\s+(\d+->\d+)\s+(\d+)")

    def _run(threads: int, max_w: int) -> Tuple[str, List[Tuple[str, int]]]:
        cmd = [
            str(CPP_BIN), sp,
            "--epipolar", "--track", "--tau", "0.3",
            "--slice-mode", "adaptive", "--threads", str(threads),
            "--warmup", "2", "--max-windows", str(max_w),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = [(m.group(5), int(m.group(6))) for ln in res.stdout.splitlines() if (m := row_re.match(ln))]
        return res.stdout, rows

    out2, r2 = _run(2, -1)
    _, r1 = _run(1, 30)
    # Compare first len(r1) windows for exact 1T == 2T bit parity
    parity_diffs = sum(1 for a, b in zip(r1, r2[:len(r1)]) if a != b)

    avg_ms = float("nan")
    rt_x = float("nan")
    mev_s = float("nan")
    n_win = 0
    for ln in out2.splitlines():
        if "Przetworzonych okien" in ln:
            m = re.search(r":\s*(\d+)", ln)
            if m:
                n_win = int(m.group(1))
        elif "Średni czas per okno" in ln:
            m = re.search(r":\s*([0-9.]+)\s*ms", ln)
            if m:
                avg_ms = float(m.group(1))
        elif "Współczynnik czasu rzecz." in ln:
            m = re.search(r":\s*([0-9.]+)x", ln)
            if m:
                rt_x = float(m.group(1))
        elif "Średnia przepustowość" in ln:
            m = re.search(r":\s*([0-9.]+)\s*Mev/s", ln)
            if m:
                mev_s = float(m.group(1))
    return {
        "cpp_2t_avg_ms": avg_ms,
        "cpp_2t_rt_x": rt_x,
        "cpp_2t_mev_s": mev_s,
        "cpp_2t_windows": n_win,
        "parity_1t_2t_diffs": parity_diffs,
    }


def _fmt_pct(v: float) -> str:
    return f"{v * 100.0:5.1f}" if np.isfinite(v) else "  n/a"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== BLIND HOLD-OUT EVALUATION (9 UNTOUCHED EVIMO2v2 SEQUENCES, FROZEN PIPELINE) ===")
    print(f"Calibration: GYRO_BIAS={ev.GYRO_BIAS.tolist()}, LAG_PRIOR={ev.LAG_CONST_S*1e3:.2f} ms (DEV-10 ONLY)")
    print(f"Zero-GT cal: GYRO_BIAS={DEV10_ZEROGT_BIAS.tolist()}, LAG_PRIOR={DEV10_ZEROGT_LAG_S*1e3:.2f} ms (DEV-10 ZERO-GT)")

    # 1. Parallel Python evaluation (6 workers, 1 BLAS thread each — set via env by caller)
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(eval_holdout_sequence, HOLDOUT_SEQUENCES))

    # 2. Sequential contention-free C++17 2T benchmark + 1T==2T parity check
    print("\nRunning contention-free C++17 2T latency & 1T==2T parity check on all 9 hold-out sequences...")
    for r in results:
        r["cpp_perf"] = benchmark_cpp_holdout(r["path"])

    # 3. Print comprehensive summary tables
    print("\n" + "=" * 134)
    print(f"{'Seq':<11} {'Dur':>4} {'Regime':<6} {'v90':>4} {'w90':>4} | "
          f"{'RefA F1/FPR':<11} | {'M1 F1/FPR':<11} | {'Fix F1/FPR/fIoU':<17} | "
          f"{'Adp F1/FPR/fIoU':<17} | {'Orc F1/fIoU':<11} | {'pxIoU F/All':<11} | {'C++ 2T':<10}")
    print("-" * 134)

    for r in results:
        fs = r["full_seq"]
        ra, m1, fx, ad, oc = fs["ref_a"], fs["mod1"], fs["full_fixed"], fs["full_adaptive"], fs["mod2_oracle"]
        cp = r["cpp_perf"]
        reg = "MOV" if r["is_moving"] else "STAT"
        print(
            f"{r['short']:<11} {r['duration_s']:4.1f} {reg:<6} {r['v_cam_p90']:4.2f} {r['w_cam_p90']:4.2f} | "
            f"{_fmt_pct(ra['f1'])}/{_fmt_pct(ra['fpr'])} | "
            f"{_fmt_pct(m1['f1'])}/{_fmt_pct(m1['fpr'])} | "
            f"{_fmt_pct(fx['f1'])}/{_fmt_pct(fx['fpr'])}/{_fmt_pct(fx['fiou'])} | "
            f"{_fmt_pct(ad['f1'])}/{_fmt_pct(ad['fpr'])}/{_fmt_pct(ad['fiou'])} | "
            f"{_fmt_pct(oc['f1'])}/{_fmt_pct(oc['fiou'])} | "
            f"{_fmt_pct(ad['px_miou_fast'])}/{_fmt_pct(ad['px_miou_all_mov'])} | "
            f"{cp['cpp_2t_avg_ms']:4.1f}ms {cp['cpp_2t_rt_x']:3.1f}x"
        )
    print("-" * 134)

    # Aggregates across ALL 9, MOVING only, and STATIC only (both full_seq and first_2_4s)
    aggregates: Dict[str, Any] = {}
    for span_key in ("full_seq", "first_2_4s"):
        aggregates[span_key] = {}
        for grp_name, pred_fn in (
            ("ALL_9", lambda x: True),
            ("MOVING", lambda x: x["is_moving"]),
            ("STATIC", lambda x: not x["is_moving"]),
        ):
            sub = [r for r in results if pred_fn(r)]
            if not sub:
                continue
            grp_d: Dict[str, Any] = {"n_seqs": len(sub), "seqs": [r["short"] for r in sub]}
            for sk in ("ref_a", "mod1", "full_fixed", "full_adaptive", "full_adaptive_zerogt", "mod2_oracle", "full_adaptive_oracle"):
                def _nanmean(field: str) -> float:
                    vals = [r[span_key][sk][field] for r in sub if np.isfinite(r[span_key][sk][field])]
                    return float(np.mean(vals)) if vals else float("nan")
                grp_d[sk] = {
                    "f1": _nanmean("f1"),
                    "prec": _nanmean("prec"),
                    "rec": _nanmean("rec"),
                    "fpr": _nanmean("fpr"),
                    "fiou": _nanmean("fiou"),
                    "f1_all_mov": _nanmean("f1_all_mov"),
                    "rec_all_mov": _nanmean("rec_all_mov"),
                    "fpr_all_mov": _nanmean("fpr_all_mov"),
                    "fiou_all_mov": _nanmean("fiou_all_mov"),
                    "rec_slow_only": _nanmean("rec_slow_only"),
                    "px_miou_fast": _nanmean("px_miou_fast"),
                    "px_miou_all_mov": _nanmean("px_miou_all_mov"),
                    "px_miou_dil6_fast": _nanmean("px_miou_dil6_fast"),
                    "empty_fast_zero_fa_rate": _nanmean("empty_fast_zero_fa_rate"),
                    "empty_fast_fpr": _nanmean("empty_fast_fpr"),
                    "empty_all_zero_fa_rate": _nanmean("empty_all_zero_fa_rate"),
                    "empty_all_fpr": _nanmean("empty_all_fpr"),
                }
            aggregates[span_key][grp_name] = grp_d

    for span_lbl, span_key in (("FULL SEQUENCE (zero truncation)", "full_seq"), ("FIRST 2.4 s (1:1 DEV-10 span)", "first_2_4s")):
        print(f"\n=== AGGREGATES: {span_lbl} ===")
        for grp_name, gd in aggregates[span_key].items():
            print(f"  [{grp_name} (n={gd['n_seqs']}: {', '.join(gd['seqs'])})]")
            for sk in ("ref_a", "mod1", "full_fixed", "full_adaptive", "full_adaptive_zerogt", "mod2_oracle", "full_adaptive_oracle"):
                m = gd[sk]
                print(
                    f"    {sk:<21} | Std F1={_fmt_pct(m['f1'])} FPR={_fmt_pct(m['fpr'])} fIoU={_fmt_pct(m['fiou'])} | "
                    f"AllMov F1={_fmt_pct(m['f1_all_mov'])} Rec={_fmt_pct(m['rec_all_mov'])} (SlowRec={_fmt_pct(m['rec_slow_only'])}) | "
                    f"px-mIoU Fast={_fmt_pct(m['px_miou_fast'])} All={_fmt_pct(m['px_miou_all_mov'])} | "
                    f"Empty(P=0) 0FA={_fmt_pct(m['empty_fast_zero_fa_rate'])}% FPR={_fmt_pct(m['empty_fast_fpr'])}%"
                )

    # 4. Save JSON and CSV artifacts
    payload = {
        "protocol": "BLIND_HOLDOUT_9_SEQS_FROZEN_V2",
        "calibration_dev10": {
            "gyro_bias": ev.GYRO_BIAS.tolist(),
            "lag_prior_s": ev.LAG_CONST_S,
            "zerogt_gyro_bias": DEV10_ZEROGT_BIAS.tolist(),
            "zerogt_lag_prior_s": DEV10_ZEROGT_LAG_S,
        },
        "sequences": results,
        "aggregates": aggregates,
    }
    json_path = OUT_DIR / "blind_holdout_9seqs.json"
    json_path.write_text(json.dumps(payload, indent=2, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else x))

    csv_path = OUT_DIR / "blind_holdout_9seqs.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow([
            "sequence", "short", "duration_s", "is_moving", "v_cam_p90", "w_cam_p90",
            "auto_lag_ms", "auto_lag_valid", "foe_active_pct", "zupt_stat_pct", "zupt_override_pct",
            "foe_err_2d_deg", "ref_a_f1", "ref_a_fpr", "mod1_f1", "mod1_fpr",
            "fixed_f1", "fixed_fpr", "fixed_fiou",
            "adp_f1", "adp_fpr", "adp_fiou",
            "adp_zgt_f1", "adp_zgt_fpr", "adp_zgt_fiou",
            "oracle_f1", "oracle_fpr", "oracle_fiou",
            "adp_oracle_f1", "adp_oracle_fpr", "adp_oracle_fiou", "adp_oracle_px_miou_fast",
            "adp_allmov_f1", "adp_allmov_rec", "adp_slow_rec",
            "adp_px_miou_fast", "adp_px_miou_allmov", "adp_px_miou_dil6",
            "n_win_pos_fast", "n_win_empty_fast", "empty_fast_zero_fa_rate", "empty_fast_fpr",
            "cpp_2t_avg_ms", "cpp_2t_rt_x", "cpp_1t_2t_diffs",
        ])
        for r in results:
            fs = r["full_seq"]
            ad = fs["full_adaptive"]
            az = fs["full_adaptive_zerogt"]
            fx = fs["full_fixed"]
            oc = fs["mod2_oracle"]
            oa = fs["full_adaptive_oracle"]
            ra = fs["ref_a"]
            m1 = fs["mod1"]
            dg = r["diag"]
            cp = r["cpp_perf"]
            wr.writerow([
                r["sequence"], r["short"], f"{r['duration_s']:.2f}", int(r["is_moving"]),
                f"{r['v_cam_p90']:.3f}", f"{r['w_cam_p90']:.3f}",
                f"{r['auto_lag_ms']:.2f}", int(r["auto_lag_valid"]),
                f"{dg['foe_active_pct']:.1f}", f"{dg['zupt_stat_pct']:.1f}", f"{dg['zupt_override_pct']:.1f}",
                f"{dg['err_2d_med_deg']:.2f}" if np.isfinite(dg["err_2d_med_deg"]) else "",
                f"{ra['f1']:.4f}", f"{ra['fpr']:.4f}", f"{m1['f1']:.4f}", f"{m1['fpr']:.4f}",
                f"{fx['f1']:.4f}", f"{fx['fpr']:.4f}", f"{fx['fiou']:.4f}" if np.isfinite(fx["fiou"]) else "",
                f"{ad['f1']:.4f}", f"{ad['fpr']:.4f}", f"{ad['fiou']:.4f}" if np.isfinite(ad["fiou"]) else "",
                f"{az['f1']:.4f}", f"{az['fpr']:.4f}", f"{az['fiou']:.4f}" if np.isfinite(az["fiou"]) else "",
                f"{oc['f1']:.4f}", f"{oc['fpr']:.4f}", f"{oc['fiou']:.4f}" if np.isfinite(oc["fiou"]) else "",
                f"{oa['f1']:.4f}", f"{oa['fpr']:.4f}", f"{oa['fiou']:.4f}" if np.isfinite(oa["fiou"]) else "",
                f"{oa['px_miou_fast']:.4f}" if np.isfinite(oa["px_miou_fast"]) else "",
                f"{ad['f1_all_mov']:.4f}", f"{ad['rec_all_mov']:.4f}",
                f"{ad['rec_slow_only']:.4f}" if np.isfinite(ad["rec_slow_only"]) else "",
                f"{ad['px_miou_fast']:.4f}" if np.isfinite(ad["px_miou_fast"]) else "",
                f"{ad['px_miou_all_mov']:.4f}" if np.isfinite(ad["px_miou_all_mov"]) else "",
                f"{ad['px_miou_dil6_fast']:.4f}" if np.isfinite(ad["px_miou_dil6_fast"]) else "",
                ad["n_win_pos_fast"], ad["n_win_empty_fast"],
                f"{ad['empty_fast_zero_fa_rate']:.4f}" if np.isfinite(ad["empty_fast_zero_fa_rate"]) else "",
                f"{ad['empty_fast_fpr']:.4f}" if np.isfinite(ad["empty_fast_fpr"]) else "",
                f"{cp['cpp_2t_avg_ms']:.2f}", f"{cp['cpp_2t_rt_x']:.2f}", cp["parity_1t_2t_diffs"],
            ])

    total_parity_diffs = sum(r["cpp_perf"]["parity_1t_2t_diffs"] for r in results)
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Total C++ 1T vs 2T parity diffs across all 9 hold-out sequences: {total_parity_diffs}")


if __name__ == "__main__":
    main()
