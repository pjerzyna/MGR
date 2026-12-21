#!/usr/bin/env python3
"""Ekstrahuje zbiór 10-kanałowych tensorów fizycznych [10, 120, 160] + dokładnych masek GT i liczników zdarzeń
ze wszystkich 19 sekwencji EVIMO2v2 (left_camera) do treningu i bezwyciekowej walidacji PI-RefineNet (Hailo-8).

Gwarancje ZERO data leakage:
  - Używa wyłącznie zamrożonej kalibracji z DEV-10 (GYRO_BIAS, LAG_CONST_S + autonomiczny Auto-Sync).
  - Każda sekwencja zapisywana jest do osobnego pliku data_cache/refine_v1/<seq_name>.npz
    z jawną metadaną podziału: split in {"dev10_train", "dev10_val", "blind_holdout"} oraz scene_group in {"scene6", "scene13", "scene14", "scene15"}.
  - Zero mieszania okien między sekwencjami ani podglądania GT w cechach wejściowych X (100% ZERO GT).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
import evimo2_common as ec
from evimo2.detector import CELL
from evimo2.kinematics import dilate as mask_dilate
from evimo2.refine_features import (
    FEATURE_CHANNEL_NAMES,
    build_refine_features,
    project_sensor_mask_to_cell_grid,
)

W, H = 640, 480
GH, GW = H // CELL, W // CELL
OUT_DIR = REPO / "data_cache" / "refine_v1"

# Dokładny podział 19 sekwencji EVIMO2v2 (100% zgodny z run_evaluation_v2.py i run_blind_holdout_eval.py):
#   - DEV-10 (10 sekwencji): 8 train + 2 val (wyłącznie z DEV-10, do early stopping i doboru progu!)
#   - BLIND HOLD-OUT (9 sekwencji): 100% zamrożony zbiór testowy!
SEQUENCES: List[Tuple[str, str, str, str]] = [
    # (seq_name, rel_path, split_proto_a, scene_group)
    # --- DEV-10 TRAIN (8 sekwencji: statyczne + rotacja + 6-DoF) ---
    ("scene6_dyn_train_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene6_dyn_train_03_000000", "dev10_train",   "scene6"),
    ("scene13_dyn_test_00_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene13_dyn_test_00_000000",  "dev10_train",   "scene13"),
    ("scene15_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_05_000000",  "dev10_train",   "scene15"),
    ("scene14_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000",  "dev10_train",   "scene14"),
    ("scene14_dyn_test_04_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_04_000000",  "dev10_train",   "scene14"),
    ("scene13_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_02_000000", "dev10_train",   "scene13"),
    ("scene13_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", "dev10_train",   "scene13"),
    ("scene15_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_02_000000",  "dev10_train",   "scene15"),
    # --- DEV-10 VAL (2 sekwencje 6-DoF do early stopping i progu tau_nn, ZERO kontaktu z Hold-Out) ---
    ("scene14_dyn_test_03_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_03_000000",  "dev10_val",     "scene14"),
    ("scene13_dyn_test_05_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene13_dyn_test_05_000000",  "dev10_val",     "scene13"),
    # --- BLIND HOLD-OUT (9 nietkniętych sekwencji testowych — identyczne z run_blind_holdout_eval.py) ---
    ("scene13_dyn_test_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_03_000000", "blind_holdout", "scene13"),
    ("scene14_dyn_test_00_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_00_000000", "blind_holdout", "scene14"),
    ("scene14_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_01_000000", "blind_holdout", "scene14"),
    ("scene14_dyn_test_02_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene14_dyn_test_02_000000", "blind_holdout", "scene14"),
    ("scene15_dyn_test_00_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_00_000000", "blind_holdout", "scene15"),
    ("scene15_dyn_test_01_000000", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_01_000000",  "blind_holdout", "scene15"),
    ("scene15_dyn_test_03_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_03_000000", "blind_holdout", "scene15"),
    ("scene15_dyn_test_04_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_04_000000", "blind_holdout", "scene15"),
    ("scene15_dyn_test_06_000000", "data/npz_left_camera_imo/left_camera/imo/train/scene15_dyn_test_06_000000", "blind_holdout", "scene15"),
]


def _mask_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    return mask_dilate(mask, r)


def _prep_slice_win(sl: Dict[str, Any], t_ev, xy_ev, p_ev, lut, intr) -> Dict[str, Any]:
    i0, i1, tc, wlen = sl["i0"], sl["i1"], sl["tc"], sl["wlen"]
    te = t_ev[i0:i1].astype(np.float64)
    xy = xy_ev[i0:i1]
    pe = (p_ev[i0:i1] != 0).astype(np.uint8)
    bx, by = lut.lookup(xy[:, 0].astype(np.int32), xy[:, 1].astype(np.int32))
    nst = max(2, int(round(wlen / 0.001)))
    return {
        "tc": tc,
        "wlen": wlen,
        "te": te,
        "pe": pe,
        "pix": xy.astype(np.float32),
        "bearing": np.stack([bx, by, np.ones_like(bx)], axis=1),
        "grid": np.linspace(sl["t_start"], sl["t_end"], nst + 1),
        "kref": nst // 2,
        "intr": intr,
    }


def _extract_frames(info: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("meta/frames", "frames", "meta"):
        if key in info and isinstance(info[key], (list, dict)):
            val = info[key]
            if isinstance(val, list):
                return val
            if isinstance(val, dict) and "frames" in val:
                return val["frames"]
    return []


def extract_one_sequence(item: Tuple[str, str, str, str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    seq_name, rel_path, split, scene_group = item
    sp = REPO / rel_path

    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)

    fx, fy, cx0, cy0 = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    u_u = fx * lut.lut_bx + cx0
    v_u = fy * lut.lut_by + cy0
    cx_lut_raw = np.floor(u_u / float(CELL)).astype(np.int32)
    cy_lut_raw = np.floor(v_u / float(CELL)).astype(np.int32)
    valid_lut = (cx_lut_raw >= 0) & (cx_lut_raw < GW) & (cy_lut_raw >= 0) & (cy_lut_raw < GH)
    cx_lut = np.clip(cx_lut_raw, 0, GW - 1)
    cy_lut = np.clip(cy_lut_raw, 0, GH - 1)

    t_ev, xy_ev, p_ev = ec.load_events(sp)
    imus = [(p, l) for p, l in ec.find_series(info).items() if ec.is_imu_series(l)]
    imus = [x for x in imus if "left" in x[0]] or imus
    cal_ts, gyro, raw_acc = ec.imu_arrays(imus[0][1])

    cal_w = ev.calibrated_gyro(gyro)
    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut, prior_lag_s=ev.LAG_CONST_S)
    lag_s = float(sync_res["lag_s"])

    vel_gt = np.load(sp / "dataset_cam_velocity.npy")
    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(_extract_frames(info))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")
    valid_fids = sorted(f for f in fts if f"mask_{f:010d}" in z_mask)
    fid_ts = np.array([fts[f] for f in valid_fids], dtype=np.float64)

    t_lo = max(float(t_ev[0]), float(cal_ts[0]), float(fid_ts[0])) + 0.08
    t_hi = min(float(t_ev[-1]), float(cal_ts[-1]), float(fid_ts[-1])) - 0.08

    in_span_v = (vel_gt[:, 0] >= t_lo) & (vel_gt[:, 0] <= t_hi)
    v_norms = np.linalg.norm(vel_gt[in_span_v, 1:4], axis=1) if np.any(in_span_v) else np.zeros(1)
    in_span_w = (cal_ts >= t_lo) & (cal_ts <= t_hi)
    w_norms = np.linalg.norm(cal_w[in_span_w], axis=1) if np.any(in_span_w) else np.zeros(1)
    is_moving = bool((float(np.percentile(v_norms, 90)) >= 0.08) or (float(np.percentile(w_norms, 90)) >= 0.25))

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
            excl_dil6 = _mask_dilate(raw_all, 6) if slow_ids else np.zeros((H, W), dtype=bool)
            fmask_dil6 = _mask_dilate(raw_fast, 6) if fast_ids else np.zeros((H, W), dtype=bool)
            cell_all = project_sensor_mask_to_cell_grid(raw_all, cx_lut, cy_lut, valid_lut, GH, GW, min_frac=0.25)
            cell_fast = project_sensor_mask_to_cell_grid(raw_fast, cx_lut, cy_lut, valid_lut, GH, GW, min_frac=0.25)
            gt_cache[fid] = {
                "excl_dil6": excl_dil6,
                "fmask_dil6": fmask_dil6,
                "cell_all": cell_all.astype(np.uint8),
                "cell_fast": cell_fast.astype(np.uint8),
            }
        return gt_cache[fid]

    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    adapt_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi, adapt_cfg, max_windows=-1)

    sm = ev.FoeTemporalSmoother()
    tr = ev.DvsSortTracker()

    X_list: List[np.ndarray] = []
    Y_all_list: List[np.ndarray] = []
    Y_fast_list: List[np.ndarray] = []
    ev_pos_fast_list: List[np.ndarray] = []
    ev_neg_fast_list: List[np.ndarray] = []
    ev_pos_all_list: List[np.ndarray] = []
    ev_neg_all_list: List[np.ndarray] = []
    m3_base_list: List[np.ndarray] = []
    tc_list: List[float] = []
    wlen_list: List[float] = []
    fid_list: List[int] = []

    for sl in adapt_slices:
        tc, wlen = float(sl["tc"]), float(sl["wlen"])
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) > 0.020:
            continue
        fid = valid_fids[j]
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

        priors = tr.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm, lag_s=lag_s,
            track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
            return_aux_maps=True,
        )
        feat = build_refine_features(xs_c, ys_c, te, tc, res, intr, W=W, H=H)

        # Zapisz również bazowy wynik M3 (0 NN) dokładnie tak jak w run_blind_holdout_eval.py!
        cc, sc, rc = ev.consolidate_imo_clusters(
            res["cell_cluster_v2"], res["strong_cids"], res["rescued_cids"], merge_gap_cells=2
        )
        pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
        dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
        tres = tr.step(dets, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        m3_grid = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)

        # Dokładne liczniki zdarzeń GT na siatce (120x160) w układzie zkompensowanym (identyczne z _update_acc!)
        gt = get_gt(fid)
        px_ev = np.clip(win["pix"][:, 0].astype(np.int32), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(np.int32), 0, H - 1)
        pos_fast = gt["fmask_dil6"][py_ev, px_ev]
        neg_fast = ~gt["excl_dil6"][py_ev, px_ev]
        pos_all = gt["excl_dil6"][py_ev, px_ev]
        neg_all = ~pos_all

        cx_e = np.floor(xs_c / float(CELL)).astype(np.int32)
        cy_e = np.floor(ys_c / float(CELL)).astype(np.int32)
        ok_e = (cx_e >= 0) & (cx_e < GW) & (cy_e >= 0) & (cy_e < GH)

        def _bin_cnt(mask_ev: np.ndarray) -> np.ndarray:
            arr = np.zeros((GH, GW), dtype=np.int32)
            sel = ok_e & mask_ev
            if np.any(sel):
                np.add.at(arr, (cy_e[sel], cx_e[sel]), 1)
            return np.clip(arr, 0, 65535).astype(np.uint16)

        X_list.append(feat.astype(np.float16))
        Y_all_list.append(gt["cell_all"])
        Y_fast_list.append(gt["cell_fast"])
        ev_pos_fast_list.append(_bin_cnt(pos_fast))
        ev_neg_fast_list.append(_bin_cnt(neg_fast))
        ev_pos_all_list.append(_bin_cnt(pos_all))
        ev_neg_all_list.append(_bin_cnt(neg_all))
        m3_base_list.append((m3_grid > 0).astype(np.uint8))
        tc_list.append(tc)
        wlen_list.append(wlen)
        fid_list.append(fid)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_DIR / f"{seq_name}.npz"
    np.savez_compressed(
        out_npz,
        X=np.stack(X_list, axis=0),                        # [N, 10, 120, 160] float16
        Y_all=np.stack(Y_all_list, axis=0),                # [N, 120, 160] uint8
        Y_fast=np.stack(Y_fast_list, axis=0),              # [N, 120, 160] uint8
        ev_pos_fast=np.stack(ev_pos_fast_list, axis=0),    # [N, 120, 160] uint16
        ev_neg_fast=np.stack(ev_neg_fast_list, axis=0),    # [N, 120, 160] uint16
        ev_pos_all=np.stack(ev_pos_all_list, axis=0),      # [N, 120, 160] uint16
        ev_neg_all=np.stack(ev_neg_all_list, axis=0),      # [N, 120, 160] uint16
        m3_base=np.stack(m3_base_list, axis=0),            # [N, 120, 160] uint8
        tc=np.asarray(tc_list, dtype=np.float64),
        wlen=np.asarray(wlen_list, dtype=np.float32),
        fid=np.asarray(fid_list, dtype=np.int32),
        lag_s=np.float64(lag_s),
        is_moving=np.bool_(is_moving),
    )
    dt = time.perf_counter() - t0
    pos_frac = float(np.mean([y.mean() for y in Y_all_list])) * 100.0
    return {
        "seq_name": seq_name,
        "rel_path": rel_path,
        "split": split,
        "scene_group": scene_group,
        "is_moving": is_moving,
        "n_windows": len(X_list),
        "pos_cell_pct": round(pos_frac, 3),
        "lag_ms": round(lag_s * 1000.0, 2),
        "file_mb": round(out_npz.stat().st_size / 1e6, 2),
        "elapsed_s": round(dt, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Ekstrakcja 10-kanałowych cech PI-RefineNet ze wszystkich {len(SEQUENCES)} sekwencji EVIMO2 ({n_workers} procesów)...")

    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(extract_one_sequence, item): item[0] for item in SEQUENCES}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"  [OK] {r['seq_name']:26s} | {r['split']:13s} | {r['scene_group']:7s} | "
                f"mov={int(r['is_moving'])} | win={r['n_windows']:4d} | pos={r['pos_cell_pct']:5.2f}% | "
                f"{r['file_mb']:5.1f} MB ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    order = {s[0]: i for i, s in enumerate(SEQUENCES)}
    results.sort(key=lambda r: order[r["seq_name"]])

    manifest = {
        "channels": list(FEATURE_CHANNEL_NAMES),
        "grid_shape": [GH, GW],
        "sequences": results,
    }
    with (OUT_DIR / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    by_split: Dict[str, int] = {}
    for r in results:
        by_split[r["split"]] = by_split.get(r["split"], 0) + r["n_windows"]
    tot_mb = sum(r["file_mb"] for r in results)
    print(f"\nGotowe w {time.perf_counter() - t_all:.1f}s | Łącznie okien: {sum(by_split.values())} {by_split} | Rozmiar: {tot_mb:.1f} MB")


if __name__ == "__main__":
    main()
