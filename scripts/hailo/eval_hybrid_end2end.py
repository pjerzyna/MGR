#!/usr/bin/env python3
"""Pełna weryfikacja end-to-end (M1 + M2 + PI-RefineNet ONNX + prawdziwy M3 DVS-SORT) na Blind Hold-Out 9/9.

Używa DOKŁADNIE tej samej pętli, tablicy UndistortLUT (480x640 px-mIoU) oraz funkcji _update_acc()
co scripts/run_blind_holdout_eval.py — dzięki czemu porównanie:
  (1) Bazowy 0 NN (M1 + M2 + M3 CPU)
  (2) Hybrydowy (M1 + M2 + PI-RefineNet QAT-INT8 ONNX + M3 DVS-SORT)
jest w 100% metodologicznie 1:1 (te same okna, te same zdarzenia, ten sam tracker DVS-SORT!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
import evimo2_common as ec
from evimo2.detector import CELL
from evimo2.kinematics import dilate as mask_dilate
from evimo2.refine_features import build_refine_features, prob_map_to_m3_grid
from run_blind_holdout_eval import (
    HOLDOUT_SEQUENCES,
    H,
    W,
    _cell_to_sensor_px_mask,
    _empty_acc,
    _finalize_acc,
    _update_acc,
    short_name,
)
from run_evaluation_v2 import _prep_slice_win, ec_find_series

ONNX_PATH = REPO / "models" / "pi_refinenet_dev10_hailo.onnx"
EVAL_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_eval.json"
OUT_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "blind_holdout_hybrid_e2e.json"


def _eval_one_holdout(args: Tuple[str, str, float]) -> Dict[str, Any]:
    seq_name, seq_rel, thr = args
    sp = REPO / seq_rel
    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)

    fx, fy, cx0, cy0 = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    u_u = fx * lut.lut_bx + cx0
    v_u = fy * lut.lut_by + cy0
    cx_lut_raw = np.floor(u_u / float(CELL)).astype(np.int32)
    cy_lut_raw = np.floor(v_u / float(CELL)).astype(np.int32)
    valid_lut = (cx_lut_raw >= 0) & (cx_lut_raw < 160) & (cy_lut_raw >= 0) & (cy_lut_raw < 120)
    cx_lut = np.clip(cx_lut_raw, 0, 159)
    cy_lut = np.clip(cy_lut_raw, 0, 119)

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

    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    adapt_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi, adapt_cfg, max_windows=-1)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Dwa niezależne tory na IDENTYCZNYCH oknach: bazowy 0 NN vs hybrydowy (M1+M2 -> PI-RefineNet -> M3)
    sm_base = ev.FoeTemporalSmoother()
    tr_base = ev.DvsSortTracker()
    sm_hyb = ev.FoeTemporalSmoother()
    tr_hyb = ev.DvsSortTracker()

    acc_base = _empty_acc()
    acc_hyb_raw = _empty_acc()
    acc_hyb_m3 = _empty_acc()

    for sl in adapt_slices:
        tc, wlen = float(sl["tc"]), float(sl["wlen"])
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) > 0.020:
            continue
        fid = valid_fids[j]
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        gt = get_gt(fid)
        px_ev = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

        # --- Tor 1: Bazowy 0 NN (M1 + M2 + M3) ---
        pr_b = tr_base.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_b = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_base, lag_s=lag_s,
            track_priors=pr_b, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc_b, sc_b, rc_b = ev.consolidate_imo_clusters(
            res_b["cell_cluster_v2"], res_b["strong_cids"], res_b["rescued_cids"], merge_gap_cells=2
        )
        pv2_b, ecl_b = ev.apply_cell_mask_to_events(xs_c, ys_c, cc_b)
        dets_b = ev.extract_cluster_detections(xs_c, ys_c, pv2_b, ecl_b, min_events=10, rescued_cids=rc_b, strong_cids=sc_b)
        tres_b = tr_base.step(dets_b, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_b = ev.refine_confirmed_mask(cc_b, tres_b["confirmed_cids"], close_r=1, fill=True)
        pred_b, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_b)
        px_b = _cell_to_sensor_px_mask(ref_b, cx_lut, cy_lut, valid_lut)
        _update_acc(acc_base, pred_b, px_b, gt, px_ev, py_ev)

        # --- Tor 2: Hybrydowy (M1 + M2 -> PI-RefineNet ONNX -> M3 DVS-SORT) ---
        pr_h = tr_hyb.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_h = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_hyb, lag_s=lag_s,
            track_priors=pr_h, adaptive_thresholds=True, adaptive_blur=True,
            return_aux_maps=True,
        )
        feat = build_refine_features(xs_c, ys_c, te, tc, res_h, intr, W=W, H=H)
        prob = sess.run(["imo_prob"], {"physics_features": feat[None, ...]})[0][0, 0]

        lab_nn, cl_nn = prob_map_to_m3_grid(prob, thr=thr, min_cells=8, W=W, H=H)
        pred_raw, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, lab_nn)
        px_raw = _cell_to_sensor_px_mask(lab_nn, cx_lut, cy_lut, valid_lut)
        _update_acc(acc_hyb_raw, pred_raw, px_raw, gt, px_ev, py_ev)

        strong_nn = {c["cid"] for c in cl_nn if c["strong_imo"]}
        pv2_h, ecl_h = ev.apply_cell_mask_to_events(xs_c, ys_c, lab_nn)
        dets_h = ev.extract_cluster_detections(xs_c, ys_c, pv2_h, ecl_h, min_events=10, rescued_cids=set(), strong_cids=strong_nn)
        tres_h = tr_hyb.step(dets_h, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        # Maski z PI-RefineNet są już pełne, więc tylko filtrujemy potwierdzone ID ścieżek (bez nadmiernego close_r)
        conf_nn = np.where(np.isin(lab_nn, list(tres_h["confirmed_cids"])), lab_nn, 0).astype(np.int32) if tres_h["confirmed_cids"] else np.zeros_like(lab_nn)
        pred_hm3, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, conf_nn)
        px_hm3 = _cell_to_sensor_px_mask(conf_nn, cx_lut, cy_lut, valid_lut)
        _update_acc(acc_hyb_m3, pred_hm3, px_hm3, gt, px_ev, py_ev)

    return {
        "seq_name": seq_name,
        "short": short_name(seq_name),
        "is_moving": is_moving,
        "base": _finalize_acc(acc_base),
        "hyb_raw": _finalize_acc(acc_hyb_raw),
        "hyb_m3": _finalize_acc(acc_hyb_m3),
    }


def _agg(rows: List[Dict[str, Any]], key: str, only_mov: bool | None = None) -> Dict[str, float]:
    sel = [r[key] for r in rows if (only_mov is None or r["is_moving"] == only_mov)]
    metrics = ["f1", "fpr", "fiou", "f1_all_mov", "rec_slow_only", "px_miou_all_mov", "px_miou_fast", "empty_fast_fpr", "empty_fast_zero_fa_rate"]
    out = {"n_seqs": len(sel)}
    for m in metrics:
        vals = [x[m] for x in sel if not math.isnan(x[m])]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    t0 = time.perf_counter()
    with EVAL_JSON.open("r", encoding="utf-8") as f:
        rep = json.load(f)
    thr = float(rep["protocol_a_blind_holdout_9"]["thr_tuned_on_dev10_val"])
    print(f"Pełna ewaluacja end-to-end Blind Hold-Out 9/9 (480x640 px-mIoU + prawdziwy DVS-SORT M3, thr={thr:.2f})...")

    tasks = [(name, rel, thr) for name, rel in HOLDOUT_SEQUENCES]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(_eval_one_holdout, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            b, h = r["base"], r["hyb_m3"]
            print(
                f"  {r['short']:10s} (mov={int(r['is_moving'])}) | "
                f"F1: {b['f1']*100:4.1f}%->{h['f1']*100:4.1f}% | "
                f"FPR: {b['fpr']*100:5.2f}%->{h['fpr']*100:5.2f}% | "
                f"ev-fIoU: {b['fiou']*100:4.1f}%->{h['fiou']*100:4.1f}% | "
                f"px-mIoU(All): {b['px_miou_all_mov']*100:4.1f}%->{h['px_miou_all_mov']*100:4.1f}%"
            )

    order = {name: i for i, (name, _) in enumerate(HOLDOUT_SEQUENCES)}
    rows.sort(key=lambda r: order[r["seq_name"]])

    summary = {}
    for grp_name, om in [("ALL_9", None), ("MOV_5", True), ("STAT_4", False)]:
        summary[grp_name] = {
            "base": _agg(rows, "base", om),
            "hyb_raw": _agg(rows, "hyb_raw", om),
            "hyb_m3": _agg(rows, "hyb_m3", om),
        }

    print("\n" + "=" * 105)
    print(f"PODSUMOWANIE END-TO-END BLIND HOLD-OUT 9/9 (czas: {time.perf_counter()-t0:.1f}s)")
    print("=" * 105)
    for grp_name in ("ALL_9", "MOV_5", "STAT_4"):
        print(f"--- {grp_name} ---")
        for k, lbl in [("base", "0 NN Bazowy (M1+M2+M3)"), ("hyb_raw", "PI-RefineNet ONNX (bez M3)"), ("hyb_m3", "Hybryda: M1+M2+PI-RefineNet+M3")]:
            a = summary[grp_name][k]
            print(
                f"  {lbl:32s} | F1={a['f1']*100:5.1f}% | FPR={a['fpr']*100:5.2f}% | "
                f"ev-fIoU={a['fiou']*100:5.1f}% | AllF1={a['f1_all_mov']*100:5.1f}% | "
                f"SlowRec={a['rec_slow_only']*100:5.1f}% | px-mIoU={a['px_miou_all_mov']*100:5.1f}% | "
                f"EmpFPR={a['empty_fast_fpr']*100:4.2f}%"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump({"thr": thr, "summary": summary, "per_sequence": rows}, f, indent=2, ensure_ascii=False)
    print(f"\nZapisano -> {OUT_JSON}")


if __name__ == "__main__":
    main()
