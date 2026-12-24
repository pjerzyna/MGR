#!/usr/bin/env python3
"""Audyt N3: Bezstronne porównanie z metodami SOTA (VCMax + oficjalny EMSGC C++)
na NIEWIDZIANYM zbiorze Blind Hold-Out 9/9 (ZERO przewagi własnego boiska!).

Dwa ściśle zdefiniowane, 1:1 protokoły na wszystkich 9 sekwencjach Blind Hold-Out:
  1. PEŁNY Hold-Out-9 (wszystkie ~2 629 okien adaptacyjnych 15-40 ms):
       - VCMax-IMU (Auto-Sync SO(3), domyślne parametry autorów)
       - Ours 0 NN (M1+M2+M3 Adapt, beztreningowy, ZERO GT)
       - Ours Hybryda (PI-RefineNet QAT-INT8 + M3, uczona wyłącznie na DEV-10, ZERO GT runtime)
  2. Zbalansowana podpróbka 1:1 Hold-Out-9 (4 okna/sekwencję = 36 identycznych okien:
     2 równomiernie wybrane okna aktywne P>0 + 2 równomiernie wybrane okna z pozostałych,
     bez jakiegokolwiek wyboru pod wynik detektora!):
       - VCMax-CMax (4-DoF CMax, 0 IMU, 0 GT)
       - VCMax-IMU  (Auto-Sync SO(3), 0 GT)
       - EMSGC Official C++ (unsupervised — 0 GT)
       - EMSGC Official C++ (oracle cluster-match — górna granica)
       - Ours 0 NN (M1+M2+M3 Adapt, beztreningowy)
       - Ours Hybryda (PI-RefineNet QAT-INT8 + M3)

Wynik zapisywany do:
  - results/v2_epipolar_foe/blind_holdout/audit_n3_holdout_sota.json
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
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
from evimo2.refine_features import build_refine_features, prob_map_to_m3_grid
from benchmark_sota_baselines import (
    EMSGC_BIN,
    EMSGC_CFG,
    VCMAX_BIN,
    finalize_acc,
    init_acc,
    oracle_match_clusters,
    update_acc,
)
from run_blind_holdout_eval import HOLDOUT_SEQUENCES, H, W, short_name
from run_evaluation_v2 import _prep_slice_win, ec_find_series

ONNX_PATH = REPO / "models" / "pi_refinenet_dev10_hailo.onnx"
EVAL_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "pi_refinenet_eval.json"
E2E_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "blind_holdout_hybrid_e2e.json"
OUT_JSON = REPO / "results" / "v2_epipolar_foe" / "blind_holdout" / "audit_n3_holdout_sota.json"


def _eval_one_holdout_sota(args: Tuple[str, str, float, int]) -> Dict[str, Any]:
    seq_name, seq_rel, thr, n_sub = args
    sname = short_name(seq_name)
    sp = REPO / seq_rel
    t0 = time.perf_counter()

    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)
    t_ev, xy_ev, p_ev = ec.load_events(sp)

    imus = [(p, l) for p, l in ec.find_series(info).items() if ec.is_imu_series(l)]
    imus = [x for x in imus if "left" in x[0]] or imus
    cal_ts, gyro, raw_acc = ec.imu_arrays(imus[0][1])
    cal_w = ev.calibrated_gyro(gyro)

    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut, prior_lag_s=ev.LAG_CONST_S)
    lag_s = float(sync_res["lag_s"])
    lag_ms = lag_s * 1e3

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

    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    adapt_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi, adapt_cfg, max_windows=-1)

    gt_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_gt_both(fid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if fid not in gt_cache:
            tsf = fts[fid]
            excl6, fmask6 = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
            raw_imo, _ = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=0)
            gt_cache[fid] = (excl6, fmask6, raw_imo)
        return gt_cache[fid]

    # Sparuj okna z GT
    paired: List[Tuple[int, Dict[str, Any], int, bool]] = []
    for idx_sl, sl in enumerate(adapt_slices):
        j = int(np.argmin(np.abs(fid_ts - sl["tc"])))
        if abs(float(fid_ts[j]) - sl["tc"]) <= 0.020:
            fid = valid_fids[j]
            _, fmask6, _ = get_gt_both(fid)
            paired.append((idx_sl, sl, fid, bool(np.any(fmask6))))

    # Deterministyczna zbalansowana podpróbka n_sub okien (połowa aktywne P>0, połowa pozostałe)
    pos_items = [x for x in paired if x[3]]
    oth_items = [x for x in paired if not x[3]]
    n_pos = min(len(pos_items), n_sub // 2)
    n_oth = min(len(oth_items), n_sub - n_pos)
    if n_pos + n_oth < n_sub and len(pos_items) > n_pos:
        n_pos = min(len(pos_items), n_sub - n_oth)
    sub_list = []
    if n_pos > 0:
        for idx in np.linspace(0, len(pos_items) - 1, n_pos, dtype=int):
            sub_list.append(pos_items[int(idx)])
    if n_oth > 0:
        for idx in np.linspace(0, len(oth_items) - 1, n_oth, dtype=int):
            sub_list.append(oth_items[int(idx)])
    sub_list.sort(key=lambda x: x[0])
    sub_idx_set = {x[0] for x in sub_list}

    # 1. Ours 0 NN + Ours Hybryda na zbalansowanej podpróbce (z 4-oknowym rozbiegiem kauzalnym przed każdym oknem dla M3 DVS-SORT!)
    # Pełny Hold-Out-9 (2 629 okien) dla Ours 0 NN i Hybrydy pobieramy 1:1 z blind_holdout_hybrid_e2e.json (te same okna!).
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    pos_by_idx = {x[0]: pos for pos, x in enumerate(paired)}
    needed_positions = set()
    for idx_sl, _, _, _ in sub_list:
        p0 = pos_by_idx[idx_sl]
        for k in range(max(0, p0 - 4), p0 + 1):
            needed_positions.add(k)

    acc_ours_sub, acc_hyb_sub = init_acc(), init_acc()
    sm_b, tr_b = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
    sm_h, tr_h = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
    prev_pos = -999

    for pos in sorted(needed_positions):
        if pos != prev_pos + 1:
            sm_b, tr_b = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
            sm_h, tr_h = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
        prev_pos = pos
        idx_sl, sl, fid, _ = paired[pos]
        tc, wlen = float(sl["tc"]), float(sl["wlen"])
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

        # 0 NN
        pr_b = tr_b.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_b = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_b, lag_s=lag_s,
            track_priors=pr_b, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc_b, sc_b, rc_b = ev.consolidate_imo_clusters(res_b["cell_cluster_v2"], res_b["strong_cids"], res_b["rescued_cids"], 2)
        pv2_b, ecl_b = ev.apply_cell_mask_to_events(xs_c, ys_c, cc_b)
        dets_b = ev.extract_cluster_detections(xs_c, ys_c, pv2_b, ecl_b, 10, rescued_cids=rc_b, strong_cids=sc_b)
        tres_b = tr_b.step(dets_b, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_b = ev.refine_confirmed_mask(cc_b, tres_b["confirmed_cids"], 1, True)
        pred_b, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_b)

        # Hybryda PI-RefineNet + M3
        pr_h = tr_h.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res_h = ev.detect_imo_v2(
            xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_h, lag_s=lag_s,
            track_priors=pr_h, adaptive_thresholds=True, adaptive_blur=True, return_aux_maps=True,
        )
        feat = build_refine_features(xs_c, ys_c, te, tc, res_h, intr, W=W, H=H)
        prob = sess.run(["imo_prob"], {"physics_features": feat[None, ...]})[0][0, 0]
        lab_nn, cl_nn = prob_map_to_m3_grid(prob, thr=thr, min_cells=8, W=W, H=H)
        pv2_h, ecl_h = ev.apply_cell_mask_to_events(xs_c, ys_c, lab_nn)
        dets_h = ev.extract_cluster_detections(xs_c, ys_c, pv2_h, ecl_h, 10, rescued_cids=set(), strong_cids={c["cid"] for c in cl_nn if c["strong_imo"]})
        tres_h = tr_h.step(dets_h, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        conf_nn = np.where(np.isin(lab_nn, list(tres_h["confirmed_cids"])), lab_nn, 0).astype(np.int32) if tres_h["confirmed_cids"] else np.zeros_like(lab_nn)
        pred_h, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, conf_nn)

        if idx_sl in sub_idx_set:
            excl6, fmask6, raw_imo = get_gt_both(fid)
            px = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
            py = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
            posm, negm = fmask6[py, px], ~excl6[py, px]
            pos_r, neg_r = raw_imo[py, px], ~raw_imo[py, px]
            update_acc(acc_ours_sub, pred_b, posm, negm, pos_r, neg_r)
            update_acc(acc_hyb_sub, pred_h, posm, negm, pos_r, neg_r)

    e2e_by_seq = {r["seq_name"]: r for r in json.load(E2E_JSON.open("r", encoding="utf-8"))["per_sequence"]}
    e2e_r = e2e_by_seq[seq_name]
    def _e2e_to_m(d: Dict[str, Any]) -> Dict[str, float]:
        return {
            "f1": float(d["f1"]),
            "fpr": float(d["fpr"]),
            "fiou": float(d["fiou"]),
            "f1_raw": float(d["f1_all_mov"]),
            "fpr_raw": float(d["fpr_all_mov"]),
            "fiou_raw": float(d["fiou_all_mov"]),
        }

    # 2. VCMax-IMU (PEŁNE wszystkie okna Hold-Out!) + VCMax-CMax & EMSGC (podpróbka sub_list)
    acc_vc_imu_full, acc_vc_imu_sub = init_acc(), init_acc()
    acc_vc_cmax_sub = init_acc()
    acc_emsgc_unsup_sub, acc_emsgc_orc_sub = init_acc(), init_acc()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        wfile_full = tdp / "windows_full.txt"
        with wfile_full.open("w") as f:
            for wid, (_idx_sl, sl, _fid, _) in enumerate(paired):
                f.write(f"{wid} {sl['i0']} {sl['i1']} {sl['t_start']:.9f} {sl['t_end']:.9f}\n")

        wfile_sub = tdp / "windows_sub.txt"
        with wfile_sub.open("w") as f:
            for wid, (_idx_sl, sl, _fid, _) in enumerate(sub_list):
                f.write(f"{wid} {sl['i0']} {sl['i1']} {sl['t_start']:.9f} {sl['t_end']:.9f}\n")

        # VCMax-IMU na WSZYSTKICH oknach Hold-Out
        vc_imu_dir = tdp / "vcmax_imu"
        subprocess.run([
            str(VCMAX_BIN), str(sp),
            "--windows", str(wfile_full), "--mode", "imu", "--out", str(vc_imu_dir),
            "--lag-ms", f"{lag_ms:.4f}",
            "--sec8-sigma", "5.0", "--sec8-norm", "0.35",
        ], check=True, capture_output=True, text=True)
        vc_imu_ms = float(np.mean([w["total_ms"] for w in json.loads((vc_imu_dir / "summary.json").read_text())["windows"]]))
        for wid, (idx_sl, sl, fid, _) in enumerate(paired):
            excl6, fmask6, raw_imo = get_gt_both(fid)
            xy = xy_ev[sl["i0"]:sl["i1"]]
            px, py = np.clip(xy[:, 0].astype(int), 0, W - 1), np.clip(xy[:, 1].astype(int), 0, H - 1)
            pred = np.fromfile(vc_imu_dir / f"win_{wid:04d}_pred.bin", dtype=np.uint8) > 0
            update_acc(acc_vc_imu_full, pred, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])
            if idx_sl in sub_idx_set:
                update_acc(acc_vc_imu_sub, pred, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])

        # VCMax-CMax na podpróbce sub_list
        vc_cmax_dir = tdp / "vcmax_cmax"
        subprocess.run([
            str(VCMAX_BIN), str(sp),
            "--windows", str(wfile_sub), "--mode", "cmax", "--out", str(vc_cmax_dir),
            "--sec8-sigma", "5.0", "--sec8-norm", "0.35",
        ], check=True, capture_output=True, text=True)
        vc_cmax_ms = float(np.mean([w["total_ms"] for w in json.loads((vc_cmax_dir / "summary.json").read_text())["windows"]]))
        for wid, (_idx_sl, sl, fid, _) in enumerate(sub_list):
            excl6, fmask6, raw_imo = get_gt_both(fid)
            xy = xy_ev[sl["i0"]:sl["i1"]]
            px, py = np.clip(xy[:, 0].astype(int), 0, W - 1), np.clip(xy[:, 1].astype(int), 0, H - 1)
            pred = np.fromfile(vc_cmax_dir / f"win_{wid:04d}_pred.bin", dtype=np.uint8) > 0
            update_acc(acc_vc_cmax_sub, pred, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])

        # EMSGC Official C++ na podpróbce sub_list (domyślne parametry autorów, max_events=30000)
        emsgc_dir = tdp / "emsgc"
        subprocess.run([
            str(EMSGC_BIN), str(sp),
            "--windows", str(wfile_sub), "--cfg", str(EMSGC_CFG),
            "--out", str(emsgc_dir), "--max-events", "30000",
        ], check=True, capture_output=True, text=True)
        emsgc_ms = float(np.mean([w["total_ms"] for w in json.loads((emsgc_dir / "summary.json").read_text())["windows"]]))
        for wid, (_idx_sl, sl, fid, _) in enumerate(sub_list):
            excl6, fmask6, raw_imo = get_gt_both(fid)
            xy = xy_ev[sl["i0"]:sl["i1"]]
            px, py = np.clip(xy[:, 0].astype(int), 0, W - 1), np.clip(xy[:, 1].astype(int), 0, H - 1)
            posm, negm = fmask6[py, px], ~excl6[py, px]
            pos_r, neg_r = raw_imo[py, px], ~raw_imo[py, px]
            labs = np.fromfile(emsgc_dir / f"win_{wid:04d}_labels.bin", dtype=np.int32)
            uniq, cnts = np.unique(labs, return_counts=True)
            dom = uniq[int(np.argmax(cnts))]
            pred_unsup = (labs != dom)
            pred_orc = oracle_match_clusters(labs, posm, negm)
            update_acc(acc_emsgc_unsup_sub, pred_unsup, posm, negm, pos_r, neg_r)
            update_acc(acc_emsgc_orc_sub, pred_orc, posm, negm, pos_r, neg_r)

    return {
        "seq_name": seq_name,
        "short": sname,
        "is_moving": is_moving,
        "n_full_windows": len(paired),
        "n_sub_windows": len(sub_list),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "full": {
            "vcmax_imu": {**finalize_acc(acc_vc_imu_full), "mean_ms": round(vc_imu_ms, 2)},
            "ours_0nn": _e2e_to_m(e2e_r["base"]),
            "ours_hybrid": _e2e_to_m(e2e_r["hyb_m3"]),
        },
        "subsample": {
            "vcmax_cmax": {**finalize_acc(acc_vc_cmax_sub), "mean_ms": round(vc_cmax_ms, 2)},
            "vcmax_imu": {**finalize_acc(acc_vc_imu_sub), "mean_ms": round(vc_imu_ms, 2)},
            "emsgc_unsup": {**finalize_acc(acc_emsgc_unsup_sub), "mean_ms": round(emsgc_ms, 1)},
            "emsgc_oracle": {**finalize_acc(acc_emsgc_orc_sub), "mean_ms": round(emsgc_ms, 1)},
            "ours_0nn": finalize_acc(acc_ours_sub),
            "ours_hybrid": finalize_acc(acc_hyb_sub),
        },
    }


def _agg_proto(rows: List[Dict[str, Any]], proto: str, method: str, only_mov: bool | None = None) -> Dict[str, float]:
    sel = [r[proto][method] for r in rows if (only_mov is None or r["is_moving"] == only_mov)]
    out: Dict[str, float] = {"n_seqs": len(sel)}
    for k in ("f1", "fpr", "fiou", "f1_raw", "fpr_raw", "fiou_raw", "mean_ms"):
        vals = [x[k] for x in sel if k in x and not math.isnan(x[k])]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def main() -> None:
    t0 = time.perf_counter()
    thr = float(json.load(EVAL_JSON.open("r", encoding="utf-8"))["protocol_a_blind_holdout_9"]["thr_tuned_on_dev10_val"])
    n_sub = 4
    print(f"=== AUDYT N3: Porównanie SOTA (VCMax + EMSGC) na BLIND HOLD-OUT 9/9 (sekwencyjnie bez rywalizacji wątków, n_sub={n_sub}/seq = {n_sub*9} okien, thr={thr:.2f}) ===", flush=True)

    tasks = [(name, rel, thr, n_sub) for name, rel in HOLDOUT_SEQUENCES]
    rows: List[Dict[str, Any]] = []
    for t in tasks:
        r = _eval_one_holdout_sota(t)
        rows.append(r)
        f = r["full"]
        s = r["subsample"]
        print(
            f"  {r['short']:10s} [{'MOV ' if r['is_moving'] else 'STAT'}] ({r['n_full_windows']:3d} ok., {r['elapsed_s']:5.1f}s) | "
            f"FULL VCMax-IMU F1={f['vcmax_imu']['f1']*100:4.1f}% vs 0NN={f['ours_0nn']['f1']*100:4.1f}% vs Hyb={f['ours_hybrid']['f1']*100:4.1f}% | "
            f"SUB EMSGC(u/o)={s['emsgc_unsup']['f1']*100:4.1f}/{s['emsgc_oracle']['f1']*100:4.1f}% ({s['emsgc_unsup']['mean_ms']/1e3:.1f}s) vs 0NN={s['ours_0nn']['f1']*100:4.1f}%",
            flush=True,
        )

    order = {name: i for i, (name, _) in enumerate(HOLDOUT_SEQUENCES)}
    rows.sort(key=lambda r: order[r["seq_name"]])

    summary = {"full": {}, "subsample": {}}
    for grp, om in [("ALL_9", None), ("MOV_5", True), ("STAT_4", False)]:
        summary["full"][grp] = {m: _agg_proto(rows, "full", m, om) for m in ("vcmax_imu", "ours_0nn", "ours_hybrid")}
        summary["subsample"][grp] = {
            m: _agg_proto(rows, "subsample", m, om)
            for m in ("vcmax_cmax", "vcmax_imu", "emsgc_unsup", "emsgc_oracle", "ours_0nn", "ours_hybrid")
        }

    print("\n" + "=" * 105)
    print(f"AUDYT N3 PODSUMOWANIE — BLIND HOLD-OUT 9/9 ({time.perf_counter()-t0:.1f}s)")
    print("=" * 105)
    for proto, methods in [
        ("full", [("vcmax_imu", "VCMax-IMU (Auto-Sync, 0 GT)"), ("ours_0nn", "Ours 0 NN (beztreningowy)"), ("ours_hybrid", "Ours Hybryda (PI-RefineNet+M3)")]),
        ("subsample", [
            ("vcmax_cmax", "VCMax-CMax (0 IMU, 0 GT)"),
            ("vcmax_imu", "VCMax-IMU (Auto-Sync, 0 GT)"),
            ("emsgc_unsup", "EMSGC Official (unsupervised)"),
            ("emsgc_oracle", "EMSGC Official (oracle match)"),
            ("ours_0nn", "Ours 0 NN (beztreningowy)"),
            ("ours_hybrid", "Ours Hybryda (PI-RefineNet+M3)"),
        ]),
    ]:
        print(f"\n>>> PROTOKÓŁ: {proto.upper()}")
        for grp in ("ALL_9", "MOV_5", "STAT_4"):
            print(f"  --- {grp} ---")
            for mk, lbl in methods:
                a = summary[proto][grp][mk]
                ms_s = f" | {a['mean_ms']:7.1f} ms" if "mean_ms" in a else ""
                print(
                    f"    {lbl:34s} | F1={a['f1']*100:5.1f}% | FPR={a['fpr']*100:5.2f}% | "
                    f"fIoU={a['fiou']*100:5.1f}% | AllF1={a['f1_raw']*100:5.1f}%{ms_s}"
                )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump({"n_sub_per_seq": n_sub, "summary": summary, "per_sequence": rows}, f, indent=2, ensure_ascii=False)
    print(f"\nZapisano -> {OUT_JSON}")


if __name__ == "__main__":
    main()
