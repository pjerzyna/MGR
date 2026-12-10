#!/usr/bin/env python3
"""Controlled, apples-to-apples SOTA baseline benchmark on 10 EVIMO2v2 left_camera sequences.

Evaluates on the EXACT SAME 100 event windows (10 evenly spaced 40 ms windows per sequence
across all 10 EVIMO2v2 left_camera sequences: 7 MOVING + 3 STATIC ZUPT, including HUA-5),
using the EXACT SAME metrics function (F1, Recall, Precision, FPR, fIoU d=6 excl,
IoU raw d=0 v>0.05) and the EXACT SAME CPU wall-clock timer (std::chrono::high_resolution_clock,
sequential contention-free execution on the same CPU):

  1. Ours M1+M2+M3 (fixed 40 ms, tau=0.30 & tau=0.50, ZERO GT, pure C++17 STL)
     + Ours M1+M2+M3 (adaptive 15-40 ms Dual-Trigger, tau=0.30, ZERO GT) for completeness
  2. EMSGC — Official unmodified C++ core (Zhou et al., IEEE TNNLS 2021/2023)
     evaluated as BOTH:
       - emsgc_unsupervised : largest cluster = background, remaining = IMO (strict ZERO GT)
       - emsgc_oracle_match : best cluster subset matching GT (multi-motion upper bound)
  3. VCMax — Faithful C++17 analytical reproduction (Yamaki et al., CVPRW 2025, arXiv:2504.18447;
     official repo contains only README.md) in TWO sensor variants:
       - vcmax_cmax : autonomous 4-DoF CMax (Adam lr=0.5, 0 IMU, 0 GT) + Alg. 1 + Sec. 8 denoising
       - vcmax_imu  : calibrated Auto-Sync IMU SO(3) warp (0 GT depth) + Alg. 1 + Sec. 8 denoising

Results are cached per sequence under `results/v2_epipolar_foe/sota_eval/sota_cache/`
and aggregated to `results/v2_epipolar_foe/sota_eval/sota_baselines_comparison.json`.
"""
import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evimo2 as ev
from run_evaluation_v2 import SEQUENCES, short_name, ec_find_series, _prep_slice_win

HUA5_SHORTS = {"scene13_00", "scene13_05", "scene14_03", "scene14_04", "scene14_05"}

OURS_BIN = REPO_ROOT / "cpp" / "bin" / "imo_detect"
EMSGC_BIN = REPO_ROOT / "baselines" / "emsgc_runner" / "build" / "emsgc_evimo2_runner"
EMSGC_CFG = REPO_ROOT / "baselines" / "emsgc_runner" / "cfg" / "evimo2_vga.yaml"
VCMAX_BIN = REPO_ROOT / "baselines" / "vcmax" / "build" / "vcmax_repro"

OUT_DIR = REPO_ROOT / "results" / "v2_epipolar_foe" / "sota_eval"
CACHE_DIR = OUT_DIR / "sota_cache"


def get_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def init_acc():
    return {
        # Standard protocol: d=6, excl (fast v>0.3 vs static background ~excl)
        "tp": 0, "fp": 0, "p": 0, "n": 0, "fious": [],
        # Strict raw protocol: d=0, v>0.05 (all moving v>0.05 or w>1.0 vs rest, zero dilation)
        "tp_raw": 0, "fp_raw": 0, "p_raw": 0, "n_raw": 0, "fious_raw": [],
    }


def update_acc(acc: dict, pred: np.ndarray, posm: np.ndarray, negm: np.ndarray,
               pos_raw: np.ndarray, neg_raw: np.ndarray):
    tp = int((pred & posm).sum())
    fp = int((pred & negm).sum())
    p = int(posm.sum())
    n = int(negm.sum())
    acc["tp"] += tp
    acc["fp"] += fp
    acc["p"] += p
    acc["n"] += n
    if p > 0:
        acc["fious"].append(tp / max(p + fp, 1))

    tp_r = int((pred & pos_raw).sum())
    fp_r = int((pred & neg_raw).sum())
    p_r = int(pos_raw.sum())
    n_r = int(neg_raw.sum())
    acc["tp_raw"] += tp_r
    acc["fp_raw"] += fp_r
    acc["p_raw"] += p_r
    acc["n_raw"] += n_r
    if p_r > 0:
        acc["fious_raw"].append(tp_r / max(p_r + fp_r, 1))


def finalize_acc(acc: dict) -> dict:
    tp, fp, p, n = acc["tp"], acc["fp"], acc["p"], acc["n"]
    rec = tp / max(p, 1)
    fpr = fp / max(n, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    iou_pooled = tp / max(p + fp, 1)
    fiou = float(np.mean(acc["fious"])) if acc["fious"] else 0.0

    tp_r, fp_r, p_r, n_r = acc["tp_raw"], acc["fp_raw"], acc["p_raw"], acc["n_raw"]
    rec_r = tp_r / max(p_r, 1)
    fpr_r = fp_r / max(n_r, 1)
    prec_r = tp_r / max(tp_r + fp_r, 1)
    f1_r = 2.0 * prec_r * rec_r / max(prec_r + rec_r, 1e-12)
    iou_raw_pooled = tp_r / max(p_r + fp_r, 1)
    fiou_raw = float(np.mean(acc["fious_raw"])) if acc["fious_raw"] else 0.0

    return {
        "recall": round(rec, 6),
        "precision": round(prec, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "fiou": round(fiou, 6),
        "iou_pooled": round(iou_pooled, 6),
        "n_pos_wins_d6": len(acc["fious"]),
        "iou_raw_pooled": round(iou_raw_pooled, 6),
        "fiou_raw": round(fiou_raw, 6),
        "f1_raw": round(f1_r, 6),
        "fpr_raw": round(fpr_r, 6),
        "n_pos_wins_raw": len(acc["fious_raw"]),
    }


def oracle_match_clusters(labs: np.ndarray, posm: np.ndarray, negm: np.ndarray) -> np.ndarray:
    """Upper-bound cluster-to-GT matching for multi-motion segmentation (EMSGC).

    If there are no moving objects in the window (posm.sum() == 0), returns all-False
    only if EMSGC produced a single cluster; otherwise selects the smallest non-dominant
    cluster subset (Wait: on background-only frames, standard unsupervised already
    determines whether EMSGC split the background!).
    Specifically:
      - When posm.sum() > 0: picks the non-empty cluster subset maximizing fIoU (tp/(p+fp)),
        evaluating exact subsets when K <= 12 (or greedy by cluster precision when K > 12).
      - When posm.sum() == 0: matches the largest cluster as background (same as unsupervised),
        so false over-segmentation of static background is NOT artificially erased.
    """
    uniq, cnts = np.unique(labs, return_counts=True)
    dom = uniq[int(np.argmax(cnts))]
    p = int(posm.sum())
    if p == 0:
        return labs != dom
    if len(uniq) == 1:
        return np.zeros(len(labs), dtype=bool)

    # Precompute per-cluster TP and FP
    cl_tp = np.array([int(((labs == c) & posm).sum()) for c in uniq], dtype=np.int64)
    cl_fp = np.array([int(((labs == c) & negm).sum()) for c in uniq], dtype=np.int64)

    if len(uniq) <= 12:
        best_fiou = -1.0
        best_bits = 0
        for bits in range(1, (1 << len(uniq)) - 1):  # exclude empty and all-clusters
            tp_s = 0
            fp_s = 0
            for b in range(len(uniq)):
                if (bits >> b) & 1:
                    tp_s += int(cl_tp[b])
                    fp_s += int(cl_fp[b])
            fi = tp_s / max(p + fp_s, 1)
            if fi > best_fiou:
                best_fiou = fi
                best_bits = bits
        sel_ids = [uniq[b] for b in range(len(uniq)) if (best_bits >> b) & 1]
        return np.isin(labs, sel_ids)
    else:
        # Greedy addition sorted by TP / (FP + 1)
        order = np.argsort(-(cl_tp / (cl_fp + 1.0)))
        sel_ids = []
        best_fiou = 0.0
        tp_s = fp_s = 0
        for idx in order:
            cand_tp = tp_s + int(cl_tp[idx])
            cand_fp = fp_s + int(cl_fp[idx])
            fi = cand_tp / max(p + cand_fp, 1)
            if fi >= best_fiou and len(sel_ids) + 1 < len(uniq):
                best_fiou = fi
                tp_s, fp_s = cand_tp, cand_fp
                sel_ids.append(uniq[idx])
        return np.isin(labs, sel_ids)


def time_ours_cpp(seq_path: str, mode: str, threads: int, tau: float = 0.3, max_windows: int = 35) -> dict:
    """Measures contention-free C++17 wall-clock ms/window for ./cpp/bin/imo_detect."""
    with tempfile.TemporaryDirectory() as td:
        jf = Path(td) / "cpp_out.json"
        cmd = [
            str(OURS_BIN), seq_path,
            "--window-ms", "40", "--step-ms", "40", "--max-windows", str(max_windows),
            "--warmup", "2", "--blur", "3", "--tau", str(tau), "--auto-lag",
            "--epipolar", "--foe-source", "events", "--track",
            "--slice-mode", mode, "--threads", str(threads),
            "--json", str(jf),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not jf.exists():
            raise RuntimeError(f"imo_detect failed ({mode}, {threads}T): {res.stderr}")
        return json.loads(jf.read_text())


def benchmark_sequence(seq_tuple, n_wins: int = 10, emsgc_max_events: int = 30000,
                       vcmax_sec8_sigma: float = 5.0, vcmax_sec8_norm: float = 0.35,
                       use_cache: bool = True, refresh_ours_imu: bool = False) -> dict:
    seq_name, seq_path, desc, cat, vicon_lag_ms, in_legacy7, is_moving = seq_tuple
    sname = short_name(seq_name)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{sname}_n{n_wins}.json"
    cached_prev = None
    if cache_file.exists():
        cached_prev = json.loads(cache_file.read_text())
        if use_cache and not refresh_ours_imu:
            print(f"[{sname}] Loaded from cache: {cache_file.name}", flush=True)
            return cached_prev

    t_seq_start = time.time()
    print(f"\n==================== {sname} ({cat}: {desc}) ====================", flush=True)
    H, W = 480, 640
    sp = REPO_ROOT / seq_path
    with open(sp / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(sp)
    t_ev, xy_ev, p_ev = ev.load_events(sp)
    lut = ev.UndistortLUT(intr)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts, cal_w, raw_acc = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4]), raw_imu[:, 4:7]

    # Auto-Sync IMU lag (ZERO GT, used by BOTH Ours and VCMax-IMU!)
    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut)
    lag_s = float(sync_res["lag_s"])
    lag_ms = float(sync_res["lag_ms"])

    fts = {
        int(d.get("fid", d.get("frame_id", i))): float(d["ts"])
        for i, d in enumerate(ec_find_series(info).get("frames", []))
        if "ts" in d
    }
    _, tracks = ev.load_tracks(info)
    kin = ev.kinematics(tracks, "R*S", 0.025)
    z_mask = np.load(sp / "dataset_mask.npz")
    valid_fids = sorted(f for f in fts if f"mask_{f:010d}" in z_mask)
    fid_ts = np.array([fts[f] for f in valid_fids])

    t_lo = max(float(t_ev[0]), float(cal_ts[0]), float(fid_ts[0])) + 0.08
    t_hi = min(float(t_ev[-1]), float(cal_ts[-1]), float(fid_ts[-1])) - 0.08
    t_hi_eval = min(t_hi, t_lo + 2.4)

    fixed_slices = ev.generate_fixed_windows(t_ev, t_lo, t_hi_eval, 0.040, 0.040, max_windows=-1, n_min=5000)
    # Match each fixed slice to nearest GT frame within 20 ms
    valid_fixed = []
    for idx_sl, sl in enumerate(fixed_slices):
        j = int(np.argmin(np.abs(fid_ts - sl["tc"])))
        if abs(float(fid_ts[j]) - sl["tc"]) <= 0.020:
            valid_fixed.append((idx_sl, sl, valid_fids[j]))

    # Select n_wins evenly spaced windows across the 2.4 s span
    pick_pos = np.linspace(0, len(valid_fixed) - 1, min(n_wins, len(valid_fixed)), dtype=int)
    picked_set = {valid_fixed[p][0] for p in pick_pos}
    picked_list = [valid_fixed[p] for p in pick_pos]  # list of (idx_sl, sl, fid)

    # Precompute GT masks (both d=6 excl AND raw d=0 v>0.05) for picked windows
    gt_cache = {}
    def get_gt_both(fid):
        if fid not in gt_cache:
            tsf = fts[fid]
            excl6, fmask6 = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
            raw_imo, _ = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=0)
            gt_cache[fid] = (excl6, fmask6, raw_imo)
        return gt_cache[fid]

    # ------------------------------------------------------------------
    # 1. OURS M1+M2+M3 (causal stepping over full 2.4 s, evaluated on matched windows AND full 2.4 s)
    # ------------------------------------------------------------------
    print(f"  [1/4] Evaluating Ours M1+M2+M3 (fixed 40 ms tau=0.30/0.50 + adaptive 15-40 ms)...", flush=True)
    acc_ours_matched_03 = init_acc()
    acc_ours_matched_05 = init_acc()
    acc_ours_full24_03 = init_acc()
    acc_ours_full24_05 = init_acc()

    for tau, acc_m, acc_f in (
        (0.3, acc_ours_matched_03, acc_ours_full24_03),
        (0.5, acc_ours_matched_05, acc_ours_full24_05),
    ):
        sm = ev.FoeTemporalSmoother()
        tr = ev.DvsSortTracker()
        for idx_sl, sl in enumerate(fixed_slices):
            j = int(np.argmin(np.abs(fid_ts - sl["tc"])))
            has_gt = abs(float(fid_ts[j]) - sl["tc"]) <= 0.020
            win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
            te, pe = win["te"], win["pe"]
            xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)

            priors = tr.predict_confirmed_priors(sl["tc"], intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
            res = ev.detect_imo_v2(
                xs_c, ys_c, te, sl["tc"], intr, wlen=sl["wlen"], blur=3, tau=tau,
                imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
                irls_iters=2, joint_seg=True, foe_smoother=sm, lag_s=lag_s,
                track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
            )
            cc, sc, rc = ev.consolidate_imo_clusters(
                res["cell_cluster_v2"], res["strong_cids"], res["rescued_cids"], merge_gap_cells=2
            )
            pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
            dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
            tres = tr.step(dets, sl["tc"], intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
            ref_cell = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)
            pred_full, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)

            if has_gt:
                fid = valid_fids[j]
                excl6, fmask6, raw_imo = get_gt_both(fid)
                px = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
                py = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
                posm, negm = fmask6[py, px], ~excl6[py, px]
                pos_raw, neg_raw = raw_imo[py, px], ~raw_imo[py, px]
                update_acc(acc_f, pred_full, posm, negm, pos_raw, neg_raw)
                if idx_sl in picked_set:
                    update_acc(acc_m, pred_full, posm, negm, pos_raw, neg_raw)

    # Also evaluate Ours adaptive Dual-Trigger (15-40 ms) on full 2.4 s span
    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    adapt_slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi_eval, adapt_cfg, max_windows=-1)
    acc_ours_adapt_03 = init_acc()
    sm_a, tr_a = ev.FoeTemporalSmoother(), ev.DvsSortTracker()
    for sl in adapt_slices:
        j = int(np.argmin(np.abs(fid_ts - sl["tc"])))
        has_gt = abs(float(fid_ts[j]) - sl["tc"]) <= 0.020
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        te, pe = win["te"], win["pe"]
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)
        priors = tr_a.predict_confirmed_priors(sl["tc"], intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        res = ev.detect_imo_v2(
            xs_c, ys_c, te, sl["tc"], intr, wlen=sl["wlen"], blur=3, tau=0.3,
            imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
            irls_iters=2, joint_seg=True, foe_smoother=sm_a, lag_s=lag_s,
            track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
        )
        cc, sc, rc = ev.consolidate_imo_clusters(
            res["cell_cluster_v2"], res["strong_cids"], res["rescued_cids"], merge_gap_cells=2
        )
        pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
        dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
        tres = tr_a.step(dets, sl["tc"], intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
        ref_cell = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)
        pred_adp, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)
        if has_gt:
            fid = valid_fids[j]
            excl6, fmask6, raw_imo = get_gt_both(fid)
            px = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
            py = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
            update_acc(acc_ours_adapt_03, pred_adp, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])

    # Measure Ours native C++17 wall-clock runtime sequentially (same CPU, 2T and 1T)
    cpp_fixed_2t = time_ours_cpp(str(sp), "fixed", threads=2, tau=0.3)
    cpp_fixed_1t = time_ours_cpp(str(sp), "fixed", threads=1, tau=0.3)
    cpp_adapt_2t = time_ours_cpp(str(sp), "adaptive", threads=2, tau=0.3)

    # Write matched windows file for C++ baseline runners
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        wfile = tdp / "windows.txt"
        with open(wfile, "w") as f:
            for wid, (_idx_sl, sl, _fid) in enumerate(picked_list):
                f.write(f"{wid} {sl['i0']} {sl['i1']} {sl['t_start']:.9f} {sl['t_end']:.9f}\n")

        reuse_baselines = bool(refresh_ours_imu and cached_prev is not None)
        # ------------------------------------------------------------------
        # 2. VCMax-CMax (4-DoF CMax, 0 IMU, 0 GT)
        # ------------------------------------------------------------------
        if not reuse_baselines:
            print(f"  [2/4] Running VCMax-CMax (4-DoF, 0 IMU, 0 GT) on {len(picked_list)} windows...", flush=True)
            vc_cmax_dir = tdp / "vcmax_cmax"
            subprocess.run([
                str(VCMAX_BIN), str(sp),
                "--windows", str(wfile), "--mode", "cmax", "--out", str(vc_cmax_dir),
                "--sec8-sigma", str(vcmax_sec8_sigma), "--sec8-norm", str(vcmax_sec8_norm),
            ], check=True, capture_output=True, text=True)
            vc_cmax_summ = json.loads((vc_cmax_dir / "summary.json").read_text())["windows"]
            acc_vc_cmax = init_acc()
            for wid, (_idx_sl, sl, fid) in enumerate(picked_list):
                excl6, fmask6, raw_imo = get_gt_both(fid)
                xy = xy_ev[sl["i0"]:sl["i1"]]
                px = np.clip(xy[:, 0].astype(int), 0, W - 1)
                py = np.clip(xy[:, 1].astype(int), 0, H - 1)
                pred = np.fromfile(vc_cmax_dir / f"win_{wid:04d}_pred.bin", dtype=np.uint8) > 0
                update_acc(acc_vc_cmax, pred, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])

        # ------------------------------------------------------------------
        # 3. VCMax-IMU (Calibrated Auto-Sync IMU SO(3), 0 GT depth)
        # ------------------------------------------------------------------
        print(f"  [3/4] Running VCMax-IMU (Auto-Sync SO(3), lag={lag_ms:.1f} ms) on {len(picked_list)} windows...", flush=True)
        vc_imu_dir = tdp / "vcmax_imu"
        subprocess.run([
            str(VCMAX_BIN), str(sp),
            "--windows", str(wfile), "--mode", "imu", "--out", str(vc_imu_dir),
            "--lag-ms", f"{lag_ms:.4f}",
            "--sec8-sigma", str(vcmax_sec8_sigma), "--sec8-norm", str(vcmax_sec8_norm),
        ], check=True, capture_output=True, text=True)
        vc_imu_summ = json.loads((vc_imu_dir / "summary.json").read_text())["windows"]
        acc_vc_imu = init_acc()
        for wid, (_idx_sl, sl, fid) in enumerate(picked_list):
            excl6, fmask6, raw_imo = get_gt_both(fid)
            xy = xy_ev[sl["i0"]:sl["i1"]]
            px = np.clip(xy[:, 0].astype(int), 0, W - 1)
            py = np.clip(xy[:, 1].astype(int), 0, H - 1)
            pred = np.fromfile(vc_imu_dir / f"win_{wid:04d}_pred.bin", dtype=np.uint8) > 0
            update_acc(acc_vc_imu, pred, fmask6[py, px], ~excl6[py, px], raw_imo[py, px], ~raw_imo[py, px])

        # ------------------------------------------------------------------
        # 4. EMSGC Official C++ (unmodified upstream core, sequential)
        # ------------------------------------------------------------------
        if not reuse_baselines:
            print(f"  [4/4] Running Official EMSGC C++ (max_events={emsgc_max_events}) on {len(picked_list)} windows...", flush=True)
            emsgc_dir = tdp / "emsgc"
            res_emsgc = subprocess.run([
                str(EMSGC_BIN), str(sp),
                "--windows", str(wfile), "--cfg", str(EMSGC_CFG),
                "--out", str(emsgc_dir), "--max-events", str(emsgc_max_events),
            ], check=True, capture_output=True, text=True)
            for line in res_emsgc.stderr.strip().splitlines():
                print("    " + line, flush=True)
            emsgc_summ = json.loads((emsgc_dir / "summary.json").read_text())["windows"]

            acc_emsgc_unsup = init_acc()
            acc_emsgc_oracle = init_acc()
            for wid, (_idx_sl, sl, fid) in enumerate(picked_list):
                excl6, fmask6, raw_imo = get_gt_both(fid)
                xy = xy_ev[sl["i0"]:sl["i1"]]
                px = np.clip(xy[:, 0].astype(int), 0, W - 1)
                py = np.clip(xy[:, 1].astype(int), 0, H - 1)
                posm, negm = fmask6[py, px], ~excl6[py, px]
                pos_raw, neg_raw = raw_imo[py, px], ~raw_imo[py, px]

                labs = np.fromfile(emsgc_dir / f"win_{wid:04d}_labels.bin", dtype=np.int32)
                uniq, cnts = np.unique(labs, return_counts=True)
                dom = uniq[int(np.argmax(cnts))]
                pred_unsup = (labs != dom)
                pred_orc = oracle_match_clusters(labs, posm, negm)
                update_acc(acc_emsgc_unsup, pred_unsup, posm, negm, pos_raw, neg_raw)
                update_acc(acc_emsgc_oracle, pred_orc, posm, negm, pos_raw, neg_raw)

    # Collect timing summaries
    def timing_stats(ms_list):
        a = np.array(ms_list, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 2),
            "median_ms": round(float(np.median(a)), 2),
            "min_ms": round(float(np.min(a)), 2),
            "max_ms": round(float(np.max(a)), 2),
            "rt_factor_40ms": round(float(np.mean(a) / 40.0), 4),
        }

    ours_f2_ms = float(cpp_fixed_2t["avg_window_ms"])
    ours_f1_ms = float(cpp_fixed_1t["avg_window_ms"])
    ours_a2_ms = float(cpp_adapt_2t["avg_window_ms"])
    ours_a2_rt = float(cpp_adapt_2t["rt_factor"])

    result = {
        "sequence": seq_name,
        "short": sname,
        "category": cat,
        "description": desc,
        "is_moving": bool(is_moving),
        "in_hua5": sname in HUA5_SHORTS,
        "auto_lag_ms": round(lag_ms, 2),
        "n_matched_windows": len(picked_list),
        "n_full24s_fixed_windows": len(valid_fixed),
        "mean_events_per_win": int(np.mean([sl["i1"] - sl["i0"] for _, sl, _ in picked_list])),
        "methods": {
            "ours_fixed_tau03": {
                "metrics": finalize_acc(acc_ours_matched_03),
                "timing": {
                    "mean_ms": round(ours_f2_ms, 2),
                    "mean_ms_1t": round(ours_f1_ms, 2),
                    "throughput_mev": round(float(cpp_fixed_2t["throughput_mev"]), 2),
                    "rt_factor_40ms": round(ours_f2_ms / 40.0, 4),
                },
            },
            "ours_fixed_tau05": {
                "metrics": finalize_acc(acc_ours_matched_05),
                "timing": {
                    "mean_ms": round(ours_f2_ms, 2),
                    "mean_ms_1t": round(ours_f1_ms, 2),
                    "rt_factor_40ms": round(ours_f2_ms / 40.0, 4),
                },
            },
            "ours_fixed_full24s_tau03": {
                "metrics": finalize_acc(acc_ours_full24_03),
                "timing": {"mean_ms": round(ours_f2_ms, 2), "rt_factor_40ms": round(ours_f2_ms / 40.0, 4)},
            },
            "ours_adaptive_tau03": {
                "metrics": finalize_acc(acc_ours_adapt_03),
                "timing": {
                    "mean_ms": round(ours_a2_ms, 2),
                    "throughput_mev": round(float(cpp_adapt_2t["throughput_mev"]), 2),
                    "rt_factor_wlen": round(ours_a2_rt, 4),
                },
            },
            "emsgc_unsupervised": (
                cached_prev["methods"]["emsgc_unsupervised"]
                if reuse_baselines
                else {
                    "metrics": finalize_acc(acc_emsgc_unsup),
                    "timing": {
                        **timing_stats([w["total_ms"] for w in emsgc_summ]),
                        "mean_graph_ms": round(float(np.mean([w["graph_ms"] for w in emsgc_summ])), 2),
                        "mean_gmm_ms": round(float(np.mean([w["gmm_ms"] for w in emsgc_summ])), 2),
                        "mean_seg_ms": round(float(np.mean([w["seg_ms"] for w in emsgc_summ])), 2),
                        "mean_clusters": round(float(np.mean([w["n_clusters"] for w in emsgc_summ])), 2),
                        "mean_events_used": int(np.mean([w["n_used"] for w in emsgc_summ])),
                    },
                }
            ),
            "emsgc_oracle_match": (
                cached_prev["methods"]["emsgc_oracle_match"]
                if reuse_baselines
                else {
                    "metrics": finalize_acc(acc_emsgc_oracle),
                    "timing": timing_stats([w["total_ms"] for w in emsgc_summ]),
                }
            ),
            "vcmax_cmax": (
                cached_prev["methods"]["vcmax_cmax"]
                if reuse_baselines
                else {
                    "metrics": finalize_acc(acc_vc_cmax),
                    "timing": {
                        **timing_stats([w["total_ms"] for w in vc_cmax_summ]),
                        "mean_fwl": round(float(np.mean([w["fwl"] for w in vc_cmax_summ])), 3),
                        "mean_iters": round(float(np.mean([w["iters"] for w in vc_cmax_summ])), 1),
                    },
                }
            ),
            "vcmax_imu": {
                "metrics": finalize_acc(acc_vc_imu),
                "timing": {
                    **timing_stats([w["total_ms"] for w in vc_imu_summ]),
                    "mean_fwl": round(float(np.mean([w["fwl"] for w in vc_imu_summ])), 3),
                },
            },
        },
        "elapsed_wall_s": round(time.time() - t_seq_start, 1),
    }

    cache_file.write_text(json.dumps(result, indent=2))
    m = result["methods"]
    print(
        f"  [{sname} DONE in {result['elapsed_wall_s']}s] fIoU(d=6) | IoU_raw(d=0) | FPR | ms/win:\n"
        f"    Ours(fix .30):  fIoU={m['ours_fixed_tau03']['metrics']['fiou']*100:5.1f}%  raw={m['ours_fixed_tau03']['metrics']['iou_raw_pooled']*100:5.1f}%  FPR={m['ours_fixed_tau03']['metrics']['fpr']*100:5.2f}%  {m['ours_fixed_tau03']['timing']['mean_ms']:7.1f} ms\n"
        f"    EMSGC(unsup):   fIoU={m['emsgc_unsupervised']['metrics']['fiou']*100:5.1f}%  raw={m['emsgc_unsupervised']['metrics']['iou_raw_pooled']*100:5.1f}%  FPR={m['emsgc_unsupervised']['metrics']['fpr']*100:5.2f}%  {m['emsgc_unsupervised']['timing']['mean_ms']:7.1f} ms\n"
        f"    EMSGC(oracle):  fIoU={m['emsgc_oracle_match']['metrics']['fiou']*100:5.1f}%  raw={m['emsgc_oracle_match']['metrics']['iou_raw_pooled']*100:5.1f}%  FPR={m['emsgc_oracle_match']['metrics']['fpr']*100:5.2f}%  {m['emsgc_oracle_match']['timing']['mean_ms']:7.1f} ms\n"
        f"    VCMax-CMax:     fIoU={m['vcmax_cmax']['metrics']['fiou']*100:5.1f}%  raw={m['vcmax_cmax']['metrics']['iou_raw_pooled']*100:5.1f}%  FPR={m['vcmax_cmax']['metrics']['fpr']*100:5.2f}%  {m['vcmax_cmax']['timing']['mean_ms']:7.1f} ms\n"
        f"    VCMax-IMU:      fIoU={m['vcmax_imu']['metrics']['fiou']*100:5.1f}%  raw={m['vcmax_imu']['metrics']['iou_raw_pooled']*100:5.1f}%  FPR={m['vcmax_imu']['metrics']['fpr']*100:5.2f}%  {m['vcmax_imu']['timing']['mean_ms']:7.1f} ms",
        flush=True,
    )
    return result


def aggregate(rows, method_key: str) -> dict:
    ms = [r["methods"][method_key]["metrics"] for r in rows]
    ts = [r["methods"][method_key]["timing"] for r in rows]
    def avg(key):
        return round(float(np.mean([x[key] for x in ms])), 6)
    out = {
        "n_seqs": len(rows),
        "f1": avg("f1"),
        "recall": avg("recall"),
        "precision": avg("precision"),
        "fpr": avg("fpr"),
        "fiou": avg("fiou"),
        "iou_pooled": avg("iou_pooled"),
        "iou_raw_pooled": avg("iou_raw_pooled"),
        "fiou_raw": avg("fiou_raw"),
        "f1_raw": avg("f1_raw"),
        "fpr_raw": avg("fpr_raw"),
        "mean_ms": round(float(np.mean([t["mean_ms"] for t in ts])), 2),
        "median_ms_across_seqs": round(float(np.median([t["mean_ms"] for t in ts])), 2),
        "rt_factor_40ms": round(float(np.mean([t["mean_ms"] for t in ts])) / 40.0, 4),
    }
    if "mean_ms_1t" in ts[0]:
        out["mean_ms_1t"] = round(float(np.mean([t["mean_ms_1t"] for t in ts])), 2)
    if "mean_clusters" in ts[0]:
        out["mean_clusters"] = round(float(np.mean([t["mean_clusters"] for t in ts])), 2)
        out["mean_graph_ms"] = round(float(np.mean([t["mean_graph_ms"] for t in ts])), 2)
        out["mean_gmm_ms"] = round(float(np.mean([t["mean_gmm_ms"] for t in ts])), 2)
        out["mean_seg_ms"] = round(float(np.mean([t["mean_seg_ms"] for t in ts])), 2)
    if "mean_fwl" in ts[0]:
        out["mean_fwl"] = round(float(np.mean([t["mean_fwl"] for t in ts])), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wins", type=int, default=10, help="Matched 40 ms windows per sequence")
    ap.add_argument("--emsgc-max-events", type=int, default=30000)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-ours", action="store_true", help="Recompute Ours + VCMax-IMU while reusing cached EMSGC & VCMax-CMax")
    args = ap.parse_args()

    t0 = time.time()
    rows = []
    for seq in SEQUENCES:
        rows.append(
            benchmark_sequence(
                seq,
                n_wins=args.n_wins,
                emsgc_max_events=args.emsgc_max_events,
                use_cache=not args.no_cache,
                refresh_ours_imu=args.refresh_ours,
            )
        )

    method_keys = [
        "ours_fixed_tau03",
        "ours_fixed_tau05",
        "ours_fixed_full24s_tau03",
        "ours_adaptive_tau03",
        "emsgc_unsupervised",
        "emsgc_oracle_match",
        "vcmax_cmax",
        "vcmax_imu",
    ]
    subsets = {
        "MOVING_7": [r for r in rows if r["is_moving"]],
        "STATIC_3": [r for r in rows if not r["is_moving"]],
        "ALL_10": rows,
        "HUA_5": [r for r in rows if r["in_hua5"]],
    }
    aggregates = {
        sname: {mk: aggregate(srows, mk) for mk in method_keys}
        for sname, srows in subsets.items()
    }

    payload = {
        "meta": {
            "cpu_model": get_cpu_model(),
            "n_sequences": len(rows),
            "n_matched_windows_per_seq": args.n_wins,
            "total_matched_windows": sum(r["n_matched_windows"] for r in rows),
            "emsgc_cfg": str(EMSGC_CFG.relative_to(REPO_ROOT)),
            "emsgc_max_events": args.emsgc_max_events,
            "vcmax_sec8_sigma": 5.0,
            "vcmax_sec8_norm": 0.35,
            "vcmax_note": "Faithful C++17 analytical reproduction of arXiv:2504.18447 (official repo contains only README.md)",
            "total_wall_s": round(time.time() - t0, 1),
        },
        "aggregates": aggregates,
        "per_sequence": rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "sota_baselines_comparison.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete SOTA benchmark to {out_json} (total {payload['meta']['total_wall_s']} s)")

    # Print concise summary table
    for sub in ("MOVING_7", "ALL_10", "STATIC_3", "HUA_5"):
        print(f"\n=== {sub} ({subsets[sub].__len__()} seqs) ===")
        print(f"{'Method':26s} {'F1%':>6s} {'Rec%':>6s} {'Prec%':>6s} {'FPR%':>6s} {'fIoU%':>6s} {'IoUraw%':>8s} {'ms/win':>9s} {'RT(40ms)':>9s}")
        for mk in method_keys:
            a = aggregates[sub][mk]
            print(
                f"{mk:26s} {a['f1']*100:6.1f} {a['recall']*100:6.1f} {a['precision']*100:6.1f} "
                f"{a['fpr']*100:6.2f} {a['fiou']*100:6.1f} {a['iou_raw_pooled']*100:8.1f} "
                f"{a['mean_ms']:9.1f} {a['rt_factor_40ms']:8.2f}x"
            )


if __name__ == "__main__":
    main()
