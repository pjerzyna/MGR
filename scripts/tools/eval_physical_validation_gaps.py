#!/usr/bin/env python3
"""FAZA 1: Ilościowa analiza luk fizyczno-walidacyjnych (bez fizycznego RPi 5):
  1. Obwiednia operacyjna Visual-Inertial ZUPT (W1) przy stałej prędkości v=const
     w funkcji prędkości (v/Z) i tekstury tła (gęsty pokój vs gładki korytarz).
  2. Ablacja limitu zdarzeń EMSGC (--max-events 30 000 vs 60 000 vs pełne okno)
     na 4 gęstych oknach ruchomych EVIMO2 (DEV-10) — czy limit 30k zaniża jakość EMSGC?
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
from benchmark_sota_baselines import (
    EMSGC_BIN,
    EMSGC_CFG,
    init_acc,
    update_acc,
    finalize_acc,
    oracle_match_clusters,
)
from run_evaluation_v2 import ec_find_series

W, H = 640, 480
OUT_JSON = REPO / "results" / "v2_epipolar_foe" / "sota_eval" / "physical_validation_gaps.json"


# =============================================================================
# 1. Obwiednia operacyjna Visual-Inertial ZUPT (W1) dla ruchu v = const
# =============================================================================
def run_w1_operating_envelope() -> List[Dict[str, Any]]:
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    tc = 1.0
    wlen = 0.040
    Z = 2.0  # [m]

    # IMU w idealnym ruchu jednostajnym (v = const -> omega = 0, a = g)
    imu_ts = np.linspace(0.5, 1.5, 501)
    cal_w = np.zeros((len(imu_ts), 3), dtype=np.float64)
    raw_acc = np.tile(np.array([0.0, 0.0, 9.81]), (len(imu_ts), 1))

    # Realistyczna siatka ciągłych krawędzi (pionowe i poziome krawędzie co 40 px — odpowiednik teksturowanego pokoju/korytarza)
    # Zamiast rzadkich kropek generujemy ciągłe krawędzie w 2D, aby powierzchnia SAE 320x240 miała pełne sąsiedztwo 3x3 Sobela.
    scenarios = [
        ("full_room_100pct", lambda u, v: True),
        ("smooth_floor_75pct", lambda u, v: v <= 360.0),
        ("half_border_60pct", lambda u, v: (u <= 480.0) and (v <= 380.0)),
        ("smooth_walls_center_only", lambda u, v: (120.0 <= u <= 520.0) and (90.0 <= v <= 390.0)),
    ]
    speeds_ms = [0.10, 0.25, 0.50, 0.80, 1.20]
    motion_dirs = [
        ("forward_Z", np.array([0.0, 0.0, 1.0])),
        ("lateral_X", np.array([1.0, 0.0, 0.0])),
    ]

    # Punkty leżące na ciągłych krawędziach pionowych (co 40 px) i poziomych (co 40 px) z gęstym próbkowaniem co 2 px
    base_pts = []
    for x0 in range(20, W - 19, 40):
        for y0 in range(16, H - 15, 2):
            base_pts.append((float(x0), float(y0)))
    for y0 in range(20, H - 19, 40):
        for x0 in range(16, W - 15, 2):
            base_pts.append((float(x0), float(y0)))
    base_pts_arr = np.array(base_pts, dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for tex_name, mask_fn in scenarios:
        keep = np.array([mask_fn(p[0], p[1]) for p in base_pts_arr], dtype=bool)
        pts = base_pts_arr[keep]
        xn = (pts[:, 0] - intr["cx"]) / intr["fx"]
        yn = (pts[:, 1] - intr["cy"]) / intr["fy"]
        for dir_name, v_unit in motion_dirs:
            for spd in speeds_ms:
                v_cam = spd * v_unit
                du_dt = intr["fx"] * (-v_cam[0] + xn * v_cam[2]) / Z
                dv_dt = intr["fy"] * (-v_cam[1] + yn * v_cam[2]) / Z
                dts = np.linspace(-wlen / 2.0, wlen / 2.0, 25)
                xs_all = (pts[:, 0:1] + du_dt[:, None] * dts[None, :]).ravel()
                ys_all = (pts[:, 1:2] + dv_dt[:, None] * dts[None, :]).ravel()
                te_all = np.broadcast_to(tc + dts[None, :], (len(pts), len(dts))).ravel()
                ok = (xs_all >= 2.0) & (xs_all < W - 2.0) & (ys_all >= 2.0) & (ys_all < H - 2.0)
                xs_a = xs_all[ok].astype(np.float32)
                ys_a = ys_all[ok].astype(np.float32)
                te_a = te_all[ok].astype(np.float64)
                if len(xs_a) < 500:
                    continue

                T_on, V_on = ev.build_time_surface(xs_a, ys_a, te_a, tc, wlen=wlen, W=W, H=H, blur_r=2)
                foe = ev.estimate_foe_normal_flow(
                    xs_a, ys_a, te_a, tc, intr, wlen=wlen, time_surface=(T_on, V_on)
                )
                ovr = ev.visual_motion_overrides_zupt(foe)
                if foe["valid"]:
                    v_est = foe["v_dir"]
                    err_deg = float(np.degrees(np.arccos(np.clip(np.dot(v_est, v_unit), -1.0, 1.0))))
                else:
                    err_deg = float("nan")
                rows.append({
                    "texture": tex_name,
                    "direction": dir_name,
                    "speed_ms": spd,
                    "v_over_z": spd / Z,
                    "n_events": len(xs_a),
                    "foe_valid": bool(foe["valid"]),
                    "tile_cov": round(float(foe["tile_coverage"]), 4),
                    "border_cov": round(float(foe["border_tile_coverage"]), 4),
                    "inlier_frac": round(float(foe["inlier_frac"]), 4),
                    "median_grad_t": round(float(foe["median_grad_t"]), 5),
                    "zupt_override": bool(ovr),
                    "foe_err_deg": round(err_deg, 2) if np.isfinite(err_deg) else None,
                })
    return rows


# =============================================================================
# 2. Ablacja limitu zdarzeń EMSGC (--max-events 30k vs 60k vs pełne okno)
# =============================================================================
def _eval_emsgc_cap_one(task: Tuple[str, str, List[int]]) -> Dict[str, Any]:
    short, seq_rel, caps = task
    sp = REPO / seq_rel
    info = ev.load_info(sp)
    t_ev, xy_ev, _ = ev.load_events(sp)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts = raw_imu[:, 0]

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

    # Wybieramy najgęstsze okno z obecnością szybkiego IMO (N > 60k, P > 0) z 10 okien benchmarkowych
    valid_fixed = []
    for idx_sl, sl in enumerate(fixed_slices):
        j = int(np.argmin(np.abs(fid_ts - sl["tc"])))
        if abs(float(fid_ts[j]) - sl["tc"]) <= 0.020:
            valid_fixed.append((idx_sl, sl, valid_fids[j]))
    pick_pos = np.linspace(0, len(valid_fixed) - 1, min(10, len(valid_fixed)), dtype=int)
    picked = [valid_fixed[p] for p in pick_pos]

    # Wybierz 1 najgęstsze okno z P > 0 z listy 10 okien benchmarkowych
    best_win = None
    best_n = -1
    for _idx, sl, fid in picked:
        tsf = fts[fid]
        excl6, fmask6 = ev.regions_for_frame(z_mask, fid, tsf, kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6)
        xy = xy_ev[sl["i0"]:sl["i1"]]
        px = np.clip(xy[:, 0].astype(int), 0, W - 1)
        py = np.clip(xy[:, 1].astype(int), 0, H - 1)
        p_cnt = int(fmask6[py, px].sum())
        n_ev = sl["i1"] - sl["i0"]
        if p_cnt > 500 and n_ev > best_n:
            best_n = n_ev
            best_win = (sl, fid, excl6, fmask6)

    sl, fid, excl6, fmask6 = best_win
    raw_imo, _ = ev.regions_for_frame(z_mask, fid, fts[fid], kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=0)
    xy = xy_ev[sl["i0"]:sl["i1"]]
    px = np.clip(xy[:, 0].astype(int), 0, W - 1)
    py = np.clip(xy[:, 1].astype(int), 0, H - 1)
    posm, negm = fmask6[py, px], ~excl6[py, px]
    pos_raw, neg_raw = raw_imo[py, px], ~raw_imo[py, px]

    out_caps: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix=f"emsgc_cap_{short}_") as td:
        tdp = Path(td)
        wfile = tdp / "win.txt"
        wfile.write_text(f"0 {sl['i0']} {sl['i1']} {sl['t_start']:.9f} {sl['t_end']:.9f}\n")
        for cap in caps:
            edir = tdp / f"cap_{cap}"
            eff_cap = cap if cap > 0 else best_n
            subprocess.run([
                str(EMSGC_BIN), str(sp),
                "--windows", str(wfile), "--cfg", str(EMSGC_CFG),
                "--out", str(edir), "--max-events", str(eff_cap),
            ], check=True, capture_output=True, text=True)
            ws = json.loads((edir / "summary.json").read_text())["windows"][0]
            labs = np.fromfile(edir / "win_0000_labels.bin", dtype=np.int32)
            uniq, cnts = np.unique(labs, return_counts=True)
            dom = uniq[int(np.argmax(cnts))]
            pred_u = (labs != dom)
            pred_o = oracle_match_clusters(labs, posm, negm)
            acc_u, acc_o = init_acc(), init_acc()
            update_acc(acc_u, pred_u, posm, negm, pos_raw, neg_raw)
            update_acc(acc_o, pred_o, posm, negm, pos_raw, neg_raw)
            key = "full" if cap == 0 else str(cap)
            out_caps[key] = {
                "effective_events": min(eff_cap, best_n),
                "wall_ms": round(float(ws["total_ms"]), 1),
                "n_clusters": int(len(uniq)),
                "unsup": finalize_acc(acc_u),
                "oracle": finalize_acc(acc_o),
            }
    return {
        "sequence": short,
        "tc": round(float(sl["tc"]), 4),
        "n_events_full": int(best_n),
        "p_events": int(posm.sum()),
        "by_cap": out_caps,
    }


def main() -> None:
    print("=== 1. Obwiednia operacyjna Visual-Inertial ZUPT (W1, v = const) ===")
    w1_rows = run_w1_operating_envelope()
    print(f"{'Texture':<25} {'Dir':<10} {'v[m/s]':>6} {'v/Z':>5} | {'tCov':>5} {'bCov':>5} {'Inl':>5} {'medGn':>7} | {'Ovr':<5} {'ErrDeg':>6}")
    print("-" * 96)
    for r in w1_rows:
        ed = f"{r['foe_err_deg']:6.2f}" if r["foe_err_deg"] is not None else "   n/a"
        print(
            f"{r['texture']:<25} {r['direction']:<10} {r['speed_ms']:6.2f} {r['v_over_z']:5.3f} | "
            f"{r['tile_cov']:5.2f} {r['border_cov']:5.2f} {r['inlier_frac']:5.2f} {r['median_grad_t']:7.4f} | "
            f"{str(r['zupt_override']):<5} {ed}"
        )

    print("\n=== 2. Ablacja limitu zdarzeń EMSGC (--max-events 30k vs 60k vs pełne okno) ===")
    emsgc_tasks = [
        ("scene14_05", "data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000", [30000, 60000, 0]),
        ("scene13_05", "data/npz_left_camera_imo/left_camera/imo/eval/scene13_dyn_test_05_000000", [30000, 60000, 0]),
        ("scene13_01", "data/npz_left_camera_imo/left_camera/imo/train/scene13_dyn_test_01_000000", [30000, 60000, 0]),
        ("scene15_02", "data/npz_left_camera_imo/left_camera/imo/eval/scene15_dyn_test_02_000000", [30000, 60000, 0]),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        emsgc_rows = list(ex.map(_eval_emsgc_cap_one, emsgc_tasks))

    print(f"{'Seq':<11} {'N_full':>7} | {'Cap':<6} {'Time[s]':>8} {'K':>3} | {'Unsup F1/FPR/fIoU':<19} | {'Oracle F1/FPR/fIoU':<19}")
    print("-" * 88)
    for r in emsgc_rows:
        for ck in ("30000", "60000", "full"):
            c = r["by_cap"][ck]
            u, o = c["unsup"], c["oracle"]
            print(
                f"{r['sequence']:<11} {r['n_events_full']:7d} | {ck:<6} {c['wall_ms']/1000.0:8.1f} {c['n_clusters']:3d} | "
                f"{u['f1']*100:5.1f}/{u['fpr']*100:5.1f}/{u['fiou']*100:5.1f}   | "
                f"{o['f1']*100:5.1f}/{o['fpr']*100:5.1f}/{o['fiou']*100:5.1f}"
            )

    OUT_JSON.write_text(json.dumps({"w1_envelope": w1_rows, "emsgc_cap_ablation": emsgc_rows}, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
