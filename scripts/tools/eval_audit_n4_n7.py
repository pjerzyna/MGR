#!/usr/bin/env python3
"""Audyt N4 + N7 (zoptymalizowany: 1 worker = 1 sekwencja, jednorazowy load + Auto-Sync + warp!):
  - N4: Ablacja FoeTemporalSmoother (SLERP + reset 55°) WŁĄCZONE vs WYŁĄCZONE na DEV-10
        (F1, FPR, ev-fIoU oraz błąd kątowy FOE: mediana i P95, w tym szczególnie scene13_02).
  - N7: Analiza wrażliwości 5 kluczowych progów na DEV-10 (one-at-a-time):
        1) tau                    (nom. 0.30): [0.20, 0.25, 0.30, 0.35, 0.40]
        2) adapt_delta_dot        (nom. 0.26): [0.18, 0.22, 0.26, 0.30, 0.34]
        3) gate_min_epipolar_hits (nom. 2)   : [1, 2, 3, 4]
        4) min_inlier_frac (FOE)  (nom. 0.72): [0.60, 0.66, 0.72, 0.78, 0.84]
        5) glrt_gamma (MV+ARE γ)  (nom. 2.5) : [1.0, 1.5, 2.5, 4.0, 6.0]

Zapisuje raport JSON oraz publikowalny 5-panelowy wykres wrażliwości:
  - results/v2_epipolar_foe/sota_eval/audit_n4_n7_results.json
  - results/v2_epipolar_foe/sota_eval/audit_n7_sensitivity.png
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
import evimo2.epipolar as ep_mod
from run_evaluation_v2 import SEQUENCES, _prep_slice_win, ec_find_series, short_name

OUT_DIR = REPO / "results" / "v2_epipolar_foe" / "sota_eval"
OUT_JSON = OUT_DIR / "audit_n4_n7_results.json"
OUT_PNG = OUT_DIR / "audit_n7_sensitivity.png"

SWEEPS: Dict[str, List[Any]] = {
    "tau": [0.20, 0.25, 0.30, 0.35, 0.40],
    "adapt_delta_dot": [0.18, 0.22, 0.26, 0.30, 0.34],
    "gate_min_epipolar_hits": [1, 2, 3, 4],
    "min_inlier_frac": [0.60, 0.66, 0.72, 0.78, 0.84],
    "glrt_gamma": [1.0, 1.5, 2.5, 4.0, 6.0],
}
NOMINALS: Dict[str, Any] = {
    "tau": 0.30,
    "adapt_delta_dot": 0.26,
    "gate_min_epipolar_hits": 2,
    "min_inlier_frac": 0.72,
    "glrt_gamma": 2.5,
}


def _ang_err_deg(v_est: np.ndarray, v_gt: np.ndarray) -> float:
    ne = float(np.linalg.norm(v_est))
    ng = float(np.linalg.norm(v_gt))
    if ne < 1e-9 or ng < 1e-9:
        return float("nan")
    c = float(np.clip(np.dot(v_est / ne, v_gt / ng), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _build_all_configs() -> List[Tuple[str, Dict[str, Any]]]:
    cfgs: List[Tuple[str, Dict[str, Any]]] = [
        ("n4_on", {"use_foe_smooth": True}),
        ("n4_off", {"use_foe_smooth": False}),
    ]
    for pkey, vals in SWEEPS.items():
        for v in vals:
            if v == NOMINALS[pkey]:
                continue
            cfgs.append((f"{pkey}={v}", {"use_foe_smooth": True, pkey: v}))
    return cfgs


def _eval_seq_all_configs(seq_tuple: Any) -> Dict[str, Any]:
    """Ładuje 1 sekwencję + Auto-Sync + warp RAZ, a następnie odpala wszystkie 20 konfiguracji N4+N7."""
    t0 = time.perf_counter()
    seq_name, seq_rel, _desc, _cat, _vlag, _leg7, is_moving = seq_tuple
    sname = short_name(seq_name)
    sp = REPO / seq_rel
    H, W = 480, 640

    with open(sp / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    info = ev.load_info(sp)
    t_ev, xy_ev, p_ev = ev.load_events(sp)
    lut = ev.UndistortLUT(intr)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts, cal_w, raw_acc = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4]), raw_imu[:, 4:7]
    vel_gt = np.load(sp / "dataset_cam_velocity.npy")

    sync_res = ev.estimate_imu_lag(t_ev, xy_ev, p_ev, cal_ts, cal_w, intr, lut=lut, prior_lag_s=ev.LAG_CONST_S)
    lag_s = float(sync_res["lag_s"])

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
    t_hi_eval = min(t_hi, t_lo + 2.4)

    adapt_cfg = ev.AdaptiveWindowConfig(dt_min=0.015, dt_max=0.040, n_target=60000, n_min=5000)
    slices = ev.generate_adaptive_windows(t_ev, t_lo, t_hi_eval, adapt_cfg, max_windows=-1)

    gt_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    prepped_windows: List[Dict[str, Any]] = []
    for sl in slices:
        tc, wlen = float(sl["tc"]), float(sl["wlen"])
        j = int(np.argmin(np.abs(fid_ts - tc)))
        if abs(float(fid_ts[j]) - tc) > 0.020:
            continue
        fid = valid_fids[j]
        if fid not in gt_cache:
            gt_cache[fid] = ev.regions_for_frame(
                z_mask, fid, fts[fid], kin, slow_v=0.05, fast_v=0.3, w_thr=1.0, dilate_px=6
            )
        excl, fmask = gt_cache[fid]
        win = _prep_slice_win(sl, t_ev, xy_ev, p_ev, lut, intr)
        xs_c, ys_c = ev.warp(win, cal_ts, cal_w, lag_s)
        px_ev = np.clip(win["pix"][:, 0].astype(int), 0, W - 1)
        py_ev = np.clip(win["pix"][:, 1].astype(int), 0, H - 1)
        v_gt = np.array([np.interp(tc, vel_gt[:, 0], vel_gt[:, k]) for k in (1, 2, 3)])
        prepped_windows.append({
            "tc": tc,
            "wlen": wlen,
            "xs_c": xs_c,
            "ys_c": ys_c,
            "te": win["te"],
            "pe": win["pe"],
            "posm": fmask[py_ev, px_ev],
            "negm": ~excl[py_ev, px_ev],
            "v_gt": v_gt,
        })

    orig_imu_stat = ep_mod.imu_is_stationary
    orig_est_foe = ep_mod.estimate_foe_normal_flow
    orig_filt = ep_mod.filter_clusters_normal_flow

    results_by_cfg: Dict[str, Dict[str, Any]] = {}
    for cid, cfg in _build_all_configs():
        gamma_val = float(cfg.get("glrt_gamma", 2.5))
        min_inlier_val = float(cfg.get("min_inlier_frac", 0.72))
        delta_dot_val = float(cfg.get("adapt_delta_dot", 0.26))
        gate_hits_val = int(cfg.get("gate_min_epipolar_hits", 2))
        tau_val = float(cfg.get("tau", 0.30))
        use_smooth = bool(cfg.get("use_foe_smooth", True))

        def _patched_imu_stat(*a, _g=gamma_val, **kw):
            kw.setdefault("glrt_gamma", _g)
            return orig_imu_stat(*a, **kw)

        def _patched_est_foe(*a, _mi=min_inlier_val, **kw):
            kw.setdefault("min_inlier_frac", _mi)
            return orig_est_foe(*a, **kw)

        def _patched_filt(*a, _dd=delta_dot_val, _gh=gate_hits_val, **kw):
            kw.setdefault("adapt_delta_dot", _dd)
            kw.setdefault("gate_min_epipolar_hits", _gh)
            return orig_filt(*a, **kw)

        ep_mod.imu_is_stationary = _patched_imu_stat
        ep_mod.estimate_foe_normal_flow = _patched_est_foe
        ep_mod.filter_clusters_normal_flow = _patched_filt

        try:
            sm = ev.FoeTemporalSmoother() if use_smooth else None
            tr = ev.DvsSortTracker()
            tp = fp = p = n = 0
            fious: List[float] = []
            foe_errs: List[float] = []

            for pw in prepped_windows:
                tc, wlen = pw["tc"], pw["wlen"]
                xs_c, ys_c, te, pe = pw["xs_c"], pw["ys_c"], pw["te"], pw["pe"]
                priors = tr.predict_confirmed_priors(tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
                res = ep_mod.detect_imo_v2(
                    xs_c, ys_c, te, tc, intr, wlen=wlen, blur=3, tau=tau_val,
                    imu_ts=cal_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe,
                    irls_iters=2, joint_seg=True, foe_smoother=sm, lag_s=lag_s,
                    track_priors=priors, adaptive_thresholds=True, adaptive_blur=True,
                )
                cc, sc, rc = ev.consolidate_imo_clusters(
                    res["cell_cluster_v2"], res["strong_cids"], res["rescued_cids"], merge_gap_cells=2
                )
                pv2, ecl = ev.apply_cell_mask_to_events(xs_c, ys_c, cc)
                dets = ev.extract_cluster_detections(xs_c, ys_c, pv2, ecl, min_events=10, rescued_cids=rc, strong_cids=sc)
                tres = tr.step(dets, tc, intr=intr, cal_ts=cal_ts, cal_w=cal_w, lag_s=lag_s)
                ref_cell = ev.refine_confirmed_mask(cc, tres["confirmed_cids"], close_r=1, fill=True)
                pred, _ = ev.apply_cell_mask_to_events(xs_c, ys_c, ref_cell)

                posm, negm = pw["posm"], pw["negm"]
                wtp = int((pred & posm).sum())
                wfp = int((pred & negm).sum())
                wp = int(posm.sum())
                wn = int(negm.sum())
                tp += wtp
                fp += wfp
                p += wp
                n += wn
                if wp >= 50:
                    fious.append(wtp / max(wp + wfp, 1))

                foe = res.get("foe", {})
                if foe.get("valid", False) and not res.get("stationary", False):
                    if float(np.linalg.norm(pw["v_gt"])) >= 0.08:
                        err_deg = _ang_err_deg(np.asarray(foe["v_dir"], dtype=np.float64), pw["v_gt"])
                        if not math.isnan(err_deg):
                            foe_errs.append(err_deg)

            results_by_cfg[cid] = {
                "short": sname,
                "is_moving": bool(is_moving),
                "f1": (2.0 * tp / (p + tp + fp)) if (p + tp + fp) > 0 else 0.0,
                "fpr": (fp / n) if n > 0 else 0.0,
                "fiou": float(np.mean(fious)) if fious else float("nan"),
                "foe_med_deg": float(np.median(foe_errs)) if foe_errs else float("nan"),
                "foe_p95_deg": float(np.percentile(foe_errs, 95)) if foe_errs else float("nan"),
                "foe_n": len(foe_errs),
            }
        finally:
            ep_mod.imu_is_stationary = orig_imu_stat
            ep_mod.estimate_foe_normal_flow = orig_est_foe
            ep_mod.filter_clusters_normal_flow = orig_filt

    return {"short": sname, "is_moving": bool(is_moving), "elapsed_s": round(time.perf_counter() - t0, 1), "cfgs": results_by_cfg}


def _agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    def m(k: str) -> float:
        vs = [r[k] for r in rows if not math.isnan(r[k])]
        return float(np.mean(vs)) if vs else float("nan")
    return {k: m(k) for k in ("f1", "fpr", "fiou", "foe_med_deg", "foe_p95_deg")}


def _plot_sensitivity(sens: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    })
    fig, axes = plt.subplots(1, 5, figsize=(15.8, 3.95), dpi=180)
    fig.suptitle(
        "Audyt N7 — Analiza wrażliwości 5 kluczowych progów na DEV-10 (zmiana 1 parametru naraz; linia pionowa = nominał)",
        fontsize=10.4, fontweight="bold", y=0.985, color="#0f172a",
    )

    specs = [
        ("tau", "Próg niespójności $\\tau$", 0.30),
        ("adapt_delta_dot", "Margines adapt_delta_dot", 0.26),
        ("gate_min_epipolar_hits", "Bramka gate_min_hits", 2),
        ("min_inlier_frac", "FOE min_inlier_frac", 0.72),
        ("glrt_gamma", "ZUPT MV+ARE $\\gamma$", 2.5),
    ]

    for ax, (key, title, nom) in zip(axes, specs):
        pts = sens[key]
        xs = [p["val"] for p in pts]
        f1_m = [p["mov7"]["f1"] * 100.0 for p in pts]
        fiou_m = [p["mov7"]["fiou"] * 100.0 for p in pts]
        f1_a = [p["all10"]["f1"] * 100.0 for p in pts]
        fpr_m = [p["mov7"]["fpr"] * 100.0 for p in pts]

        ax.plot(xs, f1_m, "-o", color="#2563eb", lw=2.0, ms=5.0, label="MOV-7 F1 [%]")
        ax.plot(xs, fiou_m, "-s", color="#059669", lw=1.7, ms=4.5, label="MOV-7 fIoU [%]")
        ax.plot(xs, f1_a, "--^", color="#7c3aed", lw=1.5, ms=4.2, label="ALL-10 F1 [%]")
        ax.axvline(nom, color="#dc2626", ls=":", lw=1.6, label="Nominał (DEV-10)")

        ax2 = ax.twinx()
        ax2.plot(xs, fpr_m, ":d", color="#ea580c", lw=1.5, ms=4.0)
        ax2.set_ylim(0, max(12.0, max(fpr_m) * 1.35))
        ax2.tick_params(axis="y", colors="#c2410c", labelsize=7.5)
        if ax is axes[-1]:
            ax2.set_ylabel("MOV-7 FPR [%]", color="#c2410c", fontsize=8.2, fontweight="bold")

        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xticks(xs)
        ax.set_ylim(30, 74)
        ax.grid(True)
        if ax is axes[0]:
            ax.set_ylabel("Jakość [%]", fontsize=8.5, fontweight="bold")

        span = max(f1_m) - min(f1_m)
        ax.text(
            0.04, 0.05, f"Δ MOV-7 F1: {span:.1f} pp",
            transform=ax.transAxes, fontsize=7.2, fontweight="bold", color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", lw=0.6),
        )

    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#ea580c", ls=":", marker="d", lw=1.5, ms=4.0, label="MOV-7 FPR [%] (prawa oś)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.0, bbox_to_anchor=(0.5, 0.01))

    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=== AUDYT N4 + N7 (zoptymalizowany: 10 sekwencji równolegle, 1× warp -> 20 konfiguracji) ===", flush=True)
    seq_results = []
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(_eval_seq_all_configs, s): short_name(s[0]) for s in SEQUENCES}
        for fut in as_completed(futs):
            r = fut.result()
            seq_results.append(r)
            print(f"  Zakończono {r['short']:10s} (20 konfiguracji w {r['elapsed_s']:4.1f} s)", flush=True)

    order = {short_name(s[0]): i for i, s in enumerate(SEQUENCES)}
    seq_results.sort(key=lambda r: order[r["short"]])

    def collect(cid: str) -> Dict[str, Any]:
        rows = [sr["cfgs"][cid] for sr in seq_results]
        return {
            "all10": _agg_rows(rows),
            "mov7": _agg_rows([r for r in rows if r["is_moving"]]),
            "stat3": _agg_rows([r for r in rows if not r["is_moving"]]),
            "per_seq": rows,
        }

    n4_on = collect("n4_on")
    n4_off = collect("n4_off")
    print("\n--- [N4] Ablacja FoeTemporalSmoother (SLERP + reset 55°) na DEV-10 ---")
    for grp in ("mov7", "all10", "stat3"):
        a_off, a_on = n4_off[grp], n4_on[grp]
        print(
            f"  {grp.upper():6s} | OFF: F1={a_off['f1']*100:5.2f}% FPR={a_off['fpr']*100:4.2f}% fIoU={a_off['fiou']*100:5.2f}% FOE(med/P95)={a_off['foe_med_deg']:4.1f}/{a_off['foe_p95_deg']:4.1f}°"
            f"  ->  ON: F1={a_on['f1']*100:5.2f}% FPR={a_on['fpr']*100:4.2f}% fIoU={a_on['fiou']*100:5.2f}% FOE(med/P95)={a_on['foe_med_deg']:4.1f}/{a_on['foe_p95_deg']:4.1f}°"
        )
    for ro, rn in zip(n4_off["per_seq"], n4_on["per_seq"]):
        if not ro["is_moving"]:
            continue
        print(
            f"    {ro['short']:10s} | OFF F1={ro['f1']*100:5.1f}% fIoU={ro['fiou']*100:5.1f}% FOE={ro['foe_med_deg']:4.1f}/{ro['foe_p95_deg']:4.1f}°"
            f" | ON F1={rn['f1']*100:5.1f}% fIoU={rn['fiou']*100:5.1f}% FOE={rn['foe_med_deg']:4.1f}/{rn['foe_p95_deg']:4.1f}°"
            f" (ΔF1={(rn['f1']-ro['f1'])*100:+5.2f} pp, ΔP95={rn['foe_p95_deg']-ro['foe_p95_deg']:+5.1f}°)"
        )

    print("\n--- [N7] Analiza wrażliwości 5 progów na DEV-10 ---")
    sens: Dict[str, List[Dict[str, Any]]] = {}
    for pkey, vals in SWEEPS.items():
        pts = []
        for v in vals:
            res = n4_on if v == NOMINALS[pkey] else collect(f"{pkey}={v}")
            pts.append({"val": v, "mov7": res["mov7"], "all10": res["all10"], "stat3": res["stat3"]})
            star = " *" if v == NOMINALS[pkey] else "  "
            print(
                f"  {pkey:23s}={str(v):4s}{star} | MOV-7 F1={res['mov7']['f1']*100:5.2f}% FPR={res['mov7']['fpr']*100:4.2f}% fIoU={res['mov7']['fiou']*100:5.2f}% | "
                f"ALL-10 F1={res['all10']['f1']*100:5.2f}%"
            )
        sens[pkey] = pts

    _plot_sensitivity(sens, OUT_PNG)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump({"n4_ablation": {"on": n4_on, "off": n4_off}, "n7_sensitivity": sens}, f, indent=2, ensure_ascii=False)
    print(f"\nGOTOWE ({time.perf_counter()-t0:.1f}s) -> {OUT_JSON} + {OUT_PNG}")


if __name__ == "__main__":
    main()
