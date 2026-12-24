#!/usr/bin/env python3
"""Audyt N8: Pełna ocena jakości END-TO-END strumieniowego silnika C++17 ImoPipeline
na zbiorze Blind Hold-Out 9/9 (vs offline Python).

Uruchamia rzeczywistą binarkę `./cpp/build/imo_detect --stream-eval` w dwóch trybach
strumieniowych (paczki MIPI 2 ms + IMU 1 kHz + online Auto-Sync MAP-CMax):
  1. `cpp_stream_online_lag`   : online Auto-Sync (bez wyprzedzania), bias DEV-10
  2. `cpp_stream_full_online`  : online Auto-Sync + online auto_gyro_bias_online (ZERO kalibracji biasu!)

Następnie ocenia wyemitowane okna i dokładne predykcje zdarzeń/masek 480x640 DOKŁADNIE
tą samą funkcją `_update_acc()` i maskami Vicon co `run_blind_holdout_eval.py`
i porównuje 1:1 z wynikami offline Pythona (`blind_holdout_hybrid_e2e.json`).
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "tools"))

import evimo2 as ev
import evimo2_common as ec
from evimo2.detector import CELL
from evimo2.kinematics import dilate as mask_dilate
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
from run_evaluation_v2 import ec_find_series

CPP_BIN = REPO / "cpp" / "build" / "imo_detect"
CFG_JSON = REPO / "configs" / "evimo2_prophesee_gen3.json"
PY_E2E_JSON = REPO / "results" / "v2_epipolar_foe" / "hailo_refine" / "blind_holdout_hybrid_e2e.json"
OUT_JSON = REPO / "results" / "v2_epipolar_foe" / "blind_holdout" / "audit_n8_cpp_streaming.json"


def _eval_stream_dump(
    seq_name: str,
    sp: Path,
    bin_path: Path,
) -> Dict[str, Any]:
    info = ec.load_info(sp)
    intr = ec.find_dict_with(info, ["fx", "fy", "cx", "cy"])
    lut = ev.UndistortLUT(intr)
    fx, fy, cx0, cy0 = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    cx_r = np.floor((fx * lut.lut_bx + cx0) / float(CELL)).astype(np.int32)
    cy_r = np.floor((fy * lut.lut_by + cy0) / float(CELL)).astype(np.int32)
    valid_lut = (cx_r >= 0) & (cx_r < 160) & (cy_r >= 0) & (cy_r < 120)
    cx_lut = np.clip(cx_r, 0, 159)
    cy_lut = np.clip(cy_r, 0, 119)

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

    acc = _empty_acc()
    n_total_emitted = 0
    n_matched_gt = 0
    last_lag_s = 0.0

    with bin_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"EVSE", f"Bad magic {magic!r}"
        uW, uH, gw, gh, n_win = struct.unpack("<5I", f.read(20))
        assert (uW, uH, gw, gh) == (W, H, 160, 120)
        ncells = gh * gw

        for _ in range(n_win):
            tc, wlen, lag_now, nev = struct.unpack("<3dI", f.read(28))
            cmask_raw = np.frombuffer(f.read(ncells), dtype=np.uint8).reshape(gh, gw)
            packed = np.frombuffer(f.read(nev * 4), dtype=np.uint32)
            n_total_emitted += 1
            last_lag_s = lag_now

            j = int(np.argmin(np.abs(fid_ts - tc)))
            if abs(float(fid_ts[j]) - tc) > 0.020:
                continue
            n_matched_gt += 1
            gt = get_gt(valid_fids[j])

            px_ev = (packed >> 16).astype(np.int32)
            py_ev = ((packed >> 1) & 0x7FFF).astype(np.int32)
            pred_ev = (packed & 1).astype(bool)
            px_mask = _cell_to_sensor_px_mask(cmask_raw.astype(np.int32), cx_lut, cy_lut, valid_lut)
            _update_acc(acc, pred_ev, px_mask, gt, px_ev, py_ev)

    res = _finalize_acc(acc)
    res["n_emitted"] = n_total_emitted
    res["n_matched_gt"] = n_matched_gt
    res["final_lag_ms"] = round(last_lag_s * 1e3, 2)
    return res


def _agg(rows: List[Dict[str, Any]], key: str, only_mov: bool | None = None) -> Dict[str, float]:
    sel = [r[key] for r in rows if (only_mov is None or r["is_moving"] == only_mov)]
    metrics = ["f1", "fpr", "fiou", "f1_all_mov", "rec_slow_only", "px_miou_all_mov", "px_miou_fast", "empty_fast_fpr", "empty_fast_zero_fa_rate"]
    out: Dict[str, float] = {"n_seqs": len(sel)}
    for m in metrics:
        vals = [x[m] for x in sel if not math.isnan(x[m])]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    t0 = time.perf_counter()
    py_ref = json.load(PY_E2E_JSON.open("r", encoding="utf-8"))
    py_by_seq = {r["seq_name"]: r for r in py_ref["per_sequence"]}

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for seq_name, seq_rel in HOLDOUT_SEQUENCES:
            sp = REPO / seq_rel
            sname = short_name(seq_name)
            py_r = py_by_seq[seq_name]
            is_mov = bool(py_r["is_moving"])

            # Tryb 1: Strumieniowy C++17 ImoPipeline (online Auto-Sync, bias DEV-10)
            b1 = Path(td) / f"{sname}_stream.bin"
            cmd1 = [
                str(CPP_BIN), str(sp),
                "--config", str(CFG_JSON),
                "--threads", "4",
                "--stream-eval", str(b1),
            ]
            p1 = subprocess.run(cmd1, capture_output=True, text=True)
            if p1.returncode != 0:
                raise RuntimeError(f"imo_detect stream-eval failed on {sname}:\n{p1.stderr}\n{p1.stdout}")
            m1 = _eval_stream_dump(seq_name, sp, b1)
            b1.unlink(missing_ok=True)

            # Tryb 2: Strumieniowy C++17 ImoPipeline (100% online: Auto-Sync + auto_gyro_bias_online)
            b2 = Path(td) / f"{sname}_fullonline.bin"
            cmd2 = [
                str(CPP_BIN), str(sp),
                "--config", str(CFG_JSON),
                "--threads", "4",
                "--auto-bias-online",
                "--stream-eval", str(b2),
            ]
            p2 = subprocess.run(cmd2, capture_output=True, text=True)
            if p2.returncode != 0:
                raise RuntimeError(f"imo_detect full-online failed on {sname}:\n{p2.stderr}\n{p2.stdout}")
            m2 = _eval_stream_dump(seq_name, sp, b2)
            b2.unlink(missing_ok=True)

            py_b = py_r["base"]
            rows.append({
                "seq_name": seq_name,
                "short": sname,
                "is_moving": is_mov,
                "python_offline": py_b,
                "cpp_stream_online_lag": m1,
                "cpp_stream_full_online": m2,
            })
            print(
                f"  {sname:10s} [{'MOV ' if is_mov else 'STAT'}] | "
                f"PyOff F1={py_b['f1']*100:5.1f}% fIoU={py_b['fiou']*100:5.1f}% pxIoU={py_b['px_miou_all_mov']*100:4.1f}% | "
                f"C++Str F1={m1['f1']*100:5.1f}% fIoU={m1['fiou']*100:5.1f}% pxIoU={m1['px_miou_all_mov']*100:4.1f}% (lag={m1['final_lag_ms']:+5.1f}ms) | "
                f"C++Full F1={m2['f1']*100:5.1f}% fIoU={m2['fiou']*100:5.1f}%",
                flush=True,
            )

    summary = {}
    for grp_name, om in [("ALL_9", None), ("MOV_5", True), ("STAT_4", False)]:
        summary[grp_name] = {
            "python_offline": _agg(rows, "python_offline", om),
            "cpp_stream_online_lag": _agg(rows, "cpp_stream_online_lag", om),
            "cpp_stream_full_online": _agg(rows, "cpp_stream_full_online", om),
        }

    print("\n" + "=" * 108)
    print(f"AUDYT N8: STRUMIENIOWY C++17 ImoPipeline vs OFFLINE PYTHON — BLIND HOLD-OUT 9/9 ({time.perf_counter()-t0:.1f}s)")
    print("=" * 108)
    for grp_name in ("ALL_9", "MOV_5", "STAT_4"):
        print(f"--- {grp_name} ---")
        for k, lbl in [
            ("python_offline", "Python Offline (ref. z raportu)"),
            ("cpp_stream_online_lag", "C++17 Streaming (online Auto-Sync)"),
            ("cpp_stream_full_online", "C++17 Streaming (100% online + bias)"),
        ]:
            a = summary[grp_name][k]
            print(
                f"  {lbl:38s} | F1={a['f1']*100:5.1f}% | FPR={a['fpr']*100:5.2f}% | "
                f"ev-fIoU={a['fiou']*100:5.1f}% | AllF1={a['f1_all_mov']*100:5.1f}% | "
                f"px-mIoU={a['px_miou_all_mov']*100:5.1f}% | P=0 FPR={a['empty_fast_fpr']*100:4.2f}%"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_sequence": rows}, f, indent=2, ensure_ascii=False)
    print(f"\nZapisano -> {OUT_JSON}")


if __name__ == "__main__":
    main()
