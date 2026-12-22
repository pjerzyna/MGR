#!/usr/bin/env python3
"""Eksportuje paczki weryfikacyjne dla fizycznego benchmarku Hailo-8 na Raspberry Pi 5 oraz wariant GenX320 (80x80).

Tworzy:
  1. data_cache/hailo_parity_holdout_64.npz:
     64 stratyfikowane okna z WSZYSTKICH 9 sekwencji Blind Hold-Out (MOV-5 + STAT-4, pozytywne + puste P=0)
     wraz z dokładnymi predykcjami referencyjnymi ONNX FP32 (models/pi_refinenet_dev10_hailo.onnx) i maskami GT Y_all.
  2. models/pi_refinenet_genx320_hailo.onnx:
     Te same złożone wagi QAT PI-RefineNet wyeksportowane dla docelowej siatki GenX320 (320x320 -> 80x80 komórek).
  3. data_cache/hailo_calib_genx320_256.npy:
     256 okien kalibracyjnych [256, 10, 80, 80] (centralny wycinek z DEV-10 hailo_calib_256.npy — ZERO Hold-Out!).
  4. data_cache/hailo_parity_genx320_64.npz:
     64 centralne wycinki [64, 10, 80, 80] z paczki Hold-Out + referencja ONNX FP32 dla GenX320.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from evimo2.refine_net import (
    PIRefineNet,
    count_params_and_macs,
    prepare_hailo_qat_model,
    strip_qat_to_clean_fp32_onnx_model,
)


def _select_stratified_indices(y_all: np.ndarray, k: int) -> np.ndarray:
    """Wybiera k indeksów z sekwencji, mieszając równomiernie okna z IMO oraz okna puste P=0."""
    n = y_all.shape[0]
    has_pos = y_all.reshape(n, -1).sum(axis=1) > 0
    pos_idx = np.flatnonzero(has_pos)
    neg_idx = np.flatnonzero(~has_pos)

    picked: List[int] = []
    if len(pos_idx) > 0 and len(neg_idx) > 0:
        n_pos = max(1, min(len(pos_idx), int(round(k * 0.65))))
        n_neg = min(len(neg_idx), k - n_pos)
        if n_pos + n_neg < k:
            n_pos = min(len(pos_idx), k - n_neg)
        picked.extend(pos_idx[np.linspace(0, len(pos_idx) - 1, n_pos, dtype=int)].tolist())
        picked.extend(neg_idx[np.linspace(0, len(neg_idx) - 1, n_neg, dtype=int)].tolist())
    else:
        picked.extend(np.linspace(0, n - 1, min(k, n), dtype=int).tolist())
    return np.array(sorted(set(picked))[:k], dtype=np.int32)


def _run_onnx_ref(onnx_path: Path, x_nchw_f16: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    n, _, h, w = x_nchw_f16.shape
    preds = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        inp = np.ascontiguousarray(x_nchw_f16[i : i + 1].astype(np.float32))
        preds[i] = sess.run([out_name], {in_name: inp})[0][0, 0]
    return preds


def _cell_f1(pred_b: np.ndarray, gt_b: np.ndarray) -> float:
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def main() -> None:
    manifest_path = REPO / "data_cache" / "refine_v1" / "manifest.json"
    onnx_vga = REPO / "models" / "pi_refinenet_dev10_hailo.onnx"
    ckpt_path = REPO / "models" / "pi_refinenet_dev10_qat.pt"
    calib_vga = REPO / "data_cache" / "hailo_calib_256.npy"

    manifest = json.loads(manifest_path.read_text())
    holdout_seqs = [s for s in manifest["sequences"] if s["split"] == "blind_holdout"]
    assert len(holdout_seqs) == 9, f"Oczekiwano 9 sekwencji Blind Hold-Out, jest {len(holdout_seqs)}"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    thr = float(ckpt["thr"])

    # 1. Paczka parytetowa 64 okien z wszystkich 9 sekwencji Blind Hold-Out (7*8 + 8 = 64)
    per_seq_counts = [7] * 8 + [8]
    xs, ys, m2s, seq_names, is_movings = [], [], [], [], []
    for s_info, k in zip(holdout_seqs, per_seq_counts):
        npz = np.load(REPO / "data_cache" / "refine_v1" / f"{s_info['seq_name']}.npz")
        idxs = _select_stratified_indices(npz["Y_all"], k)
        xs.append(npz["X"][idxs].astype(np.float16))
        ys.append(npz["Y_all"][idxs].astype(np.uint8))
        m2s.append((npz["X"][idxs, 8] > 0.5).astype(np.uint8))
        seq_names.extend([s_info["seq_name"]] * len(idxs))
        is_movings.extend([bool(s_info["is_moving"])] * len(idxs))

    x_vga = np.concatenate(xs, axis=0)  # [64, 10, 120, 160] float16
    y_vga = np.concatenate(ys, axis=0)  # [64, 120, 160] uint8
    m2_vga = np.concatenate(m2s, axis=0)  # [64, 120, 160] uint8

    ref_vga = _run_onnx_ref(onnx_vga, x_vga)
    f1_m2 = _cell_f1(m2_vga > 0, y_vga > 0)
    f1_onnx = _cell_f1(ref_vga >= thr, y_vga > 0)
    n_pos_win = int((y_vga.reshape(len(y_vga), -1).sum(axis=1) > 0).sum())
    n_empty_win = int(len(y_vga) - n_pos_win)

    out_parity_vga = REPO / "data_cache" / "hailo_parity_holdout_64.npz"
    np.savez_compressed(
        out_parity_vga,
        X_nchw=x_vga,
        ref_prob_onnx=ref_vga.astype(np.float32),
        Y_all=y_vga,
        m2_mask=m2_vga,
        seq_names=np.array(seq_names),
        is_moving=np.array(is_movings, dtype=np.bool_),
        thr=np.float32(thr),
    )
    print(
        f"[1/3] Zapisano {out_parity_vga} ({out_parity_vga.stat().st_size / 1e6:.2f} MB) | "
        f"N={len(x_vga)} (pos={n_pos_win}, P=0={n_empty_win}) | "
        f"cell-F1: M2={f1_m2*100:.2f}% -> ONNX FP32={f1_onnx*100:.2f}% (thr={thr:.2f})"
    )

    # 2. Eksport ONNX dla siatki docelowej GenX320 (320x320 -> 80x80 komórek 4x4)
    base_model = PIRefineNet(in_channels=int(ckpt["in_channels"]), base_ch=int(ckpt["base_ch"]), dropout_p=0.0)
    qat_model = prepare_hailo_qat_model(base_model)
    qat_model.load_state_dict(ckpt["qat_state"])
    deploy_model = strip_qat_to_clean_fp32_onnx_model(qat_model, apply_sigmoid=True).eval()

    params, macs_genx = count_params_and_macs(deploy_model, input_shape=(1, 10, 80, 80))
    onnx_genx = REPO / "models" / "pi_refinenet_genx320_hailo.onnx"
    dummy = torch.zeros((1, 10, 80, 80), dtype=torch.float32)
    torch.onnx.export(
        deploy_model,
        dummy,
        str(onnx_genx),
        opset_version=13,
        do_constant_folding=True,
        input_names=["physics_features"],
        output_names=["imo_prob"],
    )

    # Weryfikacja parytetu PyTorch vs ONNX dla 80x80
    x_genx = x_vga[:, :, 20:100, 40:120].copy()  # centralne 80x80 z 120x160
    y_genx = y_vga[:, 20:100, 40:120].copy()
    m2_genx = m2_vga[:, 20:100, 40:120].copy()
    with torch.no_grad():
        pt_probe = deploy_model(torch.from_numpy(x_genx[:4].astype(np.float32))).numpy()[:, 0]
    ref_genx = _run_onnx_ref(onnx_genx, x_genx)
    pt_ort_diff = float(np.max(np.abs(pt_probe - ref_genx[:4])))
    assert pt_ort_diff < 1e-5, f"Rozbieżność PyTorch vs ONNX 80x80: {pt_ort_diff}"

    print(
        f"[2/3] Zapisano {onnx_genx} ({onnx_genx.stat().st_size / 1024:.1f} KB) | "
        f"params={params:,}, MACs={macs_genx/1e9:.4f} GMAC ({2*macs_genx/1e9:.4f} GOPS) | "
        f"PyTorch<->ONNX max_diff={pt_ort_diff:.2e}"
    )

    # 3. Kalibracja (wyłącznie DEV-10!) + paczka parytetowa dla GenX320 (80x80)
    c_vga = np.load(calib_vga).astype(np.float32)  # [256, 10, 120, 160]
    c_genx = np.ascontiguousarray(c_vga[:, :, 20:100, 40:120])
    out_calib_genx = REPO / "data_cache" / "hailo_calib_genx320_256.npy"
    np.save(out_calib_genx, c_genx)

    out_parity_genx = REPO / "data_cache" / "hailo_parity_genx320_64.npz"
    np.savez_compressed(
        out_parity_genx,
        X_nchw=x_genx,
        ref_prob_onnx=ref_genx.astype(np.float32),
        Y_all=y_genx,
        m2_mask=m2_genx,
        seq_names=np.array(seq_names),
        is_moving=np.array(is_movings, dtype=np.bool_),
        thr=np.float32(thr),
    )
    print(
        f"[3/3] Zapisano {out_calib_genx} ({c_genx.shape}, DEV-10 only) oraz "
        f"{out_parity_genx} ({out_parity_genx.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
