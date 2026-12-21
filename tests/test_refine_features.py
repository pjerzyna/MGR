"""Testy jednostkowe 10-kanałowego ekstraktora cech PI-RefineNet (bez zależności od PyTorch)."""
import numpy as np
import pytest

import evimo2 as ev
from evimo2.refine_features import (
    FEATURE_CHANNEL_NAMES,
    NUM_REFINE_CHANNELS,
    build_refine_features,
    prob_map_to_m3_grid,
    project_sensor_mask_to_cell_grid,
)


def test_build_refine_features_bounds_and_channels():
    W, H = 640, 480
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    rng = np.random.default_rng(7)
    n = 15000
    tc = 1.0
    te = rng.uniform(tc - 0.015, tc + 0.015, size=n)
    # Syntetyczne tło + prostokątny obiekt IMO przesuwający się w prawo
    xs = rng.uniform(20.0, 620.0, size=n).astype(np.float32)
    ys = rng.uniform(20.0, 460.0, size=n).astype(np.float32)
    pe = rng.integers(0, 2, size=n, dtype=np.uint8)
    # Silny obiekt w oknie [260..340, 180..260]
    m_obj = np.arange(n) < 4000
    dt = (te[m_obj] - tc) / 0.030
    xs[m_obj] = np.clip(300.0 + dt * 40.0 + rng.normal(0, 4.0, size=int(m_obj.sum())), 0, W - 1)
    ys[m_obj] = np.clip(220.0 + rng.uniform(-30.0, 30.0, size=int(m_obj.sum())), 0, H - 1)

    res = ev.detect_imo_v2(
        xs, ys, te, tc, intr, wlen=0.030, blur=3, tau=0.3, pe=pe,
        return_aux_maps=True,
    )
    feat = build_refine_features(xs, ys, te, tc, res, intr, W=W, H=H)

    assert feat.shape == (NUM_REFINE_CHANNELS, 120, 160)
    assert len(FEATURE_CHANNEL_NAMES) == 10
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))
    # Kanały [0, 1] pod kwantyzację INT8 Hailo-8
    for ch in (0, 1, 2, 4, 5, 7, 8, 9):
        assert float(feat[ch].min()) >= -1e-6
        assert float(feat[ch].max()) <= 1.0 + 1e-6
    # Kanały znakowane [-1, 1]
    for ch in (3, 6):
        assert float(feat[ch].min()) >= -1.0 - 1e-6
        assert float(feat[ch].max()) <= 1.0 + 1e-6
    assert float(feat[2].max()) > 0.1  # Niezerowe wsparcie zdarzeń


def test_prob_map_to_m3_grid_and_projection():
    prob = np.zeros((120, 160), dtype=np.float32)
    prob[30:40, 50:60] = 0.85   # duży klaster (100 komórek >= 8)
    prob[5:7, 5:7] = 0.90       # szum (4 komórki < 8 -> wycięty)

    lab, clusters = prob_map_to_m3_grid(prob, thr=0.5, min_cells=8)
    assert len(clusters) == 1
    assert clusters[0]["area"] == 100
    assert clusters[0]["strong_imo"] is True
    assert int((lab > 0).sum()) == 100

    # Projekcja maski sensora na siatkę 120x160 przez prosty LUT
    yy, xx = np.mgrid[0:480, 0:640]
    cx_lut = (xx // 4).astype(np.int32)
    cy_lut = (yy // 4).astype(np.int32)
    valid_lut = np.ones((480, 640), dtype=bool)
    smask = np.zeros((480, 640), dtype=bool)
    smask[120:160, 200:240] = True
    cell_gt = project_sensor_mask_to_cell_grid(smask, cx_lut, cy_lut, valid_lut)
    assert cell_gt.shape == (120, 160)
    assert int(cell_gt.sum()) == 100
