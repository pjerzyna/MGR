"""Testy jednostkowe modułu geometrii epipolarnej, autonomicznego FOE i filtru Normal Flow Cheirality."""
import numpy as np

from evimo2.epipolar import (
    build_polarity_time_surfaces,
    build_time_surface,
    detect_imo_v2,
    epipolar_direction,
    estimate_foe_normal_flow,
    filter_clusters_normal_flow,
    imu_is_stationary,
)


def test_epipolar_direction_pure_y_translation():
    """Weryfikacja kierunku wektora epipolarnego przy czystej translacji wzdłuż osi Y."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, -0.2, 0.0])

    u_epi, norm = epipolar_direction(320.0, 240.0, v_cam, intr)
    assert norm > 0
    assert np.allclose(u_epi, [0.0, 1.0], atol=1e-5)


def test_epipolar_direction_pure_z_expansion():
    """Weryfikacja Focus of Expansion (FOE) przy ruchu kamery do przodu (+Z)."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, 0.0, 1.0])

    u_epi_center, norm_center = epipolar_direction(320.0, 240.0, v_cam, intr)
    assert norm_center < 1e-5

    u_epi_tr, _ = epipolar_direction(420.0, 140.0, v_cam, intr)
    assert u_epi_tr[0] > 0
    assert u_epi_tr[1] < 0


def _synth_translating_events(v_cam, intr, wlen=0.040, tc=1.0):
    """Generuje syntetyczny strumień zdarzeń z nieruchomej siatki krawędzi przy zadanej translacji kamery."""
    xs_l, ys_l, ts_l = [], [], []
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    u0s = np.linspace(40, 600, 12)
    v0s = np.linspace(40, 440, 9)
    ts_grid = np.linspace(tc - wlen / 2, tc + wlen / 2, 16)
    Z = 1.5
    for u0 in u0s:
        for v0 in v0s:
            xn = (u0 - cx) / fx
            yn = (v0 - cy) / fy
            ud = fx * (-v_cam[0] + xn * v_cam[2]) / Z
            vd = fy * (-v_cam[1] + yn * v_cam[2]) / Z
            for dt_t in ts_grid - tc:
                uc = u0 + ud * dt_t
                vc = v0 + vd * dt_t
                for off in (-4.0, -2.0, 0.0, 2.0, 4.0):
                    xs_l.append(uc + off); ys_l.append(vc); ts_l.append(tc + dt_t)
                    xs_l.append(uc); ys_l.append(vc + off); ts_l.append(tc + dt_t)
    return np.array(xs_l, np.float32), np.array(ys_l, np.float32), np.array(ts_l, np.float64)


def test_estimate_foe_normal_flow_expansion_and_lateral():
    """Weryfikacja autonomicznej estymacji FOE (bez GT/Vicon) dla ruchu +Z oraz -Y."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}

    # 1. Czysta ekspansja (+Z)
    xs, ys, te = _synth_translating_events(np.array([0.0, 0.0, 0.4]), intr, wlen=0.040)
    res_z = estimate_foe_normal_flow(xs, ys, te, 1.0, intr, wlen=0.040)
    assert res_z["valid"] is True
    assert res_z["inlier_frac"] > 0.85
    ang_z = np.degrees(np.arccos(np.clip(np.dot(res_z["v_dir"], [0.0, 0.0, 1.0]), -1.0, 1.0)))
    assert ang_z < 5.0

    # 2. Translacja boczna (-Y)
    xs, ys, te = _synth_translating_events(np.array([0.0, -0.3, 0.0]), intr, wlen=0.040)
    res_y = estimate_foe_normal_flow(xs, ys, te, 1.0, intr, wlen=0.040)
    assert res_y["valid"] is True
    ang_y = np.degrees(np.arccos(np.clip(np.dot(res_y["v_dir"], [0.0, -1.0, 0.0]), -1.0, 1.0)))
    assert ang_y < 5.0


def test_estimate_foe_adaptive_window_scale_invariance():
    """Weryfikacja niezmienniczości znormalizowanej powierzchni czasu T/wlen w krótkim oknie 10 ms."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    # Szybszy ruch w krótkim oknie adaptacyjnym 10 ms (4x krótszym niż 40 ms)
    xs, ys, te = _synth_translating_events(np.array([0.0, -0.8, 0.0]), intr, wlen=0.010)
    res = estimate_foe_normal_flow(xs, ys, te, 1.0, intr, wlen=0.010)
    assert res["valid"] is True
    ang = np.degrees(np.arccos(np.clip(np.dot(res["v_dir"], [0.0, -1.0, 0.0]), -1.0, 1.0)))
    assert ang < 5.0


def test_estimate_foe_normal_flow_stationary_guard():
    """Bramka stacjonarności musi wyłączyć FOE, gdy porusza się tylko jeden lokalny obiekt IMO."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    xs, ys, te = [], [], []
    for dt_t in np.linspace(-0.02, 0.02, 20):
        uc = 100.0 + 200.0 * dt_t
        vc = 100.0
        for dy in range(-15, 16, 2):
            for dx in range(-15, 16, 2):
                xs.append(uc + dx); ys.append(vc + dy); te.append(1.0 + dt_t)
    res = estimate_foe_normal_flow(
        np.array(xs, np.float32), np.array(ys, np.float32), np.array(te, np.float64), 1.0, intr, wlen=0.040
    )
    assert res["valid"] is False
    assert np.allclose(res["v_dir"], 0.0)


def test_imu_zupt_stationary_gate():
    """Weryfikacja bramki ZUPT na syntetycznych odczytach żyroskopu i akcelerometru."""
    ts = np.linspace(0.0, 1.0, 200)
    w_still = np.zeros((200, 3))
    acc_still = np.tile([0.0, 0.0, 9.81], (200, 1))
    assert imu_is_stationary(ts, w_still, acc_still, 0.5) is True

    w_move = np.tile([0.2, 0.0, 0.0], (200, 1))
    assert imu_is_stationary(ts, w_move, acc_still, 0.5) is False


def test_filter_clusters_normal_flow_aperture_cheirality():
    """Weryfikacja prawa cheiralności Normal Flow na ukośnej krawędzi tła (Problem Apertury) vs IMO."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, -1.0, 0.0])  # u_epi = [0, +1]

    # Znormalizowana powierzchnia czasu T_norm = T / wlen w pół-rozdzielczości (240x320)
    Hs, Ws = 240, 320
    T = np.zeros((Hs, Ws), dtype=np.float32)
    valid = np.zeros((Hs, Ws), dtype=bool)
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # Klaster 1 (tło z Problemem Apertury): ukośna krawędź 55 deg od u_epi = [0, 1]
    T[26:74, 36:84] = 0.125 * (0.819 * xx[26:74, 36:84] + 0.574 * yy[26:74, 36:84])
    valid[26:74, 36:84] = True

    # Klaster 2 (IMO łamiące cheiralność): ruch przeciwny do u_epi -> n . u_epi = -1.0
    T[126:174, 156:204] = -0.125 * yy[126:174, 156:204]
    valid[126:174, 156:204] = True

    clusters = [
        {"cid": 1, "bbox": (80, 160, 60, 140)},
        {"cid": 2, "bbox": (320, 400, 260, 340)},
    ]
    kept = filter_clusters_normal_flow(clusters, T, valid, v_cam, intr)
    assert len(kept) == 1
    assert kept[0]["cid"] == 2
    assert kept[0]["nf_viol_frac"] > 0.9
    assert clusters[0]["nf_mean_dot"] > 0.5 and clusters[0]["is_imo"] is False


def test_polarity_aware_foe_and_cheirality():
    """Weryfikacja dwukanałowej estymacji FOE (ON/OFF) oraz filtru cheiralności dla T_norm^+ i T_norm^-."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    xs, ys, te = _synth_translating_events(np.array([0.0, -0.35, 0.0]), intr, wlen=0.040)
    # Symulacja par krawędzi ON i OFF (przesunięta krawędź spływu OFF o 6 px)
    xs_both = np.concatenate([xs, xs + 6.0])
    ys_both = np.concatenate([ys, ys])
    te_both = np.concatenate([te, te])
    pe_both = np.concatenate([np.ones(len(xs), dtype=np.uint8), np.zeros(len(xs), dtype=np.uint8)])

    pts = build_polarity_time_surfaces(xs_both, ys_both, te_both, pe_both, 1.0, wlen=0.040)
    assert pts[0] is not None and pts[1] is not None

    res = estimate_foe_normal_flow(xs_both, ys_both, te_both, 1.0, intr, wlen=0.040, polarity_time_surfaces=pts)
    assert res["valid"] is True
    ang = np.degrees(np.arccos(np.clip(np.dot(res["v_dir"], [0.0, -1.0, 0.0]), -1.0, 1.0)))
    assert ang < 5.0

    out_v2 = detect_imo_v2(xs_both, ys_both, te_both, 1.0, intr, wlen=0.040, pe=pe_both)
    assert out_v2["foe"]["valid"] is True
    assert out_v2["polarity_time_surfaces"] is not None
