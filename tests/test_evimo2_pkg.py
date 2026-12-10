"""Testy jednostkowe modułów biblioteki evimo2 (bez konieczności posiadania datasetu)."""
import numpy as np
import pytest

import evimo2
from evimo2 import calibration, common, detector, geometry, kinematics, rotcomp


def test_package_exports():
    """Weryfikacja dostępności kluczowych funkcji w głównym namespace evimo2."""
    assert hasattr(evimo2, "load_info")
    assert hasattr(evimo2, "load_events")
    assert hasattr(evimo2, "warp")
    assert hasattr(evimo2, "iwe")
    assert hasattr(evimo2, "calibrated_gyro")
    assert hasattr(evimo2, "CLASSES")
    assert hasattr(evimo2, "detect_imo")
    assert hasattr(evimo2, "warp_translation")
    assert hasattr(evimo2, "rot_matrices")
    assert hasattr(evimo2, "depth_for_events")


def test_geometry_quaternions():
    """Poprawność iloczynu Hamiltona, koniugacji i obrotu wektora."""
    # q dla obrotu o 90 deg wokół osi Z: cos(45) + k*sin(45)
    s = np.sin(np.pi / 4.0)
    c = np.cos(np.pi / 4.0)
    qz = np.array([[c, 0.0, 0.0, s]])
    v = np.array([[1.0, 0.0, 0.0]])

    # Obrót wektora [1, 0, 0] o 90 deg wokół Z powinien dać [0, 1, 0]
    v_rot = geometry.qrot(qz, v)
    assert np.allclose(v_rot, [[0.0, 1.0, 0.0]], atol=1e-6)

    # Iloczyn kwaternionu z jego sprzężeniem powinien dać kwaternion jednostkowy [1, 0, 0, 0]
    q_inv = geometry.qconj(qz)
    q_id = geometry.qmul(qz, q_inv)
    assert np.allclose(q_id, [[1.0, 0.0, 0.0, 0.0]], atol=1e-6)


def test_rodrigues_batch():
    """Weryfikacja wzoru Rodrigues dla obrotu zerowego i 90 stopni."""
    # Obrót zerowy -> macierz jednostkowa I3
    rv_zero = np.array([[0.0, 0.0, 0.0]])
    R_zero = geometry.rodrigues_batch(rv_zero)
    assert np.allclose(R_zero[0], np.eye(3))

    # Obrót o 90 deg wokół osi Z
    rv_z90 = np.array([[0.0, 0.0, np.pi / 2.0]])
    R_z90 = geometry.rodrigues_batch(rv_z90)
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(R_z90[0], expected, atol=1e-6)


def test_undistort_pinhole():
    """Gdy współczynniki dystorsji są 0, undistort zwraca znormalizowane współrzędne pinhole."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
    px = np.array([320.0, 570.0])
    py = np.array([240.0, 490.0])
    x, y = geometry.undistort(px, py, intr)
    assert np.allclose(x, [0.0, 0.5])
    assert np.allclose(y, [0.0, 0.5])


def test_undistort_lut_exact():
    """Weryfikacja prekomputowanej tablicy LUT: 100% bitowa zgodność z undistort."""
    intr = {
        "fx": 556.57, "fy": 556.08, "cx": 321.84, "cy": 225.61,
        "k1": -0.108, "k2": 0.206, "p1": -0.00065, "p2": -0.00055
    }
    lut = geometry.UndistortLUT(intr, width=640, height=480, iters=8)

    # Test na siatce losowych pikseli
    np.random.seed(42)
    px = np.random.randint(0, 640, size=500).astype(float)
    py = np.random.randint(0, 480, size=500).astype(float)

    # Porównanie z bezpośrednim undistort
    exp_x, exp_y = geometry.undistort(px, py, intr, iters=8)
    lut_x, lut_y = lut.lookup(px, py)

    assert np.allclose(lut_x, exp_x, atol=1e-12)
    assert np.allclose(lut_y, exp_y, atol=1e-12)

    # Test w prep_window
    t = np.array([0.01, 0.02, 0.03])
    xy = np.column_stack([px[:3], py[:3]])
    win_direct = rotcomp.prep_window(0.02, 0.04, t, xy, intr)
    win_lut = rotcomp.prep_window(0.02, 0.04, t, xy, intr, lut=lut)

    assert np.allclose(win_direct["bearing"], win_lut["bearing"], atol=1e-12)


def test_calibrated_gyro():
    """Kompensacja biasu i rotacji IMU->kamera: R (omega - b)."""
    R = np.diag([-1.0, -1.0, 1.0])
    bias = np.array([0.1, -0.2, 0.3])
    raw_gyro = np.array([[0.1, -0.2, 0.3], [1.1, -0.2, 0.3]])

    cal = calibration.calibrated_gyro(raw_gyro, R=R, bias=bias)
    # Pierwsza próbka to dokładnie bias -> po odjęciu 0
    assert np.allclose(cal[0], [0.0, 0.0, 0.0])
    # Druga próbka: delta x = 1.0 -> po R diag(-1, -1, 1) powinno dać [-1.0, 0.0, 0.0]
    assert np.allclose(cal[1], [-1.0, 0.0, 0.0])


def test_iwe_accumulation():
    """Weryfikacja tworzenia obrazu zdarzeń IWE (Image of Warped Events)."""
    xs = np.array([100.0, 100.5])
    ys = np.array([50.0, 50.0])
    img = rotcomp.iwe(xs, ys, W=640, H=480)
    assert img.shape == (480, 640)
    # Suma wag w obrazie powinna równać się liczbie zdarzeń
    assert np.isclose(img.sum(), 2.0)
    # Punkt [100.0, 50.0] powinien mieć wagę >= 1.0
    assert img[50, 100] > 0.9


def test_detector_box_blur():
    """Weryfikacja szybkiego filtru pudełkowego."""
    img = np.zeros((20, 20), dtype=float)
    img[10, 10] = 1.0
    blurred = detector.box_blur(img, r=1)
    assert blurred.shape == (20, 20)
    # Promień 1 to okno 3x3 (9 komórek)
    assert np.isclose(blurred.sum(), 1.0)
    assert np.isclose(blurred[10, 10], 1.0 / 9.0)


def test_warp_translation():
    """Weryfikacja rzutowania 3D i kompensacji translacji (oracle)."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    win = {
        "intr": intr,
        "bearing": np.array([[0.0, 0.0, 1.0]]),
        "grid": np.array([0.0, 0.02, 0.04]),
        "kref": 1,
        "te": np.array([0.0]),
    }
    M = np.eye(3)[None, :, :]
    ts_gt = np.array([0.0, 0.02, 0.04])
    q_gt = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    p_gt = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    depth_z = np.array([2.0])

    xs, ys = rotcomp.warp_translation(win, M, ts_gt, q_gt, p_gt, depth_z)
    # Punkt [0, 0, 2] przy przesunięciu kamery o +1 m wzdłuż X ma w chwili ref współrzędne [-1, 0, 2]
    # Rzut: 500 * (-1 / 2) + 320 = 70.0 px, 500 * (0 / 2) + 240 = 240.0 px
    assert np.allclose(xs, [70.0])
    assert np.allclose(ys, [240.0])


def test_adaptive_windowing():
    """Weryfikacja podwójnego wyzwalacza (Dual-Trigger) w Bounded Adaptive Windowing."""
    from evimo2.rotcomp import AdaptiveWindowConfig, generate_adaptive_windows

    # 1. Scenariusz szybkiego ruchu: 20 000 zdarzeń w 15 ms (powinno wyzwolić warunek zdarzeniowy)
    t_fast = np.linspace(0.0, 0.015, 20000)
    cfg = AdaptiveWindowConfig(dt_min=0.010, dt_max=0.040, n_target=10000, n_min=1000)
    wins = generate_adaptive_windows(t_fast, 0.0, 0.015, cfg)
    assert len(wins) >= 1
    assert wins[0]["triggered_by_count"] is True
    assert wins[0]["count"] >= 10000

    # 2. Scenariusz powolnego ruchu: 5 000 zdarzeń w 50 ms (powinno wyzwolić timeout dt_max)
    t_slow = np.linspace(0.0, 0.050, 5000)
    cfg_slow = AdaptiveWindowConfig(dt_min=0.010, dt_max=0.030, n_target=10000, n_min=1000)
    wins_slow = generate_adaptive_windows(t_slow, 0.0, 0.050, cfg_slow)
    assert len(wins_slow) >= 1
    assert wins_slow[0]["triggered_by_count"] is False
    assert wins_slow[0]["wlen"] <= 0.031


def test_iwe_contrast_and_peak_detector():
    """Weryfikacja statystyk kontrastu IWE oraz detektora iwe_peak (Ref B)."""
    from evimo2.detector import detect_imo_iwe_peak, iwe_contrast_stats

    sharp_x = np.full(500, 100.0, dtype=np.float32)
    sharp_y = np.full(500, 100.0, dtype=np.float32)
    idx = np.arange(500)
    smear_x = (100.0 + (idx % 50)).astype(np.float32)
    smear_y = (100.0 + (idx // 50)).astype(np.float32)

    st_sharp = iwe_contrast_stats(sharp_x, sharp_y)
    st_smear = iwe_contrast_stats(smear_x, smear_y)
    assert st_sharp["variance"] > st_smear["variance"] * 10.0
    assert st_sharp["max_peak"] > st_smear["max_peak"] * 10.0

    # Ostra krawędź ego-motion (40 ev/px) vs rozmyty obiekt IMO (2 ev/px na 20x20 px)
    bg_x = np.repeat(np.full(20, 50.0), 40)
    bg_y = np.repeat(50.0 + np.arange(20), 40)
    gx, gy = np.meshgrid(300.0 + np.arange(20), 200.0 + np.arange(20))
    imo_x = np.repeat(gx.ravel(), 2)
    imo_y = np.repeat(gy.ravel(), 2)
    xs = np.concatenate([bg_x, imo_x]).astype(np.float32)
    ys = np.concatenate([bg_y, imo_y]).astype(np.float32)

    pred, n_cl = detect_imo_iwe_peak(xs, ys, blur=3, peak_ratio=1.5, support=1.0, min_cells=8)
    assert n_cl >= 1
    assert pred[len(bg_x):].mean() > 0.5


def test_polarity_dual_channel_residual_map():
    """Weryfikacja separacji polaryzacji ON/OFF: brak znoszenia przeciwnych krawędzi (D_pol == 1.0 vs D_old == 0.0)."""
    gy, gx = np.meshgrid(np.arange(194, 207), np.arange(194, 207))
    x0, y0 = gx.ravel().astype(np.float32), gy.ravel().astype(np.float32)

    xs = np.concatenate([x0, x0])
    ys = np.concatenate([y0, y0])
    te = np.concatenate([np.full(len(x0), 0.99), np.full(len(x0), 1.01)])
    pe = np.concatenate([np.ones(len(x0), dtype=np.uint8), np.zeros(len(x0), dtype=np.uint8)])

    D_old, S_old = detector.residual_map(xs, ys, te, 1.0, r=2)
    D_pol, S_pol = detector.residual_map(xs, ys, te, 1.0, r=2, pe=pe)

    assert D_old[200, 200] < 1e-6
    assert D_pol[200, 200] > 0.999
    assert np.allclose(S_old, S_pol, atol=1e-9)

    # Weryfikacja przekazania polaryzacji w prep_window
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
    win = rotcomp.prep_window(1.0, 0.04, te, np.column_stack([xs, ys]), intr, p=pe)
    assert "pe" in win and len(win["pe"]) == len(pe) and int(win["pe"].sum()) == len(x0)


def test_estimate_imu_lag_synthetic_and_stationary():
    """Syntetyczny test automatycznej synchronizacji IMU-DVS (CMax): odzysk d < 0, d > 0 oraz fallback ZUPT."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
    # Syntetyczna scena: 25 ostrych pionowych/poziomych krawędzi ON/OFF pod czystą rotacją sinusoidalną
    # omega_y(t) = A * sin(2*pi*f*t) -> theta_y(t) = (A/(2*pi*f)) * (1 - cos(2*pi*f*t))
    A = 1.6
    freq = 1.0
    w_freq = 2.0 * np.pi * freq

    # Punkty świata w kątach bazowych (160 punktów na ostrych liniach)
    u0_grid = np.linspace(-0.42, 0.42, 8)
    v0_grid = np.linspace(-0.32, 0.32, 20)
    uu, vv = np.meshgrid(u0_grid, v0_grid)
    bx0, by0 = uu.ravel(), vv.ravel()
    pol0 = ((np.arange(len(bx0)) % 2) == 0).astype(np.uint8)

    # Zdarzenia przez 1.6 s co 1 ms (1600 kroków * 160 punktów)
    ts_steps = np.linspace(0.0, 1.6, 1601)
    t_list, x_list, y_list, p_list = [], [], [], []
    for t_s in ts_steps:
        th = (A / w_freq) * (1.0 - np.cos(w_freq * t_s))
        # R_wc(t) = exp([0, th, 0]) => P_c(t) = R_wc(t)^T P_w = R_y(-th) P_w
        c, s = np.cos(-th), np.sin(-th)
        xc = c * bx0 + s * 1.0
        zc = -s * bx0 + c * 1.0
        px = 500.0 * (xc / zc) + 320.0
        py = 500.0 * (by0 / zc) + 240.0
        ok = (px >= 2.0) & (px <= 637.0) & (py >= 2.0) & (py <= 477.0)
        t_list.append(np.full(int(ok.sum()), t_s, dtype=np.float64))
        x_list.append(px[ok])
        y_list.append(py[ok])
        p_list.append(pol0[ok])

    t_ev = np.concatenate(t_list)
    xy_ev = np.column_stack([np.concatenate(x_list), np.concatenate(y_list)])
    p_ev = np.concatenate(p_list)
    cal_ts = np.linspace(-0.1, 1.7, 1801)

    # 1. Test ujemnego opóźnienia d_true = -26.0 ms (czysty CMax, prior_weight = 0.0!)
    for d_true_ms in (-26.0, +18.0):
        d_true = d_true_ms * 1e-3
        cal_w = np.zeros((len(cal_ts), 3), dtype=np.float64)
        cal_w[:, 1] = A * np.sin(w_freq * (cal_ts - d_true))
        res = rotcomp.estimate_imu_lag(
            t_ev, xy_ev, p_ev, cal_ts, cal_w, intr,
            prior_lag_s=0.0, prior_weight=0.0, max_windows=6,
        )
        assert res["valid"] is True
        assert abs(res["lag_ms"] - d_true_ms) < 1.5, f"Expected {d_true_ms} ms, got {res['lag_ms']:.2f} ms"

    # 2. Test kamery statycznej (ZUPT fallback do prior_lag_s)
    cal_w_zero = np.zeros((len(cal_ts), 3), dtype=np.float64)
    res_stat = rotcomp.estimate_imu_lag(
        t_ev, xy_ev, p_ev, cal_ts, cal_w_zero, intr, prior_lag_s=-0.0157,
    )
    assert res_stat["valid"] is False
    assert res_stat["reason"] == "low_excitation"
    assert np.isclose(res_stat["lag_s"], -0.0157)


def test_estimate_static_gyro_bias():
    """Weryfikacja estymatora biasu żyroskopu z początkowego okna spoczynku (1:1 z C++ calibration.hpp)."""
    true_bias = np.array([-0.031, 0.017, 0.022], dtype=np.float64)
    i = np.arange(401, dtype=np.float64)
    ts = 2.0 + i * 0.002
    raw_g = np.column_stack([
        true_bias[0] + 0.003 * np.sin(0.7 * i),
        true_bias[1] + 0.003 * np.cos(1.1 * i),
        true_bias[2] + 0.002 * np.sin(1.7 * i),
    ])
    raw_a = np.column_stack([
        0.02 * np.sin(0.5 * i),
        -0.02 * np.cos(0.9 * i),
        9.81 + 0.015 * np.sin(1.3 * i),
    ])

    r_ok = calibration.estimate_static_gyro_bias(ts, raw_g, raw_a, window_s=0.8)
    assert r_ok["valid"] is True and r_ok["reason"] == "ok"
    assert np.allclose(r_ok["bias"], true_bias, atol=1e-3)

    # Bramka bezruchu odrzuca ruch podczas rozruchu
    raw_g_mov = raw_g.copy()
    raw_g_mov[:, 2] += 0.25 * np.sin(0.05 * i)
    r_mov = calibration.estimate_static_gyro_bias(ts, raw_g_mov, raw_a, window_s=0.8)
    assert r_mov["valid"] is False and r_mov["reason"] == "motion_detected"

    # Bezpiecznik fizyczny odrzuca stały szybki obrót
    raw_g_spin = raw_g.copy()
    raw_g_spin[:, 2] += 1.2
    r_spin = calibration.estimate_static_gyro_bias(ts, raw_g_spin, raw_a, window_s=0.8)
    assert r_spin["valid"] is False and r_spin["reason"] == "excessive_bias"




