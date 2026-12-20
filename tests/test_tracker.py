"""Testy jednostkowe Modułu III: DVS-SORT (6-stanowy Kalman + Węgierski + IMU-CMC + histereza migotań)."""
import numpy as np

from evimo2.tracker import (
    ClusterDetection,
    DvsSortTracker,
    TrackerParams,
    compute_iou,
    extract_cluster_detections,
    hungarian_assignment,
    integrate_delta_rotation,
)


def test_hungarian_assignment_square_and_rectangular():
    """Dokładny algorytm węgierski (Kuhn–Munkres) dla macierzy kwadratowej i prostokątnej."""
    # Macierz 3x3: optimum (0->1: 1, 1->0: 2, 2->2: 1) => koszt 4
    C = np.array([
        [9.0, 1.0, 5.0],
        [2.0, 8.0, 6.0],
        [7.0, 4.0, 1.0],
    ])
    pairs = hungarian_assignment(C)
    assert pairs == [(0, 1), (1, 0), (2, 2)]

    # Prostokątna 3x2 (więcej wierszy niż kolumn)
    C_tall = np.array([
        [10.0, 1.0],
        [2.0, 9.0],
        [8.0, 7.0],
    ])
    pairs_tall = hungarian_assignment(C_tall)
    assert pairs_tall == [(0, 1), (1, 0)]


def test_kalman_velocity_tracking_and_flicker_suppression():
    """Weryfikacja zbieżności prędkości (vx, vy), wycinania 1-klatkowych migotań i natychmiastowego potwierdzania dużych IMO."""
    params = TrackerParams(min_hits=2, max_age=3, instant_confirm_events=3500)
    tracker = DvsSortTracker(params)

    # Klatka 0 (t=0.00s): mały obiekt realny (cid=1, 500 zd.) + 1-klatkowy błysk FP (cid=2, 200 zd.) + gigant IMO (cid=3, 5000 zd.)
    dets0 = [
        ClusterDetection(cid=1, cx=100.0, cy=200.0, x0=85.0, y0=185.0, w=30.0, h=30.0, n_events=500),
        ClusterDetection(cid=2, cx=400.0, cy=300.0, x0=390.0, y0=290.0, w=20.0, h=20.0, n_events=200),
        ClusterDetection(cid=3, cx=250.0, cy=100.0, x0=200.0, y0=60.0, w=100.0, h=80.0, n_events=5000),
    ]
    r0 = tracker.step(dets0, t_curr=0.00)
    # cid=1 i cid=2 jeszcze niepotwierdzone (hits=1 < 2), ale gigant cid=3 potwierdzony natychmiast!
    assert r0["confirmed_cids"] == {3}
    assert r0["n_suppressed_clusters"] == 2

    # Kolejne 6 klatek co dt=0.04s: obiekt cid=1 porusza się ze stałą prędkością vx=+125 px/s, vy=-50 px/s;
    # błysk cid=2 zniknął na zawsze (wycięty bez ani jednego fałszywego alarmu!)
    last_track_1 = None
    for k in range(1, 7):
        t = k * 0.04
        cx = 100.0 + 125.0 * t
        cy = 200.0 - 50.0 * t
        dets_k = [
            ClusterDetection(cid=10 + k, cx=cx, cy=cy, x0=cx - 15.0, y0=cy - 15.0, w=30.0, h=30.0, n_events=500),
        ]
        rk = tracker.step(dets_k, t_curr=t)
        assert rk["confirmed_cids"] == {10 + k}
        matched = [tr for tr in rk["tracks"] if tr.matched_cid == 10 + k]
        assert len(matched) == 1
        last_track_1 = matched[0]
        # Stałe ID=1 przez cały czas!
        assert last_track_1.id == 1

    # Prędkość z Kalmana zbiega do (125, -50) px/s
    assert last_track_1 is not None
    assert abs(last_track_1.vx - 125.0) < 20.0
    assert abs(last_track_1.vy - (-50.0)) < 15.0


def test_imu_cmc_preserves_track_id_under_fast_rotation():
    """Kompensacja rotacji kamery IMU-CMC utrzymuje ciągłe ID obiektu mimo szybkiego obrotu 2.5 rad/s."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    cal_ts = np.linspace(0.0, 0.5, 501)
    # Szybki obrót wokół osi Y: omega_y = +2.5 rad/s -> w dt=0.04s (0.1 rad) obiekt przesuwa się o ~50 px w lewo!
    cal_w = np.zeros((len(cal_ts), 3), dtype=np.float64)
    cal_w[:, 1] = 2.5

    # Bez CMC skok 50 px przekracza max_dist_px=35 i IoU=0 -> zerwałby ścieżkę!
    # Z IMU-CMC predykcja obraca punkt o dokładnie ~50 px w lewo -> idealne dopasowanie i zachowanie ID!
    params = TrackerParams(min_hits=1, max_age=2, iou_threshold=0.2, max_dist_px=25.0)
    tr_cmc = DvsSortTracker(params)
    tr_nocmc = DvsSortTracker(params)

    # Klatka 0 (t=0.10): obiekt na środku (320, 240)
    d0 = [ClusterDetection(cid=1, cx=320.0, cy=240.0, x0=305.0, y0=225.0, w=30.0, h=30.0, n_events=400)]
    r0_cmc = tr_cmc.step(d0, t_curr=0.10, intr=intr, cal_ts=cal_ts, cal_w=cal_w)
    r0_no = tr_nocmc.step(d0, t_curr=0.10)
    id0_cmc = r0_cmc["tracks"][0].id
    id0_no = r0_no["tracks"][0].id

    # Klatka 1 (t=0.14): fizyczne przesunięcie punktu przez obrót R_wc(0.14)^T R_wc(0.10)
    dR = integrate_delta_rotation(0.10, 0.14, cal_ts, cal_w, 0.0)
    p1 = dR @ np.array([0.0, 0.0, 1.0])
    cx1 = 500.0 * (p1[0] / p1[2]) + 320.0
    cy1 = 500.0 * (p1[1] / p1[2]) + 240.0
    assert abs(cx1 - 320.0) > 45.0  # duży skok > 45 px

    d1 = [ClusterDetection(cid=2, cx=cx1, cy=cy1, x0=cx1 - 15.0, y0=cy1 - 15.0, w=30.0, h=30.0, n_events=400)]
    r1_cmc = tr_cmc.step(d1, t_curr=0.14, intr=intr, cal_ts=cal_ts, cal_w=cal_w)
    r1_no = tr_nocmc.step(d1, t_curr=0.14)

    # Z CMC: zachowano identyczne ID! Bez CMC: utworzono nowe ID (zerwana ścieżka)!
    assert [t.id for t in r1_cmc["tracks"] if t.matched_cid == 2] == [id0_cmc]
    assert [t.id for t in r1_no["tracks"] if t.matched_cid == 2] != [id0_no]


def test_extract_cluster_detections_event_weighted_centroid():
    """Centroid ważony zdarzeniami ignoruje pojedynczy odprysk na brzegu bboxa."""
    # 99 zdarzeń w (100, 100) + 1 odprysk w (150, 150)
    xs = np.concatenate([np.full(99, 100.0), [150.0]])
    ys = np.concatenate([np.full(99, 100.0), [150.0]])
    pred = np.ones(100, dtype=bool)
    ev_cid = np.ones(100, dtype=np.int32)
    dets = extract_cluster_detections(xs, ys, pred, ev_cid, min_events=10)
    assert len(dets) == 1
    # Środek geometryczny bboxa to (125, 125), ale centroid ważony zdarzeniami to (100.5, 100.5)!
    assert abs(dets[0].cx - 100.5) < 1e-9
    assert abs(dets[0].cy - 100.5) < 1e-9
    assert compute_iou((0, 0, 10, 10), (5, 0, 10, 10)) > 0.33


def test_imu_cmc_independent_analytical_rodrigues():
    """Niezależny (nie-cykliczny) test konwencji znaku IMU-CMC wyprowadzony wprost z geometrii 3D R_wc(t)."""
    # Wyliczamy analityczną pozę kamery w świecie R_wc(t) = exp([omega * t]_x) bez wywoływania integrate_delta_rotation!
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    omega = np.array([0.0, 2.5, 0.0], dtype=np.float64)  # obrót kamery w prawo wokół osi Y (+2.5 rad/s)
    dt = 0.04
    theta = omega[1] * dt  # +0.10 rad
    # Analityczna macierz obrotu R_wc(t1) względem R_wc(t0)=I dla obrotu wokół osi Y o +theta:
    c, s = np.cos(theta), np.sin(theta)
    R_wc_t1 = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    # Statyczny punkt 3D P_w = [0, 0, 5] leżący na osi optycznej w t0 -> w kamerze w t1: P_c1 = R_wc(t1)^T @ P_w
    P_w = np.array([0.0, 0.0, 5.0])
    P_c0 = P_w
    P_c1 = R_wc_t1.T @ P_w
    u0 = intr["fx"] * (P_c0[0] / P_c0[2]) + intr["cx"]
    v0 = intr["fy"] * (P_c0[1] / P_c0[2]) + intr["cy"]
    u1 = intr["fx"] * (P_c1[0] / P_c1[2]) + intr["cx"]
    v1 = intr["fy"] * (P_c1[1] / P_c1[2]) + intr["cy"]
    # Gdy kamera obraca się w prawo (+omega_y), punkt na wprost ucieka w LEWO (u1 < u0 o ~50 px)!
    assert u1 < u0 - 45.0

    # Sprawdź, czy DvsSortTracker + IMU-CMC przewiduje dokładnie (u1, v1) i zachowuje ID (odwrócenie znaku zerwałoby test!)
    cal_ts = np.linspace(0.0, 0.5, 501)
    cal_w = np.tile(omega, (len(cal_ts), 1))
    tr = DvsSortTracker(TrackerParams(min_hits=1, max_age=2, iou_threshold=0.2, max_dist_px=10.0))
    r0 = tr.step([ClusterDetection(cid=1, cx=u0, cy=v0, x0=u0 - 15, y0=v0 - 15, w=30, h=30, n_events=400)],
                 t_curr=0.10, intr=intr, cal_ts=cal_ts, cal_w=cal_w)
    r1 = tr.step([ClusterDetection(cid=2, cx=u1, cy=v1, x0=u1 - 15, y0=v1 - 15, w=30, h=30, n_events=400)],
                 t_curr=0.10 + dt, intr=intr, cal_ts=cal_ts, cal_w=cal_w)
    assert r1["tracks"][0].id == r0["tracks"][0].id


def test_imu_cmc_independent_real_evimo2_iwe_correlation():
    """Niezależny test IMU-CMC na prawdziwych danych EVIMO2: korelacja IWE(k-1 -> k) dla dR vs I vs dR^T."""
    import json
    from pathlib import Path
    import pytest
    import evimo2 as ev
    from evimo2.detector import box_blur

    sp = Path("data/npz_left_camera_imo/left_camera/imo/eval/scene14_dyn_test_05_000000")
    if not sp.exists():
        pytest.skip("Brak lokalnych danych EVIMO2 (scene14_dyn_test_05)")

    with open(sp / "dataset_intrinsics.json") as f:
        intr = json.load(f)
    t_ev, xy_ev, p_ev = ev.load_events(sp)
    lut = ev.UndistortLUT(intr)
    raw_imu = np.load(sp / "dataset_imu.npy")
    cal_ts, cal_w = raw_imu[:, 0], ev.calibrated_gyro(raw_imu[:, 1:4])
    lag_s = -0.022  # stały przybliżony lag z Auto-Sync dla szybkiego testu

    def derot_win(tc_val):
        i0 = int(np.searchsorted(t_ev, tc_val - 0.015))
        i1 = int(np.searchsorted(t_ev, tc_val + 0.015))
        te = t_ev[i0:i1].astype(np.float64)
        xy = xy_ev[i0:i1]
        bx, by = lut.lookup(xy[:, 0].astype(np.int32), xy[:, 1].astype(np.int32))
        wlen = float(te[-1] - te[0])
        nst = max(2, int(round(wlen / 0.001)))
        grid = np.linspace(te[0], te[-1], nst + 1)
        win = {
            "tc": tc_val, "wlen": wlen, "te": te,
            "bearing": np.column_stack([bx, by, np.ones(len(te))]),
            "grid": grid, "kref": int(np.argmin(np.abs(grid - tc_val))), "intr": intr,
        }
        return ev.warp(win, cal_ts, cal_w, lag_s)

    t_prev, t_curr = 2.13, 2.17  # moment szybkiej rotacji (~1.95 rad/s)
    xs_p, ys_p = derot_win(t_prev)
    xs_c, ys_c = derot_win(t_curr)
    dR = integrate_delta_rotation(t_prev, t_curr, cal_ts, cal_w, lag_s)

    def rot_pts(xs, ys, R):
        r = np.column_stack([(xs - intr["cx"]) / intr["fx"], (ys - intr["cy"]) / intr["fy"], np.ones_like(xs)])
        rp = r @ R.T
        ok = rp[:, 2] > 1e-3
        return intr["fx"] * (rp[ok, 0] / rp[ok, 2]) + intr["cx"], intr["fy"] * (rp[ok, 1] / rp[ok, 2]) + intr["cy"]

    def ncc(u1, v1, u2, v2):
        I1 = box_blur(ev.iwe(u1, v1, 640, 480).astype(np.float64), 2)
        I2 = box_blur(ev.iwe(u2, v2, 640, 480).astype(np.float64), 2)
        a, b = I1 - I1.mean(), I2 - I2.mean()
        return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    u_dR, v_dR = rot_pts(xs_p, ys_p, dR)
    u_dRT, v_dRT = rot_pts(xs_p, ys_p, dR.T)
    ncc_dR = ncc(u_dR, v_dR, xs_c, ys_c)
    ncc_I = ncc(xs_p, ys_p, xs_c, ys_c)
    ncc_dRT = ncc(u_dRT, v_dRT, xs_c, ys_c)

    # Prawdziwa korelacja między oknami z dR musi zdecydowanie bić zarówno brak obrotu I, jak i odwrotny znak dR^T!
    assert ncc_dR > 0.25
    assert ncc_dR > 2.5 * ncc_I
    assert ncc_dR > 2.5 * ncc_dRT


def test_ray_space_kalman_resolution_invariance_and_roll_jacobian():
    """SOTA #4: Niezmienniczość 6D Kalmana w przestrzeni promieni na zmianę rozdzielczości/ogniskowej 0.5x + Jacobian roll."""
    intr_vga = {"fx": 556.0, "fy": 556.0, "cx": 320.0, "cy": 240.0}
    intr_half = {"fx": 278.0, "fy": 278.0, "cx": 160.0, "cy": 120.0}

    # Identical physical 3D angular trajectory projected onto 640x480 vs 320x240 (0.5x focal & sensor scale)
    tr_vga = DvsSortTracker(TrackerParams(min_hits=2, max_age=3, instant_confirm_events=5000))
    tr_half = DvsSortTracker(TrackerParams(min_hits=2, max_age=3, instant_confirm_events=5000))

    for k in range(6):
        t = k * 0.04
        cx_v = 200.0 + 140.0 * t
        cy_v = 180.0 - 60.0 * t
        w_v, h_v = 40.0, 32.0
        d_v = [ClusterDetection(cid=1, cx=cx_v, cy=cy_v, x0=cx_v - w_v / 2, y0=cy_v - h_v / 2, w=w_v, h=h_v, n_events=600)]
        d_h = [ClusterDetection(cid=1, cx=0.5 * cx_v, cy=0.5 * cy_v, x0=0.5 * (cx_v - w_v / 2), y0=0.5 * (cy_v - h_v / 2), w=0.5 * w_v, h=0.5 * h_v, n_events=600)]
        rv = tr_vga.step(d_v, t_curr=t, intr=intr_vga)
        rh = tr_half.step(d_h, t_curr=t, intr=intr_half)
        assert rv["confirmed_cids"] == rh["confirmed_cids"]
        if k == 0:
            assert len(rv["tracks"]) == 0 and len(rh["tracks"]) == 0
            continue
        tv = rv["tracks"][0]
        th = rh["tracks"][0]
        assert tv.id == th.id
        # Stan w przestrzeni promieni (xn, yn, vxn, vyn, wn, hn) musi być IDENTYCZNY co do dokładności maszynowej!
        assert abs(tv.xn - th.xn) < 1e-12
        assert abs(tv.yn - th.yn) < 1e-12
        assert abs(tv.vxn - th.vxn) < 1e-12
        assert abs(tv.vyn - th.vyn) < 1e-12
        assert abs(tv.wn - th.wn) < 1e-12
        assert abs(tv.hn - th.hn) < 1e-12
        # Prędkość rzutowana z powrotem na piksele skaluje się dokładnie o 0.5x!
        assert abs(tv.vx - 2.0 * th.vx) < 1e-9
        assert abs(tv.vy - 2.0 * th.vy) < 1e-9

    # Test dokładnego Jacobianu prędkości przy obrocie roll o 90° wokół osi Z:
    # Obiekt poruszający się w +X w klatce k po obrocie obrazu o +90° (dR = Rz(+90°)) musi poruszać się w +Y!
    tr_roll = DvsSortTracker(TrackerParams(min_hits=1, max_age=2, max_dist_rad=0.2))
    # Zbuduj ustaloną prędkość w +X (vx > 0, vy = 0)
    for k in range(5):
        t = k * 0.04
        cx = 260.0 + 200.0 * t
        tr_roll.step([ClusterDetection(cid=1, cx=cx, cy=240.0, x0=cx - 15, y0=225.0, w=30, h=30, n_events=500)], t_curr=t, intr=intr_vga)
    vx_before = tr_roll._tracks[0].vxn
    vy_before = tr_roll._tracks[0].vyn
    assert vx_before > 0.25 and abs(vy_before) < 1e-6
    # Zastosuj czysty obrót roll o +90° wokół osi Z przez cal_w = [0, 0, -pi/(2*dt)] (dR = R_wc(t1)^T R_wc(t0) = Rz(+90°))
    dt = 0.04
    cal_ts = np.linspace(0.0, 0.4, 401)
    cal_w = np.zeros((len(cal_ts), 3), dtype=np.float64)
    cal_w[:, 2] = -(np.pi / 2.0) / dt
    # Predykcja bez nowego pomiaru sprawdza sam obrót wektora prędkości przez Jacobian!
    dR = integrate_delta_rotation(0.16, 0.20, cal_ts, cal_w, 0.0)
    assert abs(dR[1, 0] - 1.0) < 1e-3  # Rz(+90°): [1,0,0] -> [0,1,0]
    tr_roll._tracks[0].predict(dt, tr_roll.params, dR=dR)
    # Po Rz(+90°): dawny ruch w +X przeszedł w +Y (vyn > 0.25, |vxn| ≈ 0)!
    assert abs(tr_roll._tracks[0].vxn) < 0.02
    assert abs(tr_roll._tracks[0].vyn - vx_before) < 0.02

