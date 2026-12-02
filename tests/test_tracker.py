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
