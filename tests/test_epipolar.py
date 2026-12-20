"""Testy jednostkowe modułu geometrii epipolarnej, autonomicznego FOE i filtru Normal Flow Cheirality."""
import numpy as np

from evimo2.epipolar import (
    BackgroundFlowStats,
    FoeSmootherParams,
    FoeTemporalSmoother,
    TrackPrior,
    build_polarity_time_surfaces,
    build_time_surface,
    detect_imo_v2,
    epipolar_direction,
    estimate_foe_normal_flow,
    filter_clusters_normal_flow,
    imu_is_stationary,
    slerp_s2,
    visual_motion_overrides_zupt,
)
from evimo2.tracker import ClusterDetection, DvsSortTracker, TrackerParams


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
    """Generuje syntetyczny strumień zdarzeń z gęstej siatki prostych krawędzi przy zadanej translacji kamery."""
    xs_l, ys_l, ts_l = [], [], []
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    u0s = np.linspace(30, 610, 16)
    v0s = np.linspace(30, 450, 12)
    ts_grid = np.linspace(tc - wlen / 2, tc + wlen / 2, 24)
    offs = np.linspace(-14.0, 14.0, 15)
    for iu, u0 in enumerate(u0s):
        for iv, v0 in enumerate(v0s):
            xn = (u0 - cx) / fx
            yn = (v0 - cy) / fy
            ud = fx * (-v_cam[0] + xn * v_cam[2])
            vd = fy * (-v_cam[1] + yn * v_cam[2])
            horiz = ((iu + iv) % 2 == 0)
            for dt_t in ts_grid - tc:
                uc = u0 + ud * dt_t
                vc = v0 + vd * dt_t
                for off in offs:
                    if horiz:
                        xs_l.append(uc + off); ys_l.append(vc); ts_l.append(tc + dt_t)
                    else:
                        xs_l.append(uc); ys_l.append(vc + off); ts_l.append(tc + dt_t)
    return np.array(xs_l, np.float32), np.array(ys_l, np.float32), np.array(ts_l, np.float64)


def test_estimate_foe_normal_flow_expansion_and_lateral():
    """Weryfikacja autonomicznej estymacji FOE (bez GT/Vicon) dla ruchu +Z oraz -Y."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}

    # 1. Czysta ekspansja (+Z)
    xs, ys, te = _synth_translating_events(np.array([0.0, 0.0, 0.8]), intr, wlen=0.040)
    res_z = estimate_foe_normal_flow(xs, ys, te, 1.0, intr, wlen=0.040)
    assert res_z["valid"] is True
    assert res_z["inlier_frac"] > 0.85
    ang_z = np.degrees(np.arccos(np.clip(np.dot(res_z["v_dir"], [0.0, 0.0, 1.0]), -1.0, 1.0)))
    assert ang_z < 5.0

    # 2. Translacja boczna (-Y)
    xs, ys, te = _synth_translating_events(np.array([0.0, -0.5, 0.0]), intr, wlen=0.040)
    res_y = estimate_foe_normal_flow(xs, ys, te, 1.0, intr, wlen=0.040)
    assert res_y["valid"] is True
    ang_y = np.degrees(np.arccos(np.clip(np.dot(res_y["v_dir"], [0.0, -1.0, 0.0]), -1.0, 1.0)))
    assert ang_y < 5.0


def test_estimate_foe_adaptive_window_scale_invariance():
    """Weryfikacja niezmienniczości znormalizowanej powierzchni czasu T/wlen w krótkim oknie 10 ms."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    # Szybszy ruch w krótkim oknie adaptacyjnym 10 ms (4x krótszym niż 40 ms)
    xs, ys, te = _synth_translating_events(np.array([0.0, -1.6, 0.0]), intr, wlen=0.010)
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


def test_joint_segmentation_giant_imo_hijacking():
    """Weryfikacja odporności Cauchy-IRLS + Joint Segmentation na gigantyczne IMO (38% kadru)."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    tc, wlen = 1.0, 0.040
    xs_l, ys_l, ts_l, ps_l = [], [], [], []

    # Statyczne tło przy translacji v_cam = [0, -0.35, 0] -> u_epi = [0, +1]
    for u0 in np.linspace(30, 610, 14):
        for v0 in np.linspace(30, 450, 10):
            if 60 <= u0 <= 420 and 40 <= v0 <= 300:
                continue
            for dt_t in np.linspace(-0.02, 0.02, 16):
                uc, vc = u0, v0 + (500.0 * 0.35 / 1.5) * dt_t
                for off in (-3.0, 0.0, 3.0):
                    xs_l.append(uc + off); ys_l.append(vc); ts_l.append(tc + dt_t); ps_l.append(1)
                    xs_l.append(uc); ys_l.append(vc + off); ts_l.append(tc + dt_t); ps_l.append(0)

    # Gigantyczne IMO (38% kadru) poruszające się przeciwnie/skośnie do tła
    for u0 in np.linspace(80, 400, 10):
        for v0 in np.linspace(60, 280, 8):
            for dt_t in np.linspace(-0.02, 0.02, 16):
                uc, vc = u0 - 350.0 * dt_t, v0 - 250.0 * dt_t
                for off in (-3.0, 0.0, 3.0):
                    xs_l.append(uc + off); ys_l.append(vc); ts_l.append(tc + dt_t); ps_l.append(1)
                    xs_l.append(uc); ys_l.append(vc + off); ts_l.append(tc + dt_t); ps_l.append(0)

    xs = np.array(xs_l, np.float32)
    ys = np.array(ys_l, np.float32)
    te = np.array(ts_l, np.float64)
    pe = np.array(ps_l, np.uint8)
    pts = build_polarity_time_surfaces(xs, ys, te, pe, tc, wlen=wlen)
    gt_dir = np.array([0.0, -1.0, 0.0])

    # 1-pass: FOE zostaje porwane przez gigantyczne IMO
    f_1p = estimate_foe_normal_flow(xs, ys, te, tc, intr, wlen=wlen, polarity_time_surfaces=pts, irls_iters=0)
    ang_1p = float(np.degrees(np.arccos(np.clip(np.dot(f_1p["v_dir_raw"], gt_dir), -1.0, 1.0))))

    # Joint Segmentation (z maską wykluczenia IMO na siatce 4x4) + Cauchy-IRLS
    excl = np.zeros((120, 160), dtype=bool)
    excl[10:76, 15:106] = True
    f_j = estimate_foe_normal_flow(xs, ys, te, tc, intr, wlen=wlen, polarity_time_surfaces=pts, exclude_grid=excl)
    ang_j = float(np.degrees(np.arccos(np.clip(np.dot(f_j["v_dir_raw"], gt_dir), -1.0, 1.0))))

    assert f_j["valid"] is True and f_j["joint_refined"] is True
    assert ang_1p > 30.0
    assert ang_j < 2.0


def test_exact_cluster_mask_vs_bbox_l_shaped_imo():
    """Klaster IMO w kształcie litery L z silnym tłem w pustym narożniku bboxa: maska zachowuje IMO, bbox myli z tłem."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, -1.0, 0.0])  # u_epi = [0, +1]

    Hs, Ws = 240, 320
    T = np.zeros((Hs, Ws), dtype=np.float32)
    valid = np.zeros((Hs, Ws), dtype=bool)
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # Obszar bboxa (half-res: x=40..100, y=40..100):
    # - Prawdziwy klaster L-kształtny (lewy pas x=40..50 + dolny pas y=90..100): ruch przeciwny (-Y, IMO)
    # - Pusty narożnik bboxa (x=56..98, y=42..84): gęste statyczne tło (+Y, dot=+1.0)
    T[40:100, 40:100] = +0.125 * yy[40:100, 40:100]
    valid[40:100, 40:100] = True
    # Nadpisanie ramion L ruchem IMO (-Y)
    T[40:100, 40:50] = -0.125 * yy[40:100, 40:50]
    T[90:100, 40:100] = -0.125 * yy[90:100, 40:100]

    cell_labels = np.zeros((120, 160), dtype=np.int32)
    cell_labels[20:50, 20:25] = 1
    cell_labels[45:50, 20:50] = 1

    cl_bbox = [{"cid": 1, "bbox": (80, 200, 80, 200)}]
    cl_mask = [{"cid": 1, "bbox": (80, 200, 80, 200)}]

    # Bez maski (prostokątny bbox): tło w pustym narożniku dominuje (>75% wektorów), więc L-klaster jest mylnie odrzucany lub ma wysoki mean_dot
    kept_bbox = filter_clusters_normal_flow(cl_bbox, T, valid, v_cam, intr, min_viol_frac=0.35, max_mean_dot=0.25)
    # Z dokładną maską klastra: oceniamy wyłącznie ramiona L -> viol_frac > 0.7, klaster zachowany!
    kept_mask = filter_clusters_normal_flow(
        cl_mask, T, valid, v_cam, intr, min_viol_frac=0.35, max_mean_dot=0.25,
        cell_labels=cell_labels, mask_dilate_cells=1,
    )
    assert len(kept_bbox) == 0
    assert len(kept_mask) == 1
    assert cl_mask[0]["nf_viol_frac"] > 0.70


def test_sobel_hessian_planarity_rejects_saddles_and_ridges():
    """Weryfikacja filtrów jakości płaszczyzny: SOTA Benosman 3x3 OLS + R^2 (2014) oraz legacy Sobel 3x3 + Hesjan."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, -1.0, 0.0])  # u_epi = [0, +1]

    Hs, Ws = 240, 320
    T = np.zeros((Hs, Ws), dtype=np.float32)
    valid = np.zeros((Hs, Ws), dtype=bool)
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # 1. Płaska krawędź: T = 0.08 * y -> R^2 == 1.0 oraz ||H_T||_F == 0 (wszystkie punkty przechodzą!)
    T[30:70, 30:70] = 0.08 * yy[30:70, 30:70]
    valid[30:70, 30:70] = True

    # 2. Punkt siodłowy / skrzyżowanie krawędzi: T = 0.15 * (x - 150) * (y - 150)
    T[146:155, 146:155] = 0.15 * (xx[146:155, 146:155] - 150.0) * (yy[146:155, 146:155] - 150.0)
    valid[146:155, 146:155] = True

    clusters = [
        {"cid": 1, "bbox": (70, 130, 70, 130)},
        {"cid": 2, "bbox": (298, 303, 298, 303)},
    ]
    # A. SOTA #2: Benosman 3x3 OLS + R^2 >= 0.80 (domyślny poziom FOE odrzuca całe siodło!)
    cl_ben_nor2 = [dict(c) for c in clusters]
    cl_ben_r80 = [dict(c) for c in clusters]
    filter_clusters_normal_flow(cl_ben_nor2, T, valid, v_cam, intr, use_benosman_plane=True, min_plane_r2=0.0)
    filter_clusters_normal_flow(cl_ben_r80, T, valid, v_cam, intr, use_benosman_plane=True, min_plane_r2=0.80)
    assert cl_ben_r80[0]["nf_vectors"] > 500 and cl_ben_r80[0]["nf_mean_dot"] > 0.99 and cl_ben_r80[0]["is_imo"] is False
    assert cl_ben_nor2[1]["nf_vectors"] > 0
    assert cl_ben_r80[1]["nf_vectors"] == 0

    # B. Legacy: Sobel 3x3 + norma Frobeniusa Hesjanu
    cl_nocurv = [dict(c) for c in clusters]
    cl_hess = [dict(c) for c in clusters]
    filter_clusters_normal_flow(
        cl_nocurv, T, valid, v_cam, intr, use_benosman_plane=False, use_sobel_planarity=True, max_curv_ratio=0.0
    )
    filter_clusters_normal_flow(
        cl_hess, T, valid, v_cam, intr, use_benosman_plane=False, use_sobel_planarity=True, max_curv_ratio=0.5
    )
    assert cl_hess[0]["nf_vectors"] > 500 and cl_hess[0]["nf_mean_dot"] > 0.99 and cl_hess[0]["is_imo"] is False
    assert cl_nocurv[1]["nf_vectors"] > 0
    assert cl_hess[1]["nf_vectors"] == 0


def test_foe_temporal_smoother_imu_slerp_and_reversal():
    """Wygładzanie FOE na sferze S^2 z kompensacją obrotu IMU (dR), SLERP, resetem zwrotu i ZUPT."""
    # 1. Geodezyjna interpolacja SLERP na S^2
    v_mid = slerp_s2(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.5)
    assert np.allclose(v_mid, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-9)

    sm = FoeTemporalSmoother(FoeSmootherParams(alpha_min=0.35, alpha_max=0.75, reset_angle_deg=55.0))

    # Klatka 0 (t=1.00s): inicjalizacja kierunkiem +Z
    obs0 = {"valid": True, "v_dir": np.array([0.0, 0.0, 1.0]), "inlier_frac": 0.90, "tile_coverage": 0.8, "n_vectors": 500}
    p0 = sm.predict(1.00)
    assert p0.has_pred is False
    out0 = sm.update(obs0, 1.00, p0, is_stationary=False)
    assert out0["smoothed"] is False
    assert np.allclose(out0["v_dir"], [0.0, 0.0, 1.0], atol=1e-9)

    # Klatka 1 (t=1.04s): obrót kamery wokół osi Y o +2.5 rad/s (0.1 rad = 5.73 deg)
    cal_ts = np.linspace(0.9, 1.2, 301)
    cal_w = np.zeros((len(cal_ts), 3), dtype=np.float64)
    cal_w[:, 1] = 2.5
    p1 = sm.predict(1.04, cal_ts=cal_ts, cal_w=cal_w, lag_s=0.0)
    assert p1.has_pred is True
    # dR = R_y(-0.1): v_pred = (-sin(0.1), 0, cos(0.1))
    expected_vp = np.array([-np.sin(0.1), 0.0, np.cos(0.1)])
    assert np.allclose(p1.v_pred, expected_vp, atol=1e-4)

    # Zaszumiona obserwacja (+20 deg od v_pred) przy granicznym inlier_frac=0.74 -> SLERP mocno tłumi szum!
    noisy_v = np.array([np.sin(np.radians(15.0)), 0.0, np.cos(np.radians(15.0))])
    obs1 = {"valid": True, "v_dir": noisy_v, "inlier_frac": 0.74, "tile_coverage": 0.8, "n_vectors": 500}
    out1 = sm.update(obs1, 1.04, p1, is_stationary=False)
    assert out1["smoothed"] is True and out1["coasted"] is False
    ang_raw = np.degrees(np.arccos(np.clip(np.dot(p1.v_pred, noisy_v), -1.0, 1.0)))
    ang_sm = np.degrees(np.arccos(np.clip(np.dot(p1.v_pred, out1["v_dir"]), -1.0, 1.0)))
    assert ang_sm < 0.55 * ang_raw

    # Klatka 2 (t=1.08s): nagły zwrot kamery (-Z, >55 deg) -> natychmiastowy snap bez rozmazywania!
    p2 = sm.predict(1.08, cal_ts=cal_ts, cal_w=cal_w, lag_s=0.0)
    obs2 = {"valid": True, "v_dir": np.array([0.0, 0.0, -1.0]), "inlier_frac": 0.88, "tile_coverage": 0.8, "n_vectors": 500}
    out2 = sm.update(obs2, 1.08, p2, is_stationary=False)
    assert out2["smoothed"] is False
    assert np.allclose(out2["v_dir"], [0.0, 0.0, -1.0], atol=1e-9)

    # Klatka 3 (t=1.12s): ZUPT (stacjonarna kamera) -> czysty reset stanu!
    p3 = sm.predict(1.12, cal_ts=cal_ts, cal_w=cal_w, lag_s=0.0)
    out3 = sm.update(obs2, 1.12, p3, is_stationary=True)
    assert out3["valid"] is False and sm.has_state is False


def test_track_assisted_epipolar_gating_blind_spot_exclusivity_and_bounds():
    """Pętla M3->M2 ratuje zaginiony silny track w ślepej plamce, ale blokuje sąsiednie tło, ściany i FP lock-in."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    v_cam = np.array([0.0, -1.0, 0.0])  # u_epi = [0, +1]
    Hs, Ws = 240, 320
    T = np.zeros((Hs, Ws), dtype=np.float32)
    valid = np.zeros((Hs, Ws), dtype=bool)
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # Klaster 1 (IMO w ślepej plamce epipolarnej: ukośny ruch zgodny z u_epi, mean_dot ≈ 0.50, viol = 0.0)
    # Kąt 60 deg od [0, 1] -> cos(60) = 0.50 (< 0.55, ale > 0.37 => bez bramki byłby odrzucony!)
    T[50:90, 50:90] = 0.125 * (0.866 * xx[50:90, 50:90] + 0.500 * yy[50:90, 50:90])
    valid[50:90, 50:90] = True

    # Klaster 2 (statyczne tło tuż obok innego, JUŻ POKRYTEGO tracka; dot = +1.0)
    T[120:160, 120:160] = 0.125 * yy[120:160, 120:160]
    valid[120:160, 120:160] = True

    # Klaster 3 (prawdziwy, wyraźny IMO pokrywający track #2; dot = -1.0)
    T[120:160, 165:205] = -0.125 * yy[120:160, 165:205]
    valid[120:160, 165:205] = True

    # Klaster 4 (gigantyczna ściana tła >50% kadru — zawsze blokowana przez gate_max_bbox_frac!)
    T[10:230, 10:260] = np.where(valid[10:230, 10:260], T[10:230, 10:260], 0.125 * yy[10:230, 10:260])

    # Zbuduj tracker z silnym trackiem #1 nad klastrem 1 (epipolar_hits=2) oraz trackiem #2 nad klastrem 3
    tr = DvsSortTracker(TrackerParams(min_hits=2, max_age=3))
    for k in range(2):
        dets = [
            ClusterDetection(cid=1, cx=140.0, cy=140.0, x0=100.0, y0=100.0, w=80.0, h=80.0,
                             n_events=600, epipolar_rescued=False, epipolar_strong=True),
            ClusterDetection(cid=2, cx=370.0, cy=280.0, x0=330.0, y0=240.0, w=80.0, h=80.0,
                             n_events=600, epipolar_rescued=False, epipolar_strong=True),
        ]
        tr.step(dets, t_curr=1.0 + k * 0.04)

    priors = tr.predict_confirmed_priors(1.08)
    assert len(priors) == 2 and all(p.epipolar_hits == 2 for p in priors)

    cl_base = [
        {"cid": 1, "bbox": (100, 180, 100, 180), "cell_bbox": (100, 180, 100, 180)},
        {"cid": 2, "bbox": (240, 320, 240, 320), "cell_bbox": (240, 320, 240, 320)},
        {"cid": 3, "bbox": (330, 410, 240, 320), "cell_bbox": (330, 410, 240, 320)},
    ]
    # Bez bramki: klaster 1 (ślepa plamka, mean_dot=0.50) odpada, przechodzi tylko klaster 3
    kept_no_gate = filter_clusters_normal_flow([dict(c) for c in cl_base], T, valid, v_cam, intr)
    assert [c["cid"] for c in kept_no_gate] == [3]

    # Z bramką M3->M2: klaster 1 zostaje URATOWANY (track #1 był niepokryty!), klaster 2 NIE zostaje uratowany (track #2 pokryty!)
    cl_gated = [dict(c) for c in cl_base]
    kept_gated = filter_clusters_normal_flow(cl_gated, T, valid, v_cam, intr, track_priors=priors)
    assert [c["cid"] for c in kept_gated] == [1, 3]
    assert cl_gated[0]["track_rescued"] is True and cl_gated[0]["matched_track_id"] == 1
    assert cl_gated[1]["is_imo"] is False
    assert cl_gated[2]["track_rescued"] is False and cl_gated[2]["strong_imo"] is True

    # Twardy limit consec_rescues=2 (zero FP lock-in!): po 2 kolejnych ratunkach bramka przestaje ratować
    priors_exhausted = [
        TrackPrior(track_id=1, cx=140.0, cy=140.0, x0=100.0, y0=100.0, w=80.0, h=80.0,
                   hits=4, epipolar_hits=2, consec_rescues=2)
    ]
    kept_exp = filter_clusters_normal_flow([dict(cl_base[0])], T, valid, v_cam, intr, track_priors=priors_exhausted)
    assert kept_exp == []

    # Słaby przeciek tła (epipolar_hits=0) NIGDY nie dostaje prawa do ratunku
    priors_weak = [
        TrackPrior(track_id=1, cx=140.0, cy=140.0, x0=100.0, y0=100.0, w=80.0, h=80.0,
                   hits=5, epipolar_hits=0, consec_rescues=0)
    ]
    kept_weak = filter_clusters_normal_flow([dict(cl_base[0])], T, valid, v_cam, intr, track_priors=priors_weak)
    assert kept_weak == []


def test_adaptive_thresholds_and_foe_uncertainty_zone():
    """Adaptacyjne progi statystyczne (n_eff + rozkład tła) oraz strefa niepewności wokół FOE."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    Hs, Ws = 240, 320
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # 1. Adaptacja do liczności próby (mały vs duży klaster) oraz szumu tła (czyste vs zaszumione okno)
    v_lat = np.array([0.0, -1.0, 0.0])  # u_epi = [0, +1], daleko od FOE (sin_psi ≈ 1)
    T = np.zeros((Hs, Ws), dtype=np.float32)
    valid = np.zeros((Hs, Ws), dtype=bool)
    # Mały klaster (ok. 16 wektorów) i duży klaster (ok. 900 wektorów) — oba o dot = +0.50 (kąt 60 deg)
    T[20:28, 20:28] = 0.125 * (0.866 * xx[20:28, 20:28] + 0.500 * yy[20:28, 20:28])
    valid[20:28, 20:28] = True
    T[100:140, 100:140] = 0.125 * (0.866 * xx[100:140, 100:140] + 0.500 * yy[100:140, 100:140])
    valid[100:140, 100:140] = True

    bg_clean = BackgroundFlowStats(valid=True, mu_dot=0.75, sigma_dot=0.22, p_viol=0.03, foe_unc_deg=5.0)
    bg_noisy = BackgroundFlowStats(valid=True, mu_dot=0.52, sigma_dot=0.36, p_viol=0.14, foe_unc_deg=14.0)

    cl_clean = [
        {"cid": 1, "bbox": (40, 56, 40, 56)},
        {"cid": 2, "bbox": (200, 280, 200, 280)},
    ]
    cl_noisy = [dict(c) for c in cl_clean]
    filter_clusters_normal_flow(cl_clean, T, valid, v_lat, intr, bg_stats=bg_clean, adaptive_thresholds=True)
    filter_clusters_normal_flow(cl_noisy, T, valid, v_lat, intr, bg_stats=bg_noisy, adaptive_thresholds=True)

    # Mały klaster ma bardziej konserwatywne progi (wyższe tau_viol, niższe tau_dot) niż duży klaster
    assert cl_clean[0]["tau_viol_used"] > cl_clean[1]["tau_viol_used"] + 0.04
    assert cl_clean[0]["tau_dot_used"] < cl_clean[1]["tau_dot_used"] - 0.05
    # W zaszumionym oknie progi automatycznie się zaostrzają (wyższe tau_viol, niższe tau_dot)
    assert cl_noisy[1]["tau_viol_used"] > cl_clean[1]["tau_viol_used"] + 0.10
    assert cl_noisy[1]["tau_dot_used"] < cl_clean[1]["tau_dot_used"] - 0.15

    # 2. Strefa niepewności kątowej wokół FOE (ruch wprzód +Z -> FOE w środku (320, 240))
    v_fwd = np.array([0.0, 0.0, 1.0])
    T2 = np.zeros((Hs, Ws), dtype=np.float32)
    valid2 = np.zeros((Hs, Ws), dtype=bool)
    # Klaster A: blisko FOE (~100 px w prawo od (320,240) -> sin_psi ≈ 0.20), z lekkim przekoszeniem kąta (dot ≈ -0.25)
    # Klaster B: daleko od FOE (~240 px w prawo -> sin_psi ≈ 0.45), silne naruszenie (dot ≈ -0.80)
    T2[110:130, 205:225] = 0.125 * (-0.25 * xx[110:130, 205:225] + 0.968 * yy[110:130, 205:225])
    valid2[110:130, 205:225] = True
    T2[110:130, 270:295] = 0.125 * (-0.80 * xx[110:130, 270:295] + 0.600 * yy[110:130, 270:295])
    valid2[110:130, 270:295] = True

    bg_foe = BackgroundFlowStats(valid=True, mu_dot=0.68, sigma_dot=0.25, p_viol=0.05, foe_unc_deg=11.0)
    cl_fixed = [{"cid": 1, "bbox": (410, 450, 220, 260)}, {"cid": 2, "bbox": (540, 590, 220, 260)}]
    cl_zone = [dict(c) for c in cl_fixed]
    filter_clusters_normal_flow(cl_fixed, T2, valid2, v_fwd, intr, adaptive_thresholds=False)
    filter_clusters_normal_flow(cl_zone, T2, valid2, v_fwd, intr, bg_stats=bg_foe, adaptive_thresholds=True)

    # Przy sztywnym marginesie -0.05 przekoszenie -0.25 blisko FOE daje viol_frac ~ 1.0;
    # Ze strefą niepewności FOE lokalny margines się poszerza i viol_frac spada wyraźnie poniżej 0.2,
    # podczas gdy prawdziwe silne naruszenie daleko od FOE (klaster B) zachowuje viol_frac > 0.95!
    assert cl_fixed[0]["nf_viol_frac"] > 0.90
    assert cl_zone[0]["nf_viol_frac"] < 0.20
    assert cl_zone[1]["nf_viol_frac"] > 0.95 and cl_zone[1]["is_imo"] is True


def test_adaptive_blur_and_post_m2_m3_consolidation():
    """Adaptacyjny blur dla krótkich okien + konsolidacja po M2 (bez dodawania komórek) + domknięcie/fill po M3."""
    from evimo2.detector import (
        adaptive_blur_radius,
        apply_cell_mask_to_events,
        consolidate_imo_clusters,
        refine_confirmed_mask,
    )

    assert adaptive_blur_radius(3, 0.040) == 3
    assert adaptive_blur_radius(3, 0.025) == 3
    assert adaptive_blur_radius(3, 0.020) == 2
    assert adaptive_blur_radius(3, 0.010) == 2
    assert adaptive_blur_radius(2, 0.010) == 2

    # Post-M2 konsolidacja fragmentów (luka 3 komórek -> dylatacja r=2 łączy, zero dodanych komórek!)
    grid = np.zeros((120, 160), dtype=np.int32)
    grid[20:23, 10:13] = 1
    grid[20:23, 16:19] = 2
    grid[80:83, 80:83] = 3
    new_lab, new_strong, new_resc = consolidate_imo_clusters(
        grid, strong_cids={1}, rescued_cids={2, 3}, merge_gap_cells=2
    )
    assert int(new_lab.max()) == 2
    assert int((new_lab == 1).sum()) == 18
    assert int((new_lab == 2).sum()) == 9
    assert int(new_lab[21, 14]) == 0  # luka nie została wypełniona przed M3
    assert new_strong == {1}          # OR
    assert new_resc == {2}            # AND (klaster 1 zawierał nie-ratowany składnik)

    # Post-M3 domknięcie i wypełnienie dziur wyłącznie dla potwierdzonych klastrów
    ring = np.zeros((120, 160), dtype=np.int32)
    ring[30:35, 30:35] = 1
    ring[31:34, 31:34] = 0
    ring[30, 32] = 0  # 1-komórkowa przerwa w krawędzi
    ring[80:83, 80:83] = 2  # niepotwierdzony klaster 2 -> musi zniknąć
    ref = refine_confirmed_mask(ring, confirmed_cids={1}, close_r=1, fill=True)
    assert int((ref == 1).sum()) == 25
    assert int((ref == 2).sum()) == 0

    xs = np.array([121.0, 129.0, 129.0, 325.0], dtype=np.float32)
    ys = np.array([121.0, 121.0, 129.0, 325.0], dtype=np.float32)
    pred, ev_cl = apply_cell_mask_to_events(xs, ys, ref)
    assert pred.tolist() == [True, True, True, False]
    assert ev_cl.tolist() == [1, 1, 1, 0]


def test_visual_inertial_zupt_constant_velocity_vs_true_rest():
    """Naprawa W1: hybrydowy Visual-Inertial ZUPT odróżnia stałą prędkość v=const (a=g, w=0) od prawdziwego spoczynku."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    tc, wlen = 1.0, 0.040
    # IMU dla obu scenariuszy jest IDENTYCZNE: w = 0, a = [0, 0, 9.81] (I zasada Newtona: brak przyspieszenia!)
    imu_ts = np.linspace(0.5, 1.5, 401)
    cal_w = np.zeros((len(imu_ts), 3), dtype=np.float64)
    raw_acc = np.tile([0.0, 0.0, 9.81], (len(imu_ts), 1))
    assert imu_is_stationary(imu_ts, cal_w, raw_acc, tc) is True

    # Scenariusz A: robot jedzie ze stałą prędkością v_cam = [0, -0.5, 0] + niezależny obiekt IMO lecący w przeciwną stronę
    xs_bg, ys_bg, te_bg = _synth_translating_events(np.array([0.0, -0.5, 0.0]), intr, wlen=wlen, tc=tc)
    xs_imo, ys_imo, te_imo = [], [], []
    for dt_t in np.linspace(-wlen / 2, wlen / 2, 24):
        uc, vc = 320.0, 240.0 - 450.0 * dt_t  # ruch w górę (-Y), przeciwny do tła (+Y)
        for dx in range(-24, 25, 2):
            xs_imo.append(uc + dx); ys_imo.append(vc); te_imo.append(tc + dt_t)
            xs_imo.append(uc + dx); ys_imo.append(vc + 6.0); te_imo.append(tc + dt_t)
    xs_a = np.concatenate([xs_bg, np.array(xs_imo, np.float32)])
    ys_a = np.concatenate([ys_bg, np.array(ys_imo, np.float32)])
    te_a = np.concatenate([te_bg, np.array(te_imo, np.float64)])
    pe_a = np.ones(len(xs_a), dtype=np.uint8)

    out_a = detect_imo_v2(
        xs_a, ys_a, te_a, tc, intr, wlen=wlen, tau=0.3,
        imu_ts=imu_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe_a,
    )
    # Bramka wizualna MUSI nadpisać IMU ZUPT i włączyć Moduł II!
    assert out_a["zupt_visual_override"] is True
    assert out_a["stationary"] is False
    assert out_a["foe"]["valid"] is True
    assert out_a["foe"]["border_tile_coverage"] >= 0.625
    ang = float(np.degrees(np.arccos(np.clip(np.dot(out_a["foe"]["v_dir"], [0.0, -1.0, 0.0]), -1.0, 1.0))))
    assert ang < 6.0
    # Tło z paralaksy zostało wycięte (FPR tła niskie), a prawdziwy IMO przeżył!
    n_bg = len(xs_bg)
    assert out_a["pred_v2"][:n_bg].mean() < 0.20
    assert out_a["pred_v2"][n_bg:].mean() > 0.60

    # Scenariusz B: prawdziwy spoczynek kamery + duży obiekt IMO w środku kadru (brak ruchu na obrzeżu)
    xs_b, ys_b, te_b = [], [], []
    for u0 in np.linspace(210, 430, 8):
        for v0 in np.linspace(140, 340, 6):
            for dt_t in np.linspace(-wlen / 2, wlen / 2, 20):
                uc, vc = u0 + 240.0 * dt_t, v0
                for off in (-6.0, 0.0, 6.0):
                    xs_b.append(uc); ys_b.append(vc + off); te_b.append(tc + dt_t)
    xs_b = np.array(xs_b, np.float32)
    ys_b = np.array(ys_b, np.float32)
    te_b = np.array(te_b, np.float64)
    pe_b = np.ones(len(xs_b), dtype=np.uint8)

    out_b = detect_imo_v2(
        xs_b, ys_b, te_b, tc, intr, wlen=wlen, tau=0.3,
        imu_ts=imu_ts, cal_w=cal_w, raw_acc=raw_acc, pe=pe_b,
    )
    # W prawdziwym spoczynku bramka ZUPT pozostaje aktywna (zero object hijacking!)
    assert out_b["zupt_visual_override"] is False
    assert out_b["stationary"] is True
    assert out_b["foe"]["valid"] is False


def test_translation_observability_gate_border_and_flat_flicker():
    """Naprawa W3: bramka obserwowalności odrzuca scentrowane IMO (niskie border_cov) i płaskie migotanie (niski grad T)."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    Hs, Ws = 240, 320
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")

    # 1. Czysta rotacja z dużym scentrowanym IMO (tło po derotacji ma T≈0 na brzegach, IMO zajmuje środek 50% kafelków)
    T_center = np.zeros((Hs, Ws), dtype=np.float32)
    V_center = np.zeros((Hs, Ws), dtype=bool)
    # Wnętrze kadru (x in [45..275], y in [42..198] w pół-rozdzielczości): brak zewnętrznego pierścienia brzegowego!
    T_center[42:198, 45:275] = 0.08 * xx[42:198, 45:275] - 10.0
    V_center[42:198, 45:275] = True
    f_center = estimate_foe_normal_flow(
        np.zeros(1), np.zeros(1), np.zeros(1), 1.0, intr, time_surface=(T_center, V_center)
    )
    assert f_center["tile_coverage"] >= 0.45
    assert f_center["border_tile_coverage"] < 0.35
    assert f_center["valid"] is False
    assert visual_motion_overrides_zupt(f_center) is False

    # 2. Płaskie globalne migotanie / niemal nieruchoma kamera (pokrywa cały kadr, ale mediana ||grad T|| = 0.014 < 0.015)
    T_flat = 0.014 * xx - 2.2
    V_flat = np.ones((Hs, Ws), dtype=bool)
    f_flat = estimate_foe_normal_flow(
        np.zeros(1), np.zeros(1), np.zeros(1), 1.0, intr, time_surface=(T_flat, V_flat)
    )
    assert f_flat["tile_coverage"] > 0.90
    assert f_flat["border_tile_coverage"] > 0.90
    assert 0.0125 < f_flat["median_grad_t"] < 0.015
    assert f_flat["valid"] is False


def test_glrt_zupt_detects_3d_tilt_and_ignores_gravity_bias():
    """SOTA #1 (Skog et al. IEEE TBME 2010): 3D GLRT MV+ARE jest niezmienniczy na bias g i wykrywa czysty przechył 3D."""
    imu_ts = np.linspace(0.0, 2.0, 1001)
    cal_w = np.zeros((len(imu_ts), 3), dtype=np.float64)

    # 1. Spoczynek z realistycznym stałym biasem akcelerometru (+0.12 m/s^2 -> ||a|| = 9.93 vs 9.807)
    raw_acc_biased = np.tile([0.05, -0.04, 9.93], (len(imu_ts), 1))
    assert imu_is_stationary(imu_ts, cal_w, raw_acc_biased, tc=1.0) is True

    # 2. Czysty powolny przechył 3D przy stałej normie ||a_k|| == g (std(||a||) == 0, ale 3D wariancja wektora a_k > 0!)
    # Przypadek: powolna zmiana kierunku wektora g o 4 stopnie w 200 ms przy zerowym żyro (lub małym żyro < 0.10 rad/s)
    theta = np.deg2rad(6.0) * np.sin(2.0 * np.pi * 2.5 * imu_ts)
    raw_acc_tilt = np.column_stack([
        9.81 * np.sin(theta),
        np.zeros_like(theta),
        9.81 * np.cos(theta),
    ])
    # Skalarna norma ||a_k|| jest dokładnie stała (= 9.81), ale 3D GLRT MV wykrywa ruch wektora przyspieszenia!
    assert np.std(np.linalg.norm(raw_acc_tilt, axis=1)) < 1e-12
    assert imu_is_stationary(imu_ts, cal_w, raw_acc_tilt, tc=1.0) is False


def test_benosman_3x3_ols_plane_and_r2():
    """SOTA #2 (Benosman et al. IEEE TNNLS 2014): zamknięty OLS 3x3 i bezpierwiastkowy test R^2."""
    from evimo2.epipolar import _extract_nf_samples

    Hs, Ws = 60, 80
    yy, xx = np.meshgrid(np.arange(Hs, dtype=np.float32), np.arange(Ws, dtype=np.float32), indexing="ij")
    # Dokładna płaszczyzna T(x, y) = 0.06 * x - 0.08 * y + 1.0 -> ||grad T|| = 0.10, R^2 = 1.0
    T = 0.06 * xx - 0.08 * yy + 1.0
    valid = np.ones((Hs, Ws), dtype=bool)
    res = _extract_nf_samples(
        T, valid, stride=4, min_grad_t=0.01, use_benosman_plane=True, min_plane_r2=0.99
    )
    assert res is not None
    _, _, nx, ny, gnorm = res
    assert len(nx) > 50
    # Kierunek normal flow n = grad T / ||grad T|| = [0.6, -0.8] i norma = 0.10 z dokładnością numeryczną!
    assert np.max(np.abs(nx - 0.6)) < 1e-4
    assert np.max(np.abs(ny - (-0.8))) < 1e-4
    assert np.max(np.abs(gnorm - 0.10)) < 1e-4

    # Płaszczyzna z dużym szumem (niskie R^2) musi zostać odrzucona przez min_plane_r2=0.80
    rng = np.random.default_rng(42)
    T_noisy = T + rng.normal(0.0, 0.35, size=T.shape).astype(np.float32)
    res_n = _extract_nf_samples(
        T_noisy, valid, stride=4, min_grad_t=0.01, use_benosman_plane=True, min_plane_r2=0.80
    )
    n_noisy = 0 if res_n is None else len(res_n[2])
    assert n_noisy < 0.25 * len(nx)


def test_yuan_max_margin_l2_svm_foe():
    """SOTA #3 (Yuan et al. ICCV 2025): Primal L2-SVM 3x3 Newton maksymalizujący margines cheiralności."""
    intr = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    # Test zarówno ruchu wprzód (+Z), jak i ruchu bocznego (-Y) — solver L2-SVM musi odzyskać FOE z błędem < 1.5°
    for v_true in (np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])):
        xs, ys, te = _synth_translating_events(v_true * 0.5, intr, wlen=0.040, tc=1.0)
        est = estimate_foe_normal_flow(
            xs, ys, te, 1.0, intr, wlen=0.040, use_max_margin_svm=True, use_benosman_plane=True
        )
        assert est["valid"] is True
        ang = float(np.degrees(np.arccos(np.clip(np.dot(est["v_dir"], v_true), -1.0, 1.0))))
        assert ang < 1.5

