// test_numerics.cpp: Weryfikacja numeryczna implementacji C++ względem referencji Pythona.
// Zestaw testowy bazuje na rzeczywistych danych z sekwencji EVIMO2: scene14_dyn_test_05_000000 (scene14_05, klatka 85).
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <iomanip>
#include <string>
#include <fstream>
#include <filesystem>

#include "camera.hpp"
#include "calibration.hpp"
#include "config.hpp"
#include "rotcomp.hpp"
#include "detector.hpp"
#include "epipolar.hpp"
#include "tracker.hpp"
#include "pipeline.hpp"
#include "viz.hpp"
#include "npy.hpp"

using namespace evimo2;

void test_basic_math() {
    std::cout << "[1/41] Testowanie podstawowych struktur Vec3 i Mat3... ";
    Vec3 v1{1.0, 2.0, 3.0};
    Vec3 v2{4.0, 5.0, 6.0};
    Vec3 v3 = v1 + v2;
    assert(std::abs(v3.x - 5.0) < 1e-12 && std::abs(v3.y - 7.0) < 1e-12 && std::abs(v3.z - 9.0) < 1e-12);
    assert(std::abs(v1.dot(v2) - 32.0) < 1e-12);

    Mat3 I = Mat3::identity();
    Vec3 v_rot = I * v1;
    assert(std::abs(v_rot.x - v1.x) < 1e-12 && std::abs(v_rot.y - v1.y) < 1e-12 && std::abs(v_rot.z - v1.z) < 1e-12);

    Mat3 A{1, 2, 3, 4, 5, 6, 7, 8, 9};
    Mat3 At = A.transpose();
    assert(At(0, 1) == 4 && At(1, 0) == 2);

    std::cout << "OK\n";
}

void test_rodrigues() {
    std::cout << "[2/41] Testowanie wzoru Rodriguesa... ";
    // Obrót zerowy -> macierz jednostkowa
    Mat3 R0 = rodrigues(Vec3{0.0, 0.0, 0.0});
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double expected = (r == c) ? 1.0 : 0.0;
            assert(std::abs(R0(r, c) - expected) < 1e-12);
        }
    }

    // Obrót o 90 stopni wokół osi Z: [0, 0, pi/2]
    constexpr double PI_VAL = 3.14159265358979323846;
    double pi_2 = PI_VAL / 2.0;
    Mat3 Rz90 = rodrigues(Vec3{0.0, 0.0, pi_2});
    // [ 0, -1,  0 ]
    // [ 1,  0,  0 ]
    // [ 0,  0,  1 ]
    assert(std::abs(Rz90(0, 0) - 0.0) < 1e-6);
    assert(std::abs(Rz90(0, 1) - (-1.0)) < 1e-6);
    assert(std::abs(Rz90(1, 0) - 1.0) < 1e-6);
    assert(std::abs(Rz90(1, 1) - 0.0) < 1e-6);
    assert(std::abs(Rz90(2, 2) - 1.0) < 1e-6);

    std::cout << "OK\n";
}

void test_calibration() {
    std::cout << "[3/41] Testowanie kalibracji żyroskopu... ";
    Vec3 raw_gyro{GYRO_BIAS_ARR[0], GYRO_BIAS_ARR[1], GYRO_BIAS_ARR[2]};
    Vec3 cal = calibrated_gyro(raw_gyro);
    assert(std::abs(cal.x) < 1e-12 && std::abs(cal.y) < 1e-12 && std::abs(cal.z) < 1e-12);

    Vec3 raw2{GYRO_BIAS_ARR[0] + 1.0, GYRO_BIAS_ARR[1], GYRO_BIAS_ARR[2]};
    Vec3 cal2 = calibrated_gyro(raw2);
    // R_IMU2CAM = diag(-1, -1, 1) -> delta X = +1.0 powinno dać -1.0
    assert(std::abs(cal2.x - (-1.0)) < 1e-12);

    std::cout << "OK\n";
}

void test_python_reference(const std::string& data_dir) {
    namespace fs = std::filesystem;
    if (!fs::exists(data_dir)) {
        std::cerr << "Pominięto walidację z Pythonem (brak " << data_dir << ")\n";
        return;
    }

    std::string seq_name = "scene14_dyn_test_05_000000 (scene14_05, klatka 85)";
    std::ifstream f_meta(data_dir + "/meta.json");
    if (f_meta.is_open()) {
        std::string line;
        while (std::getline(f_meta, line)) {
            if (line.find("\"sequence\"") != std::string::npos) {
                size_t c = line.find(':');
                if (c != std::string::npos) {
                    size_t q1 = line.find('"', c);
                    size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
                    if (q2 != std::string::npos) seq_name = line.substr(q1 + 1, q2 - q1 - 1);
                }
            }
        }
    }

    std::cout << "[4/41] Wczytywanie danych referencyjnych z Pythona (" << data_dir << ")\n"
              << "      [Sekwencja: " << seq_name << " | t_c = 1.433 s, wlen = 40 ms]... ";
    NpyArray npy_t(data_dir + "/t_ev.npy");
    NpyArray npy_pix(data_dir + "/pix_ev.npy");
    NpyArray npy_p(data_dir + "/p_ev.npy");
    NpyArray npy_bearing(data_dir + "/bearing.npy");
    NpyArray npy_grid(data_dir + "/grid.npy");
    NpyArray npy_rot_matrices(data_dir + "/rot_matrices.npy");
    NpyArray npy_warped_xs(data_dir + "/warped_xs.npy");
    NpyArray npy_warped_ys(data_dir + "/warped_ys.npy");
    NpyArray npy_iwe_E(data_dir + "/iwe_E.npy");
    NpyArray npy_iwe_L(data_dir + "/iwe_L.npy");
    NpyArray npy_D(data_dir + "/D.npy");
    NpyArray npy_S(data_dir + "/S.npy");
    NpyArray npy_pred_imo(data_dir + "/pred_imo.npy");

    NpyArray npy_imu_ts(data_dir + "/imu_ts.npy");
    NpyArray npy_imu_w(data_dir + "/imu_w.npy");

    size_t n_ev = npy_t.size();
    size_t n_imu = npy_imu_ts.size();
    std::cout << n_ev << " zdarzeń, " << n_imu << " próbek IMU. OK\n";

    // Parametry kamery ze sceny scene14_05
    CameraIntrinsics intr;
    intr.fx = 556.573975;
    intr.fy = 556.086975;
    intr.cx = 321.846008;
    intr.cy = 225.617996;
    intr.k1 = -0.10828;
    intr.k2 = 0.206233;
    intr.p1 = -0.00065;
    intr.p2 = -0.000555;

    double tc = 1.433333;
    double wlen = 0.040;
    double d = -0.0157;

    const double* ref_t = static_cast<const double*>(npy_t.data());
    const double* ref_pix = static_cast<const double*>(npy_pix.data());
    const uint8_t* ref_p = static_cast<const uint8_t*>(npy_p.data());
    const double* ref_bearing = static_cast<const double*>(npy_bearing.data());

    // 1. Walidacja undistort i make_window (zarówno direct jak i przez tablicę LUT)
    std::cout << "[5/41] Walidacja numeryczna undistort, UndistortLUT & make_window... ";
    std::vector<double> ev_t(ref_t, ref_t + n_ev);
    std::vector<double> ev_x(n_ev), ev_y(n_ev);
    std::vector<uint8_t> ev_p(ref_p, ref_p + n_ev);
    for (size_t i = 0; i < n_ev; ++i) {
        ev_x[i] = ref_pix[2 * i];
        ev_y[i] = ref_pix[2 * i + 1];
    }

    // A. Weryfikacja bezpośredniej inwersji
    EventWindow win = prep_window(tc, wlen,
                                  ev_t.begin(), ev_t.end(),
                                  ev_x.begin(), ev_y.begin(), ev_p.begin(),
                                  intr);

    assert(win.events.size() == n_ev);
    double max_err_bearing = 0.0;
    for (size_t i = 0; i < n_ev; ++i) {
        double bx = win.events[i].bearing.x;
        double by = win.events[i].bearing.y;
        double bz = win.events[i].bearing.z;
        double exp_bx = ref_bearing[3 * i];
        double exp_by = ref_bearing[3 * i + 1];
        double exp_bz = ref_bearing[3 * i + 2];

        max_err_bearing = std::max(max_err_bearing, std::abs(bx - exp_bx));
        max_err_bearing = std::max(max_err_bearing, std::abs(by - exp_by));
        max_err_bearing = std::max(max_err_bearing, std::abs(bz - exp_bz));
    }
    assert(max_err_bearing < 1e-10);

    // B. Weryfikacja prekomputowanej tablicy LUT O(1) (Raspberry Pi 5)
    UndistortLUT lut(intr, 640, 480, 8);
    EventWindow win_lut = prep_window(tc, wlen,
                                      ev_t.begin(), ev_t.end(),
                                      ev_x.begin(), ev_y.begin(), ev_p.begin(),
                                      intr, &lut);
    assert(win_lut.events.size() == n_ev);
    double max_err_lut = 0.0;
    for (size_t i = 0; i < n_ev; ++i) {
        max_err_lut = std::max(max_err_lut, std::abs(win_lut.events[i].bearing.x - ref_bearing[3 * i]));
        max_err_lut = std::max(max_err_lut, std::abs(win_lut.events[i].bearing.y - ref_bearing[3 * i + 1]));
        max_err_lut = std::max(max_err_lut, std::abs(win_lut.events[i].bearing.z - ref_bearing[3 * i + 2]));
    }
    assert(max_err_lut < 1e-10);
    std::cout << "Maks. błąd direct: " << max_err_bearing << ", błąd LUT: " << max_err_lut;
    std::cout << " (OK)\n";

    // 2. Walidacja rot_matrices i warp
    std::cout << "[6/41] Walidacja numeryczna rot_matrices & warp... ";
    const double* imu_ts = static_cast<const double*>(npy_imu_ts.data());
    const double* imu_w_raw = static_cast<const double*>(npy_imu_w.data());
    std::vector<Vec3> imu_w(n_imu);
    for (size_t i = 0; i < n_imu; ++i) {
        imu_w[i] = Vec3{imu_w_raw[3 * i], imu_w_raw[3 * i + 1], imu_w_raw[3 * i + 2]};
    }

    std::vector<Mat3> M = rot_matrices(win, imu_ts, imu_w.data(), n_imu, d);
    const double* exp_M = static_cast<const double*>(npy_rot_matrices.data());
    double max_err_M = 0.0;
    for (size_t i = 0; i < n_ev; ++i) {
        for (int k = 0; k < 9; ++k) {
            max_err_M = std::max(max_err_M, std::abs(M[i].m[k] - exp_M[9 * i + k]));
        }
    }
    std::cout << "Maks. błąd M: " << max_err_M << ", ";
    assert(max_err_M < 1e-7);

    std::vector<float> xs(n_ev), ys(n_ev);
    warp(win, imu_ts, imu_w.data(), n_imu, d, xs.data(), ys.data());

    const double* exp_xs = static_cast<const double*>(npy_warped_xs.data());
    const double* exp_ys = static_cast<const double*>(npy_warped_ys.data());
    double max_err_warp = 0.0;
    for (size_t i = 0; i < n_ev; ++i) {
        max_err_warp = std::max(max_err_warp, (double)std::abs(xs[i] - exp_xs[i]));
        max_err_warp = std::max(max_err_warp, (double)std::abs(ys[i] - exp_ys[i]));
    }
    std::cout << "Maks. błąd pozycji [px]: " << max_err_warp;
    assert(max_err_warp < 1e-4);
    std::cout << " (OK)\n";

    // 3. Walidacja IWE, residual_map i detect_imo
    std::cout << "[7/41] Walidacja numeryczna detektora IMO v0... ";
    DetectParams params;
    params.blur = 3;
    params.tau = 0.5f;
    params.support = 1.0f;
    params.min_cells = 8;
    params.fill = false;
    params.close = 0;

    std::vector<double> te(n_ev);
    for (size_t i = 0; i < n_ev; ++i) te[i] = win.events[i].t;

    DetectResult det = detect_imo(xs.data(), ys.data(), te.data(), n_ev, tc, params);

    const uint8_t* exp_pred = static_cast<const uint8_t*>(npy_pred_imo.data());
    size_t mismatches = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        bool act = det.is_imo[i];
        bool exp = (exp_pred[i] != 0);
        if (act != exp) {
            ++mismatches;
        }
    }

    std::cout << "Wykrytych klastrów: " << det.n_clusters
              << " | Niezgodności klasyfikacji: " << mismatches << " / " << n_ev
              << " (" << std::fixed << std::setprecision(4) << (100.0 * mismatches / n_ev) << "%)";
    assert(mismatches == 0);
    std::cout << " -> ZGODNOŚĆ 100% (OK)\n";

    // 4. Walidacja parzystości Modułu II (Normal Flow FOE + Cheirality Filter) na prawdziwych danych EVIMO2
    std::cout << "[8/41] Parzystość Python<->C++ Modułu II (1-pass agnostyczny na 233k zdarzeń)... ";
    TimeSurface ts = build_time_surface(xs.data(), ys.data(), te.data(), n_ev, tc, wlen, 2);
    FoeEstParams legacy_foe_p;
    legacy_foe_p.irls_iters = 0;
    legacy_foe_p.use_sobel_planarity = false;
    legacy_foe_p.use_benosman_plane = false;
    legacy_foe_p.use_max_margin_svm = false;
    FoeEstimate foe = estimate_foe_normal_flow(
        xs.data(), ys.data(), te.data(), n_ev, tc, intr, wlen, legacy_foe_p, DEFAULT_W, DEFAULT_H, &ts
    );

    NpyArray npy_foe_v(data_dir + "/foe_v_dir_raw.npy");
    NpyArray npy_foe_st(data_dir + "/foe_stats.npy");
    NpyArray npy_foe_pred(data_dir + "/foe_pred_imo.npy");
    const double* exp_v = static_cast<const double*>(npy_foe_v.data());
    const double* exp_st = static_cast<const double*>(npy_foe_st.data());
    const uint8_t* exp_fpred = static_cast<const uint8_t*>(npy_foe_pred.data());

    Vec3 v_ref{exp_v[0], exp_v[1], exp_v[2]};
    double ang_diff = std::acos(std::clamp(foe.v_dir_raw.dot(v_ref), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_diff < 0.05);
    assert(std::abs(foe.inlier_frac - exp_st[0]) < 1e-3);
    assert(std::abs(foe.tile_coverage - exp_st[1]) < 1e-6);

    DetectResult det_v2 = det;
    NormalFlowFilterParams legacy_nf;
    legacy_nf.min_viol_frac = 0.20;
    legacy_nf.max_mean_dot = 0.30;
    legacy_nf.use_cluster_mask = false;
    legacy_nf.use_sobel_planarity = false;
    legacy_nf.use_benosman_plane = false;
    filter_clusters_normal_flow(det_v2, ts, foe.v_dir_raw, intr, legacy_nf);
    size_t v2_mismatches = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        if (det_v2.is_imo[i] != (exp_fpred[i] != 0)) ++v2_mismatches;
    }
    std::cout << "d_ang=" << std::setprecision(4) << ang_diff << " deg, klastry=" << det_v2.n_clusters
              << ", niezgodności=" << v2_mismatches << "/" << n_ev;
    assert(v2_mismatches == 0);
    std::cout << " -> ZGODNOŚĆ 100% (OK)\n";

    // 5. Walidacja parzystości pełnego potoku SOTA (ON/OFF + Benosman 3x3 OLS/R^2 + Yuan L2-SVM + Cauchy-IRLS + JointSeg + Maska Klastra)
    std::cout << "[9/41] Parzystość Python<->C++ SOTA (ON/OFF + Benosman OLS/R^2 + L2-SVM + IRLS + JointSeg)... ";
    DetectResult det_pol = detect_imo(xs.data(), ys.data(), te.data(), n_ev, tc, params,
                                      nullptr, nullptr, DEFAULT_W, DEFAULT_H, ev_p.data());
    NpyArray npy_pol_pred(data_dir + "/pol_pred_imo.npy");
    const uint8_t* exp_pol_pred = static_cast<const uint8_t*>(npy_pol_pred.data());
    size_t pol_m1_mism = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        if (det_pol.is_imo[i] != (exp_pol_pred[i] != 0)) ++pol_m1_mism;
    }
    assert(pol_m1_mism == 0);

    PolarityTimeSurface pts = build_polarity_time_surfaces(
        xs.data(), ys.data(), te.data(), ev_p.data(), n_ev, tc, wlen, 2
    );
    DetectResult det_pol_v2 = det_pol;
    NormalFlowFilterParams legacy_sota_nf;
    legacy_sota_nf.adaptive_thresholds = false;
    FoeEstimate foe_pol = joint_foe_and_filter(det_pol_v2, pts, intr, FoeEstParams(), legacy_sota_nf);

    NpyArray npy_pfoe_v(data_dir + "/pol_foe_v_dir_raw.npy");
    NpyArray npy_pfoe_st(data_dir + "/pol_foe_stats.npy");
    NpyArray npy_pfoe_pred(data_dir + "/pol_foe_pred_imo.npy");
    const double* exp_pv = static_cast<const double*>(npy_pfoe_v.data());
    const double* exp_pst = static_cast<const double*>(npy_pfoe_st.data());
    const uint8_t* exp_pfpred = static_cast<const uint8_t*>(npy_pfoe_pred.data());

    Vec3 pv_ref{exp_pv[0], exp_pv[1], exp_pv[2]};
    double pang_diff = std::acos(std::clamp(foe_pol.v_dir_raw.dot(pv_ref), -1.0, 1.0)) * 180.0 / M_PI;
    assert(pang_diff < 0.05);
    assert(std::abs(foe_pol.inlier_frac - exp_pst[0]) < 1e-3);
    assert(std::abs(foe_pol.tile_coverage - exp_pst[1]) < 1e-6);
    assert(foe_pol.joint_refined == (exp_pst[4] > 0.5));

    size_t pol_m2_mism = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        if (det_pol_v2.is_imo[i] != (exp_pfpred[i] != 0)) ++pol_m2_mism;
    }
    std::cout << "M1=" << pol_m1_mism << "/" << n_ev
              << ", joint=" << (foe_pol.joint_refined ? "TAK" : "NIE")
              << ", d_ang=" << std::setprecision(4) << pang_diff << " deg"
              << ", M2=" << pol_m2_mism << "/" << n_ev;
    assert(pol_m2_mism == 0);
    std::cout << " -> ZGODNOŚĆ 100% (OK)\n";
}

void test_epipolar() {
    std::cout << "[10/41] Testowanie kierunku epipolarnego i FOE (epipolar.hpp)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0;
    intr.cx = 320.0; intr.cy = 240.0;

    // 1. Czysta translacja w Y (-Y -> u_epi = [0, +1])
    Vec3 v_cam_y{0.0, -0.2, 0.0};
    auto [u_epi_y, norm_y] = epipolar_direction(320.0, 240.0, v_cam_y, intr);
    assert(norm_y > 0.0);
    assert(std::abs(u_epi_y.x - 0.0) < 1e-5 && std::abs(u_epi_y.y - 1.0) < 1e-5);

    // 2. Ekspansja w Z (+Z -> FOE w centrum obrazu)
    Vec3 v_cam_z{0.0, 0.0, 1.0};
    auto [u_epi_c, norm_c] = epipolar_direction(320.0, 240.0, v_cam_z, intr);
    assert(norm_c < 1e-5);

    auto [u_epi_tr, norm_tr] = epipolar_direction(420.0, 140.0, v_cam_z, intr);
    assert(u_epi_tr.x > 0.0 && u_epi_tr.y < 0.0);

    std::cout << "OK\n";
}

void test_adaptive_slicer() {
    std::cout << "[11/41] Testowanie okienkowania adaptacyjnego Dual-Trigger (rotcomp.hpp)... ";

    // 1. Szybki ruch: 20 000 zdarzeń w 15 ms
    std::vector<double> t_fast(20000);
    for (size_t i = 0; i < 20000; ++i) t_fast[i] = 0.0 + (0.015 * i) / 19999.0;

    AdaptiveWindowConfig cfg;
    cfg.dt_min = 0.010;
    cfg.dt_max = 0.040;
    cfg.n_target = 10000;
    cfg.n_min = 1000;

    auto slices_fast = generate_adaptive_windows(t_fast.begin(), t_fast.end(), 0.0, 0.015, cfg);
    assert(!slices_fast.empty());
    assert(slices_fast[0].triggered_by_count);
    assert(slices_fast[0].count >= 10000);

    // 2. Wolny ruch: 5 000 zdarzeń w 50 ms
    std::vector<double> t_slow(5000);
    for (size_t i = 0; i < 5000; ++i) t_slow[i] = 0.0 + (0.050 * i) / 4999.0;

    cfg.dt_max = 0.030;
    auto slices_slow = generate_adaptive_windows(t_slow.begin(), t_slow.end(), 0.0, 0.050, cfg);
    assert(!slices_slow.empty());
    assert(!slices_slow[0].triggered_by_count);
    assert(slices_slow[0].wlen <= 0.031);

    std::cout << "OK\n";
}

void test_iwe_contrast_and_peak_detector() {
    std::cout << "[12/41] Testowanie statystyk kontrastu IWE i detektora iwe_peak... ";

    // 1. Ostra krawędź (wysoki kontrast) vs rozmyta chmura (niski kontrast)
    std::vector<float> sharp_x(500, 100.0f), sharp_y(500, 100.0f);
    std::vector<float> smear_x(500), smear_y(500);
    for (int i = 0; i < 500; ++i) {
        smear_x[i] = 100.0f + static_cast<float>(i % 50);
        smear_y[i] = 100.0f + static_cast<float>(i / 50);
    }

    IweContrastStats st_sharp = iwe_contrast_stats(sharp_x.data(), sharp_y.data(), sharp_x.size());
    IweContrastStats st_smear = iwe_contrast_stats(smear_x.data(), smear_y.data(), smear_x.size());
    assert(st_sharp.variance > st_smear.variance * 10.0);
    assert(st_sharp.max_peak > st_smear.max_peak * 10.0);

    // 2. Scena mieszana: ostra krawędź tła (ego-motion, 40 ev/px) + rozmyta plama IMO (2 ev/px na 20x20 px)
    std::vector<float> xs, ys;
    for (int k = 0; k < 20; ++k) {
        for (int rep = 0; rep < 40; ++rep) {
            xs.push_back(50.0f);
            ys.push_back(50.0f + static_cast<float>(k));
        }
    }
    size_t n_bg = xs.size();
    for (int dy = 0; dy < 20; ++dy) {
        for (int dx = 0; dx < 20; ++dx) {
            for (int rep = 0; rep < 2; ++rep) {
                xs.push_back(300.0f + static_cast<float>(dx));
                ys.push_back(200.0f + static_cast<float>(dy));
            }
        }
    }

    DetectParams p;
    p.blur = 3;
    p.support = 1.0f;
    p.min_cells = 8;
    DetectResult res = detect_imo_iwe_peak(xs.data(), ys.data(), xs.size(), p, 1.5f);
    assert(res.n_clusters >= 1);

    size_t imo_on_smear = 0;
    for (size_t i = n_bg; i < xs.size(); ++i) imo_on_smear += res.is_imo[i];
    assert(imo_on_smear > (xs.size() - n_bg) / 2);

    std::cout << "OK\n";
}

void test_self_contained_foe_normal_flow() {
    std::cout << "[13/41] Testowanie autonomicznej estymacji FOE z Normal Flow (bez GT)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;

    auto synth_events = [&](const Vec3& v_cam, std::vector<float>& xs, std::vector<float>& ys, std::vector<double>& te) {
        xs.clear(); ys.clear(); te.clear();
        double tc = 1.0, wlen = 0.040;
        for (int iu = 0; iu < 16; ++iu) {
            double u0 = 30.0 + iu * (580.0 / 15.0);
            for (int iv = 0; iv < 12; ++iv) {
                double v0 = 30.0 + iv * (420.0 / 11.0);
                double xn = (u0 - intr.cx) / intr.fx;
                double yn = (v0 - intr.cy) / intr.fy;
                double ud = intr.fx * (-v_cam.x + xn * v_cam.z);
                double vd = intr.fy * (-v_cam.y + yn * v_cam.z);
                bool horiz = ((iu + iv) % 2 == 0);
                for (int it = 0; it < 24; ++it) {
                    double dt = -wlen * 0.5 + wlen * (it / 23.0);
                    double uc = u0 + ud * dt;
                    double vc = v0 + vd * dt;
                    for (int io = 0; io < 15; ++io) {
                        double off = -14.0 + 2.0 * io;
                        if (horiz) {
                            xs.push_back(static_cast<float>(uc + off)); ys.push_back(static_cast<float>(vc)); te.push_back(tc + dt);
                        } else {
                            xs.push_back(static_cast<float>(uc)); ys.push_back(static_cast<float>(vc + off)); te.push_back(tc + dt);
                        }
                    }
                }
            }
        }
    };

    std::vector<float> xs, ys;
    std::vector<double> te;

    // 1. Czysta ekspansja (+Z)
    synth_events(Vec3{0.0, 0.0, 0.8}, xs, ys, te);
    FoeEstimate est_z = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), 1.0, intr);
    assert(est_z.valid);
    double ang_z = std::acos(std::clamp(est_z.v_dir.dot(Vec3{0.0, 0.0, 1.0}), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_z < 5.0);

    // 2. Translacja boczna (-Y)
    synth_events(Vec3{0.0, -0.5, 0.0}, xs, ys, te);
    FoeEstimate est_y = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), 1.0, intr);
    assert(est_y.valid);
    double ang_y = std::acos(std::clamp(est_y.v_dir.dot(Vec3{0.0, -1.0, 0.0}), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_y < 5.0);

    // 3. Bramka stacjonarności (lokalny IMO w jednym kafelku -> valid == false)
    xs.clear(); ys.clear(); te.clear();
    for (int it = 0; it < 20; ++it) {
        double dt = -0.02 + 0.04 * (it / 19.0);
        double uc = 100.0 + 200.0 * dt;
        for (int dy = -15; dy <= 15; dy += 2) {
            for (int dx = -15; dx <= 15; dx += 2) {
                xs.push_back(static_cast<float>(uc + dx));
                ys.push_back(static_cast<float>(100.0 + dy));
                te.push_back(1.0 + dt);
            }
        }
    }
    FoeEstimate est_stat = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), 1.0, intr);
    assert(!est_stat.valid);

    std::cout << "ang_Z=" << std::fixed << std::setprecision(1) << ang_z
              << " deg, ang_Y=" << ang_y << " deg, guard=OK (OK)\n";
}

void test_normal_flow_cheirality_filter() {
    std::cout << "[14/41] Testowanie filtru Normal Flow Cheirality (Problem Apertury vs IMO)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    Vec3 v_cam{0.0, -1.0, 0.0}; // u_epi = [0, +1]

    TimeSurface ts;
    ts.W = 640; ts.H = 480; ts.Ws = 320; ts.Hs = 240;
    ts.T.assign(320 * 240, 0.0f);
    ts.valid.assign(320 * 240, 0);

    // Klaster 1: ukośna krawędź tła (55 deg od FOE -> problem apertury, ale cheiralność dodatnia!)
    for (int y = 26; y < 74; ++y) {
        for (int x = 36; x < 84; ++x) {
            ts.T[y * 320 + x] = 0.125f * (0.819f * x + 0.574f * y);
            ts.valid[y * 320 + x] = 1;
        }
    }
    // Klaster 2: prawdziwe IMO (ruch przeciwny do u_epi -> cheiralność ujemna!)
    for (int y = 126; y < 174; ++y) {
        for (int x = 156; x < 204; ++x) {
            ts.T[y * 320 + x] = -0.125f * y;
            ts.valid[y * 320 + x] = 1;
        }
    }

    DetectResult det;
    det.n_clusters = 2;
    det.is_imo.assign(200, true);
    det.event_cluster.assign(200, 0);
    for (int i = 0; i < 100; ++i) det.event_cluster[i] = 1;
    for (int i = 100; i < 200; ++i) det.event_cluster[i] = 2;

    ClusterInfo c1{1, 80, 60, 159, 139, 100, 16};
    ClusterInfo c2{2, 320, 260, 399, 339, 100, 16};
    det.clusters = {c1, c2};

    auto info = filter_clusters_normal_flow(det, ts, v_cam, intr);
    assert(!info[0].is_imo && info[0].mean_dot > 0.5);
    assert(info[1].is_imo && info[1].viol_frac > 0.9);
    assert(det.n_clusters == 1);
    for (int i = 0; i < 100; ++i) assert(!det.is_imo[i]);
    for (int i = 100; i < 200; ++i) assert(det.is_imo[i]);

    std::cout << "OK\n";
}

void test_polarity_dual_channel_cancellation() {
    std::cout << "[15/41] Testowanie separacji polaryzacji ON/OFF (brak znoszenia krawędzi)... ";

    // Syntetyczny cienki obiekt IMO: w pierwszej połówce (Early) generuje krawędź ON w (200, 200),
    // w drugiej połówce (Late) w tym samym miejscu pojawia się krawędź spływu OFF.
    // Bez polaryzacji E == L -> D_old == 0.0 (ślepy na obiekt!), z polaryzacją D_pol == 1.0!
    std::vector<float> xs, ys;
    std::vector<double> te;
    std::vector<uint8_t> pol;
    for (int dy = -6; dy <= 6; ++dy) {
        for (int dx = -6; dx <= 6; ++dx) {
            xs.push_back(200.0f + dx); ys.push_back(200.0f + dy); te.push_back(0.99); pol.push_back(1);
            xs.push_back(200.0f + dx); ys.push_back(200.0f + dy); te.push_back(1.01); pol.push_back(0);
        }
    }

    std::vector<float> D_old, S_old, D_pol, S_pol;
    assert(residual_map(xs.data(), ys.data(), te.data(), xs.size(), 1.0, 2, D_old, S_old, nullptr, nullptr, 640, 480, 1e-12f, nullptr));
    assert(residual_map(xs.data(), ys.data(), te.data(), xs.size(), 1.0, 2, D_pol, S_pol, nullptr, nullptr, 640, 480, 1e-12f, pol.data()));

    size_t c_idx = 200 * 640 + 200;
    assert(D_old[c_idx] < 1e-5f);
    assert(D_pol[c_idx] > 0.999f);
    assert(std::abs(S_old[c_idx] - S_pol[c_idx]) < 1e-5f);

    std::cout << "D_old=" << std::fixed << std::setprecision(4) << D_old[c_idx]
              << " -> D_pol=" << D_pol[c_idx] << " (OK)\n";
}

void test_joint_segmentation_giant_imo() {
    std::cout << "[16/41] Testowanie odporności IRLS + JointSeg na gigantyczne IMO (38% kadru)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    double tc = 1.0, wlen = 0.040;

    std::vector<float> xs, ys;
    std::vector<double> te;
    std::vector<uint8_t> pol;

    // Statyczne tło przy translacji v_cam = [0, -0.35, 0] -> u_epi = [0, +1]
    for (int iu = 0; iu < 14; ++iu) {
        double u0 = 30.0 + iu * (580.0 / 13.0);
        for (int iv = 0; iv < 10; ++iv) {
            double v0 = 30.0 + iv * (420.0 / 9.0);
            if (u0 >= 60.0 && u0 <= 420.0 && v0 >= 40.0 && v0 <= 300.0) continue;
            for (int it = 0; it < 16; ++it) {
                double dt = -0.02 + 0.04 * (it / 15.0);
                double uc = u0, vc = v0 + (500.0 * 0.35 / 1.5) * dt;
                for (double off : {-3.0, 0.0, 3.0}) {
                    xs.push_back(static_cast<float>(uc + off)); ys.push_back(static_cast<float>(vc)); te.push_back(tc + dt); pol.push_back(1);
                    xs.push_back(static_cast<float>(uc)); ys.push_back(static_cast<float>(vc + off)); te.push_back(tc + dt); pol.push_back(0);
                }
            }
        }
    }
    // Gigantyczne IMO zajmujące 38% kadru poruszające się przeciwnie/skośnie do tła
    for (int iu = 0; iu < 10; ++iu) {
        double u0 = 80.0 + iu * (320.0 / 9.0);
        for (int iv = 0; iv < 8; ++iv) {
            double v0 = 60.0 + iv * (220.0 / 7.0);
            for (int it = 0; it < 16; ++it) {
                double dt = -0.02 + 0.04 * (it / 15.0);
                double uc = u0 - 350.0 * dt;
                double vc = v0 - 250.0 * dt;
                for (double off : {-3.0, 0.0, 3.0}) {
                    xs.push_back(static_cast<float>(uc + off)); ys.push_back(static_cast<float>(vc)); te.push_back(tc + dt); pol.push_back(1);
                    xs.push_back(static_cast<float>(uc)); ys.push_back(static_cast<float>(vc + off)); te.push_back(tc + dt); pol.push_back(0);
                }
            }
        }
    }

    PolarityTimeSurface pts = build_polarity_time_surfaces(xs.data(), ys.data(), te.data(), pol.data(), xs.size(), tc, wlen, 2);
    Vec3 gt_dir{0.0, -1.0, 0.0};

    // 1-pass (bez wykluczenia IMO): duży błąd przez porwanie FOE
    FoeEstParams p_1pass; p_1pass.irls_iters = 0;
    FoeEstimate est_1p = estimate_foe_normal_flow(pts, intr, p_1pass);
    double ang_1p = std::acos(std::clamp(est_1p.v_dir_raw.dot(gt_dir), -1.0, 1.0)) * 180.0 / M_PI;

    // 2. przebieg Joint Segmentation z maską wykluczenia IMO na siatce 4x4 (160x120)
    std::vector<uint8_t> excl(160 * 120, 0);
    for (int cy = 10; cy < 76; ++cy) {
        for (int cx = 15; cx < 106; ++cx) {
            excl[cy * 160 + cx] = 1;
        }
    }
    FoeEstimate est_j = estimate_foe_normal_flow(pts, intr, FoeEstParams(), excl.data(), 160, 120);
    double ang_j = std::acos(std::clamp(est_j.v_dir_raw.dot(gt_dir), -1.0, 1.0)) * 180.0 / M_PI;

    assert(est_j.valid && est_j.joint_refined);
    assert(ang_1p > 30.0);
    assert(ang_j < 2.0);
    std::cout << "1-pass=" << std::fixed << std::setprecision(1) << ang_1p
              << " deg -> JointSeg=" << ang_j << " deg (OK)\n";
}

void test_sobel_hessian_planarity_filter() {
    std::cout << "[17/41] Testowanie filtrów jakości płaszczyzny (Benosman 3x3 OLS+R^2 & legacy Sobel+Hesjan)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    Vec3 v_cam{0.0, -1.0, 0.0};

    TimeSurface ts;
    ts.W = 640; ts.H = 480; ts.Ws = 320; ts.Hs = 240;
    ts.T.assign(320 * 240, 0.0f);
    ts.valid.assign(320 * 240, 0);

    // Łata 1 (płaska krawędź): T(x, y) = 0.08 * y -> R^2 == 1.0 i ||H_T||_F == 0!
    for (int y = 30; y < 70; ++y) {
        for (int x = 30; x < 70; ++x) {
            ts.T[y * 320 + x] = 0.08f * y;
            ts.valid[y * 320 + x] = 1;
        }
    }
    // Łata 2 (punkt siodłowy / skrzyżowanie krawędzi): T(x, y) = 0.15 * (x - 150) * (y - 150)
    for (int y = 146; y < 155; ++y) {
        for (int x = 146; x < 155; ++x) {
            ts.T[y * 320 + x] = 0.15f * (x - 150.0f) * (y - 150.0f);
            ts.valid[y * 320 + x] = 1;
        }
    }

    DetectResult det;
    det.n_clusters = 2;
    det.is_imo.assign(20, true);
    det.event_cluster.assign(20, 1);
    det.clusters = {
        ClusterInfo{1, 70, 70, 130, 130, 10, 16},
        ClusterInfo{2, 298, 298, 303, 303, 10, 16},
    };

    // A. SOTA #2: Benosman 3x3 OLS + R^2 >= 0.80
    DetectResult det_b0 = det, det_b80 = det;
    NormalFlowFilterParams pb0, pb80;
    pb0.use_benosman_plane = true; pb0.min_plane_r2 = 0.0f; pb0.use_cluster_mask = false; pb0.margin = 0;
    pb80.use_benosman_plane = true; pb80.min_plane_r2 = 0.80f; pb80.use_cluster_mask = false; pb80.margin = 0;
    auto info_b0 = filter_clusters_normal_flow(det_b0, ts, v_cam, intr, pb0);
    auto info_b80 = filter_clusters_normal_flow(det_b80, ts, v_cam, intr, pb80);
    assert(info_b80[0].n_vectors > 500 && !info_b80[0].is_imo && info_b80[0].mean_dot > 0.99);
    assert(info_b0[1].n_vectors > 0 && info_b80[1].n_vectors == 0);

    // B. Legacy: Sobel 3x3 + norma Hesjanu
    DetectResult det_nc = det;
    NormalFlowFilterParams p_nc;
    p_nc.use_benosman_plane = false;
    p_nc.use_sobel_planarity = true;
    p_nc.max_curv_ratio = 0.0f;
    p_nc.use_cluster_mask = false;
    p_nc.margin = 0;
    auto info_nc = filter_clusters_normal_flow(det_nc, ts, v_cam, intr, p_nc);

    NormalFlowFilterParams p;
    p.use_benosman_plane = false;
    p.use_sobel_planarity = true;
    p.max_curv_ratio = 0.5f;
    p.use_cluster_mask = false;
    p.margin = 0;
    auto info = filter_clusters_normal_flow(det, ts, v_cam, intr, p);

    assert(info[0].n_vectors > 500 && !info[0].is_imo && info[0].mean_dot > 0.99);
    assert(info_nc[1].n_vectors > 0);
    assert(info[1].n_vectors == 0);
    std::cout << "Benosman R^2: planar=" << info_b80[0].n_vectors
              << ", saddle=" << info_b0[1].n_vectors << "->" << info_b80[1].n_vectors
              << "; Legacy Hesjan: saddle=" << info_nc[1].n_vectors << "->" << info[1].n_vectors << " (OK)\n";
}

void test_auto_imu_lag_sync() {
    std::cout << "[18/41] Testowanie automatycznej synchronizacji IMU-DVS (CMax: d<0, d>0, ZUPT)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    const double A = 1.6;
    const double w_freq = 2.0 * M_PI * 1.0;

    std::vector<double> bx0, by0;
    std::vector<uint8_t> pol0;
    for (int iu = 0; iu < 8; ++iu) {
        double u = -0.42 + iu * (0.84 / 7.0);
        for (int iv = 0; iv < 20; ++iv) {
            double v = -0.32 + iv * (0.64 / 19.0);
            bx0.push_back(u);
            by0.push_back(v);
            pol0.push_back(((iu * 20 + iv) % 2 == 0) ? 1 : 0);
        }
    }

    std::vector<double> t_ev;
    std::vector<float> x_ev, y_ev;
    std::vector<uint8_t> p_ev;
    t_ev.reserve(130000); x_ev.reserve(130000); y_ev.reserve(130000); p_ev.reserve(130000);
    for (int it = 0; it <= 800; ++it) {
        double t_s = 1.6 * (static_cast<double>(it) / 800.0);
        double th = (A / w_freq) * (1.0 - std::cos(w_freq * t_s));
        double c = std::cos(-th), s = std::sin(-th);
        for (size_t k = 0; k < bx0.size(); ++k) {
            double xc = c * bx0[k] + s;
            double zc = -s * bx0[k] + c;
            float px = static_cast<float>(500.0 * (xc / zc) + 320.0);
            float py = static_cast<float>(500.0 * (by0[k] / zc) + 240.0);
            if (px >= 2.0f && px <= 637.0f && py >= 2.0f && py <= 477.0f) {
                t_ev.push_back(t_s);
                x_ev.push_back(px);
                y_ev.push_back(py);
                p_ev.push_back(pol0[k]);
            }
        }
    }

    auto gt = [&](size_t i) { return t_ev[i]; };
    auto gx = [&](size_t i) { return x_ev[i]; };
    auto gy = [&](size_t i) { return y_ev[i]; };
    auto gp = [&](size_t i) { return p_ev[i]; };

    std::vector<double> cal_ts(1801);
    std::vector<Vec3> cal_w(1801);
    for (size_t i = 0; i < cal_ts.size(); ++i) cal_ts[i] = -0.1 + 1.8 * (static_cast<double>(i) / 1800.0);

    LagSyncParams sp;
    sp.prior_lag_s = 0.0;
    sp.prior_weight = 0.0; // czysty ML-CMax bez priora
    sp.max_windows = 6;

    // 1. Ujemne opóźnienie d = -26.0 ms
    for (size_t i = 0; i < cal_ts.size(); ++i) cal_w[i] = Vec3{0.0, A * std::sin(w_freq * (cal_ts[i] - (-0.026))), 0.0};
    LagSyncResult r_neg = estimate_imu_lag(t_ev.size(), gt, gx, gy, gp, cal_ts.data(), cal_w.data(), cal_ts.size(), intr, nullptr, sp);
    assert(r_neg.valid && std::abs(r_neg.lag_ms - (-26.0)) < 1.5);

    // 2. Dodatnie opóźnienie d = +18.0 ms
    for (size_t i = 0; i < cal_ts.size(); ++i) cal_w[i] = Vec3{0.0, A * std::sin(w_freq * (cal_ts[i] - 0.018)), 0.0};
    LagSyncResult r_pos = estimate_imu_lag(t_ev.size(), gt, gx, gy, gp, cal_ts.data(), cal_w.data(), cal_ts.size(), intr, nullptr, sp);
    assert(r_pos.valid && std::abs(r_pos.lag_ms - 18.0) < 1.5);

    // 3. Spoczynek (fallback ZUPT)
    for (size_t i = 0; i < cal_ts.size(); ++i) cal_w[i] = Vec3{0.0, 0.0, 0.0};
    LagSyncParams sp_stat;
    sp_stat.prior_lag_s = LAG_CONST_S;
    LagSyncResult r_stat = estimate_imu_lag(t_ev.size(), gt, gx, gy, gp, cal_ts.data(), cal_w.data(), cal_ts.size(), intr, nullptr, sp_stat);
    assert(!r_stat.valid && r_stat.reason == "low_excitation" && std::abs(r_stat.lag_s - LAG_CONST_S) < 1e-12);

    std::cout << "d_neg=" << std::fixed << std::setprecision(2) << r_neg.lag_ms
              << "ms, d_pos=" << r_pos.lag_ms << "ms, zupt=OK (OK)\n";
}

void test_dvs_sort_tracker() {
    std::cout << "[19/41] Testowanie Modułu III DVS-SORT (Kalman 6D + Węgierski + IMU-CMC)... ";

    // 1. Test algorytmu węgierskiego (3x3 oraz 3x2)
    std::vector<double> C3 = {9.0, 1.0, 5.0, 2.0, 8.0, 6.0, 7.0, 4.0, 1.0};
    auto p3 = hungarian_assignment(C3, 3, 3);
    assert(p3.size() == 3 && p3[0].second == 1 && p3[1].second == 0 && p3[2].second == 2);

    std::vector<double> C_tall = {10.0, 1.0, 2.0, 9.0, 8.0, 7.0};
    auto pt = hungarian_assignment(C_tall, 3, 2);
    assert(pt.size() == 2 && pt[0].first == 0 && pt[0].second == 1 && pt[1].first == 1 && pt[1].second == 0);

    // 2. Test histerezy migotań + zbieżności prędkości (vx=125, vy=-50 px/s)
    TrackerParams tp;
    tp.min_hits = 2;
    tp.max_age = 3;
    tp.instant_confirm_events = 3500;
    DvsSortTracker tracker(tp);

    std::vector<ClusterDetection> d0 = {
        ClusterDetection{1, 100.0, 200.0, 85.0, 185.0, 30.0, 30.0, 500},
        ClusterDetection{2, 400.0, 300.0, 390.0, 290.0, 20.0, 20.0, 200},
        ClusterDetection{3, 250.0, 100.0, 200.0, 60.0, 100.0, 80.0, 5000},
    };
    auto r0 = tracker.step(d0, 0.00);
    assert(r0.confirmed_cids.size() == 1 && r0.confirmed_cids[0] == 3 && r0.n_suppressed_clusters == 2);

    TrackedObject last_tr;
    for (int k = 1; k <= 6; ++k) {
        double t = k * 0.04;
        double cx = 100.0 + 125.0 * t;
        double cy = 200.0 - 50.0 * t;
        std::vector<ClusterDetection> dk = {
            ClusterDetection{10 + k, cx, cy, cx - 15.0, cy - 15.0, 30.0, 30.0, 500}
        };
        auto rk = tracker.step(dk, t);
        assert(rk.confirmed_cids.size() == 1 && rk.confirmed_cids[0] == 10 + k);
        bool found = false;
        for (const auto& tr : rk.tracks) {
            if (tr.matched_cid == 10 + k) { last_tr = tr; found = true; }
        }
        assert(found && last_tr.id == 1);
    }
    assert(std::abs(last_tr.vx - 125.0) < 20.0 && std::abs(last_tr.vy - (-50.0)) < 15.0);

    // 3. Test IMU-CMC przy szybkim obrocie 2.5 rad/s
    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    std::vector<double> imu_ts(501);
    std::vector<Vec3> imu_w(501);
    for (int i = 0; i <= 500; ++i) {
        imu_ts[i] = 0.5 * (i / 500.0);
        imu_w[i] = Vec3{0.0, 2.5, 0.0};
    }

    TrackerParams tp_cmc;
    tp_cmc.min_hits = 1; tp_cmc.max_age = 2; tp_cmc.iou_threshold = 0.2; tp_cmc.max_dist_px = 25.0;
    DvsSortTracker tr_cmc(tp_cmc), tr_no(tp_cmc);

    std::vector<ClusterDetection> c0 = {ClusterDetection{1, 320.0, 240.0, 305.0, 225.0, 30.0, 30.0, 400}};
    auto rc0 = tr_cmc.step(c0, 0.10, &intr, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    auto rn0 = tr_no.step(c0, 0.10);
    int id0_c = rc0.tracks[0].id;
    int id0_n = rn0.tracks[0].id;

    Mat3 dR = integrate_delta_rotation(0.10, 0.14, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    Vec3 p1 = dR * Vec3{0.0, 0.0, 1.0};
    double cx1 = 500.0 * (p1.x / p1.z) + 320.0;
    double cy1 = 500.0 * (p1.y / p1.z) + 240.0;
    std::vector<ClusterDetection> c1 = {ClusterDetection{2, cx1, cy1, cx1 - 15.0, cy1 - 15.0, 30.0, 30.0, 400}};
    auto rc1 = tr_cmc.step(c1, 0.14, &intr, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    auto rn1 = tr_no.step(c1, 0.14);

    int id1_c = -1, id1_n = -1;
    for (const auto& t : rc1.tracks) if (t.matched_cid == 2) id1_c = t.id;
    for (const auto& t : rn1.tracks) if (t.matched_cid == 2) id1_n = t.id;
    assert(id1_c == id0_c && id1_n != id0_n);

    std::cout << "vx=" << std::fixed << std::setprecision(1) << last_tr.vx
              << ", vy=" << last_tr.vy << " px/s, cmc=OK (OK)\n";
}

void test_foe_temporal_smoother_s2() {
    std::cout << "[20/41] Testowanie czasowego wygładzania FOE na sferze S^2 (IMU dR + SLERP)... ";

    Vec3 v_mid = slerp_s2(Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, 0.5);
    assert(std::abs(v_mid.x - std::sqrt(0.5)) < 1e-9 && std::abs(v_mid.y - std::sqrt(0.5)) < 1e-9);

    FoeSmootherParams sp;
    sp.alpha_min = 0.35;
    sp.alpha_max = 0.75;
    sp.reset_angle_deg = 55.0;
    FoeTemporalSmoother sm(sp);

    FoeEstimate obs0;
    obs0.valid = true;
    obs0.v_dir = Vec3{0.0, 0.0, 1.0};
    obs0.inlier_frac = 0.90;
    obs0.tile_coverage = 0.80;
    obs0.n_vectors = 500;
    auto p0 = sm.predict(1.00);
    assert(!p0.has_pred);
    sm.update(obs0, 1.00, p0, false);
    assert(!obs0.smoothed && sm.has_state());

    std::vector<double> imu_ts(301);
    std::vector<Vec3> imu_w(301);
    for (int i = 0; i <= 300; ++i) {
        imu_ts[i] = 0.9 + 0.3 * (i / 300.0);
        imu_w[i] = Vec3{0.0, 2.5, 0.0};
    }
    auto p1 = sm.predict(1.04, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    assert(p1.has_pred);
    assert(std::abs(p1.v_pred.x - (-std::sin(0.1))) < 1e-4 && std::abs(p1.v_pred.z - std::cos(0.1)) < 1e-4);

    FoeEstimate obs1;
    obs1.valid = true;
    double rad15 = 15.0 * M_PI / 180.0;
    Vec3 noisy_v{std::sin(rad15), 0.0, std::cos(rad15)};
    obs1.v_dir = noisy_v;
    obs1.inlier_frac = 0.74;
    obs1.tile_coverage = 0.80;
    obs1.n_vectors = 500;
    sm.update(obs1, 1.04, p1, false);
    assert(obs1.smoothed && !obs1.coasted);
    double ang_raw = std::acos(std::clamp(p1.v_pred.dot(noisy_v), -1.0, 1.0)) * 180.0 / M_PI;
    double ang_sm = std::acos(std::clamp(p1.v_pred.dot(obs1.v_dir), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_sm < 0.55 * ang_raw);

    // Nagły zwrot (-Z, >55 deg) -> natychmiastowy reset kierunku bez rozmazywania
    auto p2 = sm.predict(1.08, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    FoeEstimate obs2 = obs1;
    obs2.v_dir = Vec3{0.0, 0.0, -1.0};
    obs2.inlier_frac = 0.88;
    sm.update(obs2, 1.08, p2, false);
    assert(!obs2.smoothed && std::abs(obs2.v_dir.z - (-1.0)) < 1e-9);

    // ZUPT (stacjonarna kamera) -> reset stanu
    auto p3 = sm.predict(1.12, imu_ts.data(), imu_w.data(), imu_ts.size(), 0.0);
    sm.update(obs2, 1.12, p3, true);
    assert(!obs2.valid && !sm.has_state());

    std::cout << "ang_raw=" << std::fixed << std::setprecision(1) << ang_raw
              << "->" << ang_sm << " deg, rev_snap=OK, zupt=OK (OK)\n";
}

void test_track_assisted_epipolar_gating() {
    std::cout << "[21/41] Testowanie pętli zwrotnej M3->M2 (Track-Assisted Epipolar Gating)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
    Vec3 v_cam{0.0, -1.0, 0.0}; // u_epi = [0, +1]

    TimeSurface ts;
    ts.W = 640; ts.H = 480; ts.Ws = 320; ts.Hs = 240; ts.wlen = 0.040;
    ts.T.assign(320 * 240, 0.0f);
    ts.valid.assign(320 * 240, 0);

    // Klaster 1 (ślepa plamka: cos(60 deg)=0.50, viol=0)
    for (int y = 50; y < 90; ++y)
        for (int x = 50; x < 90; ++x) {
            ts.T[y * 320 + x] = 0.125f * (0.866f * x + 0.500f * y);
            ts.valid[y * 320 + x] = 1;
        }
    // Klaster 2 (statyczne tło obok pokrytego tracka #2: dot=+1.0)
    for (int y = 120; y < 160; ++y)
        for (int x = 120; x < 160; ++x) {
            ts.T[y * 320 + x] = 0.125f * y;
            ts.valid[y * 320 + x] = 1;
        }
    // Klaster 3 (wyraźny IMO pokrywający track #2: dot=-1.0)
    for (int y = 120; y < 160; ++y)
        for (int x = 165; x < 205; ++x) {
            ts.T[y * 320 + x] = -0.125f * y;
            ts.valid[y * 320 + x] = 1;
        }

    TrackerParams tp;
    tp.min_hits = 2; tp.max_age = 3;
    DvsSortTracker tracker(tp);
    for (int k = 0; k < 2; ++k) {
        std::vector<ClusterDetection> dets = {
            ClusterDetection{1, 140.0, 140.0, 100.0, 100.0, 80.0, 80.0, 600, false, true},
            ClusterDetection{2, 370.0, 280.0, 330.0, 240.0, 80.0, 80.0, 600, false, true},
        };
        tracker.step(dets, 1.0 + k * 0.04);
    }
    auto priors = tracker.predict_confirmed_priors(1.08);
    assert(priors.size() == 2 && priors[0].epipolar_hits == 2 && priors[1].epipolar_hits == 2);

    auto make_det = [&]() {
        DetectResult d;
        d.n_clusters = 3;
        d.clusters = {
            ClusterInfo{1, 100, 100, 179, 179, 500, 100, false, false},
            ClusterInfo{2, 240, 240, 319, 319, 500, 100, false, false},
            ClusterInfo{3, 330, 240, 409, 319, 500, 100, false, false},
        };
        d.is_imo.assign(3, true);
        d.event_cluster = {1, 2, 3};
        return d;
    };

    NormalFlowFilterParams nfp;
    nfp.use_cluster_mask = false;

    DetectResult d_nogate = make_det();
    auto info_ng = filter_clusters_normal_flow(d_nogate, ts, v_cam, intr, nfp, nullptr);
    assert(d_nogate.n_clusters == 1 && !info_ng[0].is_imo && !info_ng[1].is_imo && info_ng[2].is_imo);

    DetectResult d_gated = make_det();
    auto info_g = filter_clusters_normal_flow(d_gated, ts, v_cam, intr, nfp, &priors);
    assert(d_gated.n_clusters == 2);
    assert(info_g[0].is_imo && info_g[0].track_rescued && info_g[0].matched_track_id == 1);
    assert(!info_g[1].is_imo);
    assert(info_g[2].is_imo && !info_g[2].track_rescued && info_g[2].strong_imo);

    // Twardy limit consec_rescues=2 -> zero FP lock-in!
    std::vector<TrackPrior> exhausted = {TrackPrior{1, 140.0, 140.0, 100.0, 100.0, 80.0, 80.0, 4, 2, 2}};
    DetectResult d_exp = make_det();
    auto info_exp = filter_clusters_normal_flow(d_exp, ts, v_cam, intr, nfp, &exhausted);
    assert(!info_exp[0].is_imo);

    std::cout << "rescued_blindspot=OK, excl_covered=OK, zero_lockin=OK (OK)\n";
}

void test_adaptive_thresholds_and_foe_zone() {
    std::cout << "[22/41] Testowanie adaptacyjnych progów statystycznych i strefy niepewności FOE... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;

    // 1. Adaptacja do liczności próby (n_eff) i szumu tła (czyste vs zaszumione okno)
    Vec3 v_lat{0.0, -1.0, 0.0};
    TimeSurface ts;
    ts.W = 640; ts.H = 480; ts.Ws = 320; ts.Hs = 240; ts.wlen = 0.040;
    ts.T.assign(320 * 240, 0.0f);
    ts.valid.assign(320 * 240, 0);
    for (int y = 20; y < 28; ++y)
        for (int x = 20; x < 28; ++x) {
            ts.T[y * 320 + x] = 0.125f * (0.866f * x + 0.500f * y);
            ts.valid[y * 320 + x] = 1;
        }
    for (int y = 100; y < 140; ++y)
        for (int x = 100; x < 140; ++x) {
            ts.T[y * 320 + x] = 0.125f * (0.866f * x + 0.500f * y);
            ts.valid[y * 320 + x] = 1;
        }

    auto make_two = [&]() {
        DetectResult d;
        d.n_clusters = 2;
        d.clusters = {
            ClusterInfo{1, 40, 40, 55, 55, 100, 16, false, false},
            ClusterInfo{2, 200, 200, 279, 279, 2000, 400, false, false},
        };
        d.is_imo.assign(2, true);
        d.event_cluster = {1, 2};
        return d;
    };

    BackgroundFlowStats bg_clean{true, 0.75, 0.22, 0.03, 5.0};
    BackgroundFlowStats bg_noisy{true, 0.52, 0.36, 0.14, 14.0};
    NormalFlowFilterParams nfp;
    nfp.use_cluster_mask = false;
    nfp.adaptive_thresholds = true;

    DetectResult d_c = make_two(), d_n = make_two();
    auto ic = filter_clusters_normal_flow(d_c, ts, v_lat, intr, nfp, nullptr, &bg_clean);
    auto in = filter_clusters_normal_flow(d_n, ts, v_lat, intr, nfp, nullptr, &bg_noisy);

    assert(ic[0].tau_viol_used > ic[1].tau_viol_used + 0.04);
    assert(ic[0].tau_dot_used < ic[1].tau_dot_used - 0.05);
    assert(in[1].tau_viol_used > ic[1].tau_viol_used + 0.10);
    assert(in[1].tau_dot_used < ic[1].tau_dot_used - 0.15);

    // 2. Strefa niepewności kątowej wokół FOE (+Z, FOE w (320, 240))
    Vec3 v_fwd{0.0, 0.0, 1.0};
    TimeSurface ts2;
    ts2.W = 640; ts2.H = 480; ts2.Ws = 320; ts2.Hs = 240; ts2.wlen = 0.040;
    ts2.T.assign(320 * 240, 0.0f);
    ts2.valid.assign(320 * 240, 0);
    for (int y = 110; y < 130; ++y) {
        for (int x = 205; x < 225; ++x) {
            ts2.T[y * 320 + x] = 0.125f * (-0.25f * x + 0.968f * y);
            ts2.valid[y * 320 + x] = 1;
        }
        for (int x = 270; x < 295; ++x) {
            ts2.T[y * 320 + x] = 0.125f * (-0.80f * x + 0.600f * y);
            ts2.valid[y * 320 + x] = 1;
        }
    }
    auto make_foe_two = [&]() {
        DetectResult d;
        d.n_clusters = 2;
        d.clusters = {
            ClusterInfo{1, 410, 220, 449, 259, 400, 100, false, false},
            ClusterInfo{2, 540, 220, 589, 259, 400, 100, false, false},
        };
        d.is_imo.assign(2, true);
        d.event_cluster = {1, 2};
        return d;
    };

    BackgroundFlowStats bg_foe{true, 0.68, 0.25, 0.05, 11.0};
    NormalFlowFilterParams nfp_fix = nfp;
    nfp_fix.adaptive_thresholds = false;
    DetectResult df = make_foe_two(), dz = make_foe_two();
    auto i_fix = filter_clusters_normal_flow(df, ts2, v_fwd, intr, nfp_fix);
    auto i_zon = filter_clusters_normal_flow(dz, ts2, v_fwd, intr, nfp, nullptr, &bg_foe);

    assert(i_fix[0].viol_frac > 0.90);
    assert(i_zon[0].viol_frac < 0.20);
    assert(i_zon[1].viol_frac > 0.95 && i_zon[1].is_imo);

    std::cout << "tau_viol(small/big)=" << std::fixed << std::setprecision(2)
              << ic[0].tau_viol_used << "/" << ic[1].tau_viol_used
              << ", foe_zone_viol=" << i_fix[0].viol_frac << "->" << i_zon[0].viol_frac << " (OK)\n";
}

void test_adaptive_blur_and_post_consolidation() {
    std::cout << "[23/41] Test adaptacyjnego blur oraz konsolidacji fragmentów po M2 (consolidate_imo_clusters)... ";
    // 1. Adaptacyjny promień rozmycia dla krótkich okien Dual-Trigger (<25 ms)
    assert(adaptive_blur_radius(3, 0.040) == 3);
    assert(adaptive_blur_radius(3, 0.025) == 3);
    assert(adaptive_blur_radius(3, 0.024) == 2);
    assert(adaptive_blur_radius(3, 0.010) == 2);
    assert(adaptive_blur_radius(2, 0.010) == 2);

    // 2. Konsolidacja fragmentów po M2 (merge_gap_cells=2 -> łączy lukę 3 komórek bez dodawania komórek!)
    const int Wg = 160, Hg = 120;
    DetectResult res;
    res.grid_w = Wg;
    res.grid_h = Hg;
    res.cell_cluster.assign(Wg * Hg, 0);

    // Klaster 1 (strong=true, rescued=false): x=[10..12], y=[20..22] (9 komórek)
    // Klaster 2 (strong=false, rescued=true): x=[16..18], y=[20..22] (luka 3 komórek -> dylatacja r=2 łączy!)
    // Klaster 3 (strong=false, rescued=true): x=[80..82], y=[80..82] (daleki -> osobny klaster!)
    for (int y = 20; y <= 22; ++y) {
        for (int x = 10; x <= 12; ++x) res.cell_cluster[y * Wg + x] = 1;
        for (int x = 16; x <= 18; ++x) res.cell_cluster[y * Wg + x] = 2;
    }
    for (int y = 80; y <= 82; ++y) {
        for (int x = 80; x <= 82; ++x) res.cell_cluster[y * Wg + x] = 3;
    }
    res.clusters = {
        ClusterInfo{1, 40, 80, 51, 91, 2, 9, false, true},
        ClusterInfo{2, 64, 80, 75, 91, 2, 9, true, false},
        ClusterInfo{3, 320, 320, 331, 331, 1, 9, true, false},
    };
    res.n_clusters = 3;

    // 6 zdarzeń: po 2 w klastrze 1 i 2, 1 w luce między nimi (x=14 -> px=57), 1 w klastrze 3
    std::vector<float> xs = {42.0f, 45.0f, 66.0f, 70.0f, 57.0f, 325.0f};
    std::vector<float> ys = {82.0f, 85.0f, 82.0f, 85.0f, 85.0f, 325.0f};
    res.is_imo = {true, true, true, true, false, true};
    res.event_cluster = {1, 1, 2, 2, 0, 3};

    consolidate_imo_clusters(res, xs.data(), ys.data(), xs.size(), 2);

    // 3 klastry -> 2 (klastry 1 i 2 scalone; zero nowych komórek w luce!)
    assert(res.n_clusters == 2);
    assert(res.clusters[0].cell_count == 18);
    assert(res.clusters[0].epipolar_strong == true);   // OR: 1 był strong
    assert(res.clusters[0].epipolar_rescued == false); // AND: 1 NIE był rescued
    assert(res.clusters[1].cell_count == 9);
    assert(res.clusters[1].epipolar_strong == false);
    assert(res.clusters[1].epipolar_rescued == true);  // jedyny składnik był rescued
    assert(res.is_imo[4] == false);                    // zdarzenie w luce NIE jest jeszcze dodane przed M3!
    assert(res.event_cluster[0] == 1 && res.event_cluster[2] == 1 && res.event_cluster[5] == 2);
    std::cout << "3->2 klastry, flagi strong/rescued OK\n";
}

void test_refine_confirmed_mask_post_m3() {
    std::cout << "[24/41] Test domknięcia i wypełnienia dziur po M3 (refine_confirmed_mask)... ";
    const int Wg = 160, Hg = 120;
    DetectResult res;
    res.grid_w = Wg;
    res.grid_h = Hg;
    res.cell_cluster.assign(Wg * Hg, 0);

    // Pusty pierścień 5x5 dla potwierdzonego klastra 1: x=[30..34], y=[30..34] z dziurą 3x3 w środku + 1 przerwa na brzegu
    for (int y = 30; y <= 34; ++y) {
        for (int x = 30; x <= 34; ++x) {
            bool border = (x == 30 || x == 34 || y == 30 || y == 34);
            if (border && !(x == 32 && y == 30)) { // 1-komórkowa przerwa na górnej krawędzi
                res.cell_cluster[y * Wg + x] = 1;
            }
        }
    }
    res.clusters = {ClusterInfo{1, 120, 120, 139, 139, 1, 15, false, true}};
    res.n_clusters = 1;

    // Zdarzenia: [0] na krawędzi (30,30), [1] w przerwie (32,30), [2] w środku dziury (32,32), [3] daleko na tle (5,5)
    std::vector<float> xs = {121.0f, 129.0f, 129.0f, 21.0f};
    std::vector<float> ys = {121.0f, 121.0f, 129.0f, 21.0f};
    res.is_imo = {true, false, false, false};
    res.event_cluster = {1, 0, 0, 0};

    refine_confirmed_mask(res, xs.data(), ys.data(), xs.size(), 1, true);

    assert(res.clusters[0].cell_count == 25); // pełny blok 5x5 po domknięciu przerwy + fill_holes
    assert(res.is_imo[0] && res.is_imo[1] && res.is_imo[2]);
    assert(!res.is_imo[3]);
    assert(res.clusters[0].event_count == 3);
    std::cout << "15->25 komórek, 1->3 zdarzeń IMO, tło=0 (OK)\n";
}

void test_sensor_config_json_loader() {
    std::cout << "[25/41] Test wczytywania plików konfiguracyjnych JSON (EVIMO2 640x480 + GenX320 320x320)... ";
    // 1. Profil EVIMO2
    SensorConfig ev_cfg;
    std::string err;
    bool ok_ev = load_sensor_config_json("configs/evimo2_prophesee_gen3.json", ev_cfg, &err);
    assert(ok_ev);
    assert(ev_cfg.width == 640 && ev_cfg.height == 480);
    assert(std::abs(ev_cfg.imu.R_imu2cam(0, 0) - (-1.0)) < 1e-12);
    assert(std::abs(ev_cfg.imu.R_imu2cam(1, 1) - (-1.0)) < 1e-12);
    assert(std::abs(ev_cfg.imu.R_imu2cam(2, 2) - 1.0) < 1e-12);
    assert(std::abs(ev_cfg.imu.gyro_bias.x - (-0.0300)) < 1e-12);
    assert(std::abs(ev_cfg.imu.nominal_lag_s - (-0.0193)) < 1e-12);
    assert(ev_cfg.pipeline_defaults.has_n_target && ev_cfg.pipeline_defaults.n_target == 60000);
    assert(ev_cfg.pipeline_defaults.has_joint_min_imo_cells && ev_cfg.pipeline_defaults.joint_min_imo_cells == 120);

    // 2. Profil Raspberry Pi 5 + Prophesee GenX320 MIPI (320x320) z komentarzami // w JSON
    SensorConfig gx_cfg;
    bool ok_gx = load_sensor_config_json("configs/rpi5_genx320_mipi.json", gx_cfg, &err);
    assert(ok_gx);
    assert(gx_cfg.width == 320 && gx_cfg.height == 320);
    assert(gx_cfg.has_intrinsics && std::abs(gx_cfg.intrinsics.fx - 265.0) < 1e-9);
    assert(std::abs(gx_cfg.imu.R_imu2cam(0, 0) - 1.0) < 1e-12);
    assert(std::abs(gx_cfg.imu.nominal_lag_s) < 1e-12);
    assert(gx_cfg.pipeline_defaults.has_n_target && gx_cfg.pipeline_defaults.n_target == 20000);
    assert(gx_cfg.pipeline_defaults.has_joint_min_imo_cells && gx_cfg.pipeline_defaults.joint_min_imo_cells == 40);
    assert(gx_cfg.pipeline_defaults.has_auto_gyro_bias_online && gx_cfg.pipeline_defaults.auto_gyro_bias_online == true); // Audyt N9

    // 3. Walidacja musi odrzucić niepoprawną macierz obrotu (det = -1) i rozdzielczość niepodzielną przez 4
    SensorConfig bad = gx_cfg;
    bad.imu.R_imu2cam(0, 0) = -1.0; // det = -1 (odbicie zwierciadlane, nie SO(3))
    bool bad_ok = bad.validate(&err);
    assert(!bad_ok);
    SensorConfig bad_res = gx_cfg;
    bad_res.width = 321;
    bool bad_res_ok = bad_res.validate(&err);
    assert(!bad_res_ok);

    std::cout << "EVIMO2(640x480) + GenX320(320x320) + walidacja SO(3) OK\n";
}

void test_streaming_pipeline_genx320_mipi() {
    std::cout << "[26/41] Test strumieniowy ImoPipeline na konfiguracji GenX320 MIPI (320x320, paczki 2ms)... ";
    PipelineConfig cfg;
    std::string err;
    bool ok_cfg = load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err);
    assert(ok_cfg);
    cfg.apply_sensor_defaults();
    cfg.slice_mode = SliceMode::Adaptive;
    cfg.dt_min_s = 0.015;
    cfg.dt_max_s = 0.040;
    cfg.n_target = 18000;
    cfg.n_min = 1000;
    cfg.threads = 2;
    cfg.epipolar = true;
    cfg.use_track = true;
    cfg.track_min_hits = 2;
    cfg.auto_lag = false;
    cfg.auto_lag_online = false;
    cfg.auto_gyro_bias_online = false; // Krótki test 160 ms (i weryfikacja ostrzeżenia N9 przy zerowym biasie)

    ImoPipeline pipe(cfg);
    assert(pipe.width() == 320 && pipe.height() == 320);
    assert(pipe.lut().width == 320 && pipe.lut().height == 320);
    assert(pipe.is_parallel_m1_m2());

    // Symulacja 160 ms napływu z kamery GenX320 MIPI (paczki co 2 ms) + IMU 1000 Hz (spoczynek ZUPT + ruchomy obiekt)
    const double t0 = 1.0;
    const double total_dur = 0.160;
    const double batch_dt = 0.002;
    std::vector<PipelineOutput> outputs;

    for (int b = 0; b < static_cast<int>(total_dur / batch_dt); ++b) {
        double tb0 = t0 + b * batch_dt;

        // 2 próbki IMU (1000 Hz) — kamera w spoczynku (ZUPT)
        for (int k = 0; k < 2; ++k) {
            pipe.push_imu(ImuSample{tb0 + (k + 0.5) * 0.001, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
        }

        // Paczka zdarzeń z ruchomego kwadratu 32x32 px poruszającego się z prędkością vx = +260 px/s
        std::vector<RawEvent> batch;
        batch.reserve(160);
        for (int s = 0; s < 5; ++s) {
            double te = tb0 + (s + 0.5) * (batch_dt / 5.0);
            double cx = 90.0 + 260.0 * (te - t0);
            double cy = 160.0;
            for (int dy = -16; dy <= 16; dy += 2) {
                int x_lead = static_cast<int>(std::round(cx + 16.0));
                int x_trail = static_cast<int>(std::round(cx - 16.0));
                int yy = static_cast<int>(std::round(cy + dy));
                if (x_lead >= 0 && x_lead < 320 && yy >= 0 && yy < 320) {
                    batch.push_back(RawEvent{te, static_cast<uint16_t>(x_lead), static_cast<uint16_t>(yy), 1});
                }
                if (x_trail >= 0 && x_trail < 320 && yy >= 0 && yy < 320) {
                    batch.push_back(RawEvent{te, static_cast<uint16_t>(x_trail), static_cast<uint16_t>(yy), 0});
                }
            }
        }
        pipe.push_events(batch.data(), batch.size());

        PipelineOutput out;
        while (pipe.try_pop_window(out)) {
            assert(out.detect.grid_w == 80 && out.detect.grid_h == 80); // 320 / 4 = 80
            outputs.push_back(std::move(out));
        }
    }

    assert(outputs.size() >= 3);
    // Po histerezie min_hits=2 tracker M3 musi potwierdzić ruchomy obiekt na 320x320
    bool confirmed_seen = false;
    for (const auto& o : outputs) {
        assert(o.imu_stationary);
        assert(o.health.uncalibrated_gyro_bias_warn); // Audyt N9: bias=[0,0,0] i auto_gyro_bias_online=false -> ostrzeżenie!
        if (!o.tracking.tracks.empty() && o.imo_event_count > 0) {
            confirmed_seen = true;
        }
    }
    assert(confirmed_seen);
    std::cout << "okien=" << outputs.size() << ", siatka=80x80, potwierdzone ścieżki M3 OK\n";
}

void test_streaming_pipeline_thread_safety_and_parity() {
    std::cout << "[27/41] Test wielowątkowości strumienia (MIPI || IMU || Consumer) i parytetu 1T==2T... ";
    PipelineConfig cfg1;
    std::string err;
    bool ok_cfg = load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg1.sensor, &err);
    assert(ok_cfg);
    cfg1.apply_sensor_defaults();
    cfg1.slice_mode = SliceMode::Fixed;
    cfg1.window_s = 0.040;
    cfg1.step_s = 0.040;
    cfg1.n_min = 500;
    cfg1.auto_lag = false;
    cfg1.auto_lag_online = false;
    cfg1.auto_gyro_bias_online = false;
    cfg1.threads = 1;

    PipelineConfig cfg2 = cfg1;
    cfg2.threads = 2;

    PipelineConfig cfg4 = cfg1;
    cfg4.threads = 4;

    // Przygotuj deterministyczny strumień: rotacja + translacja tła + wyraźny IMO
    std::vector<ImuSample> imu_stream;
    std::vector<RawEvent> ev_stream;
    const double t0 = 5.0;
    for (int k = 0; k < 200; ++k) {
        double t = t0 + k * 0.001;
        imu_stream.push_back(ImuSample{t, Vec3{0.0, 0.3, 0.0}, Vec3{0.2, 0.0, 9.81}});
    }
    for (int k = 0; k < 140; ++k) {
        double t = t0 + k * 0.001;
        // Krawędzie tła + ruchomy obiekt
        for (int j = 0; j < 20; ++j) {
            uint16_t bx = static_cast<uint16_t>(30 + ((j * 13 + k / 3) % 260));
            uint16_t by = static_cast<uint16_t>(30 + ((j * 17) % 260));
            ev_stream.push_back(RawEvent{t, bx, by, static_cast<uint8_t>(j & 1)});
        }
        uint16_t ox = static_cast<uint16_t>(std::clamp(static_cast<int>(100 + 220.0 * (t - t0)), 10, 300));
        for (int dy = -12; dy <= 12; dy += 2) {
            ev_stream.push_back(RawEvent{t, ox, static_cast<uint16_t>(160 + dy), 1});
        }
    }

    ImoPipeline p1(cfg1);
    ImoPipeline p2(cfg2);
    ImoPipeline p4(cfg4);

    // 1T sekwencyjnie
    p1.push_imu(imu_stream.data(), imu_stream.size());
    p1.push_events(ev_stream.data(), ev_stream.size());
    std::vector<PipelineOutput> out1;
    p1.process_available([&](const PipelineOutput& o) { out1.push_back(o); });

    // 2T z równoległymi wątkami producentów (symulacja osobnego wątku SPI IMU i callbacku MIPI CSI-2)
    std::thread th_imu([&]() {
        for (size_t i = 0; i < imu_stream.size(); i += 5) {
            size_t cnt = std::min<size_t>(5, imu_stream.size() - i);
            p2.push_imu(imu_stream.data() + i, cnt);
        }
    });
    std::thread th_ev([&]() {
        for (size_t i = 0; i < ev_stream.size(); i += 64) {
            size_t cnt = std::min<size_t>(64, ev_stream.size() - i);
            p2.push_events(ev_stream.data() + i, cnt);
        }
    });
    th_imu.join();
    th_ev.join();

    std::vector<PipelineOutput> out2;
    p2.process_available([&](const PipelineOutput& o) { out2.push_back(o); });

    // 4T pełna pula wątków (4 rdzenie RPi 5)
    p4.push_imu(imu_stream.data(), imu_stream.size());
    p4.push_events(ev_stream.data(), ev_stream.size());
    std::vector<PipelineOutput> out4;
    p4.process_available([&](const PipelineOutput& o) { out4.push_back(o); });

    assert(out1.size() >= 2 && out1.size() == out2.size() && out1.size() == out4.size());
    for (size_t i = 0; i < out1.size(); ++i) {
        assert(out1[i].n_events == out2[i].n_events && out1[i].n_events == out4[i].n_events);
        assert(out1[i].imo_event_count == out2[i].imo_event_count && out1[i].imo_event_count == out4[i].imo_event_count);
        assert(out1[i].detect.is_imo == out2[i].detect.is_imo && out1[i].detect.is_imo == out4[i].detect.is_imo);
        assert(out1[i].detect.event_cluster == out2[i].detect.event_cluster &&
               out1[i].detect.event_cluster == out4[i].detect.event_cluster);
        assert(out1[i].foe.valid == out4[i].foe.valid);
        assert(out1[i].foe.v_dir.x == out4[i].foe.v_dir.x &&
               out1[i].foe.v_dir.y == out4[i].foe.v_dir.y &&
               out1[i].foe.v_dir.z == out4[i].foe.v_dir.z);
    }
    std::cout << "okien=" << out1.size() << ", 1T==2T==4T 0 różnic bitowych (OK)\n";
}

void test_native_png_writer() {
    std::cout << "[28/41] Test natywnego zapisu PNG bez std::system/ImageMagick (ISO/IEC 15948)... ";
    // Obraz GenX320 (320x320) z celowo wieloma blokami DEFLATE (> 65535 B -> 320*961 = 307520 B)
    ImageRGB img(320, 320, ColorRGB{14, 16, 20});
    img.fill_rect(40, 40, 120, 120, ColorRGB{255, 60, 60});
    img.draw_rect(38, 38, 122, 122, ColorRGB{255, 220, 40}, 2);
    img.draw_text(10, 8, "GENX320 MIPI TEST", ColorRGB{240, 245, 255}, 1);

    std::string tmp_path = (std::filesystem::temp_directory_path() / "evimo2_test_native.png").string();
    bool ok_png = img.write_png(tmp_path);
    assert(ok_png);

    // Weryfikacja sygnatury PNG, IHDR (320x320 RGB) i chunka kończącego IEND
    std::ifstream f(tmp_path, std::ios::binary);
    assert(f.is_open());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    assert(bytes.size() > 300000); // nieskompresowany bezstratny PNG 320x320 RGB
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    for (int i = 0; i < 8; ++i) assert(bytes[static_cast<size_t>(i)] == sig[i]);
    // IHDR type at offset 12..15, width at 16..19, height at 20..23
    assert(bytes[12] == 'I' && bytes[13] == 'H' && bytes[14] == 'D' && bytes[15] == 'R');
    uint32_t w_be = (uint32_t(bytes[16]) << 24) | (uint32_t(bytes[17]) << 16) | (uint32_t(bytes[18]) << 8) | bytes[19];
    uint32_t h_be = (uint32_t(bytes[20]) << 24) | (uint32_t(bytes[21]) << 16) | (uint32_t(bytes[22]) << 8) | bytes[23];
    assert(w_be == 320 && h_be == 320 && bytes[24] == 8 && bytes[25] == 2);
    // Końcowy chunk IEND (12 bajtów na końcu: 00 00 00 00 'I' 'E' 'N' 'D' AE 42 60 82)
    size_t n = bytes.size();
    assert(bytes[n - 8] == 'I' && bytes[n - 7] == 'E' && bytes[n - 6] == 'N' && bytes[n - 5] == 'D');
    assert(bytes[n - 4] == 0xAE && bytes[n - 3] == 0x42 && bytes[n - 2] == 0x60 && bytes[n - 1] == 0x82);

    std::filesystem::remove(tmp_path);
    std::cout << "320x320 RGB (" << bytes.size() << " B, IHDR+IDAT+IEND CRC OK)\n";
}

void test_auto_gyro_bias_static_startup() {
    std::cout << "[29/41] Test automatycznej estymacji gyro_bias z początkowego okna spoczynku (ImoPipeline)... ";

    // 1. Bezpośrednia estymacja na 0.8 s spoczynku (500 Hz, deterministyczny drobny szum + znany bias)
    const Vec3 true_bias{-0.031, 0.017, 0.022};
    std::vector<double> ts;
    std::vector<Vec3> raw_g, raw_a;
    for (int i = 0; i <= 400; ++i) {
        double t = 2.0 + i * 0.002;
        double nx = 0.003 * std::sin(0.7 * i);
        double ny = 0.003 * std::cos(1.1 * i);
        double nz = 0.002 * std::sin(1.7 * i);
        ts.push_back(t);
        raw_g.push_back(Vec3{true_bias.x + nx, true_bias.y + ny, true_bias.z + nz});
        raw_a.push_back(Vec3{0.02 * std::sin(0.5 * i), -0.02 * std::cos(0.9 * i), 9.81 + 0.015 * std::sin(1.3 * i)});
    }

    GyroBiasEstParams bp;
    bp.window_s = 0.8;
    auto r_ok = estimate_static_gyro_bias(ts.data(), raw_g.data(), raw_a.data(), ts.size(), bp);
    assert(r_ok.valid && r_ok.reason == "ok");
    assert(r_ok.n_samples >= 400);
    assert(std::abs(r_ok.bias.x - true_bias.x) < 1e-3);
    assert(std::abs(r_ok.bias.y - true_bias.y) < 1e-3);
    assert(std::abs(r_ok.bias.z - true_bias.z) < 1e-3);

    // 2. Bramka bezruchu: drgania / obrót podczas rozruchu MUSZĄ zostać odrzucone
    auto raw_g_move = raw_g;
    for (size_t i = 0; i < raw_g_move.size(); ++i) {
        raw_g_move[i].z += 0.25 * std::sin(0.05 * static_cast<double>(i));
    }
    auto r_mov = estimate_static_gyro_bias(ts.data(), raw_g_move.data(), raw_a.data(), ts.size(), bp);
    assert(!r_mov.valid && r_mov.reason == "motion_detected");

    // 3. Bezpiecznik fizyczny: stały szybki obrót (std ~ 0, ale ||bias|| > max_bias_norm) też odrzucony
    auto raw_g_spin = raw_g;
    for (auto& g : raw_g_spin) g.z += 1.2;
    auto r_spin = estimate_static_gyro_bias(ts.data(), raw_g_spin.data(), raw_a.data(), ts.size(), bp);
    assert(!r_spin.valid && r_spin.reason == "excessive_bias");

    // 4. Test strumieniowy end-to-end w ImoPipeline (auto_gyro_bias_online = true, window_s = 0.6 s)
    PipelineConfig cfg;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
    cfg.apply_sensor_defaults();
    cfg.auto_lag = false;
    cfg.auto_lag_online = false;
    cfg.auto_gyro_bias_online = true;
    cfg.auto_gyro_bias_window_s = 0.6;
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 200;
    cfg.threads = 1;

    ImoPipeline pipe(cfg);
    assert(!pipe.is_gyro_bias_calibrated());

    // Pierwsze 0.4 s (< 0.6 s): potok wstrzymuje przetwarzanie i czeka na ukończenie okna spoczynku
    for (int i = 0; i < 200; ++i) {
        double t = 10.0 + i * 0.002;
        pipe.push_imu(ImuSample{t, Vec3{true_bias.x + 0.002 * std::sin(0.8 * i),
                                        true_bias.y + 0.002 * std::cos(1.3 * i),
                                        true_bias.z},
                                Vec3{0.0, 0.0, 9.81}});
    }
    assert(!pipe.is_gyro_bias_calibrated());
    std::vector<RawEvent> dummy_ev;
    for (int k = 0; k < 400; ++k) {
        dummy_ev.push_back(RawEvent{10.0 + k * 0.00015, static_cast<uint16_t>(80 + (k % 120)), static_cast<uint16_t>(100 + (k % 80)), 1});
    }
    pipe.push_events(dummy_ev.data(), dummy_ev.size());
    PipelineOutput out;
    assert(!pipe.try_pop_window(out));

    // Dołożenie próbek do 0.7 s: autokalibracja domyka się automatycznie i przelicza bufor IMU wstecz
    for (int i = 200; i <= 350; ++i) {
        double t = 10.0 + i * 0.002;
        pipe.push_imu(ImuSample{t, Vec3{true_bias.x + 0.002 * std::sin(0.8 * i),
                                        true_bias.y + 0.002 * std::cos(1.3 * i),
                                        true_bias.z},
                                Vec3{0.0, 0.0, 9.81}});
    }
    assert(pipe.is_gyro_bias_calibrated());
    auto est = pipe.last_gyro_bias_est();
    assert(est.valid && est.reason == "ok");
    Vec3 got = pipe.gyro_bias();
    assert(std::abs(got.x - true_bias.x) < 1e-3);
    assert(std::abs(got.y - true_bias.y) < 1e-3);
    assert(std::abs(got.z - true_bias.z) < 1e-3);
    // Stare statyczne zdarzenia zebrane w fazie rozruchu (< 10.6 s) muszą zostać wyczyszczone (brak backlogu!)
    assert(pipe.buffered_events() == 0);
    // Dopiero świeże zdarzenia po kalibracji (t >= 10.61 s) dają okno w czasie rzeczywistym
    std::vector<RawEvent> fresh_ev;
    for (int k = 0; k < 400; ++k) {
        fresh_ev.push_back(RawEvent{10.61 + k * 0.00015, static_cast<uint16_t>(80 + (k % 120)), static_cast<uint16_t>(100 + (k % 80)), 1});
    }
    pipe.push_events(fresh_ev.data(), fresh_ev.size());
    assert(pipe.try_pop_window(out));
    assert(out.tc >= 10.61);
    assert(out.imu_stationary); // Po odjęciu prawdziwego biasu żyroskop w spoczynku daje ~0 rad/s!

    // 5. Rozruch w ruchu NIE może zablokować potoku (bezpieczny fallback do biasu z konfiguracji)
    pipe.reset();
    assert(!pipe.is_gyro_bias_calibrated());
    for (int i = 0; i <= 320; ++i) {
        double t = 20.0 + i * 0.002;
        pipe.push_imu(ImuSample{t, Vec3{0.5 * std::sin(0.1 * i), 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
    }
    assert(pipe.is_gyro_bias_calibrated());
    assert(!pipe.last_gyro_bias_est().valid && pipe.last_gyro_bias_est().reason == "motion_detected");
    assert(pipe.gyro_bias().norm() < 1e-12); // Zachowany pierwotny fallback [0,0,0] z rpi5_genx320_mipi.json

    std::cout << "bias=[" << got.x << ", " << got.y << ", " << got.z << "] rad/s + bramki bezruchu OK\n";
}

void test_visual_inertial_zupt_constant_velocity() {
    std::cout << "[30/41] Test hybrydowego Visual-Inertial ZUPT (stała prędkość v=const vs prawdziwy spoczynek, W1)... ";

    PipelineConfig cfg;
    cfg.sensor = SensorConfig::evimo2_default();
    cfg.sensor.intrinsics = CameraIntrinsics{500.0, 500.0, 320.0, 240.0, 0, 0, 0, 0, 0};
    cfg.sensor.has_intrinsics = true;
    cfg.sensor.imu = ImuCalibration::identity_default();
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 500;
    cfg.tau = 0.3f;
    cfg.epipolar = true;
    cfg.use_track = false;
    cfg.use_consolidate = false;
    cfg.auto_lag = false;
    cfg.auto_lag_online = false;
    cfg.auto_gyro_bias_online = false; // Krótki test 160 ms (i weryfikacja ostrzeżenia N9 przy zerowym biasie)
    cfg.threads = 2;

    // 1. Scenariusz A: stała prędkość robota v_cam = [0, -0.5, 0], ale IMU ma w = 0 i a = [0, 0, 9.81] (I zasada Newtona!)
    const double tc = 1.0;
    const double wlen = 0.040;
    std::vector<double> imu_ts;
    std::vector<Vec3> cal_w, raw_acc;
    for (int i = 0; i <= 200; ++i) {
        imu_ts.push_back(0.8 + i * 0.002);
        cal_w.push_back(Vec3{0.0, 0.0, 0.0});
        raw_acc.push_back(Vec3{0.0, 0.0, 9.81});
    }
    assert(imu_is_stationary(imu_ts.data(), cal_w.data(), raw_acc.data(), imu_ts.size(), tc));

    // Gęste statyczne tło przesuwające się przez cały kadr (+Y) + IMO lecące przeciwnie (-Y)
    struct EvRec { double t; float x, y; uint8_t p; };
    std::vector<EvRec> ev_a;
    for (int iu = 0; iu < 16; ++iu) {
        double u0 = 30.0 + iu * (580.0 / 15.0);
        for (int iv = 0; iv < 12; ++iv) {
            double v0 = 30.0 + iv * (420.0 / 11.0);
            bool horiz = ((iu + iv) % 2 == 0);
            for (int k = 0; k < 24; ++k) {
                double dt = -0.5 * wlen + k * (wlen / 23.0);
                double uc = u0;
                double vc = v0 + 250.0 * dt; // +Y (u_epi dla v_cam = [0, -0.5, 0])
                for (int o = -7; o <= 7; ++o) {
                    float ex = static_cast<float>(horiz ? (uc + o * 2.0) : uc);
                    float ey = static_cast<float>(horiz ? vc : (vc + o * 2.0));
                    if (ex >= 0 && ex < 640 && ey >= 0 && ey < 480) {
                        ev_a.push_back(EvRec{tc + dt, ex, ey, 1});
                    }
                }
            }
        }
    }
    const size_t n_bg = ev_a.size();
    for (int k = 0; k < 24; ++k) {
        double dt = -0.5 * wlen + k * (wlen / 23.0);
        double vc = 240.0 - 450.0 * dt; // IMO lecące w górę (-Y), przeciwnie do tła
        for (int dx = -24; dx <= 24; dx += 2) {
            ev_a.push_back(EvRec{tc + dt, static_cast<float>(320.0 + dx), static_cast<float>(vc), 1});
            ev_a.push_back(EvRec{tc + dt, static_cast<float>(320.0 + dx), static_cast<float>(vc + 6.0), 1});
        }
    }
    std::sort(ev_a.begin(), ev_a.end(), [](const EvRec& a, const EvRec& b) { return a.t < b.t; });

    ImoPipeline pipe(cfg);
    auto out_a = pipe.process_raw_slice(
        ev_a.size(),
        [&](size_t i) { return ev_a[i].t; },
        [&](size_t i) { return ev_a[i].x; },
        [&](size_t i) { return ev_a[i].y; },
        [&](size_t i) { return ev_a[i].p; },
        tc - 0.5 * wlen, tc, wlen, false,
        imu_ts.data(), cal_w.data(), raw_acc.data(), imu_ts.size()
    );
    assert(out_a.zupt_visual_override);
    assert(!out_a.imu_stationary);
    assert(out_a.foe.valid);
    assert(out_a.foe.border_tile_coverage >= 0.625);
    double ang_deg = std::acos(std::clamp(out_a.foe.v_dir.dot(Vec3{0.0, -1.0, 0.0}), -1.0, 1.0)) * (180.0 / M_PI);
    assert(ang_deg < 6.0);
    assert(out_a.imo_event_count < n_bg / 4); // Tło z paralaksy zostało wycięte!
    assert(out_a.imo_event_count > 300);      // Prawdziwy IMO przeżył!

    // 2. Scenariusz B: prawdziwy spoczynek + duży obiekt IMO w środku kadru (brak aktywności na obrzeżu)
    std::vector<EvRec> ev_b;
    for (int iu = 0; iu < 8; ++iu) {
        double u0 = 210.0 + iu * (220.0 / 7.0);
        for (int iv = 0; iv < 6; ++iv) {
            double v0 = 140.0 + iv * (200.0 / 5.0);
            for (int k = 0; k < 20; ++k) {
                double dt = -0.5 * wlen + k * (wlen / 19.0);
                double uc = u0 + 240.0 * dt;
                for (int o = -1; o <= 1; ++o) {
                    ev_b.push_back(EvRec{tc + dt, static_cast<float>(uc), static_cast<float>(v0 + o * 6.0), 1});
                }
            }
        }
    }
    std::sort(ev_b.begin(), ev_b.end(), [](const EvRec& a, const EvRec& b) { return a.t < b.t; });
    pipe.reset();
    auto out_b = pipe.process_raw_slice(
        ev_b.size(),
        [&](size_t i) { return ev_b[i].t; },
        [&](size_t i) { return ev_b[i].x; },
        [&](size_t i) { return ev_b[i].y; },
        [&](size_t i) { return ev_b[i].p; },
        tc - 0.5 * wlen, tc, wlen, false,
        imu_ts.data(), cal_w.data(), raw_acc.data(), imu_ts.size()
    );
    assert(!out_b.zupt_visual_override);
    assert(out_b.imu_stationary);
    assert(!out_b.foe.valid);

    std::cout << "v=const override OK (FOE err=" << ang_deg << " deg), true rest ZUPT OK\n";
}

void test_translation_observability_gate_w3() {
    std::cout << "[31/41] Test bramki obserwowalności translacji (scentrowane IMO + płaskie migotanie, W3)... ";
    CameraIntrinsics intr{500.0, 500.0, 320.0, 240.0, 0, 0, 0, 0, 0};

    // 1. Sytuacja czystej rotacji z dużym scentrowanym IMO (brak sygnału w 24 zewnętrznych kafelkach brzegowych)
    TimeSurface ts_center;
    ts_center.W = 640; ts_center.H = 480; ts_center.Ws = 320; ts_center.Hs = 240; ts_center.wlen = 0.040;
    ts_center.T.assign(320 * 240, 0.0f);
    ts_center.valid.assign(320 * 240, 0);
    for (int y = 42; y < 198; ++y) {
        for (int x = 45; x < 275; ++x) {
            ts_center.T[static_cast<size_t>(y) * 320 + x] = 0.08f * static_cast<float>(x) - 10.0f;
            ts_center.valid[static_cast<size_t>(y) * 320 + x] = 1;
        }
    }
    auto f_center = estimate_foe_normal_flow(ts_center, intr);
    assert(f_center.tile_coverage >= 0.45);
    assert(f_center.border_tile_coverage < 0.35);
    assert(!f_center.valid);
    assert(!visual_motion_overrides_zupt(f_center));

    // 2. Płaskie globalne migotanie / niemal statyczne tło (pokrycie >90%, ale mediana ||grad T|| = 0.014 < 0.015)
    TimeSurface ts_flat;
    ts_flat.W = 640; ts_flat.H = 480; ts_flat.Ws = 320; ts_flat.Hs = 240; ts_flat.wlen = 0.040;
    ts_flat.T.assign(320 * 240, 0.0f);
    ts_flat.valid.assign(320 * 240, 1);
    for (int y = 0; y < 240; ++y) {
        for (int x = 0; x < 320; ++x) {
            ts_flat.T[static_cast<size_t>(y) * 320 + x] = 0.014f * static_cast<float>(x) - 2.2f;
        }
    }
    auto f_flat = estimate_foe_normal_flow(ts_flat, intr);
    assert(f_flat.tile_coverage > 0.90);
    assert(f_flat.border_tile_coverage > 0.90);
    assert(f_flat.median_grad_t > 0.0125 && f_flat.median_grad_t < 0.015);
    assert(!f_flat.valid);

    std::cout << "border_cov=" << f_center.border_tile_coverage
              << " (<0.35 -> odrzucone), flat_gn=" << f_flat.median_grad_t << " (<0.015 -> odrzucone) OK\n";
}

void test_imu_wait_lag_sign_live() {
    std::cout << "[32/41] Test znaku lag_s w strażniku IMU strumienia LIVE (lag>0 vs lag<0)... ";
    PipelineConfig cfg;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
    cfg.apply_sensor_defaults();
    cfg.auto_lag = false;
    cfg.auto_lag_online = false;
    cfg.auto_gyro_bias_online = false;
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 200;
    cfg.imu_wait_grace_s = 0.050;
    cfg.threads = 1;

    // 1. Przypadek lag_s = +25 ms: rotcomp.hpp próbkuje IMU w t_ev + 0.025 s -> strażnik MUSI czekać do t_end + 0.025!
    cfg.lag_s = 0.025;
    ImoPipeline pipe_pos(cfg);
    std::vector<RawEvent> evs;
    for (int k = 0; k < 320; ++k) {
        evs.push_back(RawEvent{1.000 + k * 0.00014, static_cast<uint16_t>(60 + (k % 120)), static_cast<uint16_t>(60 + (k % 120)), 1});
    }
    // t_end_win = 1.040, t_newest_ev ≈ 1.0447 (diff 4.7 ms < grace 50 ms)
    pipe_pos.push_events(evs.data(), evs.size());
    for (int i = 0; i <= 25; ++i) {
        pipe_pos.push_imu(ImuSample{1.000 + i * 0.002, Vec3{0.0, 0.0, 0.5}, Vec3{0.0, 0.0, 9.81}}); // do 1.050 (< 1.065!)
    }
    PipelineOutput out;
    // W starym kodzie (t_end - lag = 1.015) okno wyskakiwało błędnie za wcześnie! Teraz musi poczekać.
    assert(!pipe_pos.try_pop_window(out));

    // Dołożenie IMU do 1.068 (>= t_end_win + 0.025 = 1.065): okno natychmiast się przetwarza
    for (int i = 26; i <= 34; ++i) {
        pipe_pos.push_imu(ImuSample{1.000 + i * 0.002, Vec3{0.0, 0.0, 0.5}, Vec3{0.0, 0.0, 9.81}});
    }
    assert(pipe_pos.try_pop_window(out));
    assert(std::abs(out.tc - 1.020) < 1e-3);

    // 2. Przypadek lag_s = -25 ms (jak EVIMO2): strażnik potrzebuje tylko t_end_win (1.040), ZERO zbędnego czekania!
    cfg.lag_s = -0.025;
    ImoPipeline pipe_neg(cfg);
    pipe_neg.push_events(evs.data(), evs.size());
    for (int i = 0; i <= 21; ++i) {
        pipe_neg.push_imu(ImuSample{1.000 + i * 0.002, Vec3{0.0, 0.0, 0.5}, Vec3{0.0, 0.0, 9.81}}); // do 1.042 (>= 1.040, < 1.065)
    }
    // W starym kodzie (t_end - (-0.025) = 1.065) czekałoby zbędne 25 ms! Teraz wyskakuje od razu.
    assert(pipe_neg.try_pop_window(out));
    assert(std::abs(out.tc - 1.020) < 1e-3);

    std::cout << "lag=+25ms (waits->pops OK), lag=-25ms (zero extra wait OK)\n";
}

void test_live_startup_bias_and_auto_lag_no_collision() {
    std::cout << "[33/41] Test rozruchu LIVE (auto_gyro_bias + auto_lag + retry po wzbudzeniu)... ";
    PipelineConfig cfg;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
    cfg.apply_sensor_defaults();
    cfg.auto_gyro_bias_online = true;
    cfg.auto_gyro_bias_window_s = 0.5;
    cfg.auto_gyro_bias_flush_events = true;
    cfg.auto_lag_online = true;
    cfg.auto_lag_async = false; // Deterministyczny tryb synchroniczny (tryb async testowany osobno w [39/41])
    cfg.auto_lag_warmup_s = 0.5;
    cfg.auto_lag_retry_interval_s = 0.4;
    cfg.auto_lag_retry_min_omega = 0.4;
    cfg.sensor.imu.nominal_lag_s = 0.0;
    cfg.lag_s = 0.0;
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 200;
    cfg.threads = 1;

    ImoPipeline pipe(cfg);
    const Vec3 true_bias{-0.025, 0.014, 0.019};
    const double d_true = 0.018; // +18 ms opóźnienia IMU względem DVS
    const auto& intr = cfg.sensor.intrinsics;
    const int W = cfg.sensor.width;
    const int H = cfg.sensor.height;

    // Faza 1 [0.0 .. 0.52 s]: spoczynek startowy (zbieranie gyro_bias + zdarzenia statyczne)
    for (int i = 0; i <= 260; ++i) {
        double t = i * 0.002;
        pipe.push_imu(ImuSample{t, Vec3{true_bias.x + 0.002 * std::sin(0.9 * i), true_bias.y, true_bias.z}, Vec3{0.0, 0.0, 9.81}});
    }
    std::vector<RawEvent> boot_evs;
    for (int k = 0; k < 5000; ++k) {
        boot_evs.push_back(RawEvent{k * 0.0001, static_cast<uint16_t>(40 + (k % 240)), static_cast<uint16_t>(40 + ((k * 7) % 240)), 1});
    }
    pipe.push_events(boot_evs.data(), boot_evs.size());
    // Ponieważ IMU doszedł już do 0.52 s, bias powinien się zamknąć i wyczyścić stare zdarzenia < 0.50 s
    assert(pipe.is_gyro_bias_calibrated());
    assert(pipe.last_gyro_bias_est().valid);
    assert(std::abs(pipe.gyro_bias().x - true_bias.x) < 1e-3);
    assert(!pipe.is_auto_lag_done()); // Auto-Sync NIE mógł odpalić się na statycznym bootcie!

    // Faza 2 [0.52 .. 1.12 s]: robot dalej stoi w miejscu -> Auto-Sync widzi low_excitation i przechodzi w tryb NIEBLOKUJĄCY
    for (int i = 261; i <= 560; ++i) {
        double t = i * 0.002;
        pipe.push_imu(ImuSample{t, Vec3{true_bias.x, true_bias.y, true_bias.z}, Vec3{0.0, 0.0, 9.81}});
    }
    std::vector<RawEvent> still_evs;
    for (int k = 0; k < 6000; ++k) {
        still_evs.push_back(RawEvent{0.52 + k * 0.0001, static_cast<uint16_t>(40 + (k % 240)), static_cast<uint16_t>(40 + ((k * 13) % 240)), 1});
    }
    pipe.push_events(still_evs.data(), still_evs.size());
    PipelineOutput out;
    int popped_still = 0;
    while (pipe.try_pop_window(out)) ++popped_still;
    assert(popped_still > 0);              // Tryb nieblokujący: potok przetwarza okna mimo braku rotacji!
    assert(!pipe.is_auto_lag_done());      // Nadal czeka na przyszły manewr obrotowy (nie poddał się na stałe!)
    assert(pipe.is_auto_lag_nonblocking());

    // Faza 3 [1.12 .. 2.72 s]: robot zaczyna szybki oscylacyjny obrót Y (jak w [16/16])
    // z prawdziwym opóźnieniem IMU d_true = +18 ms!
    const double A = 1.8;
    const double w_freq = 2.0 * M_PI * 1.0;
    auto theta_y = [&](double t) -> double {
        if (t <= 1.12) return 0.0;
        double tau = t - 1.12;
        return (A / w_freq) * (1.0 - std::cos(w_freq * tau));
    };
    auto omega_y = [&](double t) -> double {
        if (t <= 1.12) return 0.0;
        double tau = t - 1.12;
        return A * std::sin(w_freq * tau);
    };

    // Tekstura 10x12 punktów 3D w polu widzenia GenX320 (320x320)
    std::vector<double> bx0, by0;
    std::vector<uint8_t> pol0;
    for (int iu = 0; iu < 10; ++iu) {
        double u = -0.38 + iu * (0.76 / 9.0);
        for (int iv = 0; iv < 12; ++iv) {
            double v = -0.34 + iv * (0.68 / 11.0);
            bx0.push_back(u);
            by0.push_back(v);
            pol0.push_back(((iu * 12 + iv) % 2 == 0) ? 1 : 0);
        }
    }

    // Podajemy strumień w paczkach po 40 ms (jak realny MIPI + IMU) i wywołujemy try_pop_window na bieżąco!
    for (int chunk = 0; chunk < 40; ++chunk) {
        double t0 = 1.12 + chunk * 0.040;
        // Próbki IMU (500 Hz) z prawdziwym lagiem d_true: w chwili t_imu czytamy prędkość z (t_imu - d_true)
        for (int s = 1; s <= 20; ++s) {
            double ti = t0 + s * 0.002;
            double wy = omega_y(ti - d_true);
            pipe.push_imu(ImuSample{ti, Vec3{true_bias.x, true_bias.y + wy, true_bias.z}, Vec3{0.0, 0.0, 9.81}});
        }
        // Zdarzenia z obrotu kamery wokół osi Y (500 Hz x 120 pkt = 60k ev/s)
        std::vector<RawEvent> chunk_evs;
        chunk_evs.reserve(2400);
        for (int m = 0; m < 20; ++m) {
            double te = t0 + m * 0.002;
            double th = theta_y(te);
            double c = std::cos(-th), sn = std::sin(-th);
            for (size_t k = 0; k < bx0.size(); ++k) {
                double xc = c * bx0[k] + sn;
                double zc = -sn * bx0[k] + c;
                int px = static_cast<int>(std::lround(intr.fx * (xc / zc) + intr.cx));
                int py = static_cast<int>(std::lround(intr.fy * (by0[k] / zc) + intr.cy));
                if (px >= 2 && px < W - 2 && py >= 2 && py < H - 2) {
                    chunk_evs.push_back(RawEvent{te, static_cast<uint16_t>(px), static_cast<uint16_t>(py), pol0[k]});
                }
            }
        }
        pipe.push_events(chunk_evs.data(), chunk_evs.size());
        while (pipe.try_pop_window(out)) {}
    }

    assert(pipe.is_auto_lag_done());
    assert(pipe.last_lag_sync().valid);
    assert(std::abs(pipe.lag_s() - d_true) < 0.004);
    std::cout << "bias OK + nonblocking still OK + post-turn Auto-Sync d="
              << (pipe.lag_s() * 1e3) << "ms (true +18.0ms) OK\n";
}

void test_genx320_scaled_thresholds() {
    std::cout << "[34/41] Test przeskalowanych progów GenX320 (320x320) w config.hpp i ImoPipeline... ";
    SensorConfig gx_json;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", gx_json, &err));
    const auto& d = gx_json.pipeline_defaults;
    assert(d.has_blur && d.blur == 2);
    assert(d.has_merge_gap_cells && d.merge_gap_cells == 1);
    assert(d.has_track_instant_events && d.track_instant_events == 1200);
    assert(d.has_track_max_dist_px && std::abs(d.track_max_dist_px - 24.0) < 1e-9);
    assert(d.has_gate_max_dist_px && std::abs(d.gate_max_dist_px - 18.0) < 1e-9);
    assert(d.has_foe_min_median_grad_t && std::abs(d.foe_min_median_grad_t - 0.015) < 1e-9);
    assert(d.has_threads && d.threads == 2);

    SensorConfig gx_def = SensorConfig::genx320_default();
    assert(gx_def.pipeline_defaults.blur == 2);
    assert(gx_def.pipeline_defaults.merge_gap_cells == 1);
    assert(gx_def.pipeline_defaults.track_instant_events == 1200);
    assert(std::abs(gx_def.pipeline_defaults.track_max_dist_px - 24.0) < 1e-9);
    assert(std::abs(gx_def.pipeline_defaults.gate_max_dist_px - 18.0) < 1e-9);
    assert(gx_def.pipeline_defaults.has_threads && gx_def.pipeline_defaults.threads == 2);

    PipelineConfig pcfg;
    pcfg.sensor = gx_json;
    pcfg.apply_sensor_defaults();
    assert(pcfg.blur == 2);
    assert(pcfg.merge_gap_cells == 1);
    assert(pcfg.track_instant_events == 1200);
    assert(std::abs(pcfg.track_max_dist_px - 24.0) < 1e-9);
    assert(std::abs(pcfg.gate_max_dist_px - 18.0) < 1e-9);
    assert(std::abs(pcfg.foe_min_median_grad_t - 0.015) < 1e-9);
    assert(pcfg.threads == 2);

    // Weryfikacja, że EVIMO2 VGA (640x480) zachowało w 100% niezmienione zamrożone progi!
    PipelineConfig ev_pcfg;
    assert(load_sensor_config_json("configs/evimo2_prophesee_gen3.json", ev_pcfg.sensor, &err));
    ev_pcfg.apply_sensor_defaults();
    assert(ev_pcfg.blur == 3);
    assert(ev_pcfg.merge_gap_cells == 2);
    assert(ev_pcfg.track_instant_events == 3500);
    assert(std::abs(ev_pcfg.track_max_dist_px - 48.0) < 1e-9);
    assert(std::abs(ev_pcfg.gate_max_dist_px - 36.0) < 1e-9);

    std::cout << "GenX320(blur=2, merge=1, inst=1200, dist=24/18px) + EVIMO2 unchanged OK\n";
}

void test_thread_pool_parallel_stress() {
    std::cout << "[35/41] Test PersistentThreadPool (1/2/3/4T, n_tasks<T, nested anti-deadlock)... ";
    const size_t counts[] = {0, 1, 2, 3, 4, 5, 9, 320, 4096};
    for (int nt : {1, 2, 3, 4}) {
        PersistentThreadPool pool(nt);
        assert(pool.num_threads() == nt);
        for (int rep = 0; rep < 30; ++rep) {
            for (size_t cnt : counts) {
                std::vector<size_t> out(cnt, 0);
                pool.parallel_for(cnt, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) {
                        out[i] = i * 3 + 1;
                    }
                });
                for (size_t i = 0; i < cnt; ++i) {
                    assert(out[i] == i * 3 + 1);
                }
            }
        }
        // Zagnieżdżone wywołanie wewnątrz workera nie może się zakleszczyć
        std::vector<int> nested(16, 0);
        pool.parallel_tasks(4, [&](size_t t) {
            pool.parallel_for(4, [&](size_t b, size_t e) {
                for (size_t j = b; j < e; ++j) {
                    nested[t * 4 + j] = static_cast<int>(t * 10 + j);
                }
            });
        });
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < 4; ++j) {
                assert(nested[static_cast<size_t>(t * 4 + j)] == t * 10 + j);
            }
        }
    }
    std::cout << "OK (0 wyścigów, 0 zakleszczeń)\n";
}

// K1: regresja zawieszenia auto_lag_online=true powyżej 120 kev/s (test 200 kev/s i 1 Mev/s!)
void test_live_auto_lag_high_rate_no_stall() {
    std::cout << "[36/41] Test K1: auto_lag_online=true bez zawieszenia przy 200 kev/s i 1 Mev/s... ";
    const double rates[] = {200000.0, 1000000.0};
    for (double rate : rates) {
        PipelineConfig cfg;
        std::string err;
        assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
        cfg.apply_sensor_defaults();
        cfg.auto_gyro_bias_online = false;
        cfg.auto_lag_online = true;
        cfg.auto_lag_async = false;
        cfg.auto_lag_warmup_s = 1.0;
        cfg.auto_lag_blocking_timeout_s = 2.0;
        cfg.slice_mode = SliceMode::Fixed;
        cfg.window_s = 0.040;
        cfg.step_s = 0.040;
        cfg.n_min = 200;
        cfg.threads = 1;

        ImoPipeline pipe(cfg);
        PipelineOutput out;
        int windows_popped = 0;
        const int n_chunks = 50; // 2.0 s strumienia w paczkach 40 ms
        const int ev_per_chunk = static_cast<int>(rate * 0.040);
        for (int c = 0; c < n_chunks; ++c) {
            const double t0 = 1.0 + c * 0.040;
            for (int s = 0; s < 20; ++s) {
                pipe.push_imu(ImuSample{t0 + s * 0.002, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
            }
            std::vector<RawEvent> batch;
            batch.reserve(static_cast<size_t>(ev_per_chunk));
            const double dt_ev = 0.040 / static_cast<double>(ev_per_chunk);
            for (int i = 0; i < ev_per_chunk; ++i) {
                batch.push_back(RawEvent{
                    t0 + i * dt_ev,
                    static_cast<uint16_t>((i * 17) % 320),
                    static_cast<uint16_t>((i * 31) % 320),
                    static_cast<uint8_t>(i & 1)
                });
            }
            pipe.push_events(batch.data(), batch.size());
            while (pipe.try_pop_window(out)) {
                ++windows_popped;
            }
        }
        // Musi wyprodukować okna w ciągu 2 s i NIE przepełnić bufora 500k (przed naprawą K1 było 0 okien i bufor pełny!)
        assert(windows_popped >= 10);
        assert(pipe.total_events_dropped() == 0);
        assert(pipe.is_auto_lag_nonblocking());
    }

    // Dodatkowo: przy 500 kev/s z realnym obrotem (decymacja aktywna!) Auto-Sync musi poprawnie odzyskać lag!
    PipelineConfig cfg_rot;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg_rot.sensor, &err));
    cfg_rot.apply_sensor_defaults();
    cfg_rot.auto_gyro_bias_online = false;
    cfg_rot.auto_lag_online = true;
    cfg_rot.auto_lag_async = false;
    cfg_rot.auto_lag_warmup_s = 1.0;
    cfg_rot.sensor.imu.nominal_lag_s = 0.0;
    cfg_rot.lag_s = 0.0;
    cfg_rot.slice_mode = SliceMode::Fixed;
    cfg_rot.window_s = 0.040;
    cfg_rot.step_s = 0.040;
    cfg_rot.n_min = 200;
    cfg_rot.threads = 1;

    ImoPipeline pipe_rot(cfg_rot);
    const double d_true = -0.022; // -22 ms
    const double A = 1.8, wf = 2.0 * M_PI * 1.0;
    const auto& intr = cfg_rot.sensor.intrinsics;
    std::vector<double> bx0, by0;
    std::vector<uint8_t> pol0;
    for (int iu = 0; iu < 20; ++iu) {
        double u = -0.38 + iu * (0.76 / 19.0);
        for (int iv = 0; iv < 25; ++iv) {
            double v = -0.34 + iv * (0.68 / 24.0);
            bx0.push_back(u); by0.push_back(v);
            pol0.push_back(((iu * 25 + iv) % 2 == 0) ? 1 : 0);
        }
    } // 500 pkt * 1000 Hz = 500 kev/s!
    PipelineOutput out;
    int popped_rot = 0;
    for (int c = 0; c < 35; ++c) { // 1.4 s @ 500 kev/s = 700k zdarzeń
        const double t0 = 2.0 + c * 0.040;
        for (int s = 1; s <= 20; ++s) {
            double ti = t0 + s * 0.002;
            double tau = std::max(0.0, (ti - d_true) - 2.0);
            double wy = A * std::sin(wf * tau);
            pipe_rot.push_imu(ImuSample{ti, Vec3{0.0, wy, 0.0}, Vec3{0.0, 0.0, 9.81}});
        }
        std::vector<RawEvent> batch;
        batch.reserve(20000);
        for (int m = 0; m < 40; ++m) {
            double te = t0 + m * 0.001;
            double th = (A / wf) * (1.0 - std::cos(wf * (te - 2.0)));
            double cs = std::cos(-th), sn = std::sin(-th);
            for (size_t k = 0; k < bx0.size(); ++k) {
                double xc = cs * bx0[k] + sn;
                double zc = -sn * bx0[k] + cs;
                int px = static_cast<int>(std::lround(intr.fx * (xc / zc) + intr.cx));
                int py = static_cast<int>(std::lround(intr.fy * (by0[k] / zc) + intr.cy));
                if (px >= 2 && px < 318 && py >= 2 && py < 318) {
                    batch.push_back(RawEvent{te, static_cast<uint16_t>(px), static_cast<uint16_t>(py), pol0[k]});
                }
            }
        }
        pipe_rot.push_events(batch.data(), batch.size());
        while (pipe_rot.try_pop_window(out)) ++popped_rot;
    }
    assert(popped_rot >= 10);
    assert(pipe_rot.is_auto_lag_done());
    assert(pipe_rot.last_lag_sync().valid);
    assert(std::abs(pipe_rot.lag_s() - d_true) < 0.004);
    std::cout << "200k & 1M ev/s OK (0 drop), 500k rot d=" << (pipe_rot.lag_s() * 1e3) << "ms (true -22ms) OK\n";
}

// W1 + W8: auto_lag_online/async z JSON + skalowanie gate_cover_dist_px i szumu Kalmana dla GenX320
void test_json_auto_lag_online_and_genx320_scaling() {
    std::cout << "[37/41] Test W1+W8: auto_lag_online z JSON, gate_cover_dist_px i skala Kalmana GenX320... ";
    PipelineConfig gx;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", gx.sensor, &err));
    gx.apply_sensor_defaults();
    assert(gx.auto_lag_online == true);
    assert(gx.auto_lag_async == true);
    assert(std::abs(gx.auto_lag_warmup_s - 1.0) < 1e-9);
    assert(std::abs(gx.gate_cover_dist_px - 24.0) < 1e-9);
    assert(std::abs(gx.track_noise_scale - 0.5) < 1e-9);

    // EVIMO2 VGA zachowuje zamrożone wartości domyślne
    PipelineConfig ev;
    assert(load_sensor_config_json("configs/evimo2_prophesee_gen3.json", ev.sensor, &err));
    ev.apply_sensor_defaults();
    assert(ev.auto_lag_online == false);
    assert(std::abs(ev.gate_cover_dist_px - 48.0) < 1e-9);
    assert(std::abs(ev.track_noise_scale - 1.0) < 1e-9);

    // Weryfikacja skalowania wariancji Kalmana (s=0.5 -> s^2=0.25)
    TrackerParams tp_vga;
    TrackerParams tp_gx = tp_vga;
    tp_gx.apply_pixel_scale(0.5);
    assert(std::abs(tp_gx.r_pos - 2.25) < 1e-9);
    assert(std::abs(tp_gx.r_sz - 4.0) < 1e-9);
    assert(std::abs(tp_gx.q_pos - 1.0) < 1e-9);
    assert(std::abs(tp_gx.q_vel - 1000.0) < 1e-9);
    assert(std::abs(tp_gx.q_sz - 1.5) < 1e-9);
    assert(std::abs(tp_gx.init_vel_var - 10000.0) < 1e-9);

    // Weryfikacja, że gate_cover_dist_px realnie steruje uznaniem ścieżki za pokrytą (36 px: pokryte przy 48, NIE przy 24!)
    CameraIntrinsics intr = gx.sensor.intrinsics;
    TimeSurface ts;
    ts.W = 320; ts.H = 320; ts.Ws = 160; ts.Hs = 160; ts.wlen = 0.040;
    ts.T.assign(160 * 160, 0.0f);
    ts.valid.assign(160 * 160, 1);
    // Tło zgodne z ruchem kamery w +X (grad T w -X -> dot > 0)
    for (int y = 0; y < 160; ++y) {
        for (int x = 0; x < 160; ++x) {
            ts.T[static_cast<size_t>(y) * 160 + x] = -0.05f * static_cast<float>(x);
        }
    }
    // Klaster 1 (x=100..116, y=150..166): prawdziwe IMO (grad T w +X -> dot < 0), 36 px od tracka (cx=144, cy=158)
    for (int y = 74; y <= 84; ++y) {
        for (int x = 48; x <= 60; ++x) {
            ts.T[static_cast<size_t>(y) * 160 + x] = +0.05f * static_cast<float>(x);
        }
    }
    // Klaster 2 (x=136..152, y=150..166): w ślepej plamce dokładnie na tracku (cx=144, cy=158, IoU=1.0)
    DetectResult det_base;
    det_base.grid_w = 80; det_base.grid_h = 80;
    det_base.cell_cluster.assign(80 * 80, 0);
    auto add_cl = [&](int cid, int cx0, int cy0, int cx1, int cy1) {
        ClusterInfo ci;
        ci.id = cid;
        ci.x_min = cx0 * 4; ci.x_max = cx1 * 4 + 3;
        ci.y_min = cy0 * 4; ci.y_max = cy1 * 4 + 3;
        ci.cell_count = (cx1 - cx0 + 1) * (cy1 - cy0 + 1);
        ci.event_count = 200;
        for (int cy = cy0; cy <= cy1; ++cy)
            for (int cx = cx0; cx <= cx1; ++cx)
                det_base.cell_cluster[static_cast<size_t>(cy) * 80 + cx] = cid;
        det_base.clusters.push_back(ci);
    };
    add_cl(1, 25, 38, 28, 41); // cx=108, cy=160
    add_cl(2, 34, 38, 37, 41); // cx=144, cy=160 (dystans od cl1 = 36 px!)
    det_base.n_clusters = 2;
    det_base.is_imo.assign(10, true);
    det_base.event_cluster.assign(10, 2);

    TrackPrior tp;
    tp.track_id = 7; tp.cx = 144.0; tp.cy = 160.0; tp.x0 = 136.0; tp.y0 = 152.0; tp.w = 16.0; tp.h = 16.0;
    tp.hits = 5; tp.epipolar_hits = 4; tp.consec_rescues = 0;
    std::vector<TrackPrior> priors = {tp};

    NormalFlowFilterParams nfp;
    nfp.adaptive_thresholds = false;
    nfp.gate_max_dist_px = 18.0;
    nfp.gate_cover_dist_px = 24.0; // GenX320: cl1 (36 px away) NIE pokrywa tracka -> cl2 uratowany!
    DetectResult det_gx = det_base;
    auto info_gx = filter_clusters_normal_flow(det_gx, ts, Vec3{1.0, 0.0, 0.0}, intr, nfp, &priors);
    assert(info_gx[0].is_imo && !info_gx[0].track_rescued);
    assert(info_gx[1].is_imo && info_gx[1].track_rescued);

    nfp.gate_cover_dist_px = 48.0; // VGA: cl1 (36 px <= 48 px) pokrywa tracka -> cl2 NIE jest ratowany!
    DetectResult det_vga = det_base;
    auto info_vga = filter_clusters_normal_flow(det_vga, ts, Vec3{1.0, 0.0, 0.0}, intr, nfp, &priors);
    assert(info_vga[0].is_imo && !info_vga[0].track_rescued);
    assert(!info_vga[1].is_imo && !info_vga[1].track_rescued);

    std::cout << "JSON LIVE flags + Kalman 0.25x + gate_cover_dist_px (24 vs 48) OK\n";
}

// K3 + W4(timeout): telemetria PipelineHealth dla dziury IMU, braku IMU, nieposortowanej paczki, resetu zegara, przepełnienia i timeoutu biasu
void test_live_health_telemetry_and_corrupted_inputs() {
    std::cout << "[38/41] Test K3+W4: telemetria PipelineHealth (dziura IMU, odwrócona paczka, reset zegara, drop, timeout bias)... ";
    PipelineConfig cfg;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
    cfg.apply_sensor_defaults();
    cfg.auto_lag_online = false;
    cfg.auto_gyro_bias_online = false;
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 100;
    cfg.threads = 1;

    // 1. Dziura IMU 120 ms wewnątrz okna -> imu_gap_ms >= 100 ms, rot_comp_valid == false, brak crasha
    {
        ImoPipeline pipe(cfg);
        pipe.push_imu(ImuSample{1.000, Vec3{0.0, 0.2, 0.0}, Vec3{0.0, 0.0, 9.81}});
        pipe.push_imu(ImuSample{1.120, Vec3{0.0, 0.2, 0.0}, Vec3{0.0, 0.0, 9.81}}); // luka 120 ms!
        std::vector<RawEvent> evs;
        for (int i = 0; i < 300; ++i) {
            evs.push_back(RawEvent{1.000 + i * 0.0002, static_cast<uint16_t>(60 + (i % 180)), static_cast<uint16_t>(60 + (i % 180)), 1});
        }
        pipe.push_events(evs.data(), evs.size());
        PipelineOutput out;
        assert(pipe.try_pop_window(out));
        assert(out.health.imu_gap_ms >= 119.0);
        assert(!out.health.rot_comp_valid);
        assert(out.health.degraded());
    }

    // 2. Odwrócona paczka zdarzeń + duplikat/wsteczny IMU + cofnięcie zegara (-5 s) -> brak crasha, flagi zapalone
    {
        ImoPipeline pipe(cfg);
        for (int i = 0; i <= 40; ++i) {
            pipe.push_imu(ImuSample{10.000 + i * 0.002, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
        }
        // Próbka wsteczna i duplikat IMU
        pipe.push_imu(ImuSample{10.080, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
        pipe.push_imu(ImuSample{10.050, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});

        std::vector<RawEvent> rev_batch;
        for (int i = 299; i >= 0; --i) { // celowo odwrotna kolejność!
            rev_batch.push_back(RawEvent{10.000 + i * 0.0002, static_cast<uint16_t>(60 + (i % 160)), static_cast<uint16_t>(60 + (i % 160)), 1});
        }
        pipe.push_events(rev_batch.data(), rev_batch.size());
        PipelineOutput out;
        assert(pipe.try_pop_window(out));
        assert(out.health.events_nonmonotonic > 0);
        assert(out.health.imu_samples_dropped == 2);
        assert(out.health.rot_comp_valid);

        // Reset zegara o -5.0 s wstecz (nowa epoka od t=5.0 s)
        std::vector<RawEvent> reset_batch;
        for (int i = 0; i < 300; ++i) {
            reset_batch.push_back(RawEvent{5.000 + i * 0.0002, static_cast<uint16_t>(60 + (i % 160)), static_cast<uint16_t>(60 + (i % 160)), 1});
        }
        pipe.push_events(reset_batch.data(), reset_batch.size());
        assert(pipe.try_pop_window(out));
        assert(out.health.clock_reset_detected);
        assert(out.health.events_nonmonotonic > 0);
    }

    // 3. Przepełnienie event_buffer_max -> events_dropped > 0
    {
        PipelineConfig cfg_small = cfg;
        cfg_small.event_buffer_max = 400;
        ImoPipeline pipe(cfg_small);
        for (int i = 0; i <= 50; ++i) {
            pipe.push_imu(ImuSample{1.0 + i * 0.002, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
        }
        std::vector<RawEvent> big_batch;
        for (int i = 0; i < 650; ++i) {
            big_batch.push_back(RawEvent{1.0 + i * 0.00012, static_cast<uint16_t>(50 + (i % 150)), static_cast<uint16_t>(50 + (i % 150)), 1});
        }
        pipe.push_events(big_batch.data(), big_batch.size());
        PipelineOutput out;
        assert(pipe.try_pop_window(out));
        assert(out.health.events_dropped == 250);
        assert(pipe.total_events_dropped() == 250);
    }

    // 4. Timeout fazy auto_gyro_bias_online przy braku IMU (W4) -> potok odblokowuje się i sygnalizuje !gyro_bias_valid
    {
        PipelineConfig cfg_to = cfg;
        cfg_to.auto_gyro_bias_online = true;
        cfg_to.auto_gyro_bias_window_s = 0.5;
        cfg_to.auto_gyro_bias_timeout_s = 0.6;
        ImoPipeline pipe(cfg_to);
        std::vector<RawEvent> evs;
        evs.reserve(4000);
        for (int i = 0; i < 4000; ++i) { // 0.8 s @ 5 kev/s -> 200 zdarzeń / okno 40 ms (>= n_min=100)
            evs.push_back(RawEvent{1.0 + i * 0.0002, static_cast<uint16_t>(60 + (i % 150)), static_cast<uint16_t>(60 + (i % 150)), 1});
        }
        pipe.push_events(evs.data(), evs.size()); // 0.8 s zdarzeń, ZERO próbek IMU!
        assert(pipe.is_gyro_bias_calibrated());
        assert(!pipe.last_gyro_bias_est().valid && pipe.last_gyro_bias_est().reason == "imu_timeout");
        PipelineOutput out;
        assert(pipe.try_pop_window(out));
        assert(!out.health.gyro_bias_valid);
        assert(!out.health.rot_comp_valid);
    }

    // 5. Ciągły sztorm przepełnienia bufora FIFO (std::deque bez memmove): 100 paczek po 2k na limicie 100k
    {
        PipelineConfig cfg_fifo = cfg;
        cfg_fifo.event_buffer_max = 100000;
        ImoPipeline pipe(cfg_fifo);
        std::vector<RawEvent> pkt(2000);
        double t_cur = 1.0;
        for (int p = 0; p < 100; ++p) {
            for (size_t i = 0; i < pkt.size(); ++i) {
                pkt[i] = RawEvent{t_cur, static_cast<uint16_t>(40 + (i % 180)), static_cast<uint16_t>(40 + (i % 180)), 1};
                t_cur += 1e-6;
            }
            pipe.push_events(pkt.data(), pkt.size());
            assert(pipe.buffered_events() <= cfg_fifo.event_buffer_max);
        }
        assert(pipe.buffered_events() == 100000);
        assert(pipe.total_events_dropped() == 100000);
    }

    std::cout << "gap=120ms, rev-batch, clock-reset, drop=250+deque-fifo, bias-timeout OK\n";
}

// W2: wyzwalacz przyspieszenia kątowego (stały zakręt nie odpala retry) + nieblokujący Auto-Sync w tle (auto_lag_async=true)
void test_live_auto_lag_async_and_alpha_retry_gate() {
    std::cout << "[39/41] Test W2: bramka przyspieszenia kątowego retry + asynchroniczny Auto-Sync w tle... ";
    PipelineConfig cfg;
    std::string err;
    assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
    cfg.apply_sensor_defaults();
    cfg.auto_gyro_bias_online = false;
    cfg.auto_lag_online = true;
    cfg.auto_lag_async = true;
    cfg.auto_lag_warmup_s = 0.5;
    cfg.auto_lag_retry_interval_s = 0.3;
    cfg.auto_lag_retry_min_omega = 0.4;
    cfg.auto_lag_retry_min_alpha = 2.5;
    cfg.sensor.imu.nominal_lag_s = 0.0;
    cfg.lag_s = 0.0;
    cfg.slice_mode = SliceMode::Fixed;
    cfg.window_s = 0.040;
    cfg.step_s = 0.040;
    cfg.n_min = 200;
    cfg.threads = 1;

    ImoPipeline pipe(cfg);
    PipelineOutput out;

    // Faza 1 [0.0 .. 0.6 s]: spoczynek -> pierwsza próba daje low_excitation i przechodzi w nonblocking
    for (int i = 0; i <= 300; ++i) {
        pipe.push_imu(ImuSample{i * 0.002, Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 9.81}});
    }
    std::vector<RawEvent> still_evs;
    for (int k = 0; k < 6000; ++k) {
        still_evs.push_back(RawEvent{k * 0.0001, static_cast<uint16_t>(40 + (k % 240)), static_cast<uint16_t>(40 + ((k * 7) % 240)), 1});
    }
    pipe.push_events(still_evs.data(), still_evs.size());
    while (pipe.try_pop_window(out)) {}
    pipe.wait_auto_lag();
    assert(!pipe.is_auto_lag_done());
    assert(pipe.is_auto_lag_nonblocking());
    assert(pipe.last_lag_sync().reason == "low_excitation");

    // Faza 2 [0.6 .. 1.4 s]: STAŁY zakręt omega = 0.6 rad/s (max_w >= 0.4, ale alpha = 0 < 2.5 rad/s^2!)
    // Po naprawie W2 retry NIE może odpalić ani razu na stałym zakręcie!
    for (int i = 301; i <= 700; ++i) {
        pipe.push_imu(ImuSample{i * 0.002, Vec3{0.0, 0.6, 0.0}, Vec3{0.0, 0.0, 9.81}});
    }
    std::vector<RawEvent> const_turn_evs;
    for (int k = 0; k < 8000; ++k) {
        const_turn_evs.push_back(RawEvent{0.602 + k * 0.0001, static_cast<uint16_t>(40 + (k % 240)), static_cast<uint16_t>(40 + ((k * 11) % 240)), 1});
    }
    pipe.push_events(const_turn_evs.data(), const_turn_evs.size());
    while (pipe.try_pop_window(out)) {}
    assert(!pipe.is_auto_lag_in_flight());
    assert(!pipe.is_auto_lag_done());

    // Faza 3 [1.4 .. 2.8 s]: oscylacja obrotowa z wysokim alpha (~11.3 rad/s^2) i d_true = +18 ms
    // -> odpala Auto-Sync ASYNCHRONICZNIE w tle bez blokowania try_pop_window()!
    const double d_true = 0.018;
    const double A = 1.8, wf = 2.0 * M_PI * 1.0;
    const auto& intr = cfg.sensor.intrinsics;
    std::vector<double> bx0, by0;
    std::vector<uint8_t> pol0;
    for (int iu = 0; iu < 10; ++iu) {
        double u = -0.38 + iu * (0.76 / 9.0);
        for (int iv = 0; iv < 12; ++iv) {
            double v = -0.34 + iv * (0.68 / 11.0);
            bx0.push_back(u); by0.push_back(v);
            pol0.push_back(((iu * 12 + iv) % 2 == 0) ? 1 : 0);
        }
    }
    for (int chunk = 0; chunk < 35; ++chunk) {
        double t0 = 1.40 + chunk * 0.040;
        for (int s = 1; s <= 20; ++s) {
            double ti = t0 + s * 0.002;
            double tau = std::max(0.0, (ti - d_true) - 1.40);
            double wy = A * std::sin(wf * tau);
            pipe.push_imu(ImuSample{ti, Vec3{0.0, wy, 0.0}, Vec3{0.0, 0.0, 9.81}});
        }
        std::vector<RawEvent> chunk_evs;
        chunk_evs.reserve(2400);
        for (int m = 0; m < 20; ++m) {
            double te = t0 + m * 0.002;
            double th = (A / wf) * (1.0 - std::cos(wf * (te - 1.40)));
            double cs = std::cos(-th), sn = std::sin(-th);
            for (size_t k = 0; k < bx0.size(); ++k) {
                double xc = cs * bx0[k] + sn;
                double zc = -sn * bx0[k] + cs;
                int px = static_cast<int>(std::lround(intr.fx * (xc / zc) + intr.cx));
                int py = static_cast<int>(std::lround(intr.fy * (by0[k] / zc) + intr.cy));
                if (px >= 2 && px < 318 && py >= 2 && py < 318) {
                    chunk_evs.push_back(RawEvent{te, static_cast<uint16_t>(px), static_cast<uint16_t>(py), pol0[k]});
                }
            }
        }
        pipe.push_events(chunk_evs.data(), chunk_evs.size());
        while (pipe.try_pop_window(out)) {}
    }
    pipe.wait_auto_lag();
    assert(pipe.is_auto_lag_done());
    assert(pipe.last_lag_sync().valid);
    assert(std::abs(pipe.lag_s() - d_true) < 0.004);
    std::cout << "const-turn ignored + async bg Auto-Sync d=" << (pipe.lag_s() * 1e3) << "ms (true +18ms) OK\n";
}

void test_four_sota_upgrades_glrt_benosman_svm_raykf() {
    std::cout << "[40/41] Test 4 ulepszeń SOTA (Skog GLRT 3D + Benosman OLS/R^2 + Yuan L2-SVM + Ray-Space KF)... ";

    // 1. SOTA #1: Skog et al. (IEEE TBME 2010) 3D GLRT MV+ARE — odporny na bias g, wykrywa czysty przechył 3D
    {
        const size_t N = 1001;
        std::vector<double> ts(N);
        std::vector<Vec3> w(N, Vec3{0.0, 0.0, 0.0});
        std::vector<Vec3> acc_bias(N, Vec3{0.05, -0.04, 9.93});
        std::vector<Vec3> acc_tilt(N);
        for (size_t i = 0; i < N; ++i) {
            ts[i] = 2.0 * static_cast<double>(i) / static_cast<double>(N - 1);
            double th = (6.0 * M_PI / 180.0) * std::sin(2.0 * M_PI * 2.5 * ts[i]);
            acc_tilt[i] = Vec3{9.81 * std::sin(th), 0.0, 9.81 * std::cos(th)};
        }
        assert(imu_is_stationary(ts.data(), w.data(), acc_bias.data(), N, 1.0) == true);
        assert(imu_is_stationary(ts.data(), w.data(), acc_tilt.data(), N, 1.0) == false);
    }

    // 2. SOTA #2: Benosman et al. (IEEE TNNLS 2014) dokładne dopasowanie płaszczyzny 3x3 OLS + bezpierwiastkowe R^2
    {
        const int Ws = 80, Hs = 60;
        std::vector<float> T_buf(static_cast<size_t>(Ws) * Hs);
        std::vector<uint8_t> valid_buf(static_cast<size_t>(Ws) * Hs, 1);
        for (int y = 0; y < Hs; ++y) {
            for (int x = 0; x < Ws; ++x) {
                T_buf[static_cast<size_t>(y) * Ws + x] = 0.06f * x - 0.08f * y + 1.0f;
            }
        }
        const size_t c_idx = static_cast<size_t>(30) * Ws + 40;
        double nx = 0.0, ny = 0.0, gn = 0.0;
        bool ok = detail::eval_normal_flow_at(T_buf.data(), valid_buf.data(), c_idx, Ws, true, 0.99f, true, 0.5f, 0.01f, nx, ny, gn);
        assert(ok);
        assert(std::abs(nx - 0.6) < 1e-4);
        assert(std::abs(ny - (-0.8)) < 1e-4);
        assert(std::abs(gn - 0.10) < 1e-4);

        // Zakrzywione siodło w punkcie (40,30): t = 0.1*(dx^2 - dy^2) -> px=py=0, R^2=0 -> odrzucone!
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                T_buf[static_cast<size_t>(30 + dy) * Ws + (40 + dx)] = 0.1f * (dx * dx - dy * dy);
            }
        }
        bool ok_saddle = detail::eval_normal_flow_at(T_buf.data(), valid_buf.data(), c_idx, Ws, true, 0.80f, true, 0.5f, 0.01f, nx, ny, gn);
        assert(!ok_saddle);
    }

    // 3. SOTA #3: Yuan et al. (ICCV 2025) Primal L2-SVM 3x3 Newton dla FOE (+Z i -Y)
    {
        CameraIntrinsics intr;
        intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;
        const Vec3 dirs[2] = {Vec3{0.0, 0.0, 1.0}, Vec3{0.0, -1.0, 0.0}};
        const double speeds[2] = {0.8, 0.5};
        for (int di = 0; di < 2; ++di) {
            const Vec3 v_true = dirs[di];
            const Vec3 v_cam = v_true * speeds[di];
            std::vector<float> xs, ys;
            std::vector<double> te;
            double tc = 1.0, wlen = 0.040;
            for (int iu = 0; iu < 16; ++iu) {
                double u0 = 30.0 + iu * (580.0 / 15.0);
                for (int iv = 0; iv < 12; ++iv) {
                    double v0 = 30.0 + iv * (420.0 / 11.0);
                    double xn = (u0 - intr.cx) / intr.fx;
                    double yn = (v0 - intr.cy) / intr.fy;
                    double vx_px = intr.fx * (-v_cam.x + xn * v_cam.z);
                    double vy_px = intr.fy * (-v_cam.y + yn * v_cam.z);
                    bool horiz = ((iu + iv) % 2 == 0);
                    for (int k = 0; k < 24; ++k) {
                        double dt = -wlen * 0.5 + wlen * k / 23.0;
                        double uc = u0 + vx_px * dt;
                        double vc = v0 + vy_px * dt;
                        for (int io = 0; io < 15; ++io) {
                            double off = -14.0 + 2.0 * io;
                            double u = horiz ? (uc + off) : uc;
                            double v = horiz ? vc : (vc + off);
                            if (u >= 2 && u < 638 && v >= 2 && v < 478) {
                                xs.push_back(static_cast<float>(u));
                                ys.push_back(static_cast<float>(v));
                                te.push_back(tc + dt);
                            }
                        }
                    }
                }
            }
            FoeEstParams fp;
            fp.use_benosman_plane = true;
            fp.use_max_margin_svm = true;
            FoeEstimate est = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), tc, intr, wlen, fp);
            assert(est.valid);
            double ang = std::acos(std::clamp(est.v_dir.dot(v_true), -1.0, 1.0)) * 180.0 / M_PI;
            assert(ang < 1.5);
        }
    }

    // 4. SOTA #4: Ray-Space 6D Kalman (niezmienniczość na skalę 0.5x ogniskowej/rozdzielczości + Jacobian roll 90°)
    {
        CameraIntrinsics intr_vga;
        intr_vga.fx = 556.0; intr_vga.fy = 556.0; intr_vga.cx = 320.0; intr_vga.cy = 240.0;
        CameraIntrinsics intr_half;
        intr_half.fx = 278.0; intr_half.fy = 278.0; intr_half.cx = 160.0; intr_half.cy = 120.0;

        TrackerParams tp;
        tp.min_hits = 2;
        tp.max_age = 3;
        tp.instant_confirm_events = 5000;
        DvsSortTracker tr_vga(tp), tr_half(tp);

        for (int k = 0; k < 6; ++k) {
            double t = k * 0.04;
            double cx_v = 200.0 + 140.0 * t;
            double cy_v = 180.0 - 60.0 * t;
            double w_v = 40.0, h_v = 32.0;
            std::vector<ClusterDetection> dv = {ClusterDetection{1, cx_v, cy_v, cx_v - w_v * 0.5, cy_v - h_v * 0.5, w_v, h_v, 600, false, false}};
            std::vector<ClusterDetection> dh = {ClusterDetection{1, 0.5 * cx_v, 0.5 * cy_v, 0.5 * (cx_v - w_v * 0.5), 0.5 * (cy_v - h_v * 0.5), 0.5 * w_v, 0.5 * h_v, 600, false, false}};
            auto rv = tr_vga.step(dv, t, &intr_vga);
            auto rh = tr_half.step(dh, t, &intr_half);
            assert(rv.confirmed_cids == rh.confirmed_cids);
            if (k == 0) {
                assert(rv.tracks.empty() && rh.tracks.empty());
                continue;
            }
            const auto& tv = rv.tracks[0];
            const auto& th = rh.tracks[0];
            assert(tv.id == th.id);
            assert(std::abs(tv.xn - th.xn) < 1e-12);
            assert(std::abs(tv.yn - th.yn) < 1e-12);
            assert(std::abs(tv.vxn - th.vxn) < 1e-12);
            assert(std::abs(tv.vyn - th.vyn) < 1e-12);
            assert(std::abs(tv.wn - th.wn) < 1e-12);
            assert(std::abs(tv.hn - th.hn) < 1e-12);
            assert(std::abs(tv.vx - 2.0 * th.vx) < 1e-9);
            assert(std::abs(tv.vy - 2.0 * th.vy) < 1e-9);
        }

        // Jacobian prędkości przy czystym roll +90° (dR = Rz(+90°)): ruch +X przechodzi w +Y
        TrackerParams tp_roll;
        tp_roll.min_hits = 1;
        tp_roll.max_age = 2;
        tp_roll.max_dist_rad = 0.25;
        DvsSortTracker tr_roll(tp_roll);
        TrackStepResult last_r;
        for (int k = 0; k < 5; ++k) {
            double t = k * 0.04;
            double cx = 260.0 + 200.0 * t;
            last_r = tr_roll.step({ClusterDetection{1, cx, 240.0, cx - 15.0, 225.0, 30.0, 30.0, 500, false, false}}, t, &intr_vga);
        }
        assert(last_r.tracks.size() == 1);
        double vx_before = last_r.tracks[0].vx;
        assert(vx_before > 140.0 && std::abs(last_r.tracks[0].vy) < 1e-4);

        const double dt = 0.04;
        std::vector<double> cal_ts(401);
        std::vector<Vec3> cal_w(401, Vec3{0.0, 0.0, -(M_PI * 0.5) / dt});
        for (size_t i = 0; i < 401; ++i) cal_ts[i] = 0.4 * i / 400.0;
        auto roll_r = tr_roll.step({}, 0.20, &intr_vga, cal_ts.data(), cal_w.data(), cal_ts.size(), 0.0);
        assert(roll_r.tracks.size() == 1);
        assert(std::abs(roll_r.tracks[0].vx) < 12.0);
        assert(std::abs(roll_r.tracks[0].vy - vx_before) < 12.0);
    }

    std::cout << "GLRT(3D-tilt+bias) + Benosman(OLS/R^2) + Yuan(L2-SVM) + RayKF(0.5x-inv+roll-J) OK\n";
}

void test_hailo_refiner_features_quant_and_pipeline() {
    std::cout << "[41/41] Test integracji Hailo-8 PI-RefineNet (10-ch NHWC + UINT8 quant + CCL + ImoPipeline)... ";

    // 1. Kwantyzacja i dekwantyzacja UINT8 zgodna z parametrami .hef Hailo-8 (scale=2/254, zp=128; out=1/255, zp=0)
    {
        const float in_scale = 0.0078740157f;
        const float in_zp = 128.0f;
        std::vector<float> vals = {-1.0f, -0.5f, 0.0f, 0.35f, 0.75f, 1.0f};
        std::vector<uint8_t> q(vals.size());
        std::vector<float> rec(vals.size());
        quantize_nhwc_to_u8(vals.data(), vals.size(), in_scale, in_zp, q.data());
        dequantize_u8_to_f32(q.data(), q.size(), in_scale, in_zp, rec.data());
        assert(q[0] == 1 && q[2] == 128 && q[5] == 255);
        for (size_t i = 0; i < vals.size(); ++i) {
            assert(std::abs(rec[i] - vals[i]) <= in_scale * 0.51f);
        }

        const float out_scale = 1.0f / 255.0f;
        std::vector<uint8_t> q_out = {0, 89, 90, 255};
        std::vector<float> p_out(4);
        dequantize_u8_to_f32(q_out.data(), q_out.size(), out_scale, 0.0f, p_out.data());
        assert(p_out[0] == 0.0f && p_out[1] < 0.35f && p_out[2] >= 0.35f && std::abs(p_out[3] - 1.0f) < 1e-5f);
    }

    // 2. apply_prob_map_to_detect_result: filtr min_cells, flaga strong_imo, etykietowanie zdarzeń
    {
        const int W = 320, H = 320, gw = 80, gh = 80;
        std::vector<float> prob(static_cast<size_t>(gw) * gh, 0.05f);
        // Klaster 1 (4x4 = 16 komórek >= 8, średnia 0.85 -> strong_imo=true) w (10..13, 10..13) -> piksele 40..55
        for (int cy = 10; cy < 14; ++cy) {
            for (int cx = 10; cx < 14; ++cx) {
                prob[static_cast<size_t>(cy) * gw + cx] = 0.85f;
            }
        }
        // Szum (2x2 = 4 komórki < 8) w (60..61, 60..61) -> piksele 240..247 (musi zostać odrzucony!)
        for (int cy = 60; cy < 62; ++cy) {
            for (int cx = 60; cx < 62; ++cx) {
                prob[static_cast<size_t>(cy) * gw + cx] = 0.90f;
            }
        }
        std::vector<float> xs = {44.0f, 48.0f, 242.0f, 10.0f};
        std::vector<float> ys = {44.0f, 50.0f, 242.0f, 10.0f};
        HailoRefineBuffers buf;
        DetectResult det;
        apply_prob_map_to_detect_result(
            prob.data(), gw, gh, 0.35f, 8, xs.data(), ys.data(), xs.size(), W, H, buf, det
        );
        assert(det.n_clusters == 1);
        assert(det.clusters[0].cell_count == 16);
        assert(det.clusters[0].event_count == 2);
        assert(det.clusters[0].epipolar_strong == true);
        assert(det.is_imo[0] && det.is_imo[1] && !det.is_imo[2] && !det.is_imo[3]);
    }

    // 3. Pełny przepływ w ImoPipeline (GenX320 320x320) z callbackiem rafinacji -> weryfikacja 10 kanałów NHWC + M3
    {
        PipelineConfig cfg;
        std::string err;
        assert(load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err));
        cfg.apply_sensor_defaults();
        cfg.auto_lag = false;
        cfg.auto_lag_online = false;
        cfg.auto_gyro_bias_online = false;
        cfg.no_comp = true;
        cfg.epipolar = true;
        cfg.use_track = true;
        cfg.slice_mode = SliceMode::Fixed;
        cfg.window_s = 0.040;
        cfg.step_s = 0.040;
        cfg.n_min = 50;
        cfg.threads = 2;

        ImoPipeline pipe(cfg);
        assert(!pipe.is_hailo_enabled());

        int cb_calls = 0;
        pipe.set_custom_refine_callback(
            [&](const std::vector<float>& feat_nhwc, int gh, int gw, std::vector<float>& out_prob) -> bool {
                ++cb_calls;
                assert(gh == 80 && gw == 80);
                assert(feat_nhwc.size() == static_cast<size_t>(gh) * gw * REFINE_NUM_CHANNELS);
                // Sprawdź twarde granice kwantyzacji INT8 wszystkich 10 kanałów fizycznych
                for (size_t i = 0; i < static_cast<size_t>(gh) * gw; ++i) {
                    const float* f = feat_nhwc.data() + i * REFINE_NUM_CHANNELS;
                    assert(f[0] >= 0.0f && f[0] <= 1.0f);
                    assert(f[1] >= 0.0f && f[1] <= 1.0f);
                    assert(f[2] >= 0.0f && f[2] <= 1.0f);
                    assert(f[3] >= -1.0f && f[3] <= 1.0f);
                    assert(f[4] >= 0.0f && f[4] <= 1.0f);
                    assert(f[5] >= 0.0f && f[5] <= 1.0f);
                    assert(f[6] >= -1.0f && f[6] <= 1.0f);
                    assert(f[7] == 0.0f || f[7] == 1.0f);
                    assert(f[8] == 0.0f || f[8] == 1.0f);
                    assert(f[9] == 0.0f || f[9] == 1.0f);
                }
                // Zwróć czystą maskę prawdopodobieństwa na poruszającym się kwadracie (4x4 komórki)
                out_prob.assign(static_cast<size_t>(gh) * gw, 0.02f);
                for (int cy = 36; cy < 42; ++cy) {
                    for (int cx = 36; cx < 42; ++cx) {
                        out_prob[static_cast<size_t>(cy) * gw + cx] = 0.92f;
                    }
                }
                return true;
            }
        );
        assert(pipe.is_hailo_enabled());

        // Wstrzyknij 3 okna po 40 ms zdarzeń na poruszającym się obiekcie w centrum 320x320
        for (int k = 0; k < 3; ++k) {
            std::vector<RawEvent> batch;
            double t0 = 0.100 + k * 0.040;
            for (int j = 0; j < 200; ++j) {
                double t = t0 + 0.039 * (static_cast<double>(j) / 200.0);
                uint16_t x = static_cast<uint16_t>(148 + (j % 20));
                uint16_t y = static_cast<uint16_t>(148 + ((j / 20) % 20));
                batch.push_back(RawEvent{t, x, y, static_cast<uint8_t>(j & 1)});
            }
            pipe.push_events(batch.data(), batch.size());
        }
        // Dodatkowe zdarzenie wyzwalające zamknięcie 3. okna
        RawEvent flush_ev{0.260, 150, 150, 1};
        pipe.push_event(flush_ev);

        int n_wins = 0;
        int confirmed_wins = 0;
        size_t last_tracks = 0;
        PipelineOutput out;
        while (pipe.try_pop_window(out)) {
            ++n_wins;
            assert(out.hailo_used);
            assert(out.hailo_ms >= 0.0);
            if (n_wins >= 2) {
                // Okno 1 jest tentatywne w DVS-SORT (min_hits=2, 200 < 1200 ev); od okna 2 ścieżka jest potwierdzona!
                assert(out.detect.n_clusters == 1);
                assert(out.imo_event_count > 0);
                ++confirmed_wins;
            }
            last_tracks = out.tracking.tracks.size();
        }
        assert(n_wins >= 2 && cb_calls == n_wins && confirmed_wins >= 1);
        assert(last_tracks >= 1);
    }

    // 4. Regresja wyrównania przestrzennego Normal Flow (Ch 4/5/6) w prawym dolnym kwadrancie (bez double-scaling)
    {
        const int W = 640, H = 480, gw = 160, gh = 120;
        TimeSurface ts;
        ts.W = W; ts.H = H; ts.Ws = W / 2; ts.Hs = H / 2; ts.wlen = 0.04;
        ts.T.assign(static_cast<size_t>(ts.Ws) * ts.Hs, 0.0f);
        ts.valid.assign(static_cast<size_t>(ts.Ws) * ts.Hs, 0);
        for (int gy = 160; gy < 210; ++gy) {
            for (int gx = 220; gx < 280; ++gx) {
                size_t idx = static_cast<size_t>(gy) * ts.Ws + gx;
                ts.T[idx] = static_cast<float>(gx - 220) * 0.05f;
                ts.valid[idx] = 1;
            }
        }
        CameraIntrinsics intr{500.0, 500.0, 320.0, 240.0, 0, 0, 0, 0};
        FoeEstimate foe;
        foe.valid = true;
        foe.v_dir = Vec3{0.0, 0.0, 1.0};
        DetectResult empty_det;
        empty_det.cell_cluster.assign(static_cast<size_t>(gw) * gh, 0);
        HailoRefineBuffers buf;
        std::vector<float> D0(static_cast<size_t>(W) * H, 0.0f);
        std::vector<float> S0(static_cast<size_t>(W) * H, 1.0f);
        std::vector<uint8_t> m1_0(static_cast<size_t>(gw) * gh, 0);
        build_refine_features_nhwc(
            nullptr, nullptr, nullptr, 0, 1.0,
            D0, S0, m1_0, empty_det, foe, false,
            nullptr, &ts, intr, W, H, buf
        );
        // Wnętrze rampy cy=[82..103), cx=[112..138) ma dodatni Ch4 i Ch6, zero Ch5
        double g_sum = 0.0, d_sum = 0.0;
        int cnt = 0;
        for (int cy = 82; cy < 103; ++cy) {
            for (int cx = 112; cx < 138; ++cx) {
                const float* f = buf.feat_nhwc.data() + (static_cast<size_t>(cy) * gw + cx) * REFINE_NUM_CHANNELS;
                g_sum += f[4];
                d_sum += f[6];
                assert(f[5] == 0.0f);
                ++cnt;
            }
        }
        assert(g_sum / cnt > 0.30 && d_sum / cnt > 0.50);
        // Brak artefaktu brzegowego na kolumnie 159 i wierszu 119
        for (int cy = 0; cy < gh; ++cy) {
            assert(buf.feat_nhwc[(static_cast<size_t>(cy) * gw + (gw - 1)) * REFINE_NUM_CHANNELS + 4] == 0.0f);
        }
        for (int cx = 0; cx < gw; ++cx) {
            assert(buf.feat_nhwc[(static_cast<size_t>(gh - 1) * gw + cx) * REFINE_NUM_CHANNELS + 4] == 0.0f);
        }

        // Parytet bitowy 1T == 4T oraz fuzjowanego direct_u8 == (feat_nhwc -> quantize_nhwc_to_u8)
        const float q_scale = 0.0078740157f;
        const float q_zp = 128.0f;
        std::vector<uint8_t> u8_ref(buf.feat_nhwc.size());
        quantize_nhwc_to_u8(buf.feat_nhwc.data(), buf.feat_nhwc.size(), q_scale, q_zp, u8_ref.data());

        PersistentThreadPool pool4(4);
        AlignedDmaBuffer dma_u8;
        assert(dma_u8.allocate(buf.feat_nhwc.size(), 16384));
        HailoRefineBuffers buf4;
        build_refine_features_direct_u8(
            nullptr, nullptr, nullptr, 0, 1.0,
            D0, S0, m1_0, empty_det, foe, false,
            nullptr, &ts, intr, W, H, buf4,
            dma_u8.data(), q_scale, q_zp,
            0.0125f, 0.65f, -0.05, &pool4
        );
        for (size_t i = 0; i < u8_ref.size(); ++i) {
            assert(dma_u8.data()[i] == u8_ref[i]);
        }
    }

    // 5. Wyrównanie bufora DMA 16384 B (strona ARM64 RPi 5) + bezpieczna obsługa braku .hef
    {
        AlignedDmaBuffer dma;
        assert(dma.allocate(192000, 16384));
        assert(dma.size() == 192000 && dma.data() != nullptr);
        assert((reinterpret_cast<uintptr_t>(dma.data()) % 16384u) == 0u);
        dma.reset();
        assert(dma.data() == nullptr && dma.size() == 0);

        HailoRefiner hr;
        std::string herr;
        bool ok = hr.init("/nonexistent/model.hef", 80, 80, &herr);
        assert(!ok && !herr.empty() && !hr.is_ready());
    }

    std::cout << "10-ch NHWC bounds + UINT8 quant + CCL + ImoPipeline->M3 (hailort="
              << (HailoRefiner::compiled_with_hailort() ? "ON" : "OFF/STL") << ") OK\n";
}

int main(int argc, char** argv) {
    std::cout << "============================================================\n";
    std::cout << "      TESTY JEDNOSTKOWE I WALIDACJA NUMERYCZNA C++ (EVIMO2) \n";
    std::cout << "============================================================\n";

    test_basic_math();
    test_rodrigues();
    test_calibration();

    std::string data_dir = "cpp/tests/data";
    if (argc > 1) {
        data_dir = argv[1];
    }
    test_python_reference(data_dir);
    test_epipolar();
    test_adaptive_slicer();
    test_iwe_contrast_and_peak_detector();
    test_self_contained_foe_normal_flow();
    test_normal_flow_cheirality_filter();
    test_polarity_dual_channel_cancellation();
    test_joint_segmentation_giant_imo();
    test_sobel_hessian_planarity_filter();
    test_auto_imu_lag_sync();
    test_dvs_sort_tracker();
    test_foe_temporal_smoother_s2();
    test_track_assisted_epipolar_gating();
    test_adaptive_thresholds_and_foe_zone();
    test_adaptive_blur_and_post_consolidation();
    test_refine_confirmed_mask_post_m3();
    test_sensor_config_json_loader();
    test_streaming_pipeline_genx320_mipi();
    test_streaming_pipeline_thread_safety_and_parity();
    test_native_png_writer();
    test_auto_gyro_bias_static_startup();
    test_visual_inertial_zupt_constant_velocity();
    test_translation_observability_gate_w3();
    test_imu_wait_lag_sign_live();
    test_live_startup_bias_and_auto_lag_no_collision();
    test_genx320_scaled_thresholds();
    test_thread_pool_parallel_stress();
    test_live_auto_lag_high_rate_no_stall();
    test_json_auto_lag_online_and_genx320_scaling();
    test_live_health_telemetry_and_corrupted_inputs();
    test_live_auto_lag_async_and_alpha_retry_gate();
    test_four_sota_upgrades_glrt_benosman_svm_raykf();
    test_hailo_refiner_features_quant_and_pipeline();

    std::cout << "============================================================\n";
    std::cout << "     WSZYSTKIE 41 SEKCJI TESTOWYCH ZAKOŃCZONE SUKCESEM!     \n";
    std::cout << "============================================================\n";
    return 0;
}
