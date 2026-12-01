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
#include "rotcomp.hpp"
#include "detector.hpp"
#include "epipolar.hpp"
#include "npy.hpp"

using namespace evimo2;

void test_basic_math() {
    std::cout << "[1/7] Testowanie podstawowych struktur Vec3 i Mat3... ";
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
    std::cout << "[2/7] Testowanie wzoru Rodriguesa... ";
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
    std::cout << "[3/7] Testowanie kalibracji żyroskopu... ";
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

    std::cout << "[4/7] Wczytywanie danych referencyjnych z Pythona (" << data_dir << ")\n"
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
    std::cout << "[5/7] Walidacja numeryczna undistort, UndistortLUT & make_window... ";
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
    std::cout << "[6/7] Walidacja numeryczna rot_matrices & warp... ";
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
    std::cout << "[7/7] Walidacja numeryczna detektora IMO v0... ";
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
    std::cout << "[7b/12] Parzystość Python<->C++ Modułu II (FOE + Cheirality na 233k zdarzeń)... ";
    TimeSurface ts = build_time_surface(xs.data(), ys.data(), te.data(), n_ev, tc, wlen, 2);
    FoeEstimate foe = estimate_foe_normal_flow(
        xs.data(), ys.data(), te.data(), n_ev, tc, intr, wlen, FoeEstParams(), DEFAULT_W, DEFAULT_H, &ts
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
    filter_clusters_normal_flow(det_v2, ts, foe.v_dir_raw, intr, legacy_nf);
    size_t v2_mismatches = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        if (det_v2.is_imo[i] != (exp_fpred[i] != 0)) ++v2_mismatches;
    }
    std::cout << "d_ang=" << std::setprecision(4) << ang_diff << " deg, klastry=" << det_v2.n_clusters
              << ", niezgodności=" << v2_mismatches << "/" << n_ev;
    assert(v2_mismatches == 0);
    std::cout << " -> ZGODNOŚĆ 100% (OK)\n";

    // 5. Walidacja parzystości Dual-Channel ON/OFF (Moduł I D_pol + Moduł II PolarityTimeSurface)
    std::cout << "[7c/13] Parzystość Python<->C++ Dual-Channel ON/OFF (D_pol + FOE/Cheirality na 233k zdarzeń)... ";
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
    FoeEstimate foe_pol = estimate_foe_normal_flow(pts, intr);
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

    DetectResult det_pol_v2 = det_pol;
    filter_clusters_normal_flow(det_pol_v2, pts, foe_pol.v_dir_raw, intr);
    size_t pol_m2_mism = 0;
    for (size_t i = 0; i < n_ev; ++i) {
        if (det_pol_v2.is_imo[i] != (exp_pfpred[i] != 0)) ++pol_m2_mism;
    }
    std::cout << "M1=" << pol_m1_mism << "/" << n_ev
              << ", d_ang=" << std::setprecision(4) << pang_diff << " deg"
              << ", M2=" << pol_m2_mism << "/" << n_ev;
    assert(pol_m2_mism == 0);
    std::cout << " -> ZGODNOŚĆ 100% (OK)\n";
}

void test_epipolar() {
    std::cout << "[8/12] Testowanie kierunku epipolarnego i FOE (epipolar.hpp)... ";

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
    std::cout << "[9/9] Testowanie okienkowania adaptacyjnego Dual-Trigger (rotcomp.hpp)... ";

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
    std::cout << "[10/10] Testowanie statystyk kontrastu IWE i detektora iwe_peak... ";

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
    std::cout << "[11/11] Testowanie autonomicznej estymacji FOE z Normal Flow (bez GT)... ";

    CameraIntrinsics intr;
    intr.fx = 500.0; intr.fy = 500.0; intr.cx = 320.0; intr.cy = 240.0;

    auto synth_events = [&](const Vec3& v_cam, std::vector<float>& xs, std::vector<float>& ys, std::vector<double>& te) {
        xs.clear(); ys.clear(); te.clear();
        double tc = 1.0, wlen = 0.040, Z = 1.5;
        for (int iu = 0; iu < 12; ++iu) {
            double u0 = 40.0 + iu * (560.0 / 11.0);
            for (int iv = 0; iv < 9; ++iv) {
                double v0 = 40.0 + iv * (400.0 / 8.0);
                double xn = (u0 - intr.cx) / intr.fx;
                double yn = (v0 - intr.cy) / intr.fy;
                double ud = intr.fx * (-v_cam.x + xn * v_cam.z) / Z;
                double vd = intr.fy * (-v_cam.y + yn * v_cam.z) / Z;
                for (int it = 0; it < 16; ++it) {
                    double dt = -wlen * 0.5 + wlen * (it / 15.0);
                    double uc = u0 + ud * dt;
                    double vc = v0 + vd * dt;
                    for (double off : {-4.0, -2.0, 0.0, 2.0, 4.0}) {
                        xs.push_back(static_cast<float>(uc + off)); ys.push_back(static_cast<float>(vc)); te.push_back(tc + dt);
                        xs.push_back(static_cast<float>(uc)); ys.push_back(static_cast<float>(vc + off)); te.push_back(tc + dt);
                    }
                }
            }
        }
    };

    std::vector<float> xs, ys;
    std::vector<double> te;

    // 1. Czysta ekspansja (+Z)
    synth_events(Vec3{0.0, 0.0, 0.4}, xs, ys, te);
    FoeEstimate est_z = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), 1.0, intr);
    assert(est_z.valid);
    double ang_z = std::acos(std::clamp(est_z.v_dir.dot(Vec3{0.0, 0.0, 1.0}), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_z < 8.0);

    // 2. Translacja boczna (-Y)
    synth_events(Vec3{0.0, -0.3, 0.0}, xs, ys, te);
    FoeEstimate est_y = estimate_foe_normal_flow(xs.data(), ys.data(), te.data(), xs.size(), 1.0, intr);
    assert(est_y.valid);
    double ang_y = std::acos(std::clamp(est_y.v_dir.dot(Vec3{0.0, -1.0, 0.0}), -1.0, 1.0)) * 180.0 / M_PI;
    assert(ang_y < 8.0);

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
    std::cout << "[12/12] Testowanie filtru Normal Flow Cheirality (Problem Apertury vs IMO)... ";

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
    std::cout << "[13/13] Testowanie separacji polaryzacji ON/OFF (brak znoszenia krawędzi)... ";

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

    std::cout << "============================================================\n";
    std::cout << "           WSZYSTKIE TESTY ZAKOŃCZONE SUKCESEM!             \n";
    std::cout << "============================================================\n";
    return 0;
}
