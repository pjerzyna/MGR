// rotcomp.hpp: Motion compensation SO(3) z IMU (Rodrigues integration, warp, IWE accumulation, Auto-Sync MAP-CMax)
// Kontekst: Falanga, Kleber & Scaramuzza (Science Robotics 2020), Gallego et al. (CVPR 2018 / TPAMI 2022), Mitrokhin et al. (IROS 2018).
#pragma once

#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <string>
#include <numeric>
#include <chrono>

#include "camera.hpp"
#include "calibration.hpp"
#include "thread_pool.hpp"
#include <cstdint>

namespace evimo2 {

constexpr int DEFAULT_W = 640;
constexpr int DEFAULT_H = 480;

struct WarpedEvent {
    double t = 0.0;          // Czas zdarzenia [s]
    float px = 0.0f;         // Oryginalna współrzędna x [px]
    float py = 0.0f;         // Oryginalna współrzędna y [px]
    Vec3 bearing;            // Promień bez dystorsji: (bx, by, 1.0)
    uint8_t p = 0;           // Polaryzacja (0 lub 1)
};

struct EventWindow {
    double tc = 0.0;                     // Środek okna czasowego [s]
    double wlen = 0.0;                   // Szerokość okna [s]
    std::vector<WarpedEvent> events;     // Zdarzenia w oknie
    std::vector<double> grid;            // Siatka całkowania [s]
    int kref = 0;                        // Indeks chwili odniesienia w siatce
    CameraIntrinsics intr;               // Parametry kamery
};

// Konfiguracja adaptacyjnego okienkowania hybrydowego (Bounded Adaptive Windowing)
// Opisana w:
//   * Gallego et al. (IEEE TPAMI 2022) - 'Event-based Vision: A Survey',
//   * Gehrig et al. (IJCV 2020) - 'EKLT: Asynchronous Photometric Feature Tracking using Events and Frames',
//   * Rosinol et al. (IEEE RA-L 2018) - 'Ultimate SLAM? Combining Events, Images, and IMU'.
struct AdaptiveWindowConfig {
    double dt_min = 0.015;   // Minimalny czas okna [s] (15 ms -> max ~67 FPS; optimum Pareto dla gęstego tła)
    double dt_max = 0.040;   // Maksymalny czas okna / timeout [s] (np. 40 ms -> min 25 FPS, ochrona IMU)
    size_t n_target = 60000; // Docelowa liczba zdarzeń w oknie (stała złożoność O(N))
    size_t n_min = 5000;     // Minimalna liczba zdarzeń do uznania okna za poprawne
};

struct WindowSlice {
    size_t i0 = 0;                   // Początkowy indeks zdarzenia
    size_t i1 = 0;                   // Końcowy indeks zdarzenia (exclusive)
    double t_start = 0.0;            // Czas początku okna [s]
    double t_end = 0.0;              // Czas końca okna [s]
    double tc = 0.0;                 // Środek czasowy okna [s]
    double wlen = 0.0;               // Długość okna wlen = t_end - t_start [s]
    size_t count = 0;                // Liczba zdarzeń w oknie
    bool triggered_by_count = false; // true = N >= n_target; false = dt >= dt_max (timeout)
};

// Asynchroniczny generator okien adaptacyjnych sterowany podwójnym wyzwalaczem (Dual-Trigger)
template <typename TimeIterator>
inline std::vector<WindowSlice> generate_adaptive_windows(
    TimeIterator t_begin, TimeIterator t_end,
    double t_start_limit, double t_end_limit,
    const AdaptiveWindowConfig& cfg, int max_windows = -1)
{
    std::vector<WindowSlice> slices;
    size_t total = std::distance(t_begin, t_end);
    if (total == 0) return slices;

    auto it_start = std::lower_bound(t_begin, t_end, t_start_limit);
    size_t i0 = std::distance(t_begin, it_start);

    while (i0 < total) {
        double t0 = *(t_begin + i0);
        if (t0 >= t_end_limit) break;

        size_t i1 = i0;
        bool triggered_by_count = false;
        bool triggered = false;

        while (i1 < total) {
            double ti = *(t_begin + i1);
            if (ti > t_end_limit) break;

            double dt = ti - t0;
            size_t n = i1 - i0;

            // Warunek A: Osiągnięto N_target (po upływie co najmniej dt_min)
            if (n >= cfg.n_target && dt >= cfg.dt_min) {
                triggered_by_count = true;
                triggered = true;
                break;
            }
            // Warunek B: Osiągnięto timeout dt_max
            if (dt >= cfg.dt_max) {
                if (n >= cfg.n_min) {
                    triggered = true;
                }
                break;
            }
            ++i1;
        }

        size_t n = i1 - i0;
        if (triggered && n >= cfg.n_min) {
            WindowSlice s;
            s.i0 = i0;
            s.i1 = i1;
            s.t_start = t0;
            s.t_end = *(t_begin + (i1 < total ? i1 : total - 1));
            s.wlen = std::max(s.t_end - s.t_start, 1e-4);
            s.tc = 0.5 * (s.t_start + s.t_end);
            s.count = n;
            s.triggered_by_count = triggered_by_count;
            slices.push_back(s);

            if (max_windows > 0 && static_cast<int>(slices.size()) >= max_windows) {
                break;
            }
            i0 = i1; // Asynchroniczne okna ciągłe rozłączne
        } else {
            i0 += std::max<size_t>(1000, cfg.n_min / 2);
        }
    }
    return slices;
}

// Tradycyjny generator okien o stałej długości czasowej
template <typename TimeIterator>
inline std::vector<WindowSlice> generate_fixed_windows(
    TimeIterator t_begin, TimeIterator t_end,
    double t_start_limit, double t_end_limit,
    double wlen, double step, int max_windows = -1, size_t n_min = 5000)
{
    std::vector<WindowSlice> slices;
    size_t total = std::distance(t_begin, t_end);
    if (total == 0) return slices;

    for (double tc = t_start_limit; tc <= t_end_limit; tc += step) {
        double t_lo = tc - wlen * 0.5;
        double t_hi = tc + wlen * 0.5;

        auto it0 = std::lower_bound(t_begin, t_end, t_lo);
        auto it1 = std::lower_bound(t_begin, t_end, t_hi);

        size_t idx0 = std::distance(t_begin, it0);
        size_t idx1 = std::distance(t_begin, it1);
        size_t n = idx1 > idx0 ? (idx1 - idx0) : 0;

        if (n >= n_min) {
            WindowSlice s;
            s.i0 = idx0;
            s.i1 = idx1;
            s.tc = tc;
            s.wlen = wlen;
            s.t_start = t_lo;
            s.t_end = t_hi;
            s.count = n;
            s.triggered_by_count = false;
            slices.push_back(s);
            if (max_windows > 0 && static_cast<int>(slices.size()) >= max_windows) {
                break;
            }
        }
    }
    return slices;
}

// Liniowa interpolacja wektora 3D w zadanym punkcie czasowym t_query
inline Vec3 interp_vec3(double t_query, const double* ts, const Vec3* vals, size_t n) {
    if (n == 0) return Vec3{0, 0, 0};
    if (t_query <= ts[0]) return vals[0];
    if (t_query >= ts[n - 1]) return vals[n - 1];

    const double* it = std::upper_bound(ts, ts + n, t_query);
    size_t idx1 = it - ts;
    size_t idx0 = idx1 - 1;

    double t0 = ts[idx0];
    double t1 = ts[idx1];
    double dt = std::max(t1 - t0, 1e-12);
    double a = std::clamp((t_query - t0) / dt, 0.0, 1.0);
    return vals[idx0] * (1.0 - a) + vals[idx1] * a;
}

// Macierz obrotu dR = R_wc(t_curr)^T * R_wc(t_prev) do kompensacji rotacji między oknami (IMU-CMC / FOE).
inline Mat3 integrate_delta_rotation(double t_prev, double t_curr,
                                     const double* cal_ts, const Vec3* cal_w, size_t n_imu,
                                     double lag_s = 0.0) {
    double dt = t_curr - t_prev;
    if (dt <= 1e-5 || dt > 0.5 || n_imu == 0 || !cal_ts || !cal_w) {
        return Mat3::identity();
    }
    int n_steps = std::max(2, static_cast<int>(std::round(dt / 0.002)));
    double step_dt = dt / static_cast<double>(n_steps);
    Mat3 R_prev_to_curr = Mat3::identity();
    for (int k = 0; k < n_steps; ++k) {
        double t_mid = t_prev + (static_cast<double>(k) + 0.5) * step_dt + lag_s;
        Vec3 om = interp_vec3(t_mid, cal_ts, cal_w, n_imu);
        R_prev_to_curr = R_prev_to_curr * rodrigues(om * step_dt);
    }
    return R_prev_to_curr.transpose();
}

// Przygotowanie okna zdarzeń: wycięcie z bufora czasowego, odwrócenie dystorsji i budowa siatki całkowania
template <typename TimeIterator, typename XIterator, typename YIterator, typename PolIterator>
inline EventWindow prep_window(double tc, double wlen,
                               TimeIterator t_begin, TimeIterator t_end,
                               XIterator x_begin, YIterator y_begin, PolIterator p_begin,
                               const CameraIntrinsics& intr,
                               const UndistortLUT* lut = nullptr) {
    EventWindow win;
    win.tc = tc;
    win.wlen = wlen;
    win.intr = intr;

    double t_start = tc - wlen / 2.0;
    double t_stop  = tc + wlen / 2.0;

    auto it0 = std::lower_bound(t_begin, t_end, t_start);
    auto it1 = std::lower_bound(t_begin, t_end, t_stop);

    size_t idx0 = std::distance(t_begin, it0);
    size_t idx1 = std::distance(t_begin, it1);
    size_t count = idx1 > idx0 ? idx1 - idx0 : 0;

    win.events.resize(count);
    if (lut && !lut->empty()) {
        for (size_t i = 0; i < count; ++i) {
            size_t src_idx = idx0 + i;
            double t = *(t_begin + src_idx);
            float x = static_cast<float>(*(x_begin + src_idx));
            float y = static_cast<float>(*(y_begin + src_idx));
            uint8_t p = static_cast<uint8_t>(*(p_begin + src_idx));

            win.events[i].t = t;
            win.events[i].px = x;
            win.events[i].py = y;
            win.events[i].bearing = lut->lookup(static_cast<int>(x), static_cast<int>(y));
            win.events[i].p = p;
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            size_t src_idx = idx0 + i;
            double t = *(t_begin + src_idx);
            float x = static_cast<float>(*(x_begin + src_idx));
            float y = static_cast<float>(*(y_begin + src_idx));
            uint8_t p = static_cast<uint8_t>(*(p_begin + src_idx));

            double bx = 0.0, by = 0.0;
            undistort_point(x, y, intr, bx, by, 8);

            win.events[i].t = t;
            win.events[i].px = x;
            win.events[i].py = y;
            win.events[i].bearing = Vec3{bx, by, 1.0};
            win.events[i].p = p;
        }
    }

    int nst = std::max(2, static_cast<int>(std::round(wlen / 0.001)));
    win.grid.resize(nst + 1);
    double dt_step = wlen / static_cast<double>(nst);
    for (int k = 0; k <= nst; ++k) {
        win.grid[k] = t_start + k * dt_step;
    }
    win.kref = nst / 2;

    return win;
}

// Przygotowanie EventWindow na podstawie wcześniej wyznaczonego WindowSlice
template <typename TimeIterator, typename XIterator, typename YIterator, typename PolIterator>
inline EventWindow prep_window_slice(const WindowSlice& slice,
                                     TimeIterator t_begin,
                                     XIterator x_begin, YIterator y_begin, PolIterator p_begin,
                                     const CameraIntrinsics& intr,
                                     const UndistortLUT* lut = nullptr) {
    EventWindow win;
    win.tc = slice.tc;
    win.wlen = slice.wlen;
    win.intr = intr;

    size_t count = slice.count;
    size_t idx0 = slice.i0;

    win.events.resize(count);
    if (lut && !lut->empty()) {
        for (size_t i = 0; i < count; ++i) {
            size_t src_idx = idx0 + i;
            double t = *(t_begin + src_idx);
            float x = static_cast<float>(*(x_begin + src_idx));
            float y = static_cast<float>(*(y_begin + src_idx));
            uint8_t p = static_cast<uint8_t>(*(p_begin + src_idx));

            win.events[i].t = t;
            win.events[i].px = x;
            win.events[i].py = y;
            win.events[i].bearing = lut->lookup(static_cast<int>(x), static_cast<int>(y));
            win.events[i].p = p;
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            size_t src_idx = idx0 + i;
            double t = *(t_begin + src_idx);
            float x = static_cast<float>(*(x_begin + src_idx));
            float y = static_cast<float>(*(y_begin + src_idx));
            uint8_t p = static_cast<uint8_t>(*(p_begin + src_idx));

            double bx = 0.0, by = 0.0;
            undistort_point(x, y, intr, bx, by, 8);

            win.events[i].t = t;
            win.events[i].px = x;
            win.events[i].py = y;
            win.events[i].bearing = Vec3{bx, by, 1.0};
            win.events[i].p = p;
        }
    }

    int nst = std::max(2, static_cast<int>(std::round(slice.wlen / 0.001)));
    win.grid.resize(nst + 1);
    double dt_step = slice.wlen / static_cast<double>(nst);
    for (int k = 0; k <= nst; ++k) {
        win.grid[k] = slice.t_start + k * dt_step;
    }
    win.kref = nst / 2;

    return win;
}

// Wyznacza macierze obrotu M_i = R(t_ref)^T * R(t_i) dla każdego zdarzenia w oknie
inline std::vector<Mat3> rot_matrices(const EventWindow& win,
                                      const double* cal_ts, const Vec3* cal_w, size_t n_imu,
                                      double d) {
    size_t nst = win.grid.size() - 1;
    std::vector<Vec3> om(nst);
    std::vector<Mat3> steps(nst);

    for (size_t k = 0; k < nst; ++k) {
        double t_mid = 0.5 * (win.grid[k] + win.grid[k + 1]) + d;
        om[k] = interp_vec3(t_mid, cal_ts, cal_w, n_imu);
        double dt = win.grid[k + 1] - win.grid[k];
        steps[k] = rodrigues(om[k] * dt);
    }

    std::vector<Mat3> Rg(nst + 1);
    Rg[0] = Mat3::identity();
    for (size_t k = 0; k < nst; ++k) {
        Rg[k + 1] = Rg[k] * steps[k];
    }

    Mat3 R_ref_inv = Rg[win.kref].transpose();
    std::vector<Mat3> M_grid(nst);
    for (size_t k = 0; k < nst; ++k) {
        M_grid[k] = R_ref_inv * Rg[k];
    }

    size_t n_ev = win.events.size();
    std::vector<Mat3> M(n_ev);
    const double* gptr = win.grid.data();
    const int nst_i = static_cast<int>(nst);
    int ki = 0;

    for (size_t i = 0; i < n_ev; ++i) {
        double te = win.events[i].t;
        if (te < gptr[ki]) {
            auto it = std::upper_bound(win.grid.begin(), win.grid.end(), te);
            ki = std::clamp(static_cast<int>(std::distance(win.grid.begin(), it)) - 1, 0, nst_i - 1);
        } else {
            while (ki + 1 < nst_i && te >= gptr[ki + 1]) {
                ++ki;
            }
        }

        double sub_dt = te - gptr[ki];
        Mat3 E = rodrigues(om[ki] * sub_dt);
        M[i] = M_grid[ki] * E;
    }

    return M;
}

// Rzutowanie (warping) promieni zdarzeń do chwili środkowej okna (fuzja z całkowaniem SO(3):
// zero alokacji wektora macierzy M(n_ev), kursor monotoniczny O(1), wektorowy wzór Rodriguesa)
// Jeśli d jest NaN, zwracane są współrzędne bez kompensacji rotacji (wyprostowane promienie)
inline void warp(const EventWindow& win,
                 const double* cal_ts, const Vec3* cal_w, size_t n_imu,
                 double d,
                 float* out_xs, float* out_ys,
                 PersistentThreadPool* pool = nullptr) {
    size_t n = win.events.size();
    double fx = win.intr.fx;
    double fy = win.intr.fy;
    double cx = win.intr.cx;
    double cy = win.intr.cy;

    if (std::isnan(d)) {
        auto run_nocomp = [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                const Vec3& br = win.events[i].bearing;
                out_xs[i] = static_cast<float>(fx * br.x + cx);
                out_ys[i] = static_cast<float>(fy * br.y + cy);
            }
        };
        if (pool && pool->num_threads() > 1 && n >= 4096) {
            pool->parallel_for(n, run_nocomp);
        } else {
            run_nocomp(0, n);
        }
        return;
    }

    size_t nst = win.grid.size() - 1;
    std::vector<Vec3> om(nst);
    std::vector<Mat3> Rg(nst + 1);
    Rg[0] = Mat3::identity();
    for (size_t k = 0; k < nst; ++k) {
        double t_mid = 0.5 * (win.grid[k] + win.grid[k + 1]) + d;
        om[k] = interp_vec3(t_mid, cal_ts, cal_w, n_imu);
        double dt = win.grid[k + 1] - win.grid[k];
        Rg[k + 1] = Rg[k] * rodrigues(om[k] * dt);
    }

    Mat3 R_ref_inv = Rg[win.kref].transpose();
    std::vector<Mat3> M_grid(nst);
    for (size_t k = 0; k < nst; ++k) {
        M_grid[k] = R_ref_inv * Rg[k];
    }

    const double* gptr = win.grid.data();
    const WarpedEvent* ev_ptr = win.events.data();
    const int nst_i = static_cast<int>(nst);

    auto run_range = [&](size_t b_idx, size_t e_idx) {
        int ki = 0;
        for (size_t i = b_idx; i < e_idx; ++i) {
            const WarpedEvent& ev = ev_ptr[i];
            double te = ev.t;
            if (te < gptr[ki]) {
                auto it = std::upper_bound(win.grid.begin(), win.grid.end(), te);
                ki = std::clamp(static_cast<int>(std::distance(win.grid.begin(), it)) - 1, 0, nst_i - 1);
            } else {
                while (ki + 1 < nst_i && te >= gptr[ki + 1]) {
                    ++ki;
                }
            }

            double sub_dt = te - gptr[ki];
            const Vec3& w_k = om[ki];
            double rx = w_k.x * sub_dt;
            double ry = w_k.y * sub_dt;
            double rz = w_k.z * sub_dt;
            double th2 = rx * rx + ry * ry + rz * rz;

            double alpha, beta;
            if (th2 < 1e-3) {
                // Dokładność rzędu < 1e-13 względem dokładnych sin/cos dla każdego kroku < 1 ms (bez funkcji tryg.)
                alpha = 1.0 - th2 * (1.0 / 6.0 - th2 * (1.0 / 120.0));
                beta  = 0.5 - th2 * (1.0 / 24.0 - th2 * (1.0 / 720.0));
            } else {
                double th = std::sqrt(th2);
                alpha = std::sin(th) / th;
                beta  = (1.0 - std::cos(th)) / th2;
            }

            // Wektorowy wzór Rodriguesa: b_rot = b + alpha*(r x b) + beta*(r x (r x b))
            const Vec3& b = ev.bearing;
            double cx1 = ry * b.z - rz * b.y;
            double cy1 = rz * b.x - rx * b.z;
            double cz1 = rx * b.y - ry * b.x;
            double cx2 = ry * cz1 - rz * cy1;
            double cy2 = rz * cx1 - rx * cz1;
            double cz2 = rx * cy1 - ry * cx1;
            Vec3 b_rot{
                b.x + alpha * cx1 + beta * cx2,
                b.y + alpha * cy1 + beta * cy2,
                b.z + alpha * cz1 + beta * cz2
            };

            const Mat3& Mg = M_grid[ki];
            double bx = Mg.m[0] * b_rot.x + Mg.m[1] * b_rot.y + Mg.m[2] * b_rot.z;
            double by = Mg.m[3] * b_rot.x + Mg.m[4] * b_rot.y + Mg.m[5] * b_rot.z;
            double bz = Mg.m[6] * b_rot.x + Mg.m[7] * b_rot.y + Mg.m[8] * b_rot.z;

            double z_clamped = (std::abs(bz) > 1e-12) ? bz : (bz >= 0.0 ? 1e-12 : -1e-12);
            double inv_z = 1.0 / z_clamped;
            out_xs[i] = static_cast<float>(fx * bx * inv_z + cx);
            out_ys[i] = static_cast<float>(fy * by * inv_z + cy);
        }
    };

    if (pool && pool->num_threads() > 1 && n >= 4096) {
        pool->parallel_for(n, run_range);
    } else {
        run_range(0, n);
    }
}

// Akumulacja biliniowa zdarzeń do obrazu (Image of Warped Events - IWE)
inline void iwe(const float* xs, const float* ys, size_t n,
                float* img, int W = DEFAULT_W, int H = DEFAULT_H) {
    std::fill(img, img + W * H, 0.0f);
    const float max_x = static_cast<float>(W - 1);
    const float max_y = static_cast<float>(H - 1);
    for (size_t i = 0; i < n; ++i) {
        float x = xs[i];
        float y = ys[i];
        if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) {
            continue;
        }
        int x0 = static_cast<int>(x);
        int y0 = static_cast<int>(y);

        float ax = x - static_cast<float>(x0);
        float ay = y - static_cast<float>(y0);
        float om_ax = 1.0f - ax;
        float om_ay = 1.0f - ay;

        size_t idx = static_cast<size_t>(y0) * W + x0;
        img[idx]         += om_ax * om_ay;
        img[idx + 1]     += ax * om_ay;
        img[idx + W]     += om_ax * ay;
        img[idx + W + 1] += ax * ay;
    }
}

// Parametry automatycznej synchronizacji czasowej IMU-DVS metodą MAP-CMax (autorskie zastosowanie CMax, ZERO GT)
// Kontekst: Gallego et al. (CVPR 2018 / TPAMI 2022); Furgale et al. (IROS 2013, Kalibr); Mueggler et al. (T-RO 2018).
struct LagSyncParams {
    double lag_min_s = -0.050;
    double lag_max_s = 0.030;
    double coarse_step_s = 0.004;
    double fine_half_s = 0.004;
    double fine_step_s = 0.001;
    double wlen_s = 0.060;
    int max_windows = 12;
    int min_windows = 3;
    double min_sep_s = 0.10;
    size_t min_events_per_win = 4000;
    size_t max_events_per_win = 12000;
    double min_alpha_rad_s2 = 2.5;
    double min_omega_rad_s = 0.30;
    double min_contrast_swing = 0.03;
    double prior_lag_s = LAG_CONST_S;
    double prior_sigma_s = 0.025;
    double prior_weight = 0.04;
    bool use_polarity = true;
    int W = DEFAULT_W;
    int H = DEFAULT_H;
};

struct LagSyncResult {
    bool valid = false;
    double lag_s = LAG_CONST_S;
    double lag_ms = LAG_CONST_S * 1e3;
    int n_windows = 0;
    double max_omega = 0.0;
    double max_alpha = 0.0;
    double contrast_swing = 0.0;
    double elapsed_ms = 0.0;
    std::string reason = "insufficient_data";
};

inline double exact_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

inline double image_variance_double(const float* img, size_t n_pix) {
    if (n_pix == 0) return 0.0;
    double sum = 0.0;
    double sum2 = 0.0;
    for (size_t i = 0; i < n_pix; ++i) {
        double v = static_cast<double>(img[i]);
        sum += v;
        sum2 += v * v;
    }
    double mean = sum / static_cast<double>(n_pix);
    double var = sum2 / static_cast<double>(n_pix) - mean * mean;
    return var > 0.0 ? var : 0.0;
}

// Automatyczna estymacja opóźnienia czasowego IMU-DVS (Coarse-to-Fine MAP-CMax z polaryzacją ON/OFF).
// Zgodna bitowo z `evimo2.rotcomp.estimate_imu_lag` w Pythonie.
template <typename GetTime, typename GetX, typename GetY, typename GetP>
inline LagSyncResult estimate_imu_lag(
    size_t total_events,
    GetTime get_time, GetX get_x, GetY get_y, GetP get_p,
    const double* cal_ts, const Vec3* cal_w, size_t n_imu,
    const CameraIntrinsics& intr,
    const UndistortLUT* lut = nullptr,
    const LagSyncParams& p = LagSyncParams{})
{
    auto t_start_clock = std::chrono::high_resolution_clock::now();
    auto finish = [&](LagSyncResult r) {
        auto t_end_clock = std::chrono::high_resolution_clock::now();
        r.elapsed_ms = std::chrono::duration<double, std::milli>(t_end_clock - t_start_clock).count();
        return r;
    };

    LagSyncResult fallback;
    fallback.lag_s = p.prior_lag_s;
    fallback.lag_ms = p.prior_lag_s * 1e3;
    fallback.reason = "insufficient_data";

    if (total_events < p.min_events_per_win || n_imu < 10) {
        return finish(fallback);
    }

    double t_ev_lo = get_time(0);
    double t_ev_hi = get_time(total_events - 1);
    double max_abs_lag = std::max(std::abs(p.lag_min_s), std::abs(p.lag_max_s));
    double margin = std::max(0.10, 0.5 * p.wlen_s + max_abs_lag + 0.02);
    double t0 = std::max(t_ev_lo, cal_ts[0]) + margin;
    double t1 = std::min(t_ev_hi, cal_ts[n_imu - 1]) - margin;
    if (t1 <= t0 + 0.04) {
        fallback.reason = "short_sequence";
        return finish(fallback);
    }

    // 1. Deterministyczne próbkowanie IMU na jednorodnej siatce dt = 10 ms
    constexpr double dt_grid = 0.010;
    int n_pts = static_cast<int>((t1 - t0) / dt_grid) + 1;
    int n_pad = n_pts + 8;
    std::vector<Vec3> w_pad(n_pad);
    for (int j = 0; j < n_pad; ++j) {
        double tj = t0 + static_cast<double>(j - 4) * dt_grid;
        w_pad[j] = interp_vec3(tj, cal_ts, cal_w, n_imu);
    }

    std::vector<Vec3> w_sm(n_pad, Vec3{0.0, 0.0, 0.0});
    for (int j = 1; j < n_pad - 1; ++j) {
        w_sm[j] = (w_pad[j - 1] + w_pad[j] + w_pad[j + 1]) * (1.0 / 3.0);
    }

    std::vector<double> dw_norm(n_pad, 0.0);
    std::vector<double> w_norm(n_pad, 0.0);
    for (int j = 0; j < n_pad; ++j) {
        w_norm[j] = w_sm[j].norm();
    }
    for (int j = 2; j < n_pad - 2; ++j) {
        Vec3 dw = (w_sm[j + 1] - w_sm[j - 1]) * (1.0 / (2.0 * dt_grid));
        dw_norm[j] = dw.norm();
    }

    std::vector<double> cand_t(n_pts), dw_win(n_pts), w_win(n_pts);
    double max_alpha_all = 0.0, max_omega_all = 0.0;
    for (int k = 0; k < n_pts; ++k) {
        cand_t[k] = t0 + static_cast<double>(k) * dt_grid;
        int j = k + 4;
        double sum_dw = 0.0, sum_w = 0.0;
        for (int off = -2; off <= 2; ++off) {
            sum_dw += dw_norm[j + off];
            sum_w  += w_norm[j + off];
        }
        dw_win[k] = 0.2 * sum_dw;
        w_win[k]  = 0.2 * sum_w;
        if (dw_win[k] > max_alpha_all) max_alpha_all = dw_win[k];
        if (w_win[k]  > max_omega_all) max_omega_all = w_win[k];
    }
    fallback.max_alpha = max_alpha_all;
    fallback.max_omega = max_omega_all;

    // Helper: binary search na get_time (równoważne np.searchsorted(..., side='left'))
    auto lower_bound_ev = [&](double target) -> size_t {
        size_t lo = 0, hi = total_events;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (get_time(mid) < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    // 2. Dobór okien o maksymalnym |d(omega)/dt| z separacją min_sep_s
    std::vector<int> order(n_pts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (dw_win[a] != dw_win[b]) return dw_win[a] > dw_win[b];
        return a < b;
    });

    struct ChosenWin { double tc; double alpha; double omega; size_t i0; size_t i1; };
    std::vector<ChosenWin> chosen;
    chosen.reserve(p.max_windows);
    for (int k : order) {
        if (dw_win[k] < p.min_alpha_rad_s2) break;
        double tc = cand_t[k];
        bool too_close = false;
        for (const auto& c : chosen) {
            if (std::abs(tc - c.tc) < p.min_sep_s) { too_close = true; break; }
        }
        if (too_close) continue;

        size_t i0 = lower_bound_ev(tc - 0.5 * p.wlen_s);
        size_t i1 = lower_bound_ev(tc + 0.5 * p.wlen_s);
        if (i1 <= i0 || (i1 - i0) < p.min_events_per_win) continue;

        chosen.push_back(ChosenWin{tc, dw_win[k], w_win[k], i0, i1});
        if (static_cast<int>(chosen.size()) >= p.max_windows) break;
    }

    std::sort(chosen.begin(), chosen.end(), [](const ChosenWin& a, const ChosenWin& b) {
        return a.tc < b.tc;
    });

    double chosen_max_omega = 0.0, chosen_max_alpha = 0.0;
    for (const auto& c : chosen) {
        if (c.omega > chosen_max_omega) chosen_max_omega = c.omega;
        if (c.alpha > chosen_max_alpha) chosen_max_alpha = c.alpha;
    }
    if (static_cast<int>(chosen.size()) < p.min_windows || chosen_max_omega < p.min_omega_rad_s) {
        fallback.n_windows = static_cast<int>(chosen.size());
        fallback.reason = "low_excitation";
        return finish(fallback);
    }

    // Przygotowanie okien z deterministycznym równomiernym podpróbkowaniem do max_events_per_win
    std::vector<EventWindow> wins;
    wins.reserve(chosen.size());
    int nst = std::max(2, static_cast<int>(std::round(p.wlen_s / 0.001)));
    double dt_step = p.wlen_s / static_cast<double>(nst);

    for (const auto& c : chosen) {
        size_t count = c.i1 - c.i0;
        if (count < p.min_events_per_win) continue;
        size_t stride = (p.max_events_per_win > 0 && count > p.max_events_per_win)
                        ? (count / p.max_events_per_win)
                        : 1;
        EventWindow w;
        w.tc = c.tc;
        w.wlen = p.wlen_s;
        w.intr = intr;
        w.kref = nst / 2;
        w.grid.resize(nst + 1);
        double t_lo = c.tc - 0.5 * p.wlen_s;
        for (int g = 0; g <= nst; ++g) w.grid[g] = t_lo + g * dt_step;

        w.events.reserve((count + stride - 1) / stride);
        for (size_t off = 0; off < count; off += stride) {
            size_t src = c.i0 + off;
            float x = get_x(src);
            float y = get_y(src);
            WarpedEvent we;
            we.t = get_time(src);
            we.px = x;
            we.py = y;
            we.p = get_p(src);
            if (lut && !lut->empty()) {
                we.bearing = lut->lookup(static_cast<int>(x), static_cast<int>(y));
            } else {
                double bx = 0.0, by = 0.0;
                undistort_point(x, y, intr, bx, by, 8);
                we.bearing = Vec3{bx, by, 1.0};
            }
            w.events.push_back(we);
        }
        wins.push_back(std::move(w));
    }

    int n_win = static_cast<int>(wins.size());
    if (n_win < p.min_windows) {
        fallback.n_windows = n_win;
        fallback.reason = "low_excitation";
        return finish(fallback);
    }

    // Bufory robocze wielokrotnego użytku (zero alokacji w pętli optymalizacji)
    size_t n_pix = static_cast<size_t>(p.W) * static_cast<size_t>(p.H);
    std::vector<float> img_pos(n_pix, 0.0f);
    std::vector<float> img_neg(n_pix, 0.0f);
    std::vector<float> xs, ys;

    auto eval_window_contrast = [&](const EventWindow& w, double d) -> double {
        size_t n = w.events.size();
        xs.resize(n);
        ys.resize(n);
        warp(w, cal_ts, cal_w, n_imu, d, xs.data(), ys.data());

        if (p.use_polarity) {
            std::fill(img_pos.begin(), img_pos.end(), 0.0f);
            std::fill(img_neg.begin(), img_neg.end(), 0.0f);
            for (size_t i = 0; i < n; ++i) {
                float x = xs[i], y = ys[i];
                int x0 = static_cast<int>(std::floor(x));
                int y0 = static_cast<int>(std::floor(y));
                if (x0 < 0 || x0 >= p.W - 1 || y0 < 0 || y0 >= p.H - 1) continue;
                float ax = x - static_cast<float>(x0);
                float ay = y - static_cast<float>(y0);
                float* dst = (w.events[i].p > 0) ? img_pos.data() : img_neg.data();
                size_t idx = static_cast<size_t>(y0) * p.W + x0;
                dst[idx]           += (1.0f - ax) * (1.0f - ay);
                dst[idx + 1]       += ax * (1.0f - ay);
                dst[idx + p.W]     += (1.0f - ax) * ay;
                dst[idx + p.W + 1] += ax * ay;
            }
            return image_variance_double(img_pos.data(), n_pix) +
                   image_variance_double(img_neg.data(), n_pix);
        } else {
            iwe(xs.data(), ys.data(), n, img_pos.data(), p.W, p.H);
            return image_variance_double(img_pos.data(), n_pix);
        }
    };

    auto map_penalty = [&](double d) -> double {
        if (p.prior_weight <= 0.0 || p.prior_sigma_s <= 0.0) return 0.0;
        double z = (d - p.prior_lag_s) / p.prior_sigma_s;
        return p.prior_weight * z * z;
    };

    // 3. Etap 1: Coarse Grid Search
    int n_coarse = static_cast<int>(std::round((p.lag_max_s - p.lag_min_s) / p.coarse_step_s)) + 1;
    std::vector<double> coarse_lags(n_coarse);
    for (int i = 0; i < n_coarse; ++i) coarse_lags[i] = p.lag_min_s + i * p.coarse_step_s;

    std::vector<std::vector<double>> raw_coarse(n_win, std::vector<double>(n_coarse, 0.0));
    for (int m = 0; m < n_win; ++m) {
        for (int i = 0; i < n_coarse; ++i) {
            raw_coarse[m][i] = eval_window_contrast(wins[m], coarse_lags[i]);
        }
    }

    std::vector<double> win_meds(n_win, 1.0);
    for (int m = 0; m < n_win; ++m) {
        win_meds[m] = std::max(exact_median(raw_coarse[m]), 1e-12);
    }

    std::vector<double> med_coarse(n_coarse, 0.0);
    std::vector<double> col(n_win);
    double c_min = std::numeric_limits<double>::infinity();
    double c_max = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_coarse; ++i) {
        for (int m = 0; m < n_win; ++m) col[m] = raw_coarse[m][i] / win_meds[m];
        med_coarse[i] = exact_median(col);
        if (med_coarse[i] < c_min) c_min = med_coarse[i];
        if (med_coarse[i] > c_max) c_max = med_coarse[i];
    }

    double swing = c_max - c_min;
    if (swing < p.min_contrast_swing) {
        LagSyncResult r;
        r.valid = false;
        r.lag_s = p.prior_lag_s;
        r.lag_ms = p.prior_lag_s * 1e3;
        r.n_windows = n_win;
        r.max_omega = chosen_max_omega;
        r.max_alpha = chosen_max_alpha;
        r.contrast_swing = swing;
        r.reason = "low_contrast";
        return finish(r);
    }

    int i_best = 0;
    double best_sc = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_coarse; ++i) {
        double sc = med_coarse[i] - map_penalty(coarse_lags[i]);
        if (sc > best_sc) { best_sc = sc; i_best = i; }
    }
    double d_coarse = coarse_lags[i_best];

    // 4. Etap 2: Fine Grid + interpolacja paraboliczna sub-ms
    double f_lo = std::max(p.lag_min_s, d_coarse - p.fine_half_s);
    double f_hi = std::min(p.lag_max_s, d_coarse + p.fine_half_s);
    int n_fine = std::max(1, static_cast<int>(std::round((f_hi - f_lo) / p.fine_step_s)) + 1);
    std::vector<double> fine_lags(n_fine);
    for (int i = 0; i < n_fine; ++i) fine_lags[i] = f_lo + i * p.fine_step_s;

    std::vector<std::vector<double>> norm_fine(n_win, std::vector<double>(n_fine, 0.0));
    for (int m = 0; m < n_win; ++m) {
        for (int i = 0; i < n_fine; ++i) {
            norm_fine[m][i] = eval_window_contrast(wins[m], fine_lags[i]) / win_meds[m];
        }
    }

    std::vector<double> score_fine(n_fine, 0.0);
    int j_best = 0;
    double best_fsc = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_fine; ++i) {
        for (int m = 0; m < n_win; ++m) col[m] = norm_fine[m][i];
        score_fine[i] = exact_median(col) - map_penalty(fine_lags[i]);
        if (score_fine[i] > best_fsc) { best_fsc = score_fine[i]; j_best = i; }
    }

    double d_opt = fine_lags[j_best];
    if (j_best > 0 && j_best < n_fine - 1) {
        double y0 = score_fine[j_best - 1];
        double y1 = score_fine[j_best];
        double y2 = score_fine[j_best + 1];
        double den = y0 - 2.0 * y1 + y2;
        if (den < -1e-12) {
            double delta = std::clamp(0.5 * (y0 - y2) / den, -0.5, 0.5);
            d_opt += delta * p.fine_step_s;
        }
    }

    LagSyncResult res;
    res.valid = true;
    res.lag_s = d_opt;
    res.lag_ms = d_opt * 1e3;
    res.n_windows = n_win;
    res.max_omega = chosen_max_omega;
    res.max_alpha = chosen_max_alpha;
    res.contrast_swing = swing;
    res.reason = "ok";
    return finish(res);
}

} // namespace evimo2
