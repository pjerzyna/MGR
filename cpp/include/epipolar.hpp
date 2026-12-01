// epipolar.hpp: Geometria epipolarna, autonomiczna estymacja FOE i filtracja Normal Flow Cheirality (Moduł II)
// Wzorowane na: Ren et al. (ECCV 2024) oraz Hua et al. (CVPR 2025) — ZERO zależności zewnętrznych, ZERO GT!
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <utility>

#include "camera.hpp"
#include "detector.hpp"

namespace evimo2 {

// Lekki wektor 2D dla płaszczyzny matrycy
struct Vec2 {
    double x = 0.0, y = 0.0;

    Vec2() = default;
    Vec2(double x_, double y_) : x(x_), y(y_) {}

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 operator/(double s) const {
        double inv = (std::abs(s) > 1e-15) ? (1.0 / s) : 0.0;
        return {x * inv, y * inv};
    }

    double dot(const Vec2& o) const { return x * o.x + y * o.y; }
    double norm() const { return std::hypot(x, y); }
};

// Parametry autonomicznego estymatora FOE z przepływu normalnego (bez Vicona / GT)
struct FoeEstParams {
    int blur_r = 2;                  // Promień wygładzania SAE w pół-rozdzielczości (320x240)
    int stride = 4;                  // Krok siatki próbkowania w pół-rozdzielczości (odpowiednik 8 px)
    float min_grad_t = 0.0125f;      // Bezwymiarowy min. gradient T_norm = (t - tc) / wlen [1/px_half]
    double min_tile_coverage = 0.50; // Min. pokrycie 48 makrokafelków (ochrona przed IMO hijacking)
    double min_inlier_frac = 0.72;   // Min. udział zgodności cheiralnej (n . u_epi > 0)
};

// Wynik autonomicznej estymacji kierunku translacji kamery v_hat in S^2 (FOE)
struct FoeEstimate {
    Vec3 v_dir{0.0, 0.0, 0.0};       // Wyestymowany kierunek jednostkowy (0 gdy valid == false)
    Vec3 v_dir_raw{0.0, 0.0, 0.0};   // Surowy najlepszy kierunek na sferze S^2
    bool valid = false;              // True = wiarygodna globalna translacja tła
    double inlier_frac = 0.0;        // Odsetek wektorów tła spełniających cheiralność
    double tile_coverage = 0.0;      // Odsetek aktywnych makrokafelków (8x6)
    int n_vectors = 0;               // Liczba użytych wektorów przepływu normalnego
};

// Parametry SOTA filtru epipolarnego opartego o Normal Flow Cheirality (Hua CVPR 2025 / Ren ECCV 2024)
struct NormalFlowFilterParams {
    double min_speed = 0.05;         // Min. długość wektora v_cam do aktywacji filtru
    double min_viol_frac = 0.15;     // Min. odsetek wektorów łamiących cheiralność (n . u_epi < -0.05) -> IMO
    double max_mean_dot = 0.35;      // Poniżej tego średniego rzutu (tło ma E=2/pi ≈ 0.637) -> IMO
    float min_grad_t = 0.0125f;      // Bezwymiarowy min. gradient T_norm [1/px_half] (niezmienniczy na wlen)
    double neg_margin = -0.05;       // Margines błędu dla wykrywania ujemnego iloczynu skalarnego
    int min_vectors = 4;             // Min. liczba aktywnych wektorów Normal Flow w klastrze
    int margin = 4;                  // Margines rozszerzenia bounding boxa klastra [px]
    bool enabled = true;
};

struct ClusterCheiralityInfo {
    int cluster_id = 0;
    double mean_dot = 0.0;
    double viol_frac = 0.0;
    int n_vectors = 0;
    bool is_imo = false;
};

// Znormalizowana powierzchnia średniego czasu zdarzeń (SAE) w pół-rozdzielczości (W/2 x H/2):
// T_norm(u, v) = (t - t_c) / wlen in [-0.5, +0.5] (niezmiennicza względem okna adaptacyjnego 10..40 ms)
struct TimeSurface {
    int W = 0;
    int H = 0;
    int Ws = 0;
    int Hs = 0;
    double wlen = 0.040;
    std::vector<float> T;
    std::vector<uint8_t> valid;

    bool empty() const { return T.empty() || Ws <= 0 || Hs <= 0; }
};

// Para niezależnych znormalizowanych powierzchni czasu ON / OFF (Benosman TNNLS 2014; Hua CVPR 2025)
struct PolarityTimeSurface {
    TimeSurface on;
    TimeSurface off;

    bool empty() const { return on.empty() && off.empty(); }
};

// Bramka stacjonarności ZUPT (Zero-Velocity Update) z surowych odczytów IMU (bez GT)
inline bool imu_is_stationary(
    const double* imu_ts,
    const Vec3* cal_w,
    const Vec3* raw_acc,
    size_t n_imu,
    double tc,
    double half_win_s = 0.10,
    double w_thr = 0.04,
    double acc_std_thr = 0.07
) {
    if (n_imu < 5) return false;
    const double* it0 = std::lower_bound(imu_ts, imu_ts + n_imu, tc - half_win_s);
    const double* it1 = std::upper_bound(imu_ts, imu_ts + n_imu, tc + half_win_s);
    size_t i0 = static_cast<size_t>(it0 - imu_ts);
    size_t i1 = static_cast<size_t>(it1 - imu_ts);
    if (i1 <= i0 || (i1 - i0) < 5) return false;

    size_t cnt = i1 - i0;
    double w_sum = 0.0;
    double a_sum = 0.0;
    double a_sq_sum = 0.0;
    for (size_t i = i0; i < i1; ++i) {
        w_sum += cal_w[i].norm();
        double an = raw_acc[i].norm();
        a_sum += an;
        a_sq_sum += an * an;
    }
    double w_mean = w_sum / static_cast<double>(cnt);
    double a_mean = a_sum / static_cast<double>(cnt);
    double a_var = std::max(0.0, a_sq_sum / static_cast<double>(cnt) - a_mean * a_mean);
    double acc_std = std::sqrt(a_var);
    return (w_mean < w_thr) && (acc_std < acc_std_thr);
}

// Prekomputowana siatka 320 kierunków Fibonacciego na sferze jednostkowej S^2
inline const std::vector<Vec3>& fibonacci_sphere_320() {
    static const std::vector<Vec3> cands = []() {
        constexpr int N = 320;
        std::vector<Vec3> pts(N);
        const double golden = M_PI * (1.0 + std::sqrt(5.0));
        for (int i = 0; i < N; ++i) {
            double phi = std::acos(1.0 - 2.0 * (i + 0.5) / static_cast<double>(N));
            double theta = golden * i;
            double sp = std::sin(phi);
            pts[i] = Vec3{sp * std::cos(theta), sp * std::sin(theta), std::cos(phi)};
        }
        return pts;
    }();
    return cands;
}

// Wyznacza teoretyczny kierunek wektora pozornego ruchu tła na matrycy w punkcie (u, v)
inline std::pair<Vec2, double> epipolar_direction(
    double u, double v,
    const Vec3& v_cam,
    const CameraIntrinsics& intr
) {
    double x_norm = (u - intr.cx) / intr.fx;
    double y_norm = (v - intr.cy) / intr.fy;

    double u_dot = intr.fx * (-v_cam.x + x_norm * v_cam.z);
    double v_dot = intr.fy * (-v_cam.y + y_norm * v_cam.z);

    double norm = std::hypot(u_dot, v_dot);
    if (norm < 1e-7) {
        return {{0.0, 0.0}, 0.0};
    }
    return {{u_dot / norm, v_dot / norm}, norm};
}

// Buduje znormalizowaną powierzchnię średniego czasu zdarzeń (SAE) w pół-rozdzielczości (W/2 x H/2)
inline TimeSurface build_time_surface(
    const float* xs,
    const float* ys,
    const double* te,
    size_t n,
    double tc,
    double wlen = 0.040,
    int blur_r = 2,
    int W = DEFAULT_W,
    int H = DEFAULT_H
) {
    TimeSurface ts;
    if (n < 1000) return ts;

    const int Ws = W / 2;
    const int Hs = H / 2;
    const size_t img_size = static_cast<size_t>(Ws) * Hs;
    const double inv_wlen = 1.0 / std::max(wlen, 1e-4);
    std::vector<float> cnt(img_size, 0.0f);
    std::vector<float> tsum(img_size, 0.0f);
    size_t valid_ev = 0;

    for (size_t i = 0; i < n; ++i) {
        int xi = static_cast<int>(std::floor(xs[i] * 0.5f));
        int yi = static_cast<int>(std::floor(ys[i] * 0.5f));
        if (xi >= 0 && xi < Ws && yi >= 0 && yi < Hs) {
            size_t idx = static_cast<size_t>(yi) * Ws + xi;
            cnt[idx] += 1.0f;
            tsum[idx] += static_cast<float>((te[i] - tc) * inv_wlen);
            ++valid_ev;
        }
    }
    if (valid_ev < 1000) return ts;

    std::vector<float> tmp(img_size), cnt_s(img_size), tsum_s(img_size);
    box_blur(cnt.data(), tmp.data(), Ws, Hs, blur_r);
    box_blur(tmp.data(), cnt_s.data(), Ws, Hs, blur_r);

    box_blur(tsum.data(), tmp.data(), Ws, Hs, blur_r);
    box_blur(tmp.data(), tsum_s.data(), Ws, Hs, blur_r);

    double cnt_mean = 0.0;
    for (size_t i = 0; i < img_size; ++i) cnt_mean += cnt_s[i];
    cnt_mean /= static_cast<double>(img_size);
    float cnt_thr = static_cast<float>(std::max(cnt_mean, 0.5));

    ts.W = W;
    ts.H = H;
    ts.Ws = Ws;
    ts.Hs = Hs;
    ts.wlen = wlen;
    ts.valid.assign(img_size, 0);
    ts.T.assign(img_size, 0.0f);
    for (size_t i = 0; i < img_size; ++i) {
        if (cnt_s[i] >= cnt_thr) {
            ts.valid[i] = 1;
            ts.T[i] = tsum_s[i] / cnt_s[i];
        }
    }
    return ts;
}

// Buduje parę niezależnych znormalizowanych powierzchni czasu (T_norm^+, T_norm^-) dla polaryzacji ON i OFF
inline PolarityTimeSurface build_polarity_time_surfaces(
    const float* xs,
    const float* ys,
    const double* te,
    const uint8_t* pol,
    size_t n,
    double tc,
    double wlen = 0.040,
    int blur_r = 2,
    int W = DEFAULT_W,
    int H = DEFAULT_H
) {
    PolarityTimeSurface pts;
    if (!pol || n < 1000) return pts;

    std::vector<float> on_x, on_y, off_x, off_y;
    std::vector<double> on_t, off_t;
    on_x.reserve(n / 2); on_y.reserve(n / 2); on_t.reserve(n / 2);
    off_x.reserve(n / 2); off_y.reserve(n / 2); off_t.reserve(n / 2);

    for (size_t i = 0; i < n; ++i) {
        if (pol[i] > 0) {
            on_x.push_back(xs[i]);
            on_y.push_back(ys[i]);
            on_t.push_back(te[i]);
        } else {
            off_x.push_back(xs[i]);
            off_y.push_back(ys[i]);
            off_t.push_back(te[i]);
        }
    }

    if (on_x.size() >= 1000) {
        pts.on = build_time_surface(on_x.data(), on_y.data(), on_t.data(), on_x.size(), tc, wlen, blur_r, W, H);
    }
    if (off_x.size() >= 1000) {
        pts.off = build_time_surface(off_x.data(), off_y.data(), off_t.data(), off_x.size(), tc, wlen, blur_r, W, H);
    }
    return pts;
}

namespace detail {

inline FoeEstimate estimate_foe_from_surfaces(
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const CameraIntrinsics& intr,
    const FoeEstParams& params,
    int W,
    int H
) {
    FoeEstimate est;
    struct NfSample {
        double xn, yn, nx, ny, w;
        int tid;
    };
    std::vector<NfSample> samples;
    samples.reserve(static_cast<size_t>(n_surfaces) * 2048);

    int tile_counts[48] = {0};
    int tile_w = std::max(W / 8, 1);
    int tile_h = std::max(H / 6, 1);

    for (int s_idx = 0; s_idx < n_surfaces; ++s_idx) {
        const TimeSurface* ts_ptr = surfaces[s_idx];
        if (!ts_ptr || ts_ptr->empty()) continue;

        const int Ws = ts_ptr->Ws;
        const int Hs = ts_ptr->Hs;
        const auto& valid = ts_ptr->valid;
        const auto& T = ts_ptr->T;

        for (int y = 4; y < Hs - 4; y += params.stride) {
            for (int x = 4; x < Ws - 4; x += params.stride) {
                size_t c_idx = static_cast<size_t>(y) * Ws + x;
                if (!valid[c_idx] || !valid[c_idx - 1] || !valid[c_idx + 1] ||
                    !valid[c_idx - Ws] || !valid[c_idx + Ws]) {
                    continue;
                }
                float dTx = (T[c_idx + 1] - T[c_idx - 1]) * 0.5f;
                float dTy = (T[c_idx + Ws] - T[c_idx - Ws]) * 0.5f;
                float gn = std::hypot(dTx, dTy);
                if (gn <= params.min_grad_t) continue;

                double xf = (static_cast<double>(x) + 0.5) * 2.0;
                double yf = (static_cast<double>(y) + 0.5) * 2.0;
                int tx = std::clamp(static_cast<int>(xf) / tile_w, 0, 7);
                int ty = std::clamp(static_cast<int>(yf) / tile_h, 0, 5);
                int tid = ty * 8 + tx;
                tile_counts[tid]++;

                NfSample s;
                s.xn = (xf - intr.cx) / intr.fx;
                s.yn = (yf - intr.cy) / intr.fy;
                s.nx = static_cast<double>(dTx) / static_cast<double>(gn);
                s.ny = static_cast<double>(dTy) / static_cast<double>(gn);
                s.tid = tid;
                s.w = 1.0;
                samples.push_back(s);
            }
        }
    }

    est.n_vectors = static_cast<int>(samples.size());
    if (est.n_vectors < 30) return est;

    int active_tiles = 0;
    for (int t = 0; t < 48; ++t) {
        if (tile_counts[t] >= 3) ++active_tiles;
    }
    est.tile_coverage = static_cast<double>(active_tiles) / 48.0;

    double total_w = 0.0;
    for (auto& s : samples) {
        s.w = 1.0 / static_cast<double>(std::max(tile_counts[s.tid], 1));
        total_w += s.w;
    }

    auto score_dir = [&](const Vec3& vc) -> double {
        double sc = 0.0;
        for (const auto& s : samples) {
            double ud = intr.fx * (-vc.x + s.xn * vc.z);
            double vd = intr.fy * (-vc.y + s.yn * vc.z);
            double en = std::hypot(ud, vd) + 1e-9;
            double dot = (ud * s.nx + vd * s.ny) / en;
            double pt = (dot >= 0.0) ? dot : (2.0 * std::max(dot, -0.5));
            sc += s.w * pt;
        }
        return sc;
    };

    const auto& cands = fibonacci_sphere_320();
    Vec3 v_best = cands[0];
    double best_sc = -1e18;
    for (const auto& c : cands) {
        double sc = score_dir(c);
        if (sc > best_sc) {
            best_sc = sc;
            v_best = c;
        }
    }

    double step = 0.12;
    for (int iter = 0; iter < 3; ++iter) {
        Vec3 ref = (std::abs(v_best.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        Vec3 t1 = v_best.cross(ref);
        t1 = t1 / t1.norm();
        Vec3 t2 = v_best.cross(t1);

        Vec3 iter_best = v_best;
        double iter_sc = best_sc;
        const double offs[3] = {-step, 0.0, step};
        for (double a : offs) {
            for (double b : offs) {
                Vec3 vc = v_best + t1 * a + t2 * b;
                vc = vc / vc.norm();
                double sc = score_dir(vc);
                if (sc > iter_sc) {
                    iter_sc = sc;
                    iter_best = vc;
                }
            }
        }
        v_best = iter_best;
        best_sc = iter_sc;
        step *= 0.45;
    }

    double pos_w = 0.0;
    for (const auto& s : samples) {
        double ud = intr.fx * (-v_best.x + s.xn * v_best.z);
        double vd = intr.fy * (-v_best.y + s.yn * v_best.z);
        double en = std::hypot(ud, vd) + 1e-9;
        double dot = (ud * s.nx + vd * s.ny) / en;
        if (dot > 0.0) pos_w += s.w;
    }

    est.v_dir_raw = v_best;
    est.inlier_frac = (total_w > 1e-12) ? (pos_w / total_w) : 0.0;
    est.valid = (est.tile_coverage >= params.min_tile_coverage) &&
                (est.inlier_frac >= params.min_inlier_frac);
    est.v_dir = est.valid ? v_best : Vec3{0.0, 0.0, 0.0};
    return est;
}

inline std::vector<ClusterCheiralityInfo> filter_clusters_from_surfaces(
    DetectResult& result,
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params
) {
    std::vector<ClusterCheiralityInfo> info(result.clusters.size());
    if (result.n_clusters == 0) return info;

    int W = 0, H = 0;
    bool has_any = false;
    for (int s = 0; s < n_surfaces; ++s) {
        if (surfaces[s] && !surfaces[s]->empty()) {
            W = surfaces[s]->W;
            H = surfaces[s]->H;
            has_any = true;
            break;
        }
    }

    double speed = v_cam.norm();
    if (!params.enabled || !has_any || speed < params.min_speed) {
        for (size_t k = 0; k < result.clusters.size(); ++k) {
            info[k].cluster_id = result.clusters[k].id;
            info[k].is_imo = true;
        }
        return info;
    }

    for (size_t k = 0; k < result.clusters.size(); ++k) {
        const auto& cl = result.clusters[k];
        auto& ci = info[k];
        ci.cluster_id = cl.id;

        int x0 = std::max(0, cl.x_min - params.margin);
        int x1 = std::min(W, cl.x_max + params.margin + 1);
        int y0 = std::max(0, cl.y_min - params.margin);
        int y1 = std::min(H, cl.y_max + params.margin + 1);

        double sum_dot = 0.0;
        int viol_cnt = 0;
        int n_vec = 0;

        for (int s = 0; s < n_surfaces; ++s) {
            const TimeSurface* ts = surfaces[s];
            if (!ts || ts->empty()) continue;

            const int Ws = ts->Ws;
            const int Hs = ts->Hs;
            int hx0 = std::max(1, x0 / 2);
            int hx1 = std::min(Ws - 1, (x1 + 1) / 2);
            int hy0 = std::max(1, y0 / 2);
            int hy1 = std::min(Hs - 1, (y1 + 1) / 2);
            if (hx1 <= hx0 + 1 || hy1 <= hy0 + 1) continue;

            for (int y = hy0; y < hy1; ++y) {
                for (int x = hx0; x < hx1; ++x) {
                    size_t idx = static_cast<size_t>(y) * Ws + x;
                    if (!ts->valid[idx] || !ts->valid[idx - 1] || !ts->valid[idx + 1] ||
                        !ts->valid[idx - Ws] || !ts->valid[idx + Ws]) {
                        continue;
                    }
                    float dTx = 0.5f * (ts->T[idx + 1] - ts->T[idx - 1]);
                    float dTy = 0.5f * (ts->T[idx + Ws] - ts->T[idx - Ws]);
                    float gn = std::hypot(dTx, dTy);
                    if (gn <= params.min_grad_t) continue;

                    double uf = (static_cast<double>(x) + 0.5) * 2.0;
                    double vf = (static_cast<double>(y) + 0.5) * 2.0;
                    double ud = intr.fx * (-v_cam.x + ((uf - intr.cx) / intr.fx) * v_cam.z);
                    double vd = intr.fy * (-v_cam.y + ((vf - intr.cy) / intr.fy) * v_cam.z);
                    double en = std::hypot(ud, vd) + 1e-9;

                    double nx = static_cast<double>(dTx) / static_cast<double>(gn);
                    double ny = static_cast<double>(dTy) / static_cast<double>(gn);
                    double dot = (ud * nx + vd * ny) / en;

                    sum_dot += dot;
                    if (dot < params.neg_margin) ++viol_cnt;
                    ++n_vec;
                }
            }
        }

        ci.n_vectors = n_vec;
        if (n_vec < params.min_vectors) {
            ci.mean_dot = 0.0;
            ci.viol_frac = 0.0;
            ci.is_imo = true;
        } else {
            ci.mean_dot = sum_dot / static_cast<double>(n_vec);
            ci.viol_frac = static_cast<double>(viol_cnt) / static_cast<double>(n_vec);
            ci.is_imo = (ci.viol_frac >= params.min_viol_frac) || (ci.mean_dot < params.max_mean_dot);
        }
    }

    // Remapowanie zachowanych klastrów i aktualizacja etykiet zdarzeń w DetectResult
    std::vector<int> remap(result.clusters.size() + 1, 0);
    std::vector<ClusterInfo> kept_clusters;
    int new_id = 1;
    for (size_t k = 0; k < info.size(); ++k) {
        if (info[k].is_imo) {
            remap[info[k].cluster_id] = new_id;
            ClusterInfo cl = result.clusters[k];
            cl.id = new_id;
            kept_clusters.push_back(cl);
            new_id++;
        }
    }
    result.clusters = std::move(kept_clusters);
    result.n_clusters = static_cast<int>(result.clusters.size());

    for (size_t i = 0; i < result.is_imo.size(); ++i) {
        if (result.is_imo[i]) {
            int cid = result.event_cluster[i];
            if (cid > 0 && cid < static_cast<int>(remap.size()) && remap[cid] > 0) {
                result.event_cluster[i] = remap[cid];
            } else {
                result.event_cluster[i] = 0;
                result.is_imo[i] = false;
            }
        } else {
            result.event_cluster[i] = 0;
        }
    }

    return info;
}

} // namespace detail

// Autonomiczna estymacja kierunku translacji kamery v_hat in S^2 (FOE) bezpośrednio ze zdarzeń po SO(3)
inline FoeEstimate estimate_foe_normal_flow(
    const float* xs,
    const float* ys,
    const double* te,
    size_t n,
    double tc,
    const CameraIntrinsics& intr,
    double wlen = 0.040,
    const FoeEstParams& params = FoeEstParams(),
    int W = DEFAULT_W,
    int H = DEFAULT_H,
    const TimeSurface* precomputed_ts = nullptr
) {
    TimeSurface local_ts;
    const TimeSurface* ts_ptr = precomputed_ts;
    if (!ts_ptr || ts_ptr->empty()) {
        local_ts = build_time_surface(xs, ys, te, n, tc, wlen, params.blur_r, W, H);
        if (local_ts.empty()) return FoeEstimate{};
        ts_ptr = &local_ts;
    }
    const TimeSurface* arr[1] = {ts_ptr};
    return detail::estimate_foe_from_surfaces(arr, 1, intr, params, W, H);
}

// Dual-Channel ON/OFF estymacja FOE z niezależnych powierzchni czasu (Benosman 2014; Hua CVPR 2025)
inline FoeEstimate estimate_foe_normal_flow(
    const PolarityTimeSurface& pts,
    const CameraIntrinsics& intr,
    const FoeEstParams& params = FoeEstParams()
) {
    if (pts.empty()) return FoeEstimate{};
    int W = !pts.on.empty() ? pts.on.W : pts.off.W;
    int H = !pts.on.empty() ? pts.on.H : pts.off.H;
    const TimeSurface* arr[2] = {&pts.on, &pts.off};
    return detail::estimate_foe_from_surfaces(arr, 2, intr, params, W, H);
}

// SOTA filtr epipolarny Normal Flow Cheirality (Hua CVPR 2025 / Ren ECCV 2024):
// Odporny na Problem Apertury na krawędziach prostoliniowych oraz niezmienniczy względem długości okna!
inline std::vector<ClusterCheiralityInfo> filter_clusters_normal_flow(
    DetectResult& result,
    const TimeSurface& ts,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params = NormalFlowFilterParams()
) {
    const TimeSurface* arr[1] = {&ts};
    return detail::filter_clusters_from_surfaces(result, arr, 1, v_cam, intr, params);
}

// Dual-Channel ON/OFF filtr epipolarny Normal Flow Cheirality (łączy czyste statystyki z T_norm^+ i T_norm^-)
inline std::vector<ClusterCheiralityInfo> filter_clusters_normal_flow(
    DetectResult& result,
    const PolarityTimeSurface& pts,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params = NormalFlowFilterParams()
) {
    const TimeSurface* arr[2] = {&pts.on, &pts.off};
    return detail::filter_clusters_from_surfaces(result, arr, 2, v_cam, intr, params);
}

} // namespace evimo2
