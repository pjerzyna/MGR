// tracker.hpp: Module III — Lightweight DVS-SORT (6-state Normalized Ray-Space Kalman + Hungarian + SO(3) Jacobian IMU-CMC)
// Adaptacja: Bewley et al. (ICIP 2016, SORT) oraz Falanga, Kleber & Scaramuzza (Science Robotics 2020, śledzenie IMO z DVS+IMU).
// Zero external dependencies (pure C++17 STL), 100% numerical parity with `python/evimo2/tracker.py`.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>

#include "camera.hpp"
#include "rotcomp.hpp"
#include "detector.hpp"
#include "epipolar.hpp"

namespace evimo2 {

struct ClusterDetection {
    int cid = 0;
    double cx = 0.0;              // Centroid ważony zdarzeniami klastra [px]
    double cy = 0.0;
    double x0 = 0.0;              // Ciasny bbox zdarzeń [x0, y0, w, h]
    double y0 = 0.0;
    double w = 4.0;
    double h = 4.0;
    int n_events = 0;
    bool epipolar_rescued = false; // True = podtrzymany przez Track-Assisted Epipolar Gating (M3 -> M2)
    bool epipolar_strong = false;  // True = silne naruszenie cheiralności (viol>=0.25 lub dot<0.20)
};

struct TrackerParams {
    static constexpr double kRefFocalPx = 555.0;
    static constexpr double kDefaultMaxDistRad = 48.0 / kRefFocalPx;

    int min_hits = 2;                   // Histereza narodzin (wycina 1-klatkowe migotania FP)
    int max_age = 3;                    // Maks. liczba kolejnych okien bez pomiaru przed usunięciem
    double iou_threshold = 0.15;        // Próg IoU dla bramki dopasowania
    double max_dist_px = 48.0;          // Opcjonalne nadpisanie progu w pikselach (domyślnie używane jest max_dist_rad!)
    int instant_confirm_events = 3500;  // Natychmiastowe potwierdzenie ogromnych klastrów IMO (<= 0 wyłącza)
    double max_dt_s = 0.25;             // Maks. przerwa między oknami przed resetem ścieżek

    // Parametry fizyczne w znormalizowanej przestrzeni promieni (z=1, [rad, rad/s]) — z natury niezmiennicze na ogniskową i rozdzielczość!
    double ref_focal_px = kRefFocalPx;
    double max_dist_rad = kDefaultMaxDistRad;
    double q_pos_rad2 = 4.0 / (kRefFocalPx * kRefFocalPx);
    double q_vel_rad2 = 4000.0 / (kRefFocalPx * kRefFocalPx);
    double q_sz_rad2 = 6.0 / (kRefFocalPx * kRefFocalPx);
    double r_pos_rad2 = 9.0 / (kRefFocalPx * kRefFocalPx);
    double r_sz_rad2 = 16.0 / (kRefFocalPx * kRefFocalPx);
    double init_pos_var_rad2 = 16.0 / (kRefFocalPx * kRefFocalPx);
    double init_vel_var_rad2 = 40000.0 / (kRefFocalPx * kRefFocalPx);
    double init_sz_var_rad2 = 25.0 / (kRefFocalPx * kRefFocalPx);
    double min_sz_rad = 4.0 / kRefFocalPx;

    // Zachowane pola zgodności wstecznej w jednostkach pikselowych (dla testów / raportów konfiguracji)
    double q_pos = 4.0;
    double q_vel = 4000.0;
    double q_sz = 6.0;
    double r_pos = 9.0;
    double r_sz = 16.0;
    double init_pos_var = 16.0;
    double init_vel_var = 40000.0;
    double init_sz_var = 25.0;

    // Skaluje pola pikselowe kwadratem skali liniowej (w przestrzeni promieni niezmienniczość jest już natywna!)
    void apply_pixel_scale(double linear_scale) {
        if (linear_scale <= 0.0 || std::abs(linear_scale - 1.0) < 1e-12) return;
        const double s2 = linear_scale * linear_scale;
        q_pos *= s2;
        q_vel *= s2;
        q_sz *= s2;
        r_pos *= s2;
        r_sz *= s2;
        init_pos_var *= s2;
        init_vel_var *= s2;
        init_sz_var *= s2;
    }
};

struct TrackedObject {
    int id = 0;
    int matched_cid = -1;
    double cx = 0.0;
    double cy = 0.0;
    double vx = 0.0;                    // Prędkość obrazu [px/s]
    double vy = 0.0;
    double w = 4.0;
    double h = 4.0;
    int hits = 0;
    int age = 0;
    int time_since_update = 0;
    bool confirmed = false;
    int epipolar_hits = 0;
    int consec_rescues = 0;
    // Natywny stan 6D w znormalizowanej przestrzeni promieni [rad, rad/s]
    double xn = 0.0;
    double yn = 0.0;
    double vxn = 0.0;
    double vyn = 0.0;
    double wn = 0.0;
    double hn = 0.0;
};

struct TrackStepResult {
    std::vector<int> confirmed_cids;
    std::vector<TrackedObject> tracks;
    int n_input_clusters = 0;
    int n_confirmed_clusters = 0;
    int n_suppressed_clusters = 0;
};

inline double compute_iou_xywh(double x1, double y1, double w1, double h1,
                               double x2, double y2, double w2, double h2) {
    double xA = std::max(x1, x2);
    double yA = std::max(y1, y2);
    double xB = std::min(x1 + w1, x2 + w2);
    double yB = std::min(y1 + h1, y2 + h2);
    double iw = std::max(0.0, xB - xA);
    double ih = std::max(0.0, yB - yA);
    double inter = iw * ih;
    if (inter <= 0.0) return 0.0;
    double uni = w1 * h1 + w2 * h2 - inter;
    return inter / std::max(uni, 1e-9);
}

// Dokładny algorytm węgierski (Kuhn–Munkres O(min(R,C)^2 * max(R,C))) bez zależności zewnętrznych.
// Zwraca posortowane pary (row_idx, col_idx). 100% zgodności z `hungarian_assignment` w Pythonie.
inline std::vector<std::pair<int, int>> hungarian_assignment(
    const std::vector<double>& cost_flat, int n_rows, int n_cols)
{
    std::vector<std::pair<int, int>> pairs;
    if (n_rows <= 0 || n_cols <= 0) return pairs;

    bool transposed = false;
    int R = n_rows, C = n_cols;
    std::vector<double> mat;
    if (R > C) {
        transposed = true;
        mat.resize(static_cast<size_t>(C) * R);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
                mat[static_cast<size_t>(c) * R + r] = cost_flat[static_cast<size_t>(r) * C + c];
        std::swap(R, C);
    } else {
        mat = cost_flat;
    }

    std::vector<double> u(R + 1, 0.0), v(C + 1, 0.0);
    std::vector<int> p(C + 1, 0), way(C + 1, 0);
    constexpr double INF = std::numeric_limits<double>::infinity();

    for (int i = 1; i <= R; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(C + 1, INF);
        std::vector<uint8_t> used(C + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = INF;
            int j1 = 0;
            const double* row_c = &mat[static_cast<size_t>(i0 - 1) * C];
            for (int j = 1; j <= C; ++j) {
                if (!used[j]) {
                    double cur = row_c[j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= C; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (int j = 1; j <= C; ++j) {
        if (p[j] > 0) {
            int r_idx = p[j] - 1;
            int c_idx = j - 1;
            if (transposed) pairs.emplace_back(c_idx, r_idx);
            else pairs.emplace_back(r_idx, c_idx);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// Ekstrakcja detekcji klastrów (centroid ważony zdarzeniami + ciasny bbox) w 1 przebiegu O(N) bez hashowania.
inline std::vector<ClusterDetection> extract_cluster_detections(
    const float* xs, const float* ys, size_t n,
    const DetectResult& res, int min_events = 10)
{
    int max_cid = 0;
    for (const auto& cl : res.clusters) {
        if (cl.id > max_cid) max_cid = cl.id;
    }
    if (max_cid <= 0) {
        // Fallback gdy `res.clusters` nie było wypełnione przez test jednostkowy
        for (size_t i = 0; i < n; ++i) {
            if (res.is_imo[i] && res.event_cluster[i] > max_cid) {
                max_cid = res.event_cluster[i];
            }
        }
    }
    if (max_cid <= 0) return {};

    std::vector<uint8_t> rescued_by_cid(static_cast<size_t>(max_cid) + 1, 0);
    std::vector<uint8_t> strong_by_cid(static_cast<size_t>(max_cid) + 1, 0);
    for (const auto& cl : res.clusters) {
        if (cl.id > 0 && cl.id <= max_cid) {
            if (cl.epipolar_rescued) rescued_by_cid[static_cast<size_t>(cl.id)] = 1;
            if (cl.epipolar_strong)  strong_by_cid[static_cast<size_t>(cl.id)] = 1;
        }
    }

    struct Accum {
        double sx = 0.0, sy = 0.0;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        int cnt = 0;
    };
    std::vector<Accum> acc(static_cast<size_t>(max_cid) + 1);
    const int* ec = res.event_cluster.data();
    for (size_t i = 0; i < n; ++i) {
        int cid = ec[i];
        if (cid <= 0 || cid > max_cid || !res.is_imo[i]) continue;
        float x = xs[i];
        float y = ys[i];
        Accum& a = acc[static_cast<size_t>(cid)];
        a.sx += static_cast<double>(x);
        a.sy += static_cast<double>(y);
        if (x < a.x0) a.x0 = x;
        if (x > a.x1) a.x1 = x;
        if (y < a.y0) a.y0 = y;
        if (y > a.y1) a.y1 = y;
        a.cnt++;
    }

    std::vector<ClusterDetection> dets;
    dets.reserve(res.clusters.size());
    for (int cid = 1; cid <= max_cid; ++cid) {
        const Accum& a = acc[static_cast<size_t>(cid)];
        if (a.cnt < min_events) continue;
        ClusterDetection d;
        d.cid = cid;
        d.cx = a.sx / static_cast<double>(a.cnt);
        d.cy = a.sy / static_cast<double>(a.cnt);
        d.x0 = static_cast<double>(a.x0);
        d.y0 = static_cast<double>(a.y0);
        d.w = std::max(static_cast<double>(a.x1 - a.x0), 4.0);
        d.h = std::max(static_cast<double>(a.y1 - a.y0), 4.0);
        d.n_events = a.cnt;
        d.epipolar_rescued = (rescued_by_cid[static_cast<size_t>(cid)] != 0);
        d.epipolar_strong = (strong_by_cid[static_cast<size_t>(cid)] != 0);
        dets.push_back(d);
    }
    return dets;
}

class DvsSortTracker {
public:
    explicit DvsSortTracker(const TrackerParams& params = TrackerParams{}) : params_(params) {}

    void reset() {
        tracks_.clear();
        next_id_ = 1;
        has_last_t_ = false;
        last_t_ = 0.0;
    }

    // Niemutująca predykcja potwierdzonych ścieżek do chwili t_curr (pętla zwrotna M3 -> M2: Track-Assisted Gating)
    std::vector<TrackPrior> predict_confirmed_priors(
        double t_curr,
        const CameraIntrinsics* intr = nullptr,
        const double* cal_ts = nullptr,
        const Vec3* cal_w = nullptr,
        size_t n_imu = 0,
        double lag_s = 0.0,
        const Mat3* dR_override = nullptr) const
    {
        std::vector<TrackPrior> priors;
        if (!has_last_t_ || tracks_.empty()) return priors;

        double raw_dt = t_curr - last_t_;
        if (raw_dt <= 0.0 || raw_dt > params_.max_dt_s) {
            return priors;
        }

        bool has_dR = (dR_override != nullptr);
        Mat3 dR = has_dR ? (*dR_override) : Mat3::identity();
        if (!has_dR && cal_ts && cal_w && n_imu > 0) {
            dR = integrate_delta_rotation(last_t_, t_curr, cal_ts, cal_w, n_imu, lag_s);
            has_dR = true;
        }

        double fx = params_.ref_focal_px, fy = params_.ref_focal_px, cx0 = 0.0, cy0 = 0.0;
        resolve_cam_intr(intr, fx, fy, cx0, cy0);

        priors.reserve(tracks_.size());
        for (const auto& tr : tracks_) {
            if (!is_confirmed(tr)) continue;
            KalmanTrack tr_p = tr;
            tr_p.predict(raw_dt, has_dR ? &dR : nullptr, params_);
            TrackPrior tp;
            tp.track_id = tr_p.id;
            tp.cx = fx * tr_p.xn + cx0;
            tp.cy = fy * tr_p.yn + cy0;
            tp.w = fx * tr_p.wn;
            tp.h = fy * tr_p.hn;
            tp.x0 = tp.cx - 0.5 * tp.w;
            tp.y0 = tp.cy - 0.5 * tp.h;
            tp.hits = tr_p.hits;
            tp.epipolar_hits = tr_p.epipolar_hits;
            tp.consec_rescues = tr_p.consec_rescues;
            priors.push_back(tp);
        }
        return priors;
    }

    TrackStepResult step(const std::vector<ClusterDetection>& raw_dets,
                         double t_curr,
                         const CameraIntrinsics* intr = nullptr,
                         const double* cal_ts = nullptr,
                         const Vec3* cal_w = nullptr,
                         size_t n_imu = 0,
                         double lag_s = 0.0,
                         const Mat3* dR_override = nullptr) {
        double fx = params_.ref_focal_px, fy = params_.ref_focal_px, cx0 = 0.0, cy0 = 0.0;
        resolve_cam_intr(intr, fx, fy, cx0, cy0);
        const double max_dist_rad = resolve_max_dist_rad(fx, fy);

        std::vector<ClusterDetection> dets = raw_dets;
        std::sort(dets.begin(), dets.end(), [](const ClusterDetection& a, const ClusterDetection& b) {
            return a.cid < b.cid;
        });

        double dt = 0.040;
        bool has_dR = (dR_override != nullptr);
        Mat3 dR = has_dR ? (*dR_override) : Mat3::identity();

        if (has_last_t_) {
            double raw_dt = t_curr - last_t_;
            if (raw_dt <= 0.0 || raw_dt > params_.max_dt_s) {
                tracks_.clear();
                has_dR = false;
                dt = 0.040;
            } else {
                dt = raw_dt;
                if (!has_dR && cal_ts && cal_w && n_imu > 0) {
                    dR = integrate_delta_rotation(last_t_, t_curr, cal_ts, cal_w, n_imu, lag_s);
                    has_dR = true;
                }
            }
        }
        has_last_t_ = true;
        last_t_ = t_curr;

        // 1. Predykcja wszystkich istniejących ścieżek w przestrzeni promieni z natywnym SO(3) IMU-CMC
        for (auto& tr : tracks_) {
            tr.predict(dt, has_dR ? &dR : nullptr, params_);
        }

        // 2. Macierz kosztu (hybrydowy IoU + kątowa odległość centroidów [rad]) i asocjacja węgierska
        int n_t = static_cast<int>(tracks_.size());
        int n_d = static_cast<int>(dets.size());
        std::vector<uint8_t> matched_d(n_d, 0);
        std::vector<std::pair<int, int>> matches;

        if (n_t > 0 && n_d > 0) {
            std::vector<double> cost(static_cast<size_t>(n_t) * n_d, 1e3);
            std::vector<uint8_t> valid_pair(static_cast<size_t>(n_t) * n_d, 0);
            const double max_d = std::max(max_dist_rad, 1e-9);

            for (int ti = 0; ti < n_t; ++ti) {
                const auto& tr = tracks_[ti];
                const double tx0 = tr.xn - 0.5 * tr.wn;
                const double ty0 = tr.yn - 0.5 * tr.hn;
                for (int di = 0; di < n_d; ++di) {
                    const auto& det = dets[di];
                    const double dxn = (det.cx - cx0) / fx;
                    const double dyn = (det.cy - cy0) / fy;
                    const double dx0 = (det.x0 - cx0) / fx;
                    const double dy0 = (det.y0 - cy0) / fy;
                    const double dw = det.w / fx;
                    const double dh = det.h / fy;
                    double iou = compute_iou_xywh(tx0, ty0, tr.wn, tr.hn, dx0, dy0, dw, dh);
                    double dist_rad = std::hypot(tr.xn - dxn, tr.yn - dyn);
                    if (iou >= params_.iou_threshold || dist_rad <= max_dist_rad) {
                        size_t idx = static_cast<size_t>(ti) * n_d + di;
                        cost[idx] = 0.7 * (1.0 - iou) + 0.3 * std::min(dist_rad / max_d, 1.0);
                        valid_pair[idx] = 1;
                    }
                }
            }

            auto assigned = hungarian_assignment(cost, n_t, n_d);
            for (const auto& pr : assigned) {
                size_t idx = static_cast<size_t>(pr.first) * n_d + pr.second;
                if (valid_pair[idx]) {
                    matches.push_back(pr);
                    matched_d[pr.second] = 1;
                }
            }
        }

        // 3. Aktualizacja dopasowanych ścieżek
        std::vector<int> confirmed_cids;
        for (const auto& pr : matches) {
            auto& tr = tracks_[pr.first];
            tr.update(dets[pr.second], fx, fy, cx0, cy0, params_);
            if (is_confirmed(tr)) {
                confirmed_cids.push_back(dets[pr.second].cid);
            }
        }

        // 4. Nowe ścieżki dla niedopasowanych detekcji
        for (int di = 0; di < n_d; ++di) {
            if (matched_d[di]) continue;
            KalmanTrack tr(next_id_++, dets[di], fx, fy, cx0, cy0, params_);
            if (is_confirmed(tr)) {
                confirmed_cids.push_back(dets[di].cid);
            }
            tracks_.push_back(tr);
        }

        // 5. Usunięcie wygasłych ścieżek
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                           [&](const KalmanTrack& tr) { return tr.time_since_update > params_.max_age; }),
            tracks_.end()
        );

        std::sort(confirmed_cids.begin(), confirmed_cids.end());

        TrackStepResult out;
        out.confirmed_cids = confirmed_cids;
        out.n_input_clusters = n_d;
        out.n_confirmed_clusters = static_cast<int>(confirmed_cids.size());
        out.n_suppressed_clusters = n_d - out.n_confirmed_clusters;
        for (const auto& tr : tracks_) {
            if (!is_confirmed(tr)) continue;
            TrackedObject obj;
            obj.id = tr.id;
            obj.matched_cid = tr.matched_cid;
            obj.cx = fx * tr.xn + cx0;
            obj.cy = fy * tr.yn + cy0;
            obj.vx = fx * tr.vxn;
            obj.vy = fy * tr.vyn;
            obj.w = fx * tr.wn;
            obj.h = fy * tr.hn;
            obj.hits = tr.hits;
            obj.age = tr.age;
            obj.time_since_update = tr.time_since_update;
            obj.confirmed = true;
            obj.epipolar_hits = tr.epipolar_hits;
            obj.consec_rescues = tr.consec_rescues;
            obj.xn = tr.xn; obj.yn = tr.yn;
            obj.vxn = tr.vxn; obj.vyn = tr.vyn;
            obj.wn = tr.wn; obj.hn = tr.hn;
            out.tracks.push_back(obj);
        }
        return out;
    }

    // Filtruje wynik `DetectResult` in-place, usuwając niepotwierdzone 1-klatkowe migotania FP.
    TrackStepResult filter_detect_result(DetectResult& res,
                                         const float* xs, const float* ys, size_t n,
                                         double t_curr,
                                         const CameraIntrinsics* intr = nullptr,
                                         const double* cal_ts = nullptr,
                                         const Vec3* cal_w = nullptr,
                                         size_t n_imu = 0,
                                         double lag_s = 0.0) {
        auto dets = extract_cluster_detections(xs, ys, n, res, 10);
        TrackStepResult tr_res = step(dets, t_curr, intr, cal_ts, cal_w, n_imu, lag_s);

        if (tr_res.n_suppressed_clusters == 0 &&
            static_cast<int>(res.clusters.size()) == tr_res.n_confirmed_clusters) {
            return tr_res;
        }

        int max_cid = 0;
        for (const auto& cl : res.clusters) {
            if (cl.id > max_cid) max_cid = cl.id;
        }
        for (int cid : tr_res.confirmed_cids) {
            if (cid > max_cid) max_cid = cid;
        }
        std::vector<uint8_t> keep(static_cast<size_t>(max_cid) + 1, 0);
        for (int cid : tr_res.confirmed_cids) {
            if (cid > 0 && cid <= max_cid) keep[static_cast<size_t>(cid)] = 1;
        }

        int* ec = res.event_cluster.data();
        for (size_t i = 0; i < n; ++i) {
            int cid = ec[i];
            if (cid > 0 && res.is_imo[i]) {
                if (cid > max_cid || !keep[static_cast<size_t>(cid)]) {
                    res.is_imo[i] = false;
                    ec[i] = 0;
                }
            }
        }
        for (size_t i = 0; i < res.cell_cluster.size(); ++i) {
            int cid = res.cell_cluster[i];
            if (cid > 0 && (cid > max_cid || !keep[static_cast<size_t>(cid)])) {
                res.cell_cluster[i] = 0;
            }
        }
        std::vector<ClusterInfo> kept_clusters;
        kept_clusters.reserve(tr_res.confirmed_cids.size());
        for (const auto& cl : res.clusters) {
            if (cl.id > 0 && cl.id <= max_cid && keep[static_cast<size_t>(cl.id)]) {
                kept_clusters.push_back(cl);
            }
        }
        res.clusters = std::move(kept_clusters);
        res.n_clusters = static_cast<int>(res.clusters.size());
        return tr_res;
    }

private:
    void resolve_cam_intr(const CameraIntrinsics* intr, double& fx, double& fy, double& cx0, double& cy0) const {
        if (intr && intr->fx > 1e-6 && intr->fy > 1e-6) {
            fx = intr->fx;
            fy = intr->fy;
            cx0 = intr->cx;
            cy0 = intr->cy;
        } else {
            fx = params_.ref_focal_px;
            fy = params_.ref_focal_px;
            cx0 = 0.0;
            cy0 = 0.0;
        }
    }

    double resolve_max_dist_rad(double fx, double fy) const {
        if (std::abs(params_.max_dist_px - 48.0) > 1e-9 &&
            std::abs(params_.max_dist_rad - TrackerParams::kDefaultMaxDistRad) < 1e-12) {
            return params_.max_dist_px / std::max(0.5 * (fx + fy), 1e-6);
        }
        return params_.max_dist_rad;
    }

    struct KalmanTrack {
        int id = 0;
        int matched_cid = -1;
        // Stan 6D w znormalizowanej przestrzeni promieni [xn, vxn, yn, vyn, wn, hn] [rad, rad/s]
        double xn = 0.0, vxn = 0.0, px00 = 0.0, px01 = 0.0, px11 = 0.0;
        double yn = 0.0, vyn = 0.0, py00 = 0.0, py01 = 0.0, py11 = 0.0;
        double wn = 0.0, pw = 0.0;
        double hn = 0.0, ph = 0.0;
        int age = 1;
        int hits = 1;
        int intrinsic_hits = 1;
        int epipolar_hits = 0;
        int consec_rescues = 0;
        int time_since_update = 0;
        int last_events = 0;

        KalmanTrack(int track_id, const ClusterDetection& det,
                    double fx, double fy, double cx0, double cy0, const TrackerParams& tp)
            : id(track_id), matched_cid(det.cid),
              xn((det.cx - cx0) / fx), px00(tp.init_pos_var_rad2), px11(tp.init_vel_var_rad2),
              yn((det.cy - cy0) / fy), py00(tp.init_pos_var_rad2), py11(tp.init_vel_var_rad2),
              wn(std::max(det.w / fx, tp.min_sz_rad)), pw(tp.init_sz_var_rad2),
              hn(std::max(det.h / fy, tp.min_sz_rad)), ph(tp.init_sz_var_rad2),
              intrinsic_hits(det.epipolar_rescued ? 0 : 1),
              epipolar_hits((!det.epipolar_rescued && det.epipolar_strong) ? 1 : 0),
              consec_rescues(det.epipolar_rescued ? 1 : 0),
              last_events(det.n_events) {}

        void predict(double dt, const Mat3* dR, const TrackerParams& tp) {
            if (dR) {
                Vec3 r2 = (*dR) * Vec3{xn, yn, 1.0};
                if (r2.z > 1e-3) {
                    const double inv_z = 1.0 / r2.z;
                    const double nx = r2.x * inv_z;
                    const double ny = r2.y * inv_z;
                    // Dokładny jakobian rzutowy obrotu prędkości kątowej w SO(3)
                    const Vec3 dr = (*dR) * Vec3{vxn, vyn, 0.0};
                    vxn = (dr.x - nx * dr.z) * inv_z;
                    vyn = (dr.y - ny * dr.z) * inv_z;
                    xn = nx;
                    yn = ny;
                }
            }

            const double dt_n = std::max(dt / 0.033, 0.25);
            const double q_pos = tp.q_pos_rad2 * dt_n;
            const double q_vel = tp.q_vel_rad2 * dt_n;
            const double q_sz = tp.q_sz_rad2 * dt_n;

            xn += vxn * dt;
            px00 = px00 + 2.0 * dt * px01 + dt * dt * px11 + q_pos;
            px01 = px01 + dt * px11;
            px11 = px11 + q_vel;

            yn += vyn * dt;
            py00 = py00 + 2.0 * dt * py01 + dt * dt * py11 + q_pos;
            py01 = py01 + dt * py11;
            py11 = py11 + q_vel;

            pw += q_sz;
            ph += q_sz;

            age += 1;
            time_since_update += 1;
            matched_cid = -1;
        }

        void update(const ClusterDetection& det, double fx, double fy, double cx0, double cy0, const TrackerParams& tp) {
            const double r_pos = tp.r_pos_rad2;
            const double r_sz = tp.r_sz_rad2;
            const double zx = (det.cx - cx0) / fx;
            const double zy = (det.cy - cy0) / fy;
            const double zw = std::max(det.w / fx, tp.min_sz_rad);
            const double zh = std::max(det.h / fy, tp.min_sz_rad);

            double sx = px00 + r_pos;
            double kx0 = px00 / sx;
            double kx1 = px01 / sx;
            double yx = zx - xn;
            xn += kx0 * yx;
            vxn += kx1 * yx;
            double a00 = 1.0 - kx0, a10 = -kx1;
            double ap00 = a00 * px00;
            double ap01 = a00 * px01;
            double ap10 = a10 * px00 + px01;
            double ap11 = a10 * px01 + px11;
            px00 = ap00 * a00 + kx0 * kx0 * r_pos;
            px01 = ap00 * a10 + ap01 + kx0 * kx1 * r_pos;
            px11 = ap10 * a10 + ap11 + kx1 * kx1 * r_pos;

            double sy = py00 + r_pos;
            double ky0 = py00 / sy;
            double ky1 = py01 / sy;
            double yy = zy - yn;
            yn += ky0 * yy;
            vyn += ky1 * yy;
            double b00 = 1.0 - ky0, b10 = -ky1;
            double bp00 = b00 * py00;
            double bp01 = b00 * py01;
            double bp10 = b10 * py00 + py01;
            double bp11 = b10 * py01 + py11;
            py00 = bp00 * b00 + ky0 * ky0 * r_pos;
            py01 = bp00 * b10 + bp01 + ky0 * ky1 * r_pos;
            py11 = bp10 * b10 + bp11 + ky1 * ky1 * r_pos;

            double sw = pw + r_sz;
            double kw = pw / sw;
            wn = std::max(wn + kw * (zw - wn), tp.min_sz_rad);
            pw = (1.0 - kw) * (1.0 - kw) * pw + kw * kw * r_sz;

            double sh = ph + r_sz;
            double kh = ph / sh;
            hn = std::max(hn + kh * (zh - hn), tp.min_sz_rad);
            ph = (1.0 - kh) * (1.0 - kh) * ph + kh * kh * r_sz;

            hits += 1;
            if (det.epipolar_rescued) {
                consec_rescues += 1;
            } else {
                intrinsic_hits += 1;
                if (det.epipolar_strong) {
                    epipolar_hits += 1;
                    consec_rescues = 0;
                }
            }
            time_since_update = 0;
            last_events = det.n_events;
            matched_cid = det.cid;
        }
    };

    bool is_confirmed(const KalmanTrack& tr) const {
        if (tr.intrinsic_hits <= 0) return false;
        return (tr.hits >= params_.min_hits) ||
               (params_.instant_confirm_events > 0 && tr.last_events >= params_.instant_confirm_events);
    }

    TrackerParams params_;
    std::vector<KalmanTrack> tracks_;
    int next_id_ = 1;
    bool has_last_t_ = false;
    double last_t_ = 0.0;
};

} // namespace evimo2
