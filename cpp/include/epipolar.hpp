// epipolar.hpp: Geometria epipolarna, autonomiczna estymacja FOE i filtracja Normal Flow Cheirality (Moduł II)
// Fundament teoretyczny: Fermüller & Aloimonos (IJCV 1995), Skog et al. (IEEE TBME 2010 — GLRT ZUPT),
// Benosman et al. (IEEE TNNLS 2014 — lokalne dopasowanie płaszczyzny SAE), Yuan et al. (ICCV 2025 — max-margin Positive Depth L2-SVM);
// kontekst i inspiracja: Ren et al. (ECCV 2024), Z. Hua, D. Yuan & C. Fermüller (arXiv:2507.14500, 2025) — ZERO zależności, ZERO GT!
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
    double min_border_coverage = 0.35; // Min. pokrycie 24 zewnętrznych kafelków brzegowych (bramka obserwowalności translacji W3)
    double min_median_grad_t = 0.015;  // Min. mediana ||grad T_norm|| (odrzuca płaskie migotanie T≈0 bez przycinania okien 15 ms)
    double min_inlier_frac = 0.72;   // Min. udział zgodności cheiralnej (n . u_epi > 0)
    int irls_iters = 2;              // Iteracje tłumienia outlierów Cauchy-IRLS ze strefą martwą (early-stop <0.1 deg; 0 = 1-pass)
    double irls_deadzone = 0.25;     // Strefa martwa chroniąca brzeg stożka cheiralności (c_i in [-0.25, 0])
    double irls_scale = 0.35;        // Skala wagi Cauchy'ego dla silnych naruszeń cheiralności (outliery IMO)
    bool use_sobel_planarity = true; // Tryb legacy (gdy use_benosman_plane=false): Sobel 3x3 + norma Hesjanu
    float max_curv_ratio = 0.5f;     // Max ||H_T||_F / ||grad T|| w trybie legacy (<= 0 wyłącza)
    // SOTA #2: Benosman et al. (IEEE TNNLS 2014) dokładne dopasowanie płaszczyzny OLS 3x3 + test R^2
    bool use_benosman_plane = true;  // True = zamknięty OLS 3x3 + bezpierwiastkowy test planarności R^2
    float min_plane_r2 = 0.80f;      // Min. współczynnik determinacji R^2 płaszczyzny lokalnej dla tła FOE
    // SOTA #3: Yuan et al. (ICCV 2025) Primal L2-SVM 3x3 Newton (maksymalny margines Positive Depth)
    bool use_max_margin_svm = true;  // True = Primal L2-SVM 3x3 Newton + Cauchy-IRLS; False = legacy siatka Fibonacciego 320 pkt
    double svm_C = 20.0;             // Parametr regularyzacji C dla znormalizowanych wag kafelkowych (sum alpha_i = 1)
    int svm_max_newton = 12;         // Maks. liczba kroków Newtona 3x3 z przeszukiwaniem liniowym Armijo
};

// Zmierzony rozkład statystyczny przepływu normalnego tła w bieżącym oknie (do adaptacyjnych progów i strefy FOE)
struct BackgroundFlowStats {
    bool valid = false;
    double mu_dot = 0.6366;      // Zmierzona średnia n . u_epi na tle (teoria: 2/pi ≈ 0.637)
    double sigma_dot = 0.3077;   // Zmierzone odchylenie std n . u_epi na tle
    double p_viol = 0.05;        // Zmierzony bazowy odsetek naruszeń cheiralności na tle (po strefie FOE)
    double foe_unc_deg = 8.0;    // Estymowana niepewność kątowa FOE [deg] z inlier_frac bieżącego okna
};

// Wynik autonomicznej estymacji kierunku translacji kamery v_hat in S^2 (FOE)
struct FoeEstimate {
    Vec3 v_dir{0.0, 0.0, 0.0};       // Wyestymowany kierunek jednostkowy (0 gdy valid == false)
    Vec3 v_dir_raw{0.0, 0.0, 0.0};   // Surowy najlepszy kierunek na sferze S^2
    bool valid = false;              // True = wiarygodna globalna translacja tła
    double inlier_frac = 0.0;        // Odsetek wektorów tła spełniających cheiralność
    double prior_inlier_frac = 0.0;  // Bezstronna zgodność priora FOE (v_pred) w bieżącym oknie
    double tile_coverage = 0.0;      // Odsetek aktywnych makrokafelków (8x6)
    double border_tile_coverage = 0.0; // Odsetek aktywnych 24 zewnętrznych kafelków brzegowych (obserwowalność W3/W1)
    double median_grad_t = 0.0;      // Mediana ||grad T_norm|| [1/px_half] (odrzuca płaskie migotanie T≈0)
    int n_vectors = 0;               // Liczba użytych wektorów przepływu normalnego
    int irls_steps_done = 0;         // Wykonane kroki Cauchy-IRLS (early-stop przy < 0.1 deg)
    bool joint_refined = false;      // True = zastosowano 2. przebieg Joint Segmentation po wykluczeniu IMO
    bool smoothed = false;           // True = wygładzono czasowo na sferze S^2 (SLERP + IMU dR)
    bool coasted = false;            // True = podtrzymano obrócony prior FOE przy chwilowo słabym oknie
    int n_track_rescued = 0;         // Liczba klastrów podtrzymanych przez Track-Assisted Epipolar Gating
    BackgroundFlowStats bg_stats;    // Statystyka rozkładu tła w bieżącym oknie (adaptacyjne progi + strefa FOE)
};

// Parametry czasowego wygładzania FOE na sferze S^2 z kompensacją obrotu IMU (dR = R_curr^T R_prev)
struct FoeSmootherParams {
    double alpha_min = 0.35;             // Min. waga SLERP dla słabszego/granicznego okna (inlier_frac ~ 0.72)
    double alpha_max = 0.75;             // Max. waga SLERP dla pewnego okna (inlier_frac >= 0.95)
    double inlier_low = 0.72;            // Dolna granica rampy pewności inlier_frac
    double inlier_high = 0.95;           // Górna granica rampy pewności inlier_frac
    double ref_dt_s = 0.040;             // Referencyjny krok okna [s] (ciągłe skalowanie pod Dual-Trigger)
    double max_dt_s = 0.25;              // Maks. przerwa czasowa między oknami przed resetem priora [s]
    double reset_angle_deg = 55.0;       // Próg kąta [deg] na natychmiastowy reset przy nagłym zwrocie kamery
    int max_coast_windows = 0;           // Domyślnie 0 (brak sztucznego podtrzymywania przy braku translacji); >0 włącza coasting
    double coast_min_inlier_frac = 0.68; // Min. bezstronna zgodność v_pred na bieżących wektorach dla coastingu
    double coast_min_tile_coverage = 0.50; // Min. pokrycie kafelków tła dla coastingu
};

struct FoePrediction {
    bool has_pred = false;
    Vec3 v_pred{0.0, 0.0, 0.0};
    double dt = 0.0;
};

// Geodezyjna interpolacja sferyczna (SLERP) dwóch wektorów jednostkowych na sferze S^2
inline Vec3 slerp_s2(const Vec3& v0, const Vec3& v1, double alpha) {
    double c = std::clamp(v0.dot(v1), -1.0, 1.0);
    double omega = std::acos(c);
    if (omega < 1e-6) {
        Vec3 v = v0 * (1.0 - alpha) + v1 * alpha;
        double n = v.norm();
        return (n > 1e-12) ? (v / n) : v1;
    }
    double sin_o = std::sin(omega);
    double s0 = std::sin((1.0 - alpha) * omega) / sin_o;
    double s1 = std::sin(alpha * omega) / sin_o;
    Vec3 v = v0 * s0 + v1 * s1;
    double n = v.norm();
    return (n > 1e-12) ? (v / n) : v1;
}

// Stanowy filtr czasowy kierunku FOE na sferze S^2 z kompensacją rotacji IMU między oknami
class FoeTemporalSmoother {
public:
    explicit FoeTemporalSmoother(const FoeSmootherParams& params = FoeSmootherParams{})
        : params_(params) {}

    void reset() {
        has_state_ = false;
        v_smooth_ = Vec3{0.0, 0.0, 0.0};
        last_t_ = 0.0;
        coast_count_ = 0;
    }

    bool has_state() const { return has_state_; }
    const Vec3& v_smooth() const { return v_smooth_; }
    int coast_count() const { return coast_count_; }
    const FoeSmootherParams& params() const { return params_; }

    // Przewiduje kierunek FOE w bieżącym układzie kamery: v_pred = normalize(dR * v_prev)
    // Metoda niemutująca (const) — nie modyfikuje stanu filtra aż do wywołania update().
    FoePrediction predict(double t_curr,
                          const double* cal_ts = nullptr,
                          const Vec3* cal_w = nullptr,
                          size_t n_imu = 0,
                          double lag_s = 0.0,
                          const Mat3* dR_override = nullptr) const {
        FoePrediction pred;
        if (!has_state_) return pred;
        double raw_dt = t_curr - last_t_;
        pred.dt = raw_dt;
        if (raw_dt <= 0.0 || raw_dt > params_.max_dt_s) {
            return pred;
        }
        Mat3 dR = dR_override
            ? (*dR_override)
            : ((cal_ts && cal_w && n_imu > 0)
                   ? integrate_delta_rotation(last_t_, t_curr, cal_ts, cal_w, n_imu, lag_s)
                   : Mat3::identity());
        Vec3 vp = dR * v_smooth_;
        double n = vp.norm();
        if (n <= 1e-12) return pred;
        pred.has_pred = true;
        pred.v_pred = vp / n;
        return pred;
    }

    // Podgląd wygładzonego/podtrzymanego FOE bez mutacji stanu (używany przed 2. przebiegiem JointSeg)
    FoeEstimate preview(const FoeEstimate& obs, const FoePrediction& pred) const {
        FoeEstimate out = obs;
        out.smoothed = false;
        out.coasted = false;

        if (obs.valid) {
            if (pred.has_pred) {
                double c = std::clamp(pred.v_pred.dot(obs.v_dir), -1.0, 1.0);
                double ang_deg = std::acos(c) * (180.0 / M_PI);
                if (ang_deg <= params_.reset_angle_deg) {
                    double denom = std::max(params_.inlier_high - params_.inlier_low, 1e-6);
                    double conf = std::clamp((obs.inlier_frac - params_.inlier_low) / denom, 0.0, 1.0);
                    double alpha_base = params_.alpha_min + (params_.alpha_max - params_.alpha_min) * conf;
                    double dt_ratio = std::clamp(pred.dt / std::max(params_.ref_dt_s, 1e-4), 0.1, 4.0);
                    double alpha = 1.0 - std::pow(1.0 - alpha_base, dt_ratio);
                    out.v_dir = slerp_s2(pred.v_pred, obs.v_dir, alpha);
                    out.smoothed = true;
                }
            }
            return out;
        }

        if (pred.has_pred &&
            coast_count_ < params_.max_coast_windows &&
            obs.n_vectors >= 30 &&
            obs.tile_coverage >= params_.coast_min_tile_coverage &&
            obs.prior_inlier_frac >= params_.coast_min_inlier_frac) {
            out.v_dir = pred.v_pred;
            out.valid = true;
            out.smoothed = true;
            out.coasted = true;
            return out;
        }

        out.v_dir = Vec3{0.0, 0.0, 0.0};
        out.valid = false;
        return out;
    }

    // Zatwierdza pojedynczą aktualizację stanu na okno czasowe i aktualizuje FoeEstimate in-place
    void update(FoeEstimate& est, double t_curr, const FoePrediction& pred, bool is_stationary = false) {
        if (is_stationary) {
            reset();
            est.valid = false;
            est.v_dir = Vec3{0.0, 0.0, 0.0};
            est.smoothed = false;
            est.coasted = false;
            return;
        }

        FoeEstimate out = preview(est, pred);
        if (est.valid) {
            v_smooth_ = out.v_dir;
            has_state_ = true;
            last_t_ = t_curr;
            coast_count_ = 0;
        } else if (out.coasted) {
            v_smooth_ = out.v_dir;
            has_state_ = true;
            last_t_ = t_curr;
            coast_count_ += 1;
        } else {
            reset();
        }
        est = out;
    }

private:
    FoeSmootherParams params_;
    bool has_state_ = false;
    Vec3 v_smooth_{0.0, 0.0, 0.0};
    double last_t_ = 0.0;
    int coast_count_ = 0;
};

// Predykcja potwierdzonego tracka z Modułu III (DVS-SORT) przekazywana do Modułu II (pętla zwrotna M3 -> M2)
struct TrackPrior {
    int track_id = 0;
    double cx = 0.0;
    double cy = 0.0;
    double x0 = 0.0;
    double y0 = 0.0;
    double w = 4.0;
    double h = 4.0;
    int hits = 0;
    int epipolar_hits = 0;   // Liczba potwierdzeń niezależnych od bramki (prawdziwe naruszenia cheiralności)
    int consec_rescues = 0;  // Liczba kolejnych okien podtrzymanych przez bramkę (twardy limit -> zero FP lock-in)
};

// Pomocnicza funkcja IoU ramek (x0, y0, w, h) — identyczna z tracker.hpp
inline double epipolar_bbox_iou(double x1, double y1, double w1, double h1,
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

// Parametry filtru epipolarnego opartego o cheiralność Normal Flow (Fermüller & Aloimonos IJCV 1995; insp. Hua arXiv:2507.14500)
struct NormalFlowFilterParams {
    double min_speed = 0.05;             // Min. długość wektora v_cam do aktywacji filtru
    double min_viol_frac = 0.12;         // Min. odsetek wektorów łamiących cheiralność (n . u_epi < -0.05) -> IMO
    double max_mean_dot = 0.37;          // Poniżej tego średniego rzutu (tło ma E=2/pi ≈ 0.637) -> IMO
    float min_grad_t = 0.0125f;          // Bezwymiarowy min. gradient T_norm [1/px_half] (niezmienniczy na wlen)
    double neg_margin = -0.05;           // Margines błędu dla wykrywania ujemnego iloczynu skalarnego
    int min_vectors = 4;                 // Min. liczba aktywnych wektorów Normal Flow w klastrze
    int margin = 4;                      // Margines rozszerzenia bounding boxa klastra [px]
    bool use_cluster_mask = true;        // Dokładna maska komórek klastra zamiast prostokątnego bboxa (eliminuje tło z narożników)
    int mask_dilate_cells = 1;           // Dylatacja maski klastra w komórkach 4x4 (1 = margines 4 px, 8-sąsiedztwo)
    bool use_sobel_planarity = true;     // Tryb legacy (gdy use_benosman_plane=false): Sobel 3x3 + norma Hesjanu
    float max_curv_ratio = 1.0f;         // Max ||H_T||_F / ||grad T|| w trybie legacy
    bool use_benosman_plane = true;      // SOTA #2: dokładne dopasowanie płaszczyzny OLS 3x3 (Benosman TNNLS 2014) + R^2
    float min_plane_r2 = 0.65f;          // Min. R^2 płaszczyzny wewnątrz klastrów IMO (wyższa gęstość na małych krawędziach)
    bool enabled = true;

    // Statystycznie adaptacyjne progi + strefa niepewności kątowej wokół FOE
    bool adaptive_thresholds = true;     // True = adaptacja progów do rozkładu tła w oknie (gdy bg_stats->valid)
    double foe_margin_scale = 0.6;       // Lokalny margines przy FOE: -max(|neg_margin|, scale * sin(dphi))
    double corr_cell_size = 8.0;         // Efektywny rozmiar korelacji przestrzennej SAE (n_indep = w_sum / corr_cell_size)
    double adapt_delta_dot = 0.26;       // Bazowy margines spadku mean_dot poniżej mu_bg
    double adapt_z_dot = 1.5;            // Mnożnik sigma_bg / sqrt(n_indep) w 1-stronnym teście Z dla mean_dot
    double adapt_delta_viol = 0.08;      // Bazowy margines wzrostu viol_frac powyżej p_bg
    double adapt_z_viol = 2.0;           // Mnożnik błędu standardowego (2-sigma) w teście dwumianowym dla viol_frac

    // Wspólne progi silnej detekcji IMO (używane spójnie w ocenie klastrów i bramce Pass 2 JointSeg)
    int strong_min_vectors = 8;          // Min. liczba / waga wektorów dla flagi strong_imo i maski Pass 2
    double strong_min_viol_frac = 0.25;  // Próg vfrac dla silnego IMO (w trybie adapt.: max(this, tau_viol + 0.08))
    double strong_max_mean_dot = 0.20;   // Próg mean_dot dla silnego IMO (w trybie adapt.: min(this, tau_dot - 0.10))

    // Pętla zwrotna Moduł III -> Moduł II: Track-Assisted Epipolar Gating (ekskluzywny ratunek 1-do-1 zaginionych tracków)
    double gate_iou_threshold = 0.20;      // Próg IoU dopasowania klastra do predykcji zaginionego tracka
    double gate_radial_iou_threshold = 0.35; // Ciaśniejszy próg IoU dla ruchu czysto radialnego wzdłuż linii epipolarnej
    double gate_max_dist_px = 36.0;        // Próg odległości centroidów [px] dla ruchu ukośnego (z ochroną skali pola)
    double gate_cover_dist_px = 48.0;      // Próg odległości centroidów [px] uznania ścieżki za już pokrytą (VGA: 48, GenX320: 24)
    double gate_max_area_ratio = 2.5;      // Maks. stosunek pól klaster/track (chroni przed ratowaniem ścian tła przez mały track)
    double gate_max_bbox_frac = 0.25;      // Maks. udział bboxa klastra w polu widzenia (blokuje zlane ściany tła >25% kadru)
    double gate_min_viol_frac = 0.08;      // Próg naruszeń cheiralności dla ruchu blisko-epipolarnego
    double gate_near_epipolar_max_mean_dot = 0.68; // Górny limit mean_dot dla ruchu blisko-epipolarnego przy vfrac >= gate_min_viol_frac
    double gate_max_mean_dot = 0.55;       // Złagodzony próg średniego rzutu n . u_epi dla śledzonego IMO
    int gate_min_epipolar_hits = 2;        // Min. SILNYCH potwierdzeń epipolarnych przed ratunkiem ukośnym
    int gate_radial_min_epipolar_hits = 3; // Min. SILNYCH potwierdzeń przed ratunkiem czysto radialnym
    int gate_max_consec_rescues = 2;       // Maks. kolejnych okien podtrzymania przez bramkę (zero FP lock-in)
};

struct ClusterCheiralityInfo {
    int cluster_id = 0;
    double mean_dot = 0.0;
    double viol_frac = 0.0;
    double eff_vectors = 0.0;
    double tau_dot_used = 0.37;
    double tau_viol_used = 0.12;
    int n_vectors = 0;
    bool is_imo = false;
    bool strong_imo = false;
    bool track_rescued = false;
    int matched_track_id = -1;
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

// Para niezależnych znormalizowanych powierzchni czasu ON / OFF (Benosman TNNLS 2014; Hua et al., arXiv 2025)
struct PolarityTimeSurface {
    TimeSurface on;
    TimeSurface off;

    bool empty() const { return on.empty() && off.empty(); }
};

// Bramka stacjonarności ZUPT oparta o sumę detektorów MV + ARE (Skog et al., IEEE TBME 2010;
// próg gamma = 2.5 wyznaczony na DEV-10). Odporna na bias/skalę grawitacji (w odróżnieniu od
// SHOE/GLRT nie zakłada dokładnego |g|), wykrywa 3D przechyły a_k oraz energię obrotu ||w_k||^2:
//   T_MV_ARE = (1/W) * sum_k ( ||a_k - a_bar||^2 / sigma_a^2 + ||w_k||^2 / sigma_w^2 ) < gamma
inline bool imu_is_stationary(
    const double* imu_ts,
    const Vec3* cal_w,
    const Vec3* raw_acc,
    size_t n_imu,
    double tc,
    double half_win_s = 0.10,
    double w_thr = 0.04,
    double acc_std_thr = 0.07,
    double glrt_gamma = 2.5
) {
    if (n_imu < 5) return false;
    const double* it0 = std::lower_bound(imu_ts, imu_ts + n_imu, tc - half_win_s);
    const double* it1 = std::upper_bound(imu_ts, imu_ts + n_imu, tc + half_win_s);
    size_t i0 = static_cast<size_t>(it0 - imu_ts);
    size_t i1 = static_cast<size_t>(it1 - imu_ts);
    if (i1 <= i0 || (i1 - i0) < 5) return false;

    const size_t cnt = i1 - i0;
    const double inv_cnt = 1.0 / static_cast<double>(cnt);
    Vec3 a_sum{0.0, 0.0, 0.0};
    for (size_t i = i0; i < i1; ++i) {
        a_sum = a_sum + raw_acc[i];
    }
    const Vec3 a_bar = a_sum * inv_cnt;

    const double inv_sa2 = 1.0 / std::max(acc_std_thr * acc_std_thr, 1e-12);
    const double inv_sw2 = 1.0 / std::max(w_thr * w_thr, 1e-12);
    double glrt_sum = 0.0;
    for (size_t i = i0; i < i1; ++i) {
        const Vec3 da = raw_acc[i] - a_bar;
        const Vec3& w = cal_w[i];
        const double da2 = da.x * da.x + da.y * da.y + da.z * da.z;
        const double w2  = w.x * w.x + w.y * w.y + w.z * w.z;
        glrt_sum += da2 * inv_sa2 + w2 * inv_sw2;
    }
    const double t_glrt = glrt_sum * inv_cnt;
    return t_glrt < glrt_gamma;
}

// Wizualne nadpisanie bramki ZUPT (naprawa luki W1: stała prędkość translacji v=const, w≈0, a≈g).
// Zwraca true WYŁĄCZNIE wtedy, gdy obraz wykazuje silny, pełnokadrowy, brzegowo spójny przepływ
// globalny tła (nie lokalny obiekt IMO ani płaskie migotanie T≈0), więc kamera na pewno się transluje!
inline bool visual_motion_overrides_zupt(
    const FoeEstimate& foe,
    double min_tile_cov = 0.72,
    double min_border_cov = 0.625,
    double min_inlier = 0.80,
    double min_med_grad_t = 0.022
) {
    return foe.valid &&
           (foe.tile_coverage >= min_tile_cov) &&
           (foe.border_tile_coverage >= min_border_cov) &&
           (foe.inlier_frac >= min_inlier) &&
           (foe.median_grad_t >= min_med_grad_t);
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

// Wewnętrzny helper finalizujący powierzchnię czasu z już zakumulowanych siatek cnt / tsum
namespace detail {

inline TimeSurface finalize_time_surface(
    float* cnt_buf,
    float* tsum_buf,
    size_t valid_ev,
    double wlen,
    int blur_r,
    int W,
    int H,
    PersistentThreadPool* pool = nullptr
) {
    TimeSurface ts;
    if (valid_ev < 1000) return ts;
    const int Ws = W / 2;
    const int Hs = H / 2;
    const size_t img_size = static_cast<size_t>(Ws) * static_cast<size_t>(Hs);

    if (pool && pool->num_threads() > 1) {
        float* bufs[2] = {cnt_buf, tsum_buf};
        pool->parallel_tasks(2, [&](size_t ch) {
            double_box_blur(bufs[ch], Ws, Hs, blur_r, 1.0f);
        });
    } else {
        double_box_blur(cnt_buf, Ws, Hs, blur_r, 1.0f);
        double_box_blur(tsum_buf, Ws, Hs, blur_r, 1.0f);
    }

    double cnt_mean = 0.0;
    for (size_t i = 0; i < img_size; ++i) cnt_mean += static_cast<double>(cnt_buf[i]);
    cnt_mean /= static_cast<double>(img_size);
    const float cnt_thr = static_cast<float>(std::max(cnt_mean, 0.5));

    ts.W = W;
    ts.H = H;
    ts.Ws = Ws;
    ts.Hs = Hs;
    ts.wlen = wlen;
    ts.valid.assign(img_size, 0);
    ts.T.assign(img_size, 0.0f);
    for (size_t i = 0; i < img_size; ++i) {
        if (cnt_buf[i] >= cnt_thr) {
            ts.valid[i] = 1;
            ts.T[i] = tsum_buf[i] / cnt_buf[i];
        }
    }
    return ts;
}

inline TimeSurface finish_blurred_time_surface(
    const float* cnt_s,
    const float* tsum_s,
    double wlen,
    int W,
    int H
) {
    TimeSurface ts;
    const int Ws = W / 2;
    const int Hs = H / 2;
    const size_t img_size = static_cast<size_t>(Ws) * static_cast<size_t>(Hs);

    double cnt_mean = 0.0;
    for (size_t i = 0; i < img_size; ++i) cnt_mean += static_cast<double>(cnt_s[i]);
    cnt_mean /= static_cast<double>(img_size);
    const float cnt_thr = static_cast<float>(std::max(cnt_mean, 0.5));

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

} // namespace detail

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
    int H = DEFAULT_H,
    PersistentThreadPool* pool = nullptr
) {
    TimeSurface ts;
    if (n < 1000) return ts;

    const int Ws = W / 2;
    const int Hs = H / 2;
    const size_t img_size = static_cast<size_t>(Ws) * static_cast<size_t>(Hs);
    const double inv_wlen = 1.0 / std::max(wlen, 1e-4);

    thread_local std::vector<float> cnt_buf, tsum_buf;
    cnt_buf.assign(img_size, 0.0f);
    tsum_buf.assign(img_size, 0.0f);
    float* cnt = cnt_buf.data();
    float* tsum = tsum_buf.data();
    size_t valid_ev = 0;

    for (size_t i = 0; i < n; ++i) {
        float x = xs[i];
        float y = ys[i];
        if (x >= 0.0f && y >= 0.0f) {
            int xi = static_cast<int>(x * 0.5f);
            int yi = static_cast<int>(y * 0.5f);
            if (xi < Ws && yi < Hs) {
                size_t idx = static_cast<size_t>(yi) * Ws + xi;
                cnt[idx] += 1.0f;
                tsum[idx] += static_cast<float>((te[i] - tc) * inv_wlen);
                ++valid_ev;
            }
        }
    }
    return detail::finalize_time_surface(cnt, tsum, valid_ev, wlen, blur_r, W, H, pool);
}

// Buduje parę niezależnych znormalizowanych powierzchni czasu (T_norm^+, T_norm^-) (opcjonalnie równolegle na 2-4 rdzeniach)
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
    int H = DEFAULT_H,
    PersistentThreadPool* pool = nullptr
) {
    PolarityTimeSurface pts;
    if (!pol || n < 1000) return pts;

    const int Ws = W / 2;
    const int Hs = H / 2;
    const size_t img_size = static_cast<size_t>(Ws) * static_cast<size_t>(Hs);
    const double inv_wlen = 1.0 / std::max(wlen, 1e-4);
    const bool use_mt = (pool != nullptr && pool->num_threads() > 1);

    thread_local std::vector<float> cnt_on_buf, tsum_on_buf, cnt_off_buf, tsum_off_buf;
    if (cnt_on_buf.size() != img_size) cnt_on_buf.resize(img_size);
    if (tsum_on_buf.size() != img_size) tsum_on_buf.resize(img_size);
    if (cnt_off_buf.size() != img_size) cnt_off_buf.resize(img_size);
    if (tsum_off_buf.size() != img_size) tsum_off_buf.resize(img_size);

    float* cnt_on = cnt_on_buf.data();
    float* tsum_on = tsum_on_buf.data();
    float* cnt_off = cnt_off_buf.data();
    float* tsum_off = tsum_off_buf.data();
    size_t on_valid = 0, off_valid = 0;

    if (use_mt) {
        if (pool->num_threads() >= 3 && Hs >= 4) {
            // 4-wątkowy rozrzut (ON/OFF x górna/dolna połówka Y): wszystkie 4 rdzenie pracują jednocześnie,
            // każdy piksel (xi, yi) akumuluje zdarzenia w dokładnej kolejności 0..n-1 (100% bitowy parytet!),
            // a rozmiar roboczego bufora per wątek (~307 KB) mieści się w prywatnym L2 Cortex-A76 (512 KB).
            const int Hs_half = Hs / 2;
            size_t part_valid[4] = {0, 0, 0, 0};
            pool->parallel_tasks(4, [&](size_t t) {
                const bool want_on = (t < 2);
                const bool want_top = ((t & 1) == 0);
                const int y_beg = want_top ? 0 : Hs_half;
                const int y_end = want_top ? Hs_half : Hs;
                float* c_dst = want_on ? cnt_on : cnt_off;
                float* t_dst = want_on ? tsum_on : tsum_off;
                const size_t off_beg = static_cast<size_t>(y_beg) * Ws;
                const size_t off_end = static_cast<size_t>(y_end) * Ws;
                std::fill(c_dst + off_beg, c_dst + off_end, 0.0f);
                std::fill(t_dst + off_beg, t_dst + off_end, 0.0f);
                size_t local_valid = 0;
                for (size_t i = 0; i < n; ++i) {
                    if ((pol[i] > 0) != want_on) continue;
                    float x = xs[i];
                    float y = ys[i];
                    if (x >= 0.0f && y >= 0.0f) {
                        int yi = static_cast<int>(y * 0.5f);
                        if (yi < y_beg || yi >= y_end) continue;
                        int xi = static_cast<int>(x * 0.5f);
                        if (xi < Ws) {
                            size_t idx = static_cast<size_t>(yi) * Ws + xi;
                            c_dst[idx] += 1.0f;
                            t_dst[idx] += static_cast<float>((te[i] - tc) * inv_wlen);
                            ++local_valid;
                        }
                    }
                }
                part_valid[t] = local_valid;
            });
            on_valid  = part_valid[0] + part_valid[1];
            off_valid = part_valid[2] + part_valid[3];
        } else {
            // 2 niezależne kanały ON / OFF w równoległych wątkach (identyczna kolejność zdarzeń 0..n-1 -> 100% bitowy parytet!)
            pool->parallel_tasks(2, [&](size_t ch) {
                const bool want_on = (ch == 0);
                float* c_dst = want_on ? cnt_on : cnt_off;
                float* t_dst = want_on ? tsum_on : tsum_off;
                std::fill(c_dst, c_dst + img_size, 0.0f);
                std::fill(t_dst, t_dst + img_size, 0.0f);
                size_t local_valid = 0;
                for (size_t i = 0; i < n; ++i) {
                    if ((pol[i] > 0) != want_on) continue;
                    float x = xs[i];
                    float y = ys[i];
                    if (x >= 0.0f && y >= 0.0f) {
                        int xi = static_cast<int>(x * 0.5f);
                        int yi = static_cast<int>(y * 0.5f);
                        if (xi < Ws && yi < Hs) {
                            size_t idx = static_cast<size_t>(yi) * Ws + xi;
                            c_dst[idx] += 1.0f;
                            t_dst[idx] += static_cast<float>((te[i] - tc) * inv_wlen);
                            ++local_valid;
                        }
                    }
                }
                if (want_on) on_valid = local_valid; else off_valid = local_valid;
            });
        }

        const bool has_on = (on_valid >= 1000);
        const bool has_off = (off_valid >= 1000);
        if (!has_on && !has_off) return pts;

        // Do 4 niezależnych sfuzjonowanych łańcuchów 2x box_blur w miejscu (zero dodatkowych buforów w RAM!)
        float* blur_bufs[4];
        size_t n_blur = 0;
        if (has_on) {
            blur_bufs[n_blur++] = cnt_on;
            blur_bufs[n_blur++] = tsum_on;
        }
        if (has_off) {
            blur_bufs[n_blur++] = cnt_off;
            blur_bufs[n_blur++] = tsum_off;
        }
        pool->parallel_tasks(n_blur, [&](size_t t) {
            double_box_blur(blur_bufs[t], Ws, Hs, blur_r, 1.0f);
        });

        if (has_on && has_off) {
            pool->parallel_tasks(2, [&](size_t ch) {
                if (ch == 0) pts.on  = detail::finish_blurred_time_surface(cnt_on,  tsum_on,  wlen, W, H);
                else         pts.off = detail::finish_blurred_time_surface(cnt_off, tsum_off, wlen, W, H);
            });
        } else if (has_on) {
            pts.on = detail::finish_blurred_time_surface(cnt_on, tsum_on, wlen, W, H);
        } else {
            pts.off = detail::finish_blurred_time_surface(cnt_off, tsum_off, wlen, W, H);
        }
        return pts;
    }

    std::fill(cnt_on, cnt_on + img_size, 0.0f);
    std::fill(tsum_on, tsum_on + img_size, 0.0f);
    std::fill(cnt_off, cnt_off + img_size, 0.0f);
    std::fill(tsum_off, tsum_off + img_size, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        float x = xs[i];
        float y = ys[i];
        if (x >= 0.0f && y >= 0.0f) {
            int xi = static_cast<int>(x * 0.5f);
            int yi = static_cast<int>(y * 0.5f);
            if (xi < Ws && yi < Hs) {
                size_t idx = static_cast<size_t>(yi) * Ws + xi;
                float tn = static_cast<float>((te[i] - tc) * inv_wlen);
                if (pol[i] > 0) {
                    cnt_on[idx] += 1.0f;
                    tsum_on[idx] += tn;
                    ++on_valid;
                } else {
                    cnt_off[idx] += 1.0f;
                    tsum_off[idx] += tn;
                    ++off_valid;
                }
            }
        }
    }

    if (on_valid >= 1000) {
        pts.on = detail::finalize_time_surface(cnt_on, tsum_on, on_valid, wlen, blur_r, W, H);
    }
    if (off_valid >= 1000) {
        pts.off = detail::finalize_time_surface(cnt_off, tsum_off, off_valid, wlen, blur_r, W, H);
    }
    return pts;
}

namespace detail {

// Zunifikowany estymator przepływu normalnego w pikselu (x, y) pół-rozdzielczej powierzchni czasu SAE:
//  - Domyślnie (use_benosman_plane=true): dokładne dopasowanie płaszczyzny OLS 3x3 (Benosman et al., IEEE TNNLS 2014)
//    w postaci zamkniętej z algebraicznym, bezpierwiastkowym testem planarności R^2 = 6*(px^2+py^2) / SST >= min_plane_r2.
//  - Tryb legacy (use_benosman_plane=false): Sobel 3x3 + Hesjan lub różnica centralna.
inline bool eval_normal_flow_at(
    const float* T_p,
    const uint8_t* valid_p,
    size_t idx,
    int Ws,
    bool use_benosman_plane,
    float min_plane_r2,
    bool use_sobel_planarity,
    float max_curv_ratio,
    float min_grad_t,
    double& out_nx,
    double& out_ny,
    double& out_gn
) {
    if (use_benosman_plane) {
        if (!valid_p[idx] ||
            !valid_p[idx - Ws - 1] || !valid_p[idx - Ws] || !valid_p[idx - Ws + 1] ||
            !valid_p[idx - 1]      ||                       !valid_p[idx + 1] ||
            !valid_p[idx + Ws - 1] || !valid_p[idx + Ws] || !valid_p[idx + Ws + 1]) {
            return false;
        }
        const double t00 = static_cast<double>(T_p[idx - Ws - 1]);
        const double t01 = static_cast<double>(T_p[idx - Ws]);
        const double t02 = static_cast<double>(T_p[idx - Ws + 1]);
        const double t10 = static_cast<double>(T_p[idx - 1]);
        const double t11 = static_cast<double>(T_p[idx]);
        const double t12 = static_cast<double>(T_p[idx + 1]);
        const double t20 = static_cast<double>(T_p[idx + Ws - 1]);
        const double t21 = static_cast<double>(T_p[idx + Ws]);
        const double t22 = static_cast<double>(T_p[idx + Ws + 1]);

        const double px = ((t02 + t12 + t22) - (t00 + t10 + t20)) * (1.0 / 6.0);
        const double py = ((t20 + t21 + t22) - (t00 + t01 + t02)) * (1.0 / 6.0);
        const double gn2 = px * px + py * py;
        const double mg = static_cast<double>(min_grad_t);
        if (gn2 <= mg * mg) return false;

        if (min_plane_r2 > 0.0f) {
            const double s1 = t00 + t01 + t02 + t10 + t11 + t12 + t20 + t21 + t22;
            const double s2 = t00 * t00 + t01 * t01 + t02 * t02
                            + t10 * t10 + t11 * t11 + t12 * t12
                            + t20 * t20 + t21 * t21 + t22 * t22;
            const double sst = std::max(s2 - (s1 * s1) * (1.0 / 9.0), 1e-12);
            if (6.0 * gn2 < static_cast<double>(min_plane_r2) * sst) return false;
        }
        const double gn = std::sqrt(gn2);
        out_nx = px / gn;
        out_ny = py / gn;
        out_gn = gn;
        return true;
    }

    float dTx = 0.0f, dTy = 0.0f, gn = 0.0f;
    if (!use_sobel_planarity) {
        if (!valid_p[idx] || !valid_p[idx - 1] || !valid_p[idx + 1] ||
            !valid_p[idx - Ws] || !valid_p[idx + Ws]) {
            return false;
        }
        dTx = 0.5f * (T_p[idx + 1] - T_p[idx - 1]);
        dTy = 0.5f * (T_p[idx + Ws] - T_p[idx - Ws]);
        gn = std::sqrt(dTx * dTx + dTy * dTy);
        if (gn <= min_grad_t) return false;
    } else {
        if (!valid_p[idx] ||
            !valid_p[idx - Ws - 1] || !valid_p[idx - Ws] || !valid_p[idx - Ws + 1] ||
            !valid_p[idx - 1]      ||                       !valid_p[idx + 1] ||
            !valid_p[idx + Ws - 1] || !valid_p[idx + Ws] || !valid_p[idx + Ws + 1]) {
            return false;
        }
        const float t_tl = T_p[idx - Ws - 1], t_tc = T_p[idx - Ws], t_tr = T_p[idx - Ws + 1];
        const float t_ml = T_p[idx - 1],      t_mc = T_p[idx],      t_mr = T_p[idx + 1];
        const float t_bl = T_p[idx + Ws - 1], t_bc = T_p[idx + Ws], t_br = T_p[idx + Ws + 1];

        dTx = 0.125f * ((t_tr + 2.0f * t_mr + t_br) - (t_tl + 2.0f * t_ml + t_bl));
        dTy = 0.125f * ((t_bl + 2.0f * t_bc + t_br) - (t_tl + 2.0f * t_tc + t_tr));
        gn = std::sqrt(dTx * dTx + dTy * dTy);
        if (gn <= min_grad_t) return false;

        if (max_curv_ratio > 0.0f) {
            const float txx = t_ml - 2.0f * t_mc + t_mr;
            const float tyy = t_tc - 2.0f * t_mc + t_bc;
            const float txy = 0.25f * (t_br - t_bl - t_tr + t_tl);
            const float h_norm = std::sqrt(txx * txx + 2.0f * txy * txy + tyy * tyy);
            if (h_norm > max_curv_ratio * gn) return false;
        }
    }
    out_nx = static_cast<double>(dTx) / static_cast<double>(gn);
    out_ny = static_cast<double>(dTy) / static_cast<double>(gn);
    out_gn = static_cast<double>(gn);
    return true;
}

// SOTA #3 (Yuan et al., ICCV 2025): Primal L2-SVM bez wyrazu wolnego na warunku dodatniej głębokości q_i^T w >= 1.
// Ściśle wypukła optymalizacja 3D: min_w 0.5*||w||^2 + C * sum_i alpha_i * max(0, 1 - q_i^T w)^2
// rozwiązywana dokładną metodą Newtona 3x3 (zamknięta inwersja kofaktorowa, 0 zależności, 100% parytetu z Pythonem).
inline Vec3 solve_l2_svm_max_margin(
    const double* qx,
    const double* qy,
    const double* qz,
    const double* weights,
    size_t n,
    double C,
    const Vec3* w_init,
    int max_newton
) {
    if (n == 0) return Vec3{0.0, 0.0, 1.0};
    double w_sum = 0.0;
    for (size_t i = 0; i < n; ++i) w_sum += weights[i];
    if (w_sum <= 1e-12) return Vec3{0.0, 0.0, 1.0};
    const double inv_wsum = 1.0 / w_sum;

    double wx = 0.0, wy = 0.0, wz = 1.0;
    if (w_init != nullptr) {
        wx = w_init->x;
        wy = w_init->y;
        wz = w_init->z;
    } else {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double a = weights[i] * inv_wsum;
            s0 += a * qx[i];
            s1 += a * qy[i];
            s2 += a * qz[i];
        }
        const double wn = std::sqrt(s0 * s0 + s1 * s1 + s2 * s2);
        if (wn > 1e-9) {
            wx = s0 / wn;
            wy = s1 / wn;
            wz = s2 / wn;
        }
    }

    const double two_C = 2.0 * C;
    for (int it = 0; it < max_newton; ++it) {
        double sum_am0 = 0.0, sum_am1 = 0.0, sum_am2 = 0.0;
        double h00 = 1.0, h01 = 0.0, h02 = 0.0, h11 = 1.0, h12 = 0.0, h22 = 1.0;
        double loss_hinge = 0.0;
        bool any_act = false;

        for (size_t i = 0; i < n; ++i) {
            const double m = 1.0 - (qx[i] * wx + qy[i] * wy + qz[i] * wz);
            if (m > 0.0) {
                any_act = true;
                const double a = weights[i] * inv_wsum;
                const double am = a * m;
                sum_am0 += am * qx[i];
                sum_am1 += am * qy[i];
                sum_am2 += am * qz[i];
                const double ta = two_C * a;
                h00 += ta * qx[i] * qx[i];
                h01 += ta * qx[i] * qy[i];
                h02 += ta * qx[i] * qz[i];
                h11 += ta * qy[i] * qy[i];
                h12 += ta * qy[i] * qz[i];
                h22 += ta * qz[i] * qz[i];
                loss_hinge += a * m * m;
            }
        }
        if (!any_act) break;

        const double g0 = wx - two_C * sum_am0;
        const double g1 = wy - two_C * sum_am1;
        const double g2 = wz - two_C * sum_am2;

        const double c00 = h11 * h22 - h12 * h12;
        const double c01 = h02 * h12 - h01 * h22;
        const double c02 = h01 * h12 - h02 * h11;
        const double c11 = h00 * h22 - h02 * h02;
        const double c12 = h01 * h02 - h00 * h12;
        const double c22 = h00 * h11 - h01 * h01;
        const double det = h00 * c00 + h01 * c01 + h02 * c02;
        if (det <= 1e-18) break;
        const double inv_det = 1.0 / det;

        const double sx = -(c00 * g0 + c01 * g1 + c02 * g2) * inv_det;
        const double sy = -(c01 * g0 + c11 * g1 + c12 * g2) * inv_det;
        const double sz = -(c02 * g0 + c12 * g1 + c22 * g2) * inv_det;

        const double g_dot_s = g0 * sx + g1 * sy + g2 * sz;
        if (g_dot_s >= -1e-12) break;
        const double f0 = 0.5 * (wx * wx + wy * wy + wz * wz) + C * loss_hinge;

        double step_t = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 8; ++ls) {
            const double tx = wx + step_t * sx;
            const double ty = wy + step_t * sy;
            const double tz = wz + step_t * sz;
            double hl = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double mt = 1.0 - (qx[i] * tx + qy[i] * ty + qz[i] * tz);
                if (mt > 0.0) hl += (weights[i] * inv_wsum) * mt * mt;
            }
            const double ft = 0.5 * (tx * tx + ty * ty + tz * tz) + C * hl;
            if (ft <= f0 + 1e-4 * step_t * g_dot_s) {
                wx = tx;
                wy = ty;
                wz = tz;
                accepted = true;
                break;
            }
            step_t *= 0.5;
        }
        if (!accepted) break;
        if (std::sqrt((step_t * sx) * (step_t * sx) + (step_t * sy) * (step_t * sy) + (step_t * sz) * (step_t * sz)) < 1e-7) {
            break;
        }
    }

    const double nrm = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (nrm > 1e-12) return Vec3{wx / nrm, wy / nrm, wz / nrm};
    return Vec3{0.0, 0.0, 1.0};
}

inline FoeEstimate estimate_foe_from_surfaces(
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const CameraIntrinsics& intr,
    const FoeEstParams& params,
    int W,
    int H,
    const uint8_t* exclude_grid = nullptr,
    int grid_w = 0,
    int grid_h = 0,
    const Vec3* v_prior = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    FoeEstimate est;
    // Structure-of-Arrays (SoA) dla automatycznej wektoryzacji SIMD (AVX2 / ARM NEON) w pętli score_dir
    const size_t cap = static_cast<size_t>(n_surfaces) * 2048;
    std::vector<double> s_xn, s_yn, s_nx, s_ny, s_gn, s_w_base, s_w;
    std::vector<int> s_tid;
    s_xn.reserve(cap); s_yn.reserve(cap);
    s_nx.reserve(cap); s_ny.reserve(cap);
    s_gn.reserve(cap);
    s_w_base.reserve(cap); s_w.reserve(cap);
    s_tid.reserve(cap);

    int tile_counts[48] = {0};
    int tile_w = std::max(W / 8, 1);
    int tile_h = std::max(H / 6, 1);
    const bool use_excl = (exclude_grid != nullptr && grid_w > 0 && grid_h > 0);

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
                double nx_val = 0.0, ny_val = 0.0, gn_val = 0.0;
                if (!eval_normal_flow_at(T.data(), valid.data(), c_idx, Ws,
                                         params.use_benosman_plane, params.min_plane_r2,
                                         params.use_sobel_planarity, params.max_curv_ratio,
                                         params.min_grad_t,
                                         nx_val, ny_val, gn_val)) {
                    continue;
                }

                double xf = (static_cast<double>(x) + 0.5) * 2.0;
                double yf = (static_cast<double>(y) + 0.5) * 2.0;

                if (use_excl) {
                    int cx_i = std::clamp(static_cast<int>(xf) / CELL_SIZE, 0, grid_w - 1);
                    int cy_i = std::clamp(static_cast<int>(yf) / CELL_SIZE, 0, grid_h - 1);
                    if (exclude_grid[static_cast<size_t>(cy_i) * grid_w + cx_i] != 0) {
                        continue;
                    }
                }

                int tx = std::clamp(static_cast<int>(xf) / tile_w, 0, 7);
                int ty = std::clamp(static_cast<int>(yf) / tile_h, 0, 5);
                int tid = ty * 8 + tx;
                tile_counts[tid]++;

                s_xn.push_back((xf - intr.cx) / intr.fx);
                s_yn.push_back((yf - intr.cy) / intr.fy);
                s_nx.push_back(nx_val);
                s_ny.push_back(ny_val);
                s_gn.push_back(gn_val);
                s_tid.push_back(tid);
            }
        }
    }

    const size_t n_samp = s_xn.size();
    est.n_vectors = static_cast<int>(n_samp);
    if (est.n_vectors < 30) return est;

    int active_tiles = 0;
    int border_active = 0;
    for (int t = 0; t < 48; ++t) {
        if (tile_counts[t] >= 3) {
            ++active_tiles;
            int ty_t = t / 8;
            int tx_t = t % 8;
            if (ty_t == 0 || ty_t == 5 || tx_t == 0 || tx_t == 7) {
                ++border_active;
            }
        }
    }
    est.tile_coverage = static_cast<double>(active_tiles) / 48.0;
    est.border_tile_coverage = static_cast<double>(border_active) / 24.0;
    const size_t mid_gn = n_samp / 2;
    std::nth_element(s_gn.begin(), s_gn.begin() + static_cast<std::ptrdiff_t>(mid_gn), s_gn.end());
    if (n_samp & 1) {
        est.median_grad_t = s_gn[mid_gn];
    } else {
        double lo_max = *std::max_element(s_gn.begin(), s_gn.begin() + static_cast<std::ptrdiff_t>(mid_gn));
        est.median_grad_t = 0.5 * (lo_max + s_gn[mid_gn]);
    }

    s_w_base.resize(n_samp);
    s_w.resize(n_samp);
    double total_w = 0.0;
    for (size_t i = 0; i < n_samp; ++i) {
        double wb = 1.0 / static_cast<double>(std::max(tile_counts[s_tid[i]], 1));
        s_w_base[i] = wb;
        s_w[i] = wb;
        total_w += wb;
    }

    const double* xn_p = s_xn.data();
    const double* yn_p = s_yn.data();
    const double* nx_p = s_nx.data();
    const double* ny_p = s_ny.data();
    const double* wb_p = s_w_base.data();
    double* w_p = s_w.data();

    auto score_dir = [&](const Vec3& vc) -> double {
        const double fx_x = -intr.fx * vc.x;
        const double fx_z =  intr.fx * vc.z;
        const double fy_y = -intr.fy * vc.y;
        const double fy_z =  intr.fy * vc.z;
        double sc = 0.0;
        for (size_t i = 0; i < n_samp; ++i) {
            double ud = fx_x + xn_p[i] * fx_z;
            double vd = fy_y + yn_p[i] * fy_z;
            double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
            double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
            double pt = (dot >= 0.0) ? dot : (2.0 * std::max(dot, -0.5));
            sc += w_p[i] * pt;
        }
        return sc;
    };

    const bool use_mt = (pool != nullptr && pool->num_threads() > 1 && n_samp >= 64);

    auto refine_tangent = [&](Vec3 vb, double step0, int n_steps) -> Vec3 {
        double step = step0;
        for (int iter = 0; iter < n_steps; ++iter) {
            Vec3 ref = (std::abs(vb.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            Vec3 t1 = vb.cross(ref);
            t1 = t1 / t1.norm();
            Vec3 t2 = vb.cross(t1);

            Vec3 local_vc[9];
            double local_sc[9];
            const double offs[3] = {-step, 0.0, step};
            int m = 0;
            for (double a : offs) {
                for (double b : offs) {
                    Vec3 vc = vb + t1 * a + t2 * b;
                    local_vc[m++] = vc / vc.norm();
                }
            }
            if (use_mt && n_samp >= 384) {
                pool->parallel_for(9, [&](size_t b_i, size_t e_i) {
                    for (size_t idx = b_i; idx < e_i; ++idx) {
                        local_sc[idx] = score_dir(local_vc[idx]);
                    }
                });
            } else {
                for (int idx = 0; idx < 9; ++idx) {
                    local_sc[idx] = score_dir(local_vc[idx]);
                }
            }

            Vec3 iter_best = vb;
            double iter_sc = -1e18;
            for (int idx = 0; idx < 9; ++idx) {
                if (local_sc[idx] > iter_sc) {
                    iter_sc = local_sc[idx];
                    iter_best = local_vc[idx];
                }
            }
            vb = iter_best;
            step *= 0.45;
        }
        return vb;
    };

    const double inv_scale = 1.0 / std::max(params.irls_scale, 1e-6);
    Vec3 v_best{0.0, 0.0, 1.0};
    int irls_done = 0;

    if (params.use_max_margin_svm) {
        // SOTA #3 (Yuan et al., ICCV 2025): Primal L2-SVM 3x3 Newton na warunku dodatniej głębokości + Cauchy-IRLS
        std::vector<double> qx(n_samp), qy(n_samp), qz(n_samp);
        for (size_t i = 0; i < n_samp; ++i) {
            const double q0 = -intr.fx * nx_p[i];
            const double q1 = -intr.fy * ny_p[i];
            const double q2 = intr.fx * xn_p[i] * nx_p[i] + intr.fy * yn_p[i] * ny_p[i];
            const double qn = std::max(std::sqrt(q0 * q0 + q1 * q1 + q2 * q2), 1e-12);
            qx[i] = q0 / qn;
            qy[i] = q1 / qn;
            qz[i] = q2 / qn;
        }
        v_best = solve_l2_svm_max_margin(qx.data(), qy.data(), qz.data(), wb_p, n_samp,
                                         params.svm_C, nullptr, params.svm_max_newton);
        for (int it = 0; it < params.irls_iters; ++it) {
            const double fx_x = -intr.fx * v_best.x;
            const double fx_z =  intr.fx * v_best.z;
            const double fy_y = -intr.fy * v_best.y;
            const double fy_z =  intr.fy * v_best.z;
            for (size_t i = 0; i < n_samp; ++i) {
                const double ud = fx_x + xn_p[i] * fx_z;
                const double vd = fy_y + yn_p[i] * fy_z;
                const double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
                const double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
                const double excess = std::max(0.0, -dot - params.irls_deadzone);
                const double u = excess * inv_scale;
                w_p[i] = wb_p[i] / (1.0 + u * u);
            }
            Vec3 v_new = solve_l2_svm_max_margin(qx.data(), qy.data(), qz.data(), w_p, n_samp,
                                                 params.svm_C, &v_best, params.svm_max_newton);
            ++irls_done;
            const double cos_chg = v_best.dot(v_new);
            v_best = v_new;
            if (cos_chg > 0.9999985) break; // zbieżność < 0.1 deg
        }
    } else {
        // Tryb legacy: globalna siatka Fibonacciego 320 pkt w float SIMD (+ opcjonalny prior czasowy v_prior) + Cauchy-IRLS
        std::vector<float> f_xn(n_samp), f_yn(n_samp), f_nx(n_samp), f_ny(n_samp), f_w(n_samp);
        for (size_t i = 0; i < n_samp; ++i) {
            f_xn[i] = static_cast<float>(xn_p[i]);
            f_yn[i] = static_cast<float>(yn_p[i]);
            f_nx[i] = static_cast<float>(nx_p[i]);
            f_ny[i] = static_cast<float>(ny_p[i]);
            f_w[i]  = static_cast<float>(wb_p[i]);
        }
        const float* fxn_p = f_xn.data();
        const float* fyn_p = f_yn.data();
        const float* fnx_p = f_nx.data();
        const float* fny_p = f_ny.data();
        const float* fw_p  = f_w.data();

        auto score_dir_coarse_f = [&](const Vec3& vc) -> float {
            const float fx_x = static_cast<float>(-intr.fx * vc.x);
            const float fx_z = static_cast<float>( intr.fx * vc.z);
            const float fy_y = static_cast<float>(-intr.fy * vc.y);
            const float fy_z = static_cast<float>( intr.fy * vc.z);
            float sc = 0.0f;
            for (size_t i = 0; i < n_samp; ++i) {
                float ud = fx_x + fxn_p[i] * fx_z;
                float vd = fy_y + fyn_p[i] * fy_z;
                float en = std::sqrt(ud * ud + vd * vd) + 1e-9f;
                float dot = (ud * fnx_p[i] + vd * fny_p[i]) / en;
                float pt = (dot >= 0.0f) ? dot : (2.0f * std::max(dot, -0.5f));
                sc += fw_p[i] * pt;
            }
            return sc;
        };

        const auto& cands = fibonacci_sphere_320();
        float cands_sc[320];
        if (use_mt) {
            pool->parallel_for(cands.size(), [&](size_t b_i, size_t e_i) {
                for (size_t j = b_i; j < e_i; ++j) {
                    cands_sc[j] = score_dir_coarse_f(cands[j]);
                }
            });
        } else {
            for (size_t j = 0; j < cands.size(); ++j) {
                cands_sc[j] = score_dir_coarse_f(cands[j]);
            }
        }
        v_best = cands[0];
        float best_sc_f = -1e30f;
        for (size_t j = 0; j < cands.size(); ++j) {
            if (cands_sc[j] > best_sc_f) {
                best_sc_f = cands_sc[j];
                v_best = cands[j];
            }
        }
        if (v_prior != nullptr && v_prior->norm() > 0.5) {
            Vec3 vp = (*v_prior) / v_prior->norm();
            float sc_p = score_dir_coarse_f(vp);
            if (sc_p > best_sc_f) {
                best_sc_f = sc_p;
                v_best = vp;
            }
        }
        v_best = refine_tangent(v_best, 0.12, 3);

        for (int it = 0; it < params.irls_iters; ++it) {
            const double fx_x = -intr.fx * v_best.x;
            const double fx_z =  intr.fx * v_best.z;
            const double fy_y = -intr.fy * v_best.y;
            const double fy_z =  intr.fy * v_best.z;
            auto update_irls_w = [&](size_t b_i, size_t e_i) {
                for (size_t i = b_i; i < e_i; ++i) {
                    double ud = fx_x + xn_p[i] * fx_z;
                    double vd = fy_y + yn_p[i] * fy_z;
                    double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
                    double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
                    double excess = std::max(0.0, -dot - params.irls_deadzone);
                    double u = excess * inv_scale;
                    double r_w = 1.0 / (1.0 + u * u);
                    w_p[i] = wb_p[i] * r_w;
                }
            };
            if (use_mt && n_samp >= 1024) pool->parallel_for(n_samp, update_irls_w);
            else update_irls_w(0, n_samp);
            Vec3 v_new = refine_tangent(v_best, 0.10, 3);
            ++irls_done;
            double cos_chg = v_best.dot(v_new);
            v_best = v_new;
            if (cos_chg > 0.9999985) break; // zbieżność < 0.1 deg
        }
    }

    // Ocena wiarygodności ZAWSZE na pierwotnych wagach kafelkowych w_base
    double pos_w = 0.0;
    {
        const double fx_x = -intr.fx * v_best.x;
        const double fx_z =  intr.fx * v_best.z;
        const double fy_y = -intr.fy * v_best.y;
        const double fy_z =  intr.fy * v_best.z;
        for (size_t i = 0; i < n_samp; ++i) {
            double ud = fx_x + xn_p[i] * fx_z;
            double vd = fy_y + yn_p[i] * fy_z;
            double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
            double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
            if (dot > 0.0) pos_w += wb_p[i];
        }
    }

    // Bezstronna ocena zgodności priora czasowego (do bezpiecznego coastingu bez dryfu)
    double prior_pos_w = 0.0;
    if (v_prior != nullptr && v_prior->norm() > 0.5) {
        Vec3 vp = (*v_prior) / v_prior->norm();
        const double fx_x = -intr.fx * vp.x;
        const double fx_z =  intr.fx * vp.z;
        const double fy_y = -intr.fy * vp.y;
        const double fy_z =  intr.fy * vp.z;
        for (size_t i = 0; i < n_samp; ++i) {
            double ud = fx_x + xn_p[i] * fx_z;
            double vd = fy_y + yn_p[i] * fy_z;
            double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
            double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
            if (dot > 0.0) prior_pos_w += wb_p[i];
        }
    }

    est.v_dir_raw = v_best;
    est.inlier_frac = (total_w > 1e-12) ? (pos_w / total_w) : 0.0;
    est.prior_inlier_frac = (total_w > 1e-12) ? (prior_pos_w / total_w) : 0.0;
    est.valid = (est.tile_coverage >= params.min_tile_coverage) &&
                (est.border_tile_coverage >= params.min_border_coverage) &&
                (est.median_grad_t >= params.min_median_grad_t) &&
                (est.inlier_frac >= params.min_inlier_frac);
    est.v_dir = est.valid ? v_best : Vec3{0.0, 0.0, 0.0};
    est.irls_steps_done = irls_done;
    est.joint_refined = use_excl && est.valid;

    // Statystyka rozkładu tła w bieżącym oknie (adaptacyjne progi + strefa niepewności wokół FOE)
    if (est.valid && n_samp > 0) {
        double conf = std::clamp((est.inlier_frac - 0.72) / 0.23, 0.0, 1.0);
        double foe_unc_deg = 5.0 + (15.0 - 5.0) * (1.0 - conf);
        double sin_dfoe = std::sin(foe_unc_deg * (M_PI / 180.0));

        double w_sum = 0.0;
        double viol_w = 0.0;
        double wm_sum = 0.0;
        double mu_sum = 0.0;
        std::vector<double> dots_buf(n_samp, 0.0);
        std::vector<double> wm_buf(n_samp, 0.0);

        const double fx_x = -intr.fx * v_best.x;
        const double fx_z =  intr.fx * v_best.z;
        const double fy_y = -intr.fy * v_best.y;
        const double fy_z =  intr.fy * v_best.z;

        if (use_mt && n_samp >= 1024) {
            std::vector<double> weff_buf(n_samp, 0.0);
            std::vector<uint8_t> viol_flag(n_samp, 0);
            double* dots_p = dots_buf.data();
            double* wm_p = wm_buf.data();
            double* weff_p = weff_buf.data();
            uint8_t* vf_p = viol_flag.data();
            pool->parallel_for(n_samp, [&](size_t b_i, size_t e_i) {
                for (size_t i = b_i; i < e_i; ++i) {
                    double xn_i = xn_p[i];
                    double yn_i = yn_p[i];
                    double ud = fx_x + xn_i * fx_z;
                    double vd = fy_y + yn_i * fy_z;
                    double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
                    double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
                    dots_p[i] = dot;

                    double r_inv = 1.0 / std::sqrt(xn_i * xn_i + yn_i * yn_i + 1.0);
                    double rx = xn_i * r_inv, ry = yn_i * r_inv, rz = r_inv;
                    double cx_v = ry * v_best.z - rz * v_best.y;
                    double cy_v = rz * v_best.x - rx * v_best.z;
                    double cz_v = rx * v_best.y - ry * v_best.x;
                    double sin_psi = std::sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v);

                    double sin_dphi = std::min(1.0, sin_dfoe / std::max(sin_psi, 1e-6));
                    double rel = std::sqrt(std::max(0.0, 1.0 - sin_dphi * sin_dphi));

                    double excess = std::max(0.0, -dot - params.irls_deadzone);
                    double u = excess * inv_scale;
                    double rw = 1.0 / (1.0 + u * u);

                    double w_eff = wb_p[i] * rw * rel;
                    weff_p[i] = w_eff;
                    double neg_m = -std::max(0.05, 0.6 * sin_dphi);
                    if (dot < neg_m) vf_p[i] = 1;
                    if (dot >= -0.25) wm_p[i] = w_eff;
                }
            });
            // Sekwencyjna redukcja w dokładnej kolejności 0..n_samp-1 -> 100% parytet bitowy (0 ULP)
            for (size_t i = 0; i < n_samp; ++i) {
                double w_eff = weff_p[i];
                w_sum += w_eff;
                if (vf_p[i]) viol_w += w_eff;
                if (wm_p[i] > 0.0) {
                    wm_sum += wm_p[i];
                    mu_sum += wm_p[i] * dots_p[i];
                }
            }
        } else {
            for (size_t i = 0; i < n_samp; ++i) {
                double xn_i = xn_p[i];
                double yn_i = yn_p[i];
                double ud = fx_x + xn_i * fx_z;
                double vd = fy_y + yn_i * fy_z;
                double en = std::sqrt(ud * ud + vd * vd) + 1e-9;
                double dot = (ud * nx_p[i] + vd * ny_p[i]) / en;
                dots_buf[i] = dot;

                double r_inv = 1.0 / std::sqrt(xn_i * xn_i + yn_i * yn_i + 1.0);
                double rx = xn_i * r_inv, ry = yn_i * r_inv, rz = r_inv;
                double cx_v = ry * v_best.z - rz * v_best.y;
                double cy_v = rz * v_best.x - rx * v_best.z;
                double cz_v = rx * v_best.y - ry * v_best.x;
                double sin_psi = std::sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v);

                double sin_dphi = std::min(1.0, sin_dfoe / std::max(sin_psi, 1e-6));
                double rel = std::sqrt(std::max(0.0, 1.0 - sin_dphi * sin_dphi));

                double excess = std::max(0.0, -dot - params.irls_deadzone);
                double u = excess * inv_scale;
                double rw = 1.0 / (1.0 + u * u);

                double w_eff = wb_p[i] * rw * rel;
                w_sum += w_eff;
                double neg_m = -std::max(0.05, 0.6 * sin_dphi);
                if (dot < neg_m) viol_w += w_eff;

                if (dot >= -0.25) {
                    wm_buf[i] = w_eff;
                    wm_sum += w_eff;
                    mu_sum += w_eff * dot;
                }
            }
        }

        if (w_sum > 1e-9) {
            double mu_bg = 0.6366;
            double sig_bg = 0.3077;
            if (wm_sum > 1e-9) {
                mu_bg = mu_sum / wm_sum;
                double var_sum = 0.0;
                for (size_t i = 0; i < n_samp; ++i) {
                    if (wm_buf[i] > 0.0) {
                        double diff = dots_buf[i] - mu_bg;
                        var_sum += wm_buf[i] * diff * diff;
                    }
                }
                sig_bg = std::sqrt(std::max(var_sum / wm_sum, 1e-4));
            }
            est.bg_stats.valid = true;
            est.bg_stats.mu_dot = std::clamp(mu_bg, 0.45, 0.78);
            est.bg_stats.sigma_dot = std::clamp(sig_bg, 0.18, 0.42);
            est.bg_stats.p_viol = std::clamp(viol_w / w_sum, 0.02, 0.22);
            est.bg_stats.foe_unc_deg = foe_unc_deg;
        }
    }
    return est;
}

// Prekalkulowana mapa wektorów przepływu normalnego (Sobel 3x3 + filtr płaskości Hesjanu) na unii masek klastrów.
// Liczona RAZ równolegle po wierszach Y (wszystkie 4 rdzenie pracują nawet przy 1 ogromnym klastrze!)
// i współdzielona między Pass 1 oraz Pass 2 (Joint Segmentation) z dokładnością 0 ULP.
struct NormalFlowCache {
    int Ws = 0;
    int Hs = 0;
    std::vector<uint8_t> ok;
    std::vector<double> nx;
    std::vector<double> ny;
};

inline void build_normal_flow_cache(
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const DetectResult& result,
    const NormalFlowFilterParams& params,
    std::vector<NormalFlowCache>& caches,
    PersistentThreadPool* pool = nullptr
) {
    caches.resize(static_cast<size_t>(std::max(0, n_surfaces)));
    if (result.n_clusters == 0 || !params.enabled) {
        for (auto& c : caches) { c.Ws = 0; c.Hs = 0; }
        return;
    }

    int W = 0, H = 0, Ws_ref = 0, Hs_ref = 0;
    for (int s = 0; s < n_surfaces; ++s) {
        if (surfaces[s] && !surfaces[s]->empty()) {
            W = surfaces[s]->W;
            H = surfaces[s]->H;
            Ws_ref = surfaces[s]->Ws;
            Hs_ref = surfaces[s]->Hs;
            break;
        }
    }
    if (Ws_ref < 3 || Hs_ref < 3) {
        for (auto& c : caches) { c.Ws = 0; c.Hs = 0; }
        return;
    }

    const bool use_mask = params.use_cluster_mask &&
                          !result.cell_cluster.empty() &&
                          result.grid_w > 0 && result.grid_h > 0;
    const int Wg = use_mask ? result.grid_w : ((Ws_ref + 1) / 2);
    const int Hg = use_mask ? result.grid_h : ((Hs_ref + 1) / 2);
    const int dil_r = std::max(0, params.mask_dilate_cells);

    // Zbuduj unię aktywnych komórek 4x4 px (160x120 = 19 KB), aby nie liczyć Sobela na pustym tle
    thread_local std::vector<uint8_t> union_cell;
    thread_local std::vector<uint8_t> row_has_any;
    union_cell.assign(static_cast<size_t>(Wg) * static_cast<size_t>(Hg), 0);
    row_has_any.assign(static_cast<size_t>(Hg), 0);

    if (use_mask) {
        for (int cy = 0; cy < Hg; ++cy) {
            const int* crow = result.cell_cluster.data() + static_cast<size_t>(cy) * Wg;
            for (int cx = 0; cx < Wg; ++cx) {
                if (crow[cx] <= 0) continue;
                int yy0 = std::max(0, cy - dil_r);
                int yy1 = std::min(Hg - 1, cy + dil_r);
                int xx0 = std::max(0, cx - dil_r);
                int xx1 = std::min(Wg - 1, cx + dil_r);
                for (int yy = yy0; yy <= yy1; ++yy) {
                    row_has_any[static_cast<size_t>(yy)] = 1;
                    uint8_t* urow = union_cell.data() + static_cast<size_t>(yy) * Wg;
                    for (int xx = xx0; xx <= xx1; ++xx) urow[xx] = 1;
                }
            }
        }
    } else {
        for (const auto& cl : result.clusters) {
            int x0 = std::max(0, cl.x_min - params.margin);
            int x1 = std::min(W, cl.x_max + params.margin + 1);
            int y0 = std::max(0, cl.y_min - params.margin);
            int y1 = std::min(H, cl.y_max + params.margin + 1);
            int hx0 = std::max(1, x0 / 2);
            int hx1 = std::min(Ws_ref - 1, (x1 + 1) / 2);
            int hy0 = std::max(1, y0 / 2);
            int hy1 = std::min(Hs_ref - 1, (y1 + 1) / 2);
            if (hx1 <= hx0 + 1 || hy1 <= hy0 + 1) continue;
            int cy0 = std::clamp(hy0 / 2, 0, Hg - 1);
            int cy1 = std::clamp((hy1 - 1) / 2, 0, Hg - 1);
            int cx0 = std::clamp(hx0 / 2, 0, Wg - 1);
            int cx1 = std::clamp((hx1 - 1) / 2, 0, Wg - 1);
            for (int yy = cy0; yy <= cy1; ++yy) {
                row_has_any[static_cast<size_t>(yy)] = 1;
                uint8_t* urow = union_cell.data() + static_cast<size_t>(yy) * Wg;
                for (int xx = cx0; xx <= cx1; ++xx) urow[xx] = 1;
            }
        }
    }

    const uint8_t* ucell_ptr = union_cell.data();
    const uint8_t* rany_ptr = row_has_any.data();
    const bool use_mt = (pool != nullptr && pool->num_threads() > 1);

    for (int s = 0; s < n_surfaces; ++s) {
        const TimeSurface* ts = surfaces[s];
        auto& c = caches[static_cast<size_t>(s)];
        if (!ts || ts->empty() || ts->Ws < 3 || ts->Hs < 3) {
            c.Ws = 0;
            c.Hs = 0;
            continue;
        }
        const int Ws = ts->Ws;
        const int Hs = ts->Hs;
        const size_t sz = static_cast<size_t>(Ws) * static_cast<size_t>(Hs);
        c.Ws = Ws;
        c.Hs = Hs;
        c.ok.assign(sz, 0);
        if (c.nx.size() < sz) c.nx.resize(sz);
        if (c.ny.size() < sz) c.ny.resize(sz);

        uint8_t* ok_p = c.ok.data();
        double* nx_p = c.nx.data();
        double* ny_p = c.ny.data();
        const uint8_t* valid_p = ts->valid.data();
        const float* T_p = ts->T.data();
        const bool ben = params.use_benosman_plane;
        const float min_r2 = params.min_plane_r2;
        const bool sobel = params.use_sobel_planarity;
        const float min_g = params.min_grad_t;
        const float max_cr = params.max_curv_ratio;

        auto proc_rows = [&](size_t rb, size_t re) {
            for (size_t ri = rb; ri < re; ++ri) {
                const int y = static_cast<int>(ri) + 1;
                const int cy = y / 2;
                if (cy >= Hg || !rany_ptr[cy]) continue;
                const uint8_t* urow = ucell_ptr + static_cast<size_t>(cy) * Wg;
                const size_t row_off = static_cast<size_t>(y) * Ws;
                for (int x = 1; x < Ws - 1; ++x) {
                    const int cx = x / 2;
                    if (cx >= Wg || !urow[cx]) continue;
                    const size_t idx = row_off + static_cast<size_t>(x);
                    double nx_v = 0.0, ny_v = 0.0, gn_v = 0.0;
                    if (!eval_normal_flow_at(T_p, valid_p, idx, Ws,
                                             ben, min_r2, sobel, max_cr, min_g,
                                             nx_v, ny_v, gn_v)) {
                        continue;
                    }
                    ok_p[idx] = 1;
                    nx_p[idx] = nx_v;
                    ny_p[idx] = ny_v;
                }
            }
        };

        const size_t n_rows = static_cast<size_t>(Hs - 2);
        if (use_mt && n_rows >= 8) pool->parallel_for(n_rows, proc_rows);
        else proc_rows(0, n_rows);
    }
}

// Niemutująca ewaluacja cheiralności klastrów (zero kopii DetectResult między Pass 1 i Pass 2 JointSeg!)
inline std::vector<ClusterCheiralityInfo> evaluate_clusters_from_surfaces(
    const DetectResult& result,
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params,
    const std::vector<TrackPrior>* track_priors = nullptr,
    const BackgroundFlowStats* bg_stats = nullptr,
    PersistentThreadPool* pool = nullptr,
    const std::vector<NormalFlowCache>* nf_caches = nullptr,
    bool* did_filter = nullptr
) {
    if (did_filter) *did_filter = false;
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

    const bool use_mask = params.use_cluster_mask &&
                          !result.cell_cluster.empty() &&
                          result.grid_w > 0 && result.grid_h > 0;
    const int Wg = result.grid_w;
    const int Hg = result.grid_h;
    const int dil_r = std::max(0, params.mask_dilate_cells);

    auto cell_in_cluster = [&](int cx, int cy, int target_cid) -> bool {
        if (cx < 0 || cx >= Wg || cy < 0 || cy >= Hg) return false;
        if (result.cell_cluster[static_cast<size_t>(cy) * Wg + cx] == target_cid) return true;
        if (dil_r == 0) return false;
        int cy0 = std::max(0, cy - dil_r);
        int cy1 = std::min(Hg - 1, cy + dil_r);
        int cx0 = std::max(0, cx - dil_r);
        int cx1 = std::min(Wg - 1, cx + dil_r);
        for (int yy = cy0; yy <= cy1; ++yy) {
            const int* row = result.cell_cluster.data() + static_cast<size_t>(yy) * Wg;
            for (int xx = cx0; xx <= cx1; ++xx) {
                if (row[xx] == target_cid) return true;
            }
        }
        return false;
    };

    const bool use_adapt = params.adaptive_thresholds && (bg_stats != nullptr) && bg_stats->valid;
    const Vec3 v_unit = v_cam / speed;
    const double sin_dfoe = use_adapt ? std::sin(bg_stats->foe_unc_deg * (M_PI / 180.0)) : 0.0;
    const double base_neg_abs = std::abs(params.neg_margin);

    auto eval_one_cluster = [&](size_t k, std::vector<uint8_t>& row_cell_ok) {
        const auto& cl = result.clusters[k];
        auto& ci = info[k];
        ci.cluster_id = cl.id;

        int x0 = std::max(0, cl.x_min - params.margin);
        int x1 = std::min(W, cl.x_max + params.margin + 1);
        int y0 = std::max(0, cl.y_min - params.margin);
        int y1 = std::min(H, cl.y_max + params.margin + 1);

        double sum_dot = 0.0;
        double sum_viol = 0.0;
        double sum_w = 0.0;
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

            const int cx_min = hx0 / 2;
            const int cx_max = (hx1 - 1) / 2;
            const size_t row_cells = static_cast<size_t>(cx_max - cx_min + 1);
            if (use_mask && row_cell_ok.size() < row_cells) {
                row_cell_ok.resize(row_cells);
            }
            int cached_cell_y = -1;

            const NormalFlowCache* nfc =
                (nf_caches != nullptr && s < static_cast<int>(nf_caches->size()) &&
                 (*nf_caches)[static_cast<size_t>(s)].Ws == Ws &&
                 (*nf_caches)[static_cast<size_t>(s)].Hs == Hs)
                    ? &(*nf_caches)[static_cast<size_t>(s)]
                    : nullptr;
            const uint8_t* nfc_ok = nfc ? nfc->ok.data() : nullptr;
            const double* nfc_nx = nfc ? nfc->nx.data() : nullptr;
            const double* nfc_ny = nfc ? nfc->ny.data() : nullptr;

            for (int y = hy0; y < hy1; ++y) {
                const int cell_y = y / 2;
                if (use_mask && cell_y != cached_cell_y) {
                    cached_cell_y = cell_y;
                    for (int cx = cx_min; cx <= cx_max; ++cx) {
                        row_cell_ok[static_cast<size_t>(cx - cx_min)] = cell_in_cluster(cx, cell_y, cl.id) ? 1 : 0;
                    }
                }
                const double vf = (static_cast<double>(y) + 0.5) * 2.0;
                const double yn = (vf - intr.cy) / intr.fy;
                const double vd = intr.fy * (-v_cam.y + yn * v_cam.z);
                const double yn_sq = yn * yn;
                for (int x = hx0; x < hx1; ++x) {
                    if (use_mask && !row_cell_ok[static_cast<size_t>((x / 2) - cx_min)]) {
                        continue;
                    }
                    size_t idx = static_cast<size_t>(y) * Ws + x;
                    double nx = 0.0, ny = 0.0;
                    if (nfc_ok != nullptr) {
                        if (!nfc_ok[idx]) continue;
                        nx = nfc_nx[idx];
                        ny = nfc_ny[idx];
                    } else {
                        double gn_v = 0.0;
                        if (!eval_normal_flow_at(ts->T.data(), ts->valid.data(), idx, Ws,
                                                 params.use_benosman_plane, params.min_plane_r2,
                                                 params.use_sobel_planarity, params.max_curv_ratio,
                                                 params.min_grad_t,
                                                 nx, ny, gn_v)) {
                            continue;
                        }
                    }

                    double uf = (static_cast<double>(x) + 0.5) * 2.0;
                    double xn = (uf - intr.cx) / intr.fx;
                    double ud = intr.fx * (-v_cam.x + xn * v_cam.z);
                    double en = std::sqrt(ud * ud + vd * vd) + 1e-9;

                    double dot = (ud * nx + vd * ny) / en;

                    if (use_adapt) {
                        double r_inv = 1.0 / std::sqrt(xn * xn + yn_sq + 1.0);
                        double rx = xn * r_inv, ry = yn * r_inv, rz = r_inv;
                        double cx_v = ry * v_unit.z - rz * v_unit.y;
                        double cy_v = rz * v_unit.x - rx * v_unit.z;
                        double cz_v = rx * v_unit.y - ry * v_unit.x;
                        double sin_psi = std::sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v);
                        double sin_dphi = std::min(1.0, sin_dfoe / std::max(sin_psi, 1e-6));
                        double rel = std::sqrt(std::max(0.0, 1.0 - sin_dphi * sin_dphi));
                        double neg_m = -std::max(base_neg_abs, params.foe_margin_scale * sin_dphi);
                        sum_w += rel;
                        sum_dot += rel * dot;
                        if (dot < neg_m) sum_viol += rel;
                    } else {
                        sum_w += 1.0;
                        sum_dot += dot;
                        if (dot < params.neg_margin) sum_viol += 1.0;
                    }
                    ++n_vec;
                }
            }
        }

        ci.n_vectors = n_vec;
        ci.eff_vectors = sum_w;
        ci.strong_imo = false;
        ci.track_rescued = false;
        ci.matched_track_id = -1;
        ci.tau_dot_used = params.max_mean_dot;
        ci.tau_viol_used = params.min_viol_frac;
        if (n_vec < params.min_vectors || sum_w < static_cast<double>(params.min_vectors)) {
            ci.mean_dot = 0.0;
            ci.viol_frac = 0.0;
            ci.is_imo = true;
        } else {
            ci.mean_dot = sum_dot / sum_w;
            ci.viol_frac = sum_viol / sum_w;
            if (use_adapt) {
                double n_ind = std::max(1.0, sum_w / std::max(params.corr_cell_size, 1.0));
                double tau_dot = bg_stats->mu_dot - params.adapt_delta_dot -
                                 params.adapt_z_dot * (bg_stats->sigma_dot / std::sqrt(n_ind));
                tau_dot = std::clamp(tau_dot, 0.15, 0.48);
                double p_bg = bg_stats->p_viol;
                double tau_viol = p_bg + params.adapt_delta_viol +
                                  params.adapt_z_viol * std::sqrt(p_bg * (1.0 - p_bg) / n_ind);
                tau_viol = std::clamp(tau_viol, 0.08, 0.45);
                ci.tau_dot_used = tau_dot;
                ci.tau_viol_used = tau_viol;
                ci.is_imo = (ci.viol_frac >= tau_viol) || (ci.mean_dot < tau_dot);
                ci.strong_imo = ci.is_imo && (sum_w >= static_cast<double>(params.strong_min_vectors)) &&
                                (ci.viol_frac >= std::max(params.strong_min_viol_frac, tau_viol + 0.08) ||
                                 ci.mean_dot < std::min(params.strong_max_mean_dot, tau_dot - 0.10));
            } else {
                ci.is_imo = (ci.viol_frac >= params.min_viol_frac) || (ci.mean_dot < params.max_mean_dot);
                ci.strong_imo = ci.is_imo && (n_vec >= params.strong_min_vectors) &&
                                (ci.viol_frac >= params.strong_min_viol_frac || ci.mean_dot < params.strong_max_mean_dot);
            }
        }
    };

    const size_t n_cl = result.clusters.size();
    if (pool && pool->num_threads() > 1 && n_cl >= 2) {
        // Dynamiczne równoważenie obciążenia (work-stealing od największych klastrów -> 0 przestoju rdzeni!)
        std::vector<size_t> order(n_cl);
        for (size_t i = 0; i < n_cl; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& ca = result.clusters[a];
            const auto& cb = result.clusters[b];
            long long aa = static_cast<long long>(ca.x_max - ca.x_min + 1) * (ca.y_max - ca.y_min + 1);
            long long ab = static_cast<long long>(cb.x_max - cb.x_min + 1) * (cb.y_max - cb.y_min + 1);
            return aa > ab;
        });
        std::atomic<size_t> next_idx{0};
        const size_t n_workers = std::min(n_cl, static_cast<size_t>(pool->num_threads()));
        pool->parallel_tasks(n_workers, [&](size_t) {
            thread_local std::vector<uint8_t> row_cell_ok;
            for (;;) {
                size_t oi = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (oi >= n_cl) break;
                eval_one_cluster(order[oi], row_cell_ok);
            }
        });
    } else {
        thread_local std::vector<uint8_t> row_cell_ok;
        for (size_t k = 0; k < n_cl; ++k) {
            eval_one_cluster(k, row_cell_ok);
        }
    }

    // Pętla zwrotna Moduł III -> Moduł II: Ekskluzywny 1-do-1 Track-Assisted Epipolar Gating
    // Ratuje WYŁĄCZNIE zaginione (niepokryte) potwierdzone ścieżki z twardym limitem consec_rescues i kontrolą skali.
    if (track_priors != nullptr && !track_priors->empty()) {
        const size_t n_p = track_priors->size();
        const size_t n_c = result.clusters.size();
        std::vector<uint8_t> prior_covered(n_p, 0);

        auto cluster_box = [&](size_t k, double& bx0, double& by0, double& bw, double& bh, double& bcx, double& bcy) {
            const auto& cl = result.clusters[k];
            bx0 = static_cast<double>(cl.x_min);
            by0 = static_cast<double>(cl.y_min);
            bw = std::max(static_cast<double>(cl.x_max - cl.x_min + 1), 4.0);
            bh = std::max(static_cast<double>(cl.y_max - cl.y_min + 1), 4.0);
            bcx = bx0 + 0.5 * bw;
            bcy = by0 + 0.5 * bh;
        };

        // Krok 1: Oznacz ścieżki już pokryte przez klastry intrinsic_imo (nie są w ślepej plamce!)
        for (size_t k = 0; k < n_c; ++k) {
            if (!info[k].is_imo) continue;
            double bx0, by0, bw, bh, bcx, bcy;
            cluster_box(k, bx0, by0, bw, bh, bcx, bcy);
            for (size_t p = 0; p < n_p; ++p) {
                if (prior_covered[p]) continue;
                const auto& tp = (*track_priors)[p];
                double iou = epipolar_bbox_iou(tp.x0, tp.y0, tp.w, tp.h, bx0, by0, bw, bh);
                double dist = std::hypot(tp.cx - bcx, tp.cy - bcy);
                if (iou >= 0.15 || dist <= params.gate_cover_dist_px) {
                    prior_covered[p] = 1;
                }
            }
        }

        // Krok 2: Zbierz dopuszczalne pary (niepokryty track <-> odrzucony klaster) i przydziel ściśle 1-do-1
        struct GateCand {
            double cost;
            size_t p_idx;
            size_t k_idx;
        };
        std::vector<GateCand> cands;
        const double max_d_norm = std::max(params.gate_max_dist_px, 1e-6);
        const double max_ar = std::max(params.gate_max_area_ratio, 1.0);
        const double max_cl_area = params.gate_max_bbox_frac * static_cast<double>(W) * static_cast<double>(H);

        for (size_t p = 0; p < n_p; ++p) {
            if (prior_covered[p]) continue;
            const auto& tp = (*track_priors)[p];
            if (tp.epipolar_hits < params.gate_min_epipolar_hits) continue;
            if (tp.consec_rescues >= params.gate_max_consec_rescues) continue;
            const double tp_area = std::max(tp.w * tp.h, 16.0);

            for (size_t k = 0; k < n_c; ++k) {
                if (info[k].is_imo) continue;
                double bx0, by0, bw, bh, bcx, bcy;
                cluster_box(k, bx0, by0, bw, bh, bcx, bcy);
                const double cl_area = std::max(bw * bh, 16.0);
                if (max_cl_area > 0.0 && cl_area > max_cl_area) continue;
                const double area_ratio = std::max(cl_area / tp_area, tp_area / cl_area);
                if (area_ratio > max_ar) continue;

                const double iou = epipolar_bbox_iou(tp.x0, tp.y0, tp.w, tp.h, bx0, by0, bw, bh);
                const double dist = std::hypot(tp.cx - bcx, tp.cy - bcy);
                const bool near_epipolar =
                    (info[k].mean_dot < params.gate_max_mean_dot) ||
                    (info[k].mean_dot < params.gate_near_epipolar_max_mean_dot && info[k].viol_frac >= params.gate_min_viol_frac);

                bool eligible = false;
                if (near_epipolar) {
                    eligible = (iou >= params.gate_iou_threshold) || (dist <= params.gate_max_dist_px);
                } else if (tp.epipolar_hits >= params.gate_radial_min_epipolar_hits) {
                    eligible = (iou >= params.gate_radial_iou_threshold);
                }
                if (eligible) {
                    double cost = 0.7 * (1.0 - iou) + 0.3 * std::min(dist / max_d_norm, 1.0);
                    cands.push_back(GateCand{cost, p, k});
                }
            }
        }

        std::sort(cands.begin(), cands.end(), [](const GateCand& a, const GateCand& b) {
            if (std::abs(a.cost - b.cost) > 1e-12) return a.cost < b.cost;
            if (a.p_idx != b.p_idx) return a.p_idx < b.p_idx;
            return a.k_idx < b.k_idx;
        });

        std::vector<uint8_t> used_p(n_p, 0);
        std::vector<uint8_t> used_k(n_c, 0);
        for (const auto& gc : cands) {
            if (used_p[gc.p_idx] || used_k[gc.k_idx]) continue;
            used_p[gc.p_idx] = 1;
            used_k[gc.k_idx] = 1;
            info[gc.k_idx].is_imo = true;
            info[gc.k_idx].track_rescued = true;
            info[gc.k_idx].matched_track_id = (*track_priors)[gc.p_idx].track_id;
        }
    }

    if (did_filter) *did_filter = true;
    return info;
}

// Jednorazowe in-place remapowanie zachowanych klastrów, etykiet zdarzeń i siatki komórek w DetectResult
inline void apply_cluster_filter_to_result(
    DetectResult& result,
    const std::vector<ClusterCheiralityInfo>& info
) {
    std::vector<int> remap(result.clusters.size() + 1, 0);
    std::vector<ClusterInfo> kept_clusters;
    kept_clusters.reserve(result.clusters.size());
    int new_id = 1;
    for (size_t k = 0; k < info.size(); ++k) {
        if (info[k].is_imo) {
            remap[info[k].cluster_id] = new_id;
            ClusterInfo cl = result.clusters[k];
            cl.id = new_id;
            cl.epipolar_rescued = info[k].track_rescued;
            cl.epipolar_strong = info[k].strong_imo;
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

    for (size_t i = 0; i < result.cell_cluster.size(); ++i) {
        int cid = result.cell_cluster[i];
        if (cid > 0 && cid < static_cast<int>(remap.size())) {
            result.cell_cluster[i] = remap[cid];
        } else {
            result.cell_cluster[i] = 0;
        }
    }
}

inline std::vector<ClusterCheiralityInfo> filter_clusters_from_surfaces(
    DetectResult& result,
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params,
    const std::vector<TrackPrior>* track_priors = nullptr,
    const BackgroundFlowStats* bg_stats = nullptr,
    PersistentThreadPool* pool = nullptr,
    const std::vector<NormalFlowCache>* nf_caches = nullptr
) {
    bool did_filter = false;
    auto info = evaluate_clusters_from_surfaces(
        result, surfaces, n_surfaces, v_cam, intr, params,
        track_priors, bg_stats, pool, nf_caches, &did_filter
    );
    if (did_filter) {
        apply_cluster_filter_to_result(result, info);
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

// Jednokanałowa estymacja FOE z gotowej powierzchni czasu TimeSurface
inline FoeEstimate estimate_foe_normal_flow(
    const TimeSurface& ts,
    const CameraIntrinsics& intr,
    const FoeEstParams& params = FoeEstParams(),
    const uint8_t* exclude_grid = nullptr,
    int grid_w = 0,
    int grid_h = 0,
    const Vec3* v_prior = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    if (ts.empty()) return FoeEstimate{};
    const TimeSurface* arr[1] = {&ts};
    return detail::estimate_foe_from_surfaces(arr, 1, intr, params, ts.W, ts.H, exclude_grid, grid_w, grid_h, v_prior, pool);
}

// Dual-Channel ON/OFF estymacja FOE z niezależnych powierzchni czasu (Fermüller & Aloimonos IJCV 1995; Benosman TNNLS 2014)
inline FoeEstimate estimate_foe_normal_flow(
    const PolarityTimeSurface& pts,
    const CameraIntrinsics& intr,
    const FoeEstParams& params = FoeEstParams(),
    const uint8_t* exclude_grid = nullptr,
    int grid_w = 0,
    int grid_h = 0,
    const Vec3* v_prior = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    if (pts.empty()) return FoeEstimate{};
    int W = !pts.on.empty() ? pts.on.W : pts.off.W;
    int H = !pts.on.empty() ? pts.on.H : pts.off.H;
    const TimeSurface* arr[2] = {&pts.on, &pts.off};
    return detail::estimate_foe_from_surfaces(arr, 2, intr, params, W, H, exclude_grid, grid_w, grid_h, v_prior, pool);
}

// Filtr epipolarny Normal Flow Cheirality (Fermüller & Aloimonos IJCV 1995; Ren ECCV 2024; insp. Hua arXiv:2507.14500):
// Odporny na Problem Apertury na krawędziach prostoliniowych oraz niezmienniczy względem długości okna!
inline std::vector<ClusterCheiralityInfo> filter_clusters_normal_flow(
    DetectResult& result,
    const TimeSurface& ts,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params = NormalFlowFilterParams(),
    const std::vector<TrackPrior>* track_priors = nullptr,
    const BackgroundFlowStats* bg_stats = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    const TimeSurface* arr[1] = {&ts};
    return detail::filter_clusters_from_surfaces(result, arr, 1, v_cam, intr, params, track_priors, bg_stats, pool);
}

// Dual-Channel ON/OFF filtr epipolarny Normal Flow Cheirality (łączy czyste statystyki z T_norm^+ i T_norm^-)
inline std::vector<ClusterCheiralityInfo> filter_clusters_normal_flow(
    DetectResult& result,
    const PolarityTimeSurface& pts,
    const Vec3& v_cam,
    const CameraIntrinsics& intr,
    const NormalFlowFilterParams& params = NormalFlowFilterParams(),
    const std::vector<TrackPrior>* track_priors = nullptr,
    const BackgroundFlowStats* bg_stats = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    const TimeSurface* arr[2] = {&pts.on, &pts.off};
    return detail::filter_clusters_from_surfaces(result, arr, 2, v_cam, intr, params, track_priors, bg_stats, pool);
}

// Wspólna naprzemienna estymacja FOE i segmentacja IMO (autorski 2-przebiegowy Pass 2 + Cauchy-IRLS, insp. Hua et al., arXiv:2507.14500)
// z opcjonalnym czasowym wygładzaniem FOE na S^2 (IMU dR + SLERP) oraz Track-Assisted Epipolar Gating (M3 -> M2).
inline FoeEstimate joint_foe_and_filter(
    DetectResult& result,
    const TimeSurface* const* surfaces,
    int n_surfaces,
    const CameraIntrinsics& intr,
    const FoeEstParams& foe_params = FoeEstParams(),
    const NormalFlowFilterParams& nf_params = NormalFlowFilterParams(),
    bool enable_joint_seg = true,
    int joint_min_imo_cells = 120,
    FoeTemporalSmoother* foe_smoother = nullptr,
    double tc = 0.0,
    const double* cal_ts = nullptr,
    const Vec3* cal_w = nullptr,
    size_t n_imu = 0,
    double lag_s = 0.0,
    const std::vector<TrackPrior>* track_priors = nullptr,
    const Mat3* dR_override = nullptr,
    const FoeEstimate* precomputed_foe1 = nullptr,
    const FoePrediction* precomputed_pred = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    int W = 0, H = 0;
    for (int s = 0; s < n_surfaces; ++s) {
        if (surfaces[s] && !surfaces[s]->empty()) {
            W = surfaces[s]->W;
            H = surfaces[s]->H;
            break;
        }
    }
    if (W <= 0 || H <= 0) {
        if (foe_smoother) foe_smoother->reset();
        return FoeEstimate{};
    }

    FoePrediction pred;
    const Vec3* v_prior_ptr = nullptr;
    if (precomputed_pred) {
        pred = *precomputed_pred;
        if (pred.has_pred) v_prior_ptr = &pred.v_pred;
    } else if (foe_smoother) {
        pred = foe_smoother->predict(tc, cal_ts, cal_w, n_imu, lag_s, dR_override);
        if (pred.has_pred) v_prior_ptr = &pred.v_pred;
    }

    // Przebieg 1: estymacja FOE z Cauchy-IRLS (+ seed v_prior) — lub użycie wyniku policzonego wcześniej
    FoeEstimate foe = precomputed_foe1
        ? (*precomputed_foe1)
        : detail::estimate_foe_from_surfaces(
              surfaces, n_surfaces, intr, foe_params, W, H, nullptr, 0, 0, v_prior_ptr, pool
          );

    // Podgląd wygładzonego/podtrzymanego kierunku FOE bez mutacji stanu przed JointSeg
    FoeEstimate foe1_eff = foe_smoother ? foe_smoother->preview(foe, pred) : foe;

    if (!foe1_eff.valid || result.n_clusters == 0) {
        if (foe_smoother) {
            foe_smoother->update(foe, tc, pred, false);
        }
        return foe;
    }

    // Prekalkulacja Sobela 3x3 + Hesjanu RAZ (równolegle na 4 rdzeniach) dla unii klastrów —
    // współdzielona między Pass 1 oraz Pass 2 (JointSeg) oraz eliminująca redundancję nakładających się bboxów.
    thread_local std::vector<detail::NormalFlowCache> g_nf_caches;
    const std::vector<detail::NormalFlowCache>* nf_caches_ptr = nullptr;
    if (nf_params.enabled && foe1_eff.v_dir.norm() >= nf_params.min_speed) {
        detail::build_normal_flow_cache(surfaces, n_surfaces, result, nf_params, g_nf_caches, pool);
        nf_caches_ptr = &g_nf_caches;
    }

    // Wstępna klasyfikacja klastrów (ZERO kopii DetectResult — ewaluacja niemutująca!)
    const BackgroundFlowStats* bg1_ptr = foe1_eff.bg_stats.valid ? &foe1_eff.bg_stats : nullptr;
    bool did_filter1 = false;
    auto info1 = detail::evaluate_clusters_from_surfaces(
        result, surfaces, n_surfaces, foe1_eff.v_dir, intr, nf_params, track_priors, bg1_ptr, pool, nf_caches_ptr, &did_filter1
    );

    // Przebieg 2 (Joint Segmentation): wykluczenie pewnych, NIE-ratowanych klastrów IMO i ponowna estymacja FOE na tle
    if (enable_joint_seg && !result.cell_cluster.empty() && result.grid_w > 0 && result.grid_h > 0) {
        std::vector<uint8_t> conf_cid(result.clusters.size() + 1, 0);
        bool any_conf = false;
        for (const auto& ci : info1) {
            if (ci.is_imo && !ci.track_rescued && ci.n_vectors >= nf_params.strong_min_vectors &&
                (ci.viol_frac >= nf_params.strong_min_viol_frac || ci.mean_dot < nf_params.strong_max_mean_dot)) {
                if (ci.cluster_id > 0 && ci.cluster_id < static_cast<int>(conf_cid.size())) {
                    conf_cid[ci.cluster_id] = 1;
                    any_conf = true;
                }
            }
        }
        if (any_conf) {
            std::vector<uint8_t> excl_grid(result.cell_cluster.size(), 0);
            int excl_cells = 0;
            for (size_t i = 0; i < result.cell_cluster.size(); ++i) {
                int cid = result.cell_cluster[i];
                if (cid > 0 && cid < static_cast<int>(conf_cid.size()) && conf_cid[cid]) {
                    excl_grid[i] = 1;
                    ++excl_cells;
                }
            }
            if (excl_cells >= joint_min_imo_cells) {
                FoeEstimate foe2 = detail::estimate_foe_from_surfaces(
                    surfaces, n_surfaces, intr, foe_params, W, H,
                    excl_grid.data(), result.grid_w, result.grid_h, v_prior_ptr, pool
                );
                if (foe2.valid) {
                    if (foe_smoother) {
                        foe_smoother->update(foe2, tc, pred, false);
                    }
                    const BackgroundFlowStats* bg2_ptr = foe2.bg_stats.valid ? &foe2.bg_stats : nullptr;
                    bool did_filter2 = false;
                    auto info2 = detail::evaluate_clusters_from_surfaces(
                        result, surfaces, n_surfaces, foe2.v_dir, intr, nf_params, track_priors, bg2_ptr, pool, nf_caches_ptr, &did_filter2
                    );
                    if (did_filter2) {
                        detail::apply_cluster_filter_to_result(result, info2);
                    }
                    int n_resc = 0;
                    for (const auto& ci : info2) if (ci.track_rescued) ++n_resc;
                    foe2.n_track_rescued = n_resc;
                    return foe2;
                }
            }
        }
    }

    if (foe_smoother) {
        foe_smoother->update(foe, tc, pred, false);
    }
    if (did_filter1) {
        detail::apply_cluster_filter_to_result(result, info1);
    }
    int n_resc = 0;
    for (const auto& ci : info1) if (ci.track_rescued) ++n_resc;
    foe.n_track_rescued = n_resc;
    return foe;
}

inline FoeEstimate joint_foe_and_filter(
    DetectResult& result,
    const PolarityTimeSurface& pts,
    const CameraIntrinsics& intr,
    const FoeEstParams& foe_params = FoeEstParams(),
    const NormalFlowFilterParams& nf_params = NormalFlowFilterParams(),
    bool enable_joint_seg = true,
    int joint_min_imo_cells = 120,
    FoeTemporalSmoother* foe_smoother = nullptr,
    double tc = 0.0,
    const double* cal_ts = nullptr,
    const Vec3* cal_w = nullptr,
    size_t n_imu = 0,
    double lag_s = 0.0,
    const std::vector<TrackPrior>* track_priors = nullptr,
    const Mat3* dR_override = nullptr,
    const FoeEstimate* precomputed_foe1 = nullptr,
    const FoePrediction* precomputed_pred = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    const TimeSurface* arr[2] = {&pts.on, &pts.off};
    return joint_foe_and_filter(
        result, arr, 2, intr, foe_params, nf_params, enable_joint_seg, joint_min_imo_cells,
        foe_smoother, tc, cal_ts, cal_w, n_imu, lag_s, track_priors, dR_override,
        precomputed_foe1, precomputed_pred, pool
    );
}

inline FoeEstimate joint_foe_and_filter(
    DetectResult& result,
    const TimeSurface& ts,
    const CameraIntrinsics& intr,
    const FoeEstParams& foe_params = FoeEstParams(),
    const NormalFlowFilterParams& nf_params = NormalFlowFilterParams(),
    bool enable_joint_seg = true,
    int joint_min_imo_cells = 120,
    FoeTemporalSmoother* foe_smoother = nullptr,
    double tc = 0.0,
    const double* cal_ts = nullptr,
    const Vec3* cal_w = nullptr,
    size_t n_imu = 0,
    double lag_s = 0.0,
    const std::vector<TrackPrior>* track_priors = nullptr,
    const Mat3* dR_override = nullptr,
    const FoeEstimate* precomputed_foe1 = nullptr,
    const FoePrediction* precomputed_pred = nullptr,
    PersistentThreadPool* pool = nullptr
) {
    const TimeSurface* arr[1] = {&ts};
    return joint_foe_and_filter(
        result, arr, 1, intr, foe_params, nf_params, enable_joint_seg, joint_min_imo_cells,
        foe_smoother, tc, cal_ts, cal_w, n_imu, lag_s, track_priors, dR_override,
        precomputed_foe1, precomputed_pred, pool
    );
}

} // namespace evimo2
