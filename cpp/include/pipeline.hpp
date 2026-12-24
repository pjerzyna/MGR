// pipeline.hpp: Production-ready, zero-dependency streaming ImoPipeline (M1 + M2 + M3) in pure C++17 STL.
// Designed for live MIPI CSI-2 event cameras (e.g. Raspberry Pi 5 + Prophesee GenX320 320x320) + IMU
// as well as zero-copy offline EVIMO2 evaluation (640x480), preserving 100% bit-exact parity.
//
// Example live integration on Raspberry Pi 5 (Prophesee GenX320 over MIPI CSI-2 + IMU thread):
//
//   evimo2::PipelineConfig cfg;
//   std::string err;
//   evimo2::load_sensor_config_json("configs/rpi5_genx320_mipi.json", cfg.sensor, &err);
//   cfg.apply_sensor_defaults();
//   cfg.auto_gyro_bias_online = true;       // Opcjonalna kalibracja biasu IMU z 0.5-1.0 s spoczynku na starcie
//   cfg.auto_gyro_bias_window_s = 0.8;
//   evimo2::ImoPipeline pipe(cfg);
//
//   // From IMU I2C/SPI reader thread (400-1000 Hz):
//   pipe.push_imu(evimo2::ImuSample{t_s, {gx, gy, gz}, {ax, ay, az}});
//
//   // From MIPI CSI-2 CD event callback (e.g. Metavision SDK / V4L2):
//   pipe.push_events(batch.data(), batch.size());
//
//   // From processing loop (or same thread):
//   evimo2::PipelineOutput out;
//   while (pipe.try_pop_window(out)) {
//       for (const auto& tr : out.tracking.tracks) { /* tr.id, tr.x, tr.y, tr.vx, tr.vy */ }
//   }
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "camera.hpp"
#include "calibration.hpp"
#include "config.hpp"
#include "rotcomp.hpp"
#include "detector.hpp"
#include "epipolar.hpp"
#include "tracker.hpp"
#include "hailo_refiner.hpp"

namespace evimo2 {

// Surowe zdarzenie DVS (POD kompatybilne z paczkami MIPI CSI-2 / Metavision SDK EventCD)
struct RawEvent {
    double t = 0.0;        // Monotoniczny czas zdarzenia [s]
    uint16_t x = 0;        // Współrzędna kolumny [0 .. W-1]
    uint16_t y = 0;        // Współrzędna wiersza [0 .. H-1]
    uint8_t p = 1;         // Polaryzacja: 1 = ON, 0 = OFF
};

// Pojedyncza próbka z 6-osiowego IMU (surowy żyroskop + surowy akcelerometr)
struct ImuSample {
    double t = 0.0;        // Monotoniczny czas próbki [s]
    Vec3 gyro;             // Surowa prędkość kątowa [rad/s] w układzie IMU
    Vec3 acc;              // Surowe przyspieszenie liniowe [m/s^2] (do bramki ZUPT)
};

enum class SliceMode {
    Fixed,
    Adaptive
};

// Pełna konfiguracja potoku ImoPipeline (sensor + M1 + M2 + M3 + okienkowanie strumieniowe)
struct PipelineConfig {
    SensorConfig sensor = SensorConfig::evimo2_default();

    // Okienkowanie (Dual-Trigger Adaptive lub Fixed)
    SliceMode slice_mode = SliceMode::Adaptive;
    double window_s = 0.040;
    double step_s = 0.040;
    double dt_min_s = 0.015;
    double dt_max_s = 0.040;
    size_t n_target = 60000;
    size_t n_min = 5000;

    // Tor wspólny i Moduł I
    int blur = 3;
    float tau = 0.3f;
    float support = 1.0f;
    int min_cells = 8;
    bool use_lut = true;
    bool use_polarity = true;
    bool no_comp = false;
    bool use_adaptive_blur = true;
    bool log_contrast = false;
    std::string detector_mode = "residual"; // "residual" (D_pol) lub "iwe_peak" (Ref B)
    float peak_ratio = 1.5f;

    // Synchronizacja czasowa IMU-DVS oraz opcjonalna autokalibracja biasu żyroskopu na starcie robota
    bool auto_lag = true;
    bool auto_lag_online = false;           // Automatyczna kalibracja opóźnienia na starcie strumienia LIVE
    bool auto_lag_async = false;            // True = Auto-Sync w wątku tła bez blokowania try_pop_window() (domyślne w profilu LIVE)
    double auto_lag_warmup_s = 1.0;         // Horyzont bufora przed auto-kalibracją w trybie LIVE [s]
    double auto_lag_blocking_timeout_s = 2.0; // Maks. czas fazy blokującej Auto-Sync przed przejściem na nieblokującą [s]
    double auto_lag_retry_interval_s = 1.0; // Minimalny odstęp ponowienia Auto-Sync po low_excitation [s]
    int auto_lag_max_retries = 3;           // Maks. liczba prób Auto-Sync przy obecnej rotacji przed fallbackiem
    double auto_lag_retry_min_omega = 0.4;  // Min. szczytowa ||omega|| w buforze IMU, aby ponowić Auto-Sync [rad/s]
    double auto_lag_retry_min_alpha = 2.5;  // Min. przyspieszenie kątowe ||d(omega)/dt||, aby ponowić Auto-Sync [rad/s^2]
    double lag_s = LAG_CONST_S;
    bool auto_gyro_bias_online = false;     // Pomiar gyro_bias z początkowego okna spoczynku (0.5-1.0 s, ZERO GT)
    double auto_gyro_bias_window_s = 1.0;   // Czas zbierania próbek spoczynku na starcie [s]
    double auto_gyro_bias_timeout_s = 2.5;  // Maks. czas oczekiwania zdarzeń na start IMU przed odblokowaniem potoku [s]
    bool auto_gyro_bias_flush_events = true;// Czyść stare zdarzenia z fazy statycznego rozruchu po estymacji biasu
    size_t auto_gyro_bias_min_samples = 20; // Minimalna liczba próbek IMU w oknie estymacji biasu
    double auto_gyro_bias_max_gyro_std = 0.03; // Maks. odchylenie std na osi żyroskopu [rad/s] (bramka bezruchu)
    double auto_gyro_bias_max_acc_std = 0.15;  // Maks. odchylenie std ||a|| [m/s^2] (bramka bezruchu)
    double auto_gyro_bias_max_norm = 0.50;     // Limit fizyczny ||bias|| [rad/s] przeciw stałemu obrotowi na starcie

    // Moduł II (FOE S^2 + Normal Flow Cheirality + JointSeg + AdaptNF)
    bool epipolar = true;
    double epipolar_min_speed = 0.05;
    double nf_min_viol_frac = 0.12;
    double nf_max_mean_dot = 0.37;
    double foe_min_median_grad_t = 0.015;   // Bramka obserwowalności W3 (skalowalna per sensor)
    double gate_max_dist_px = 36.0;         // Próg odległości centroidów bramki M3->M2 [px] (VGA: 36, GenX320: 18)
    double gate_cover_dist_px = 48.0;       // Próg pokrycia ścieżki w bramce M3->M2 [px] (VGA: 48, GenX320: 24)
    int irls_iters = 2;
    bool use_joint_seg = true;
    int joint_min_imo_cells = 120;
    bool use_foe_smooth = true;
    bool use_adaptive_nf = true;
    bool use_track_gate = true;

    // Moduł III (DVS-SORT + konsolidacja po M2 + domknięcie po M3)
    bool use_track = true;
    int track_min_hits = 2;
    int track_max_age = 3;
    int track_instant_events = 3500;        // Natychmiastowe potwierdzenie dużych klastrów (VGA: 3500, GenX320: 1200)
    double track_max_dist_px = 48.0;        // Bramka odległości centroidów DVS-SORT [px] (VGA: 48, GenX320: 24)
    double track_noise_scale = 1.0;         // Skala liniowa szumu Kalmana (1.0=VGA, 0.5=GenX320 -> wariancje x0.25)
    bool use_consolidate = true;
    int merge_gap_cells = 2;
    int refine_close = 1;
    bool refine_fill = true;

    // Opcjonalna rafinacja hybrydowa PI-RefineNet na akceleratorze Hailo-8 (libhailort C++)
    std::string hailo_hef_path = "";        // Puste = bazowy tor 0 NN (CPU); ścieżka .hef = aktywuje Hailo-8 między M2 a M3
    float hailo_thr = 0.35f;                // Próg prawdopodobieństwa (strojony wyłącznie na DEV-10 Val: 0.35)

    // Wydajność i bezpieczeństwo pamięci (embedded RPi 5)
    int threads = 2;                        // Liczba wątków puli PersistentThreadPool (1=sekwencyjnie, 4=RPi 5)
    double imu_buffer_horizon_s = 2.5;      // Maksymalny horyzont trzymany w buforze IMU [s]
    double imu_wait_grace_s = 0.050;        // Max oczekiwanie na spóźnione próbki IMU [s] (ochrona przed blokadą)
    size_t event_buffer_max = 500000;       // Twardy limit kolejki zdarzeń przeciw OOM

    // Przepisuje domyślne parametry z sekcji "pipeline" pliku konfiguracyjnego sensora
    void apply_sensor_defaults() {
        lag_s = sensor.imu.nominal_lag_s;
        const auto& d = sensor.pipeline_defaults;
        if (d.has_slice_mode) slice_mode = (d.slice_mode == "adaptive") ? SliceMode::Adaptive : SliceMode::Fixed;
        if (d.has_window_ms) window_s = d.window_ms * 1e-3;
        if (d.has_step_ms) step_s = d.step_ms * 1e-3;
        if (d.has_dt_min_ms) dt_min_s = d.dt_min_ms * 1e-3;
        if (d.has_dt_max_ms) dt_max_s = d.dt_max_ms * 1e-3;
        if (d.has_n_target) n_target = d.n_target;
        if (d.has_n_min) n_min = d.n_min;
        if (d.has_blur) blur = d.blur;
        if (d.has_tau) tau = d.tau;
        if (d.has_support) support = d.support;
        if (d.has_min_cells) min_cells = d.min_cells;
        if (d.has_joint_min_imo_cells) joint_min_imo_cells = d.joint_min_imo_cells;
        if (d.has_foe_min_median_grad_t) foe_min_median_grad_t = d.foe_min_median_grad_t;
        if (d.has_gate_max_dist_px) gate_max_dist_px = d.gate_max_dist_px;
        if (d.has_gate_cover_dist_px) gate_cover_dist_px = d.gate_cover_dist_px;
        if (d.has_track_instant_events) track_instant_events = d.track_instant_events;
        if (d.has_track_max_dist_px) track_max_dist_px = d.track_max_dist_px;
        if (d.has_track_noise_scale) track_noise_scale = d.track_noise_scale;
        if (d.has_merge_gap_cells) merge_gap_cells = d.merge_gap_cells;
        if (d.has_threads) threads = std::max(1, d.threads);
        if (d.has_auto_lag) auto_lag = d.auto_lag;
        if (d.has_auto_lag_online) auto_lag_online = d.auto_lag_online;
        if (d.has_auto_lag_warmup_s) auto_lag_warmup_s = d.auto_lag_warmup_s;
        if (d.has_auto_lag_async) auto_lag_async = d.auto_lag_async;
        if (d.has_auto_gyro_bias_online) auto_gyro_bias_online = d.auto_gyro_bias_online;
        if (d.has_auto_gyro_bias_window_s) auto_gyro_bias_window_s = d.auto_gyro_bias_window_s;
        if (d.has_use_lut) use_lut = d.use_lut;
        if (d.has_use_polarity) use_polarity = d.use_polarity;
        if (d.has_epipolar) epipolar = d.epipolar;
        if (d.has_use_track) use_track = d.use_track;
    }
};

// Telemetria zdrowia strumienia wejściowego i stanu kompensacji (chroni przed cichą degradacją w LIVE)
struct PipelineHealth {
    uint64_t events_dropped = 0;         // Zdarzenia utracone przez przepełnienie event_buffer_max od poprzedniego okna
    uint64_t events_nonmonotonic = 0;    // Zdarzenia spoza porządku monotonicznego w push_events (posortowane / reset)
    uint64_t imu_samples_dropped = 0;    // Próbki IMU spoza ścisłego porządku monotonicznego (t <= prev_t)
    uint64_t windows_skipped_sparse = 0; // Liczba zbyt rzadkich okien (n_slice < n_min) pominiętych przed tym oknem
    double imu_gap_ms = 0.0;             // Maks. luka lub ekstrapolacja IMU w tym oknie [ms]
    bool clock_reset_detected = false;   // Wykryto cofnięcie zegara DVS > 0.5 s w push_events
    bool rot_comp_valid = true;          // False gdy no_comp==false, ale brak IMU lub luka > 50 ms
    bool cmc_valid = true;               // False gdy przerwa między oknami > 0.5 s lub brak ważnej rotacji IMU
    bool gyro_bias_valid = true;         // False gdy auto_gyro_bias_online nie powiodło się (ruch / timeout)
    bool uncalibrated_gyro_bias_warn = false; // True gdy gyro_bias==[0,0,0], no_comp==false i auto_gyro_bias_online==false (N9)
    bool lag_sync_valid = true;          // False gdy auto_lag_online jeszcze czeka lub zwróciło fallback

    bool degraded() const {
        return events_dropped > 0 || events_nonmonotonic > 0 || clock_reset_detected ||
               !rot_comp_valid || !cmc_valid;
    }
};

// Wynik przetworzenia pojedynczego okna czasowego przez ImoPipeline
struct PipelineOutput {
    double tc = 0.0;
    double wlen = 0.0;
    size_t n_events = 0;
    bool triggered_by_count = false;

    DetectResult detect;
    TrackStepResult tracking;
    FoeEstimate foe;
    IweContrastStats iwe_stats;
    PipelineHealth health;

    bool imu_stationary = false;
    bool zupt_visual_override = false; // True = IMU widział spoczynek, ale obraz wykrył translację v=const (W1)
    bool used_short_blur = false;
    bool hailo_used = false;           // True = aktywna rafinacja PI-RefineNet (Hailo-8 .hef lub callback testowy)
    int v1_clusters = 0;
    int merged_fragments = 0;
    size_t imo_event_count = 0;

    // Profilowanie per etap [ms]
    double undist_ms = 0.0;
    double warp_ms = 0.0;
    double detect_ms = 0.0;
    double epipolar_ms = 0.0;
    double hailo_ms = 0.0;
    double track_ms = 0.0;
    double total_ms = 0.0;
};

// Wydzielona klasa strumieniowa i obliczeniowa pełnego potoku M1 + M2 + M3 (czysty C++17 STL).
// Bezpiecznie separuje warstwę pozyskiwania danych (MIPI CSI-2 / plik .npy / ROS2) od algorytmu.
class ImoPipeline {
public:
    explicit ImoPipeline(const PipelineConfig& cfg)
        : cfg_(cfg),
          initial_gyro_bias_(cfg.sensor.imu.gyro_bias),
          lag_s_(cfg.lag_s),
          online_sync_done_(!cfg.auto_lag_online),
          online_bias_done_(!cfg.auto_gyro_bias_online) {
        std::string err;
        if (!cfg_.sensor.validate(&err)) {
            throw std::invalid_argument("ImoPipeline: nieprawidłowa konfiguracja sensora: " + err);
        }

        // Prekomputacja tablicy LUT O(1) dla zadanej rozdzielczości (np. 640x480 lub GenX320 320x320)
        if (cfg_.use_lut && cfg_.sensor.has_intrinsics) {
            lut_.init(cfg_.sensor.intrinsics, cfg_.sensor.width, cfg_.sensor.height, 8);
        }

        // Parametry detektora M1 i trackera M3
        det_params_.blur = cfg_.blur;
        det_params_.tau = cfg_.tau;
        det_params_.support = cfg_.support;
        det_params_.min_cells = cfg_.min_cells;

        TrackerParams tr_p;
        tr_p.min_hits = cfg_.track_min_hits;
        tr_p.max_age = cfg_.track_max_age;
        tr_p.max_dist_px = cfg_.track_max_dist_px;
        tr_p.instant_confirm_events = cfg_.track_instant_events;
        tr_p.apply_pixel_scale(cfg_.track_noise_scale);
        tracker_ = DvsSortTracker(tr_p);

        win_.intr = cfg_.sensor.intrinsics;

        // Trwała pula wątków dla równoległego przetwarzania (undistort, warp, M1, M2 Pass 1/2)
        if (cfg_.threads >= 2) {
            pool_ = std::make_unique<PersistentThreadPool>(cfg_.threads);
        }

        // Opcjonalna inicjalizacja akceleratora Hailo-8 (libhailort C++ InferModel) dla PI-RefineNet
        if (!cfg_.hailo_hef_path.empty()) {
            hailo_refiner_ = std::make_unique<HailoRefiner>();
            std::string herr;
            const int gh = cfg_.sensor.height / CELL_SIZE;
            const int gw = cfg_.sensor.width / CELL_SIZE;
            if (!hailo_refiner_->init(cfg_.hailo_hef_path, gh, gw, &herr)) {
                throw std::runtime_error("ImoPipeline: błąd inicjalizacji Hailo-8: " + herr);
            }
        }
    }

    ~ImoPipeline() {
        join_sync_thread();
    }

    ImoPipeline(const ImoPipeline&) = delete;
    ImoPipeline& operator=(const ImoPipeline&) = delete;

    // -------------------------------------------------------------------------
    // 1. Konfiguracja i stan runtime
    // -------------------------------------------------------------------------
    const PipelineConfig& config() const { return cfg_; }
    int width() const { return cfg_.sensor.width; }
    int height() const { return cfg_.sensor.height; }
    double lag_s() const { return lag_s_.load(std::memory_order_acquire); }
    void set_lag_s(double lag_s) {
        join_sync_thread();
        std::lock_guard<std::mutex> lk(ingest_mu_);
        lag_s_.store(lag_s, std::memory_order_release);
        online_sync_done_ = true;
        online_sync_nonblocking_ = false;
        clear_sync_buffers_locked();
    }
    bool is_auto_lag_done() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return online_sync_done_;
    }
    bool is_auto_lag_nonblocking() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return online_sync_nonblocking_;
    }
    bool is_auto_lag_in_flight() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return online_sync_in_flight_;
    }
    void wait_auto_lag() {
        join_sync_thread();
    }
    int num_threads() const { return pool_ ? pool_->num_threads() : 1; }
    bool is_parallel_m1_m2() const { return pool_ != nullptr; }
    bool is_hailo_enabled() const {
        return (hailo_refiner_ && hailo_refiner_->is_ready()) || static_cast<bool>(custom_refine_cb_);
    }
    const HailoRefiner* hailo_refiner() const { return hailo_refiner_.get(); }
    using RefineCallback = std::function<bool(const std::vector<float>&, int, int, std::vector<float>&)>;
    void set_custom_refine_callback(RefineCallback cb) { custom_refine_cb_ = std::move(cb); }
    const UndistortLUT& lut() const { return lut_; }
    LagSyncResult last_lag_sync() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return last_lag_sync_;
    }
    uint64_t total_events_dropped() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return total_events_dropped_;
    }
    uint64_t total_events_nonmonotonic() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return total_events_nonmonotonic_;
    }
    uint64_t total_imu_samples_dropped() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return total_imu_dropped_;
    }

    Vec3 gyro_bias() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return cfg_.sensor.imu.gyro_bias;
    }

    bool is_gyro_bias_calibrated() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return online_bias_done_;
    }

    GyroBiasEstResult last_gyro_bias_est() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return last_gyro_bias_est_;
    }

    // Ręczne ustawienie biasu żyroskopu w układzie surowego IMU (przeskalowuje już zbuforowane próbki)
    void set_gyro_bias(const Vec3& bias) {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        apply_gyro_bias_locked(bias);
        online_bias_done_ = true;
        clear_bias_init_buffers_locked();
    }

    // Jawna kalibracja biasu żyroskopu z podanego wycinka spoczynku (np. 0.5-1.0 s przed startem robota)
    GyroBiasEstResult calibrate_gyro_bias_static(
        const double* imu_ts,
        const Vec3* raw_gyro,
        const Vec3* raw_acc,
        size_t n_imu,
        const GyroBiasEstParams& params = GyroBiasEstParams{}
    ) {
        GyroBiasEstResult res = estimate_static_gyro_bias(imu_ts, raw_gyro, raw_acc, n_imu, params);
        std::lock_guard<std::mutex> lk(ingest_mu_);
        last_gyro_bias_est_ = res;
        if (res.valid) {
            apply_gyro_bias_locked(res.bias);
            online_bias_done_ = true;
            clear_bias_init_buffers_locked();
        }
        return res;
    }

    // Dostęp bez kopiowania do buforów ostatniego okna (np. dla wizualizacji lub diagnostyki)
    const std::vector<float>& last_xs() const { return xs_; }
    const std::vector<float>& last_ys() const { return ys_; }
    const EventWindow& last_window() const { return win_; }

    // Resetuje stan czasowy (FOE S^2, DVS-SORT oraz bufory strumieniowe) bez przebudowy LUT
    void reset() {
        join_sync_thread();
        std::lock_guard<std::mutex> lk(ingest_mu_);
        ev_buf_.clear();
        slice_ev_.clear();
        imu_t_snap_.clear();
        imu_w_snap_.clear();
        imu_a_snap_.clear();
        imu_ts_.clear();
        imu_cal_w_.clear();
        imu_raw_acc_.clear();
        stream_win_start_set_ = false;
        stream_win_start_t_ = 0.0;
        online_sync_done_ = !cfg_.auto_lag_online;
        online_sync_nonblocking_ = false;
        online_sync_in_flight_ = false;
        online_sync_motion_attempts_ = 0;
        auto_lag_ready_after_t_ = -std::numeric_limits<double>::infinity();
        next_auto_lag_retry_t_ = -std::numeric_limits<double>::infinity();
        clear_sync_buffers_locked();
        online_bias_done_ = !cfg_.auto_gyro_bias_online;
        bias_wait_first_ev_set_ = false;
        bias_wait_first_ev_t_ = 0.0;
        cfg_.sensor.imu.gyro_bias = initial_gyro_bias_;
        lag_s_.store(cfg_.lag_s, std::memory_order_release);
        last_lag_sync_ = LagSyncResult{};
        last_gyro_bias_est_ = GyroBiasEstResult{};
        clear_bias_init_buffers_locked();
        pending_events_dropped_ = 0;
        pending_events_nonmonotonic_ = 0;
        pending_imu_dropped_ = 0;
        pending_windows_skipped_ = 0;
        pending_clock_reset_ = false;
        need_temporal_reset_ = false;
        total_events_dropped_ = 0;
        total_events_nonmonotonic_ = 0;
        total_imu_dropped_ = 0;
        has_last_processed_tc_ = false;
        last_processed_tc_ = 0.0;
        tracker_.reset();
        foe_smoother_.reset();
    }

    // -------------------------------------------------------------------------
    // 2. Interfejs strumieniowy (thread-safe dla osobnych wątków MIPI DVS i IMU)
    // -------------------------------------------------------------------------

    // Dodaje surową próbkę IMU (automatycznie stosuje R_imu2cam i gyro_bias z SensorConfig)
    void push_imu(const ImuSample& sample) {
        push_imu(&sample, 1);
    }

    void push_imu(const ImuSample* samples, size_t count) {
        if (!samples || count == 0) return;
        std::lock_guard<std::mutex> lk(ingest_mu_);
        for (size_t i = 0; i < count; ++i) {
            const auto& s = samples[i];
            if (!imu_ts_.empty() && s.t <= imu_ts_.back()) {
                ++pending_imu_dropped_;
                ++total_imu_dropped_;
                continue; // Ignoruj próbki spoza ścisłego porządku monotonicznego (wsteczne i duplikaty)
            }
            imu_ts_.push_back(s.t);
            imu_cal_w_.push_back(cfg_.sensor.imu.calibrate_gyro(s.gyro));
            imu_raw_acc_.push_back(s.acc);

            if (cfg_.auto_gyro_bias_online && !online_bias_done_) {
                bias_init_ts_.push_back(s.t);
                bias_init_raw_w_.push_back(s.gyro);
                bias_init_raw_acc_.push_back(s.acc);
                if (bias_init_ts_.size() >= cfg_.auto_gyro_bias_min_samples &&
                    (bias_init_ts_.back() - bias_init_ts_.front()) >= cfg_.auto_gyro_bias_window_s) {
                    finalize_online_gyro_bias_locked();
                }
            }
        }
        trim_imu_locked();
    }

    // Wariant dla zewnętrznie skalibrowanego żyroskopu (np. z gotowego modułu VIO)
    void push_imu_calibrated(double t, const Vec3& cal_w, const Vec3& raw_acc) {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        if (!imu_ts_.empty() && t <= imu_ts_.back()) {
            ++pending_imu_dropped_;
            ++total_imu_dropped_;
            return;
        }
        imu_ts_.push_back(t);
        imu_cal_w_.push_back(cal_w);
        imu_raw_acc_.push_back(raw_acc);
        trim_imu_locked();
    }

    // Dodaje paczkę surowych zdarzeń prosto z callbacku MIPI CSI-2 / Metavision SDK
    void push_events(const RawEvent* events, size_t count) {
        if (!events || count == 0) return;
        const uint16_t max_x = static_cast<uint16_t>(cfg_.sensor.width);
        const uint16_t max_y = static_cast<uint16_t>(cfg_.sensor.height);
        const bool inv_pol = cfg_.sensor.invert_polarity;

        // Szybki skan paczki poza blokadą: sprawdzenie monotoniczności wewnętrznej i granic czasowych
        double batch_min_t = std::numeric_limits<double>::infinity();
        double prev_in_t = -std::numeric_limits<double>::infinity();
        uint64_t internal_inversions = 0;
        size_t valid_count = 0;
        for (size_t i = 0; i < count; ++i) {
            const RawEvent& e = events[i];
            if (e.x >= max_x || e.y >= max_y) continue;
            if (valid_count > 0 && e.t < prev_in_t) {
                ++internal_inversions;
            }
            if (e.t < batch_min_t) batch_min_t = e.t;
            prev_in_t = e.t;
            ++valid_count;
        }
        if (valid_count == 0) return;

        std::lock_guard<std::mutex> lk(ingest_mu_);

        // Wykrywanie cofnięcia zegara (clock reset > 0.5 s wstecz) vs drobnego nieuporządkowania paczki
        bool need_sort_ev = (internal_inversions > 0);
        if (internal_inversions > 0) {
            pending_events_nonmonotonic_ += internal_inversions;
            total_events_nonmonotonic_ += internal_inversions;
        }
        if (!ev_buf_.empty()) {
            const double buf_last_t = ev_buf_.back().t;
            if (batch_min_t + 0.5 < buf_last_t) {
                // Cofnięcie zegara kamery > 0.5 s: wyczyść nieaktualny strumień, oznacz w telemetrii health
                ++pending_events_nonmonotonic_;
                ++total_events_nonmonotonic_;
                pending_clock_reset_ = true;
                need_temporal_reset_ = true;
                ev_buf_.clear();
                stream_win_start_set_ = false;
                clear_sync_buffers_locked();
                need_sort_ev = (internal_inversions > 0);
            } else if (batch_min_t < buf_last_t) {
                ++pending_events_nonmonotonic_;
                ++total_events_nonmonotonic_;
                need_sort_ev = true;
            }
        }

        // Twarde ograniczenie pamięci na RPi 5 z jawnym zliczaniem utraconych zdarzeń w telemetrii health.
        // std::deque::erase(begin, begin+k) zwalnia przednie bloki w O(k) BEZ przesuwania (memmove) ogona —
        // eliminuje sztorm LPDDR4X (~4 GB/s) wykryty podczas testu HIL VGA 2T na fizycznym Raspberry Pi 5!
        const size_t avail = ev_buf_.size();
        size_t skip_incoming = 0;
        if (avail + valid_count > cfg_.event_buffer_max) {
            const size_t excess = (avail + valid_count) - cfg_.event_buffer_max;
            const size_t drop_old = std::min(avail, excess);
            if (drop_old > 0) {
                ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(drop_old));
                pending_events_dropped_ += drop_old;
                total_events_dropped_ += drop_old;
                if (!ev_buf_.empty()) {
                    stream_win_start_t_ = ev_buf_.front().t;
                    stream_win_start_set_ = true;
                } else {
                    stream_win_start_set_ = false;
                }
            }
            if (excess > drop_old) {
                skip_incoming = excess - drop_old;
                pending_events_dropped_ += skip_incoming;
                total_events_dropped_ += skip_incoming;
            }
        }

        const bool track_sync = (cfg_.auto_lag_online && !online_sync_done_ && !cfg_.no_comp && online_bias_done_);
        size_t seen_valid = 0;
        bool sync_inserted_out_of_order = false;

        for (size_t i = 0; i < count; ++i) {
            RawEvent e = events[i];
            if (e.x >= max_x || e.y >= max_y) continue;
            if (seen_valid++ < skip_incoming) continue;
            e.p = inv_pol ? (e.p ? 0 : 1) : (e.p ? 1 : 0);
            ev_buf_.push_back(e);

            if (track_sync && e.t >= auto_lag_ready_after_t_) {
                if (!sync_first_ev_set_) {
                    sync_first_ev_t_ = e.t;
                    sync_first_ev_set_ = true;
                }
                if ((sync_ev_seen_++ % sync_ev_stride_) == 0) {
                    if (sync_ev_head_ < sync_ev_buf_.size() && e.t < sync_ev_buf_.back().t) {
                        sync_inserted_out_of_order = true;
                    }
                    sync_ev_buf_.push_back(e);
                }
            }
        }

        if (need_sort_ev && !ev_buf_.empty()) {
            std::stable_sort(
                ev_buf_.begin(),
                ev_buf_.end(),
                [](const RawEvent& a, const RawEvent& b) { return a.t < b.t; }
            );
            if (stream_win_start_set_ && ev_buf_.front().t < stream_win_start_t_) {
                stream_win_start_t_ = ev_buf_.front().t;
            }
        }
        if (track_sync && sync_ev_head_ < sync_ev_buf_.size() && !ev_buf_.empty()) {
            // Zawsze zadbaj, aby najnowszy czas był obecny na końcu sync_ev_buf_ (istotne przy stride > 1)
            const RawEvent& newest_ev = ev_buf_.back();
            if (newest_ev.t >= auto_lag_ready_after_t_ && newest_ev.t > sync_ev_buf_.back().t) {
                sync_ev_buf_.push_back(newest_ev);
            }
            if (sync_inserted_out_of_order || need_sort_ev) {
                std::stable_sort(
                    sync_ev_buf_.begin() + static_cast<std::ptrdiff_t>(sync_ev_head_),
                    sync_ev_buf_.end(),
                    [](const RawEvent& a, const RawEvent& b) { return a.t < b.t; }
                );
            }
            trim_sync_events_locked();
        }
        if (!stream_win_start_set_ && !ev_buf_.empty()) {
            stream_win_start_t_ = ev_buf_.front().t;
            stream_win_start_set_ = true;
        }

        // Timeout dla fazy auto_gyro_bias_online: jeśli IMU nie wystartowało, nie blokuj potoku w nieskończoność!
        if (cfg_.auto_gyro_bias_online && !online_bias_done_ && !cfg_.no_comp && !ev_buf_.empty()) {
            if (!bias_wait_first_ev_set_) {
                bias_wait_first_ev_t_ = ev_buf_.front().t;
                bias_wait_first_ev_set_ = true;
            }
            const double wait_span = ev_buf_.back().t - bias_wait_first_ev_t_;
            const bool buf_pressure = ev_buf_.size() >= (cfg_.event_buffer_max * 3) / 4;
            if (wait_span >= cfg_.auto_gyro_bias_timeout_s || buf_pressure) {
                if (bias_init_ts_.size() >= cfg_.auto_gyro_bias_min_samples) {
                    finalize_online_gyro_bias_locked();
                } else {
                    last_gyro_bias_est_ = GyroBiasEstResult{};
                    last_gyro_bias_est_.valid = false;
                    last_gyro_bias_est_.reason = "imu_timeout";
                    online_bias_done_ = true;
                    clear_bias_init_buffers_locked();
                    auto_lag_ready_after_t_ = ev_buf_.front().t;
                }
            }
        }
    }

    void push_event(const RawEvent& ev) {
        push_events(&ev, 1);
    }

    // Rozmiar aktualnie zbuforowanych zdarzeń i próbek IMU (diagnostyka telemetryczna)
    size_t buffered_events() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return ev_buf_.size();
    }

    size_t buffered_imu() const {
        std::lock_guard<std::mutex> lk(ingest_mu_);
        return imu_ts_.size();
    }

    // Uruchamia Auto-Sync MAP-CMax na dowolnym źródle danych (np. mmap offline lub bufor startowy)
    template <typename GetTime, typename GetX, typename GetY, typename GetP>
    LagSyncResult run_auto_sync(size_t total_events,
                                GetTime get_time, GetX get_x, GetY get_y, GetP get_p,
                                const double* cal_ts, const Vec3* cal_w, size_t n_imu,
                                bool mark_done = true) {
        LagSyncParams sp;
        sp.use_polarity = cfg_.use_polarity;
        sp.prior_lag_s = cfg_.sensor.imu.nominal_lag_s;
        sp.W = cfg_.sensor.width;
        sp.H = cfg_.sensor.height;
        // Skalowanie progu liczby zdarzeń Auto-Sync z powierzchnią matrycy (VGA 640x480 -> dokładnie 4000; GenX320 320x320 -> ~1333)
        const double area_ratio = (static_cast<double>(sp.W) * static_cast<double>(sp.H)) / (640.0 * 480.0);
        if (area_ratio < 0.99) {
            sp.min_events_per_win = std::max<size_t>(1000, static_cast<size_t>(std::llround(4000.0 * area_ratio)));
        }

        LagSyncResult sr = estimate_imu_lag(
            total_events, get_time, get_x, get_y, get_p,
            cal_ts, cal_w, n_imu,
            cfg_.sensor.intrinsics,
            (cfg_.use_lut && !lut_.empty()) ? &lut_ : nullptr,
            sp
        );
        {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            last_lag_sync_ = sr;
            lag_s_.store(sr.lag_s, std::memory_order_release);
            if (mark_done) {
                online_sync_done_ = true;
                online_sync_nonblocking_ = false;
                clear_sync_buffers_locked();
            }
        }
        return sr;
    }

    // Uruchamia Auto-Sync MAP-CMax na aktualnie zgromadzonych buforach strumieniowych (np. rozruch RPi 5)
    LagSyncResult run_auto_sync_from_buffers(
        double min_event_t = -std::numeric_limits<double>::infinity(),
        bool mark_done = true
    ) {
        std::vector<RawEvent> ev_snap;
        std::vector<double> imu_t_snap;
        std::vector<Vec3> imu_w_snap;
        {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            snapshot_sync_buffers_locked(min_event_t, ev_snap, imu_t_snap, imu_w_snap);
        }
        return run_auto_sync(
            ev_snap.size(),
            [&](size_t i) { return ev_snap[i].t; },
            [&](size_t i) { return static_cast<float>(ev_snap[i].x); },
            [&](size_t i) { return static_cast<float>(ev_snap[i].y); },
            [&](size_t i) { return ev_snap[i].p; },
            imu_t_snap.data(), imu_w_snap.data(), imu_t_snap.size(),
            mark_done
        );
    }

    // Próbuje pobrać i przetworzyć jedno gotowe okno ze strumienia (Dual-Trigger Adaptive lub Fixed).
    // Zwraca true, jeśli okno było gotowe i zostało przetworzone; false gdy trzeba poczekać na więcej danych.
    bool try_pop_window(PipelineOutput& out) {
        double t_start_win = 0.0;
        double t_end_win = 0.0;
        bool triggered_by_count = false;
        PipelineHealth pending_health;

        // Zbierz zakończony wątek Auto-Sync w tle (jeśli działał w trybie auto_lag_async)
        reap_finished_sync_thread();

        // Obsłuż ewentualny reset stanu czasowego po cofnięciu zegara DVS w push_events()
        {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            if (need_temporal_reset_) {
                need_temporal_reset_ = false;
                has_last_processed_tc_ = false;
                tracker_.reset();
                foe_smoother_.reset();
            }
        }

        // Opcjonalna jednorazowa autokalibracja biasu żyroskopu z początkowego okna spoczynku (0.5-1.0 s)
        if (cfg_.auto_gyro_bias_online && !cfg_.no_comp) {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            if (!online_bias_done_) {
                return false;
            }
        }

        // Opcjonalna jednorazowa auto-kalibracja opóźnienia na starcie strumienia LIVE (K1 + W2).
        // - Decymacja w sync_ev_buf_ gwarantuje pełny horyzont czasowy nawet przy > 1 Mev/s (brak zawieszenia K1).
        // - Timeout fazy blokującej + limit wypełnienia bufora chronią przed zawieszeniem przy braku IMU.
        // - W trybie auto_lag_async obliczenia wykonuje osobny wątek tła bez blokowania try_pop_window().
        // - Ponowienie po low_excitation wymaga przyspieszenia kątowego ||d(omega)/dt|| >= auto_lag_retry_min_alpha.
        if (cfg_.auto_lag_online && !cfg_.no_comp) {
            bool trigger_sync = false;
            bool blocking_wait = false;
            double t_now_ev = 0.0;
            std::vector<RawEvent> sync_ev_snap;
            std::vector<double> sync_imu_t_snap;
            std::vector<Vec3> sync_imu_w_snap;

            const double area_ratio =
                (static_cast<double>(cfg_.sensor.width) * static_cast<double>(cfg_.sensor.height)) / (640.0 * 480.0);
            const size_t min_sync_ev = (area_ratio < 0.99)
                ? std::max<size_t>(1000, static_cast<size_t>(std::llround(4000.0 * area_ratio)))
                : 4000;

            {
                std::lock_guard<std::mutex> lk(ingest_mu_);
                if (!online_sync_done_ && !online_sync_in_flight_) {
                    const double min_sync_t = auto_lag_ready_after_t_;
                    blocking_wait = !online_sync_nonblocking_;
                    const bool use_sync_buf = (sync_ev_head_ < sync_ev_buf_.size());

                    const double t_latest_any = !ev_buf_.empty()
                        ? ev_buf_.back().t
                        : (use_sync_buf ? sync_ev_buf_.back().t : 0.0);
                    const bool blocking_timed_out =
                        blocking_wait &&
                        ((sync_first_ev_set_ && (t_latest_any - sync_first_ev_t_) >= cfg_.auto_lag_blocking_timeout_s) ||
                         (ev_buf_.size() >= (cfg_.event_buffer_max * 3) / 4));

                    auto check_sync_ready = [&](auto it_begin, auto it_end) {
                        if (it_begin == it_end) return;
                        auto it_start = std::lower_bound(
                            it_begin, it_end, min_sync_t,
                            [](const RawEvent& e, double val) { return e.t < val; }
                        );
                        const size_t avail_sync = static_cast<size_t>(std::distance(it_start, it_end));
                        if (avail_sync >= min_sync_ev) {
                            auto it_last = it_end;
                            --it_last;
                            t_now_ev = it_last->t;
                            const double span = t_now_ev - it_start->t;
                            if (!online_sync_nonblocking_) {
                                if (span >= cfg_.auto_lag_warmup_s || blocking_timed_out) {
                                    trigger_sync = true;
                                }
                            } else if (t_now_ev >= next_auto_lag_retry_t_ &&
                                       span >= std::min(0.4, cfg_.auto_lag_warmup_s)) {
                                if (has_imu_angular_excitation_locked(
                                        it_start->t,
                                        cfg_.auto_lag_retry_min_omega,
                                        cfg_.auto_lag_retry_min_alpha)) {
                                    trigger_sync = true;
                                }
                            }
                        }
                    };
                    if (imu_ts_.size() >= 20) {
                        if (use_sync_buf) {
                            check_sync_ready(
                                sync_ev_buf_.begin() + static_cast<std::ptrdiff_t>(sync_ev_head_),
                                sync_ev_buf_.end()
                            );
                        } else if (!ev_buf_.empty()) {
                            check_sync_ready(ev_buf_.begin(), ev_buf_.end());
                        }
                    }

                    if (trigger_sync) {
                        snapshot_sync_buffers_locked(min_sync_t, sync_ev_snap, sync_imu_t_snap, sync_imu_w_snap);
                        if (cfg_.auto_lag_async) {
                            online_sync_in_flight_ = true;
                            online_sync_nonblocking_ = true;
                            blocking_wait = false;
                        }
                    } else if (blocking_timed_out) {
                        // Bezpiecznik K1: brak IMU lub zbyt mało zdarzeń po upływie timeoutu -> przejdź na nieblokujący
                        online_sync_nonblocking_ = true;
                        blocking_wait = false;
                        next_auto_lag_retry_t_ = t_latest_any + cfg_.auto_lag_retry_interval_s;
                    }
                }
            }

            if (trigger_sync) {
                if (cfg_.auto_lag_async) {
                    launch_async_sync_thread(
                        std::move(sync_ev_snap),
                        std::move(sync_imu_t_snap),
                        std::move(sync_imu_w_snap),
                        t_now_ev
                    );
                } else {
                    LagSyncResult sr = compute_lag_sync_on_snapshot(sync_ev_snap, sync_imu_t_snap, sync_imu_w_snap);
                    std::lock_guard<std::mutex> lk(ingest_mu_);
                    apply_sync_result_locked(sr, t_now_ev);
                }
            } else if (blocking_wait) {
                return false;
            }
        }

        // Krok 1: Krótka sekcja krytyczna — wyznaczenie granic gotowego okna i skopiowanie wycinka
        for (;;) {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            if (ev_buf_.empty()) return false;
            if (!stream_win_start_set_) {
                stream_win_start_t_ = ev_buf_.front().t;
                stream_win_start_set_ = true;
            }

            const size_t total_avail = ev_buf_.size();
            const double t_newest_ev = ev_buf_.back().t;
            t_start_win = stream_win_start_t_;

            size_t slice_end_idx = 0;
            bool ready = false;

            if (cfg_.slice_mode == SliceMode::Adaptive) {
                // Online'owy Dual-Trigger identyczny z generate_adaptive_windows():
                //   Trigger A (Count):  N >= n_target oraz dt >= dt_min
                //   Trigger B (Timeout): dt >= dt_max
                const double t_min_end = t_start_win + cfg_.dt_min_s;
                const double t_max_end = t_start_win + cfg_.dt_max_s;

                size_t idx_dt_min = find_ev_lower_locked(t_min_end);
                size_t idx_dt_max = find_ev_lower_locked(t_max_end);
                size_t idx_count  = std::min(total_avail, cfg_.n_target);

                // Czy n_target został osiągnięty przed t_max_end?
                if (total_avail >= cfg_.n_target && ev_buf_[idx_count - 1].t <= t_max_end) {
                    if (ev_buf_[idx_count - 1].t >= t_min_end) {
                        slice_end_idx = idx_count;
                        t_end_win = ev_buf_[idx_count - 1].t;
                        triggered_by_count = true;
                        ready = true;
                    } else if (t_newest_ev >= t_min_end) {
                        slice_end_idx = idx_dt_min;
                        t_end_win = t_min_end;
                        triggered_by_count = true;
                        ready = true;
                    }
                } else if (t_newest_ev >= t_max_end) {
                    slice_end_idx = idx_dt_max;
                    t_end_win = t_max_end;
                    triggered_by_count = false;
                    ready = true;
                }
            } else {
                // Okno stałe [t_start_win, t_start_win + window_s] z przesunięciem step_s
                t_end_win = t_start_win + cfg_.window_s;
                if (t_newest_ev >= t_end_win) {
                    slice_end_idx = find_ev_lower_locked(t_end_win);
                    triggered_by_count = false;
                    ready = true;
                }
            }

            if (!ready) return false;

            // Sprawdź, czy próbki IMU pokrywają koniec okna (rotcomp.hpp próbkuje IMU w chwili t_ev + cur_lag!).
            // max(t_end_win, t_end_win + cur_lag) zapewnia interpolację dla cur_lag > 0 bez dokładania zbędnej latencji dla cur_lag <= 0.
            const double cur_lag = lag_s_.load(std::memory_order_acquire);
            if (!cfg_.no_comp && !imu_ts_.empty()) {
                double need_imu_t = std::max(t_end_win, t_end_win + cur_lag);
                if (imu_ts_.back() < need_imu_t && (t_newest_ev - t_end_win) < cfg_.imu_wait_grace_s) {
                    return false; // Poczekaj jeszcze chwilę na paczkę IMU z magistrali I2C/SPI
                }
            }

            const size_t n_slice = slice_end_idx;

            // Zbyt rzadkie okno (< n_min): zlicz w telemetrii, przesuń początek i sprawdź, czy kolejne okno jest już gotowe
            if (n_slice < cfg_.n_min) {
                ++pending_windows_skipped_;
                if (cfg_.slice_mode == SliceMode::Adaptive) {
                    ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(slice_end_idx));
                    stream_win_start_t_ = !ev_buf_.empty() ? std::max(t_end_win, ev_buf_.front().t) : t_end_win;
                } else {
                    stream_win_start_t_ = t_start_win + cfg_.step_s;
                    const size_t drop_n = find_ev_lower_locked(stream_win_start_t_);
                    ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(drop_n));
                }
                continue;
            }

            // Skopiuj wycinek zdarzeń i lokalny fragment bufora IMU [t_start - 0.15s, t_end + 0.15s]
            // do reużywalnych buforów członkowskich (zero per-oknowych mmap/munmap i page-faultów!).
            slice_ev_.assign(
                ev_buf_.begin(),
                ev_buf_.begin() + static_cast<std::ptrdiff_t>(slice_end_idx)
            );

            if (!imu_ts_.empty()) {
                double imu_lo = t_start_win - std::abs(cur_lag) - 0.15;
                double imu_hi = t_end_win + std::abs(cur_lag) + 0.15;
                auto it0 = std::lower_bound(imu_ts_.begin(), imu_ts_.end(), imu_lo);
                if (it0 != imu_ts_.begin()) --it0;
                auto it1 = std::upper_bound(imu_ts_.begin(), imu_ts_.end(), imu_hi);
                if (it1 != imu_ts_.end()) ++it1;
                size_t k0 = static_cast<size_t>(std::distance(imu_ts_.begin(), it0));
                size_t k1 = static_cast<size_t>(std::distance(imu_ts_.begin(), it1));
                imu_t_snap_.assign(imu_ts_.begin() + static_cast<std::ptrdiff_t>(k0),
                                   imu_ts_.begin() + static_cast<std::ptrdiff_t>(k1));
                imu_w_snap_.assign(imu_cal_w_.begin() + static_cast<std::ptrdiff_t>(k0),
                                   imu_cal_w_.begin() + static_cast<std::ptrdiff_t>(k1));
                imu_a_snap_.assign(imu_raw_acc_.begin() + static_cast<std::ptrdiff_t>(k0),
                                   imu_raw_acc_.begin() + static_cast<std::ptrdiff_t>(k1));
            } else {
                imu_t_snap_.clear();
                imu_w_snap_.clear();
                imu_a_snap_.clear();
            }

            // Pobierz i wyzeruj liczniki zdarzeń zdrowia nagromadzone przed tym oknem
            pending_health.events_dropped = pending_events_dropped_;
            pending_health.events_nonmonotonic = pending_events_nonmonotonic_;
            pending_health.imu_samples_dropped = pending_imu_dropped_;
            pending_health.windows_skipped_sparse = pending_windows_skipped_;
            pending_health.clock_reset_detected = pending_clock_reset_;
            pending_events_dropped_ = 0;
            pending_events_nonmonotonic_ = 0;
            pending_imu_dropped_ = 0;
            pending_windows_skipped_ = 0;
            pending_clock_reset_ = false;

            // Przesuń początek kolejki std::deque w O(k) BEZ memmove ogona
            if (cfg_.slice_mode == SliceMode::Adaptive) {
                ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(slice_end_idx));
                stream_win_start_t_ = t_end_win;
            } else {
                stream_win_start_t_ = t_start_win + cfg_.step_s;
                const size_t drop_n = find_ev_lower_locked(stream_win_start_t_);
                ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(drop_n));
            }
            break;
        }

        // Krok 2: Przetwarzanie pełnego potoku M1 + M2 + M3 poza sekcją krytyczną!
        const double wlen = std::max(t_end_win - t_start_win, 1e-6);
        const double tc = 0.5 * (t_start_win + t_end_win);
        out = process_raw_slice(
            slice_ev_.size(),
            [&](size_t i) { return slice_ev_[i].t; },
            [&](size_t i) { return static_cast<float>(slice_ev_[i].x); },
            [&](size_t i) { return static_cast<float>(slice_ev_[i].y); },
            [&](size_t i) { return slice_ev_[i].p; },
            t_start_win, tc, wlen, triggered_by_count,
            imu_t_snap_.data(), imu_w_snap_.data(), imu_a_snap_.data(), imu_t_snap_.size(),
            nullptr
        );
        out.health.events_dropped = pending_health.events_dropped;
        out.health.events_nonmonotonic = pending_health.events_nonmonotonic;
        out.health.imu_samples_dropped = pending_health.imu_samples_dropped;
        out.health.windows_skipped_sparse = pending_health.windows_skipped_sparse;
        out.health.clock_reset_detected = pending_health.clock_reset_detected;
        return true;
    }

    // Przetwarza wszystkie gotowe okna ze strumienia, wywołując callback(const PipelineOutput&)
    template <typename Callback>
    size_t process_available(Callback&& on_output) {
        size_t count = 0;
        PipelineOutput out;
        while (try_pop_window(out)) {
            on_output(out);
            ++count;
        }
        return count;
    }

    // -------------------------------------------------------------------------
    // 3. Bezpośrednie przetwarzanie okna zero-copy (wspólne jądro dla LIVE i offline mmap!)
    // -------------------------------------------------------------------------
    template <typename GetTime, typename GetX, typename GetY, typename GetP>
    PipelineOutput process_raw_slice(
        size_t n,
        GetTime get_time, GetX get_x, GetY get_y, GetP get_p,
        double t_start_win, double tc, double win_wlen, bool triggered_by_count,
        const double* imu_ts, const Vec3* cal_w, const Vec3* raw_acc, size_t n_imu,
        const Vec3* vcam_override = nullptr
    ) {
        using Clock = std::chrono::high_resolution_clock;
        const int W = cfg_.sensor.width;
        const int H = cfg_.sensor.height;
        const CameraIntrinsics& intr = cfg_.sensor.intrinsics;

        PipelineOutput out;
        out.tc = tc;
        out.wlen = win_wlen;
        out.n_events = n;
        out.triggered_by_count = triggered_by_count;
        if (n == 0) return out;

        PersistentThreadPool* pool_ptr = pool_.get();

        // 1. Undistort + przygotowanie okna (równoległe na puli wątków, zero realokacji buforów)
        auto t0 = Clock::now();
        win_.tc = tc;
        win_.wlen = win_wlen;
        win_.intr = intr;
        win_.events.resize(n);
        te_.resize(n);
        pol_.resize(n);

        if (cfg_.use_lut && !lut_.empty()) {
            auto run_undist_lut = [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    float x = get_x(i);
                    float y = get_y(i);
                    double t_val = get_time(i);
                    uint8_t p_val = get_p(i);
                    win_.events[i].t = t_val;
                    win_.events[i].px = x;
                    win_.events[i].py = y;
                    win_.events[i].bearing = lut_.lookup(static_cast<int>(x), static_cast<int>(y));
                    win_.events[i].p = p_val;
                    te_[i] = t_val;
                    pol_[i] = p_val;
                }
            };
            if (pool_ptr && n >= 4096) pool_ptr->parallel_for(n, run_undist_lut);
            else run_undist_lut(0, n);
        } else {
            auto run_undist_iter = [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    float x = get_x(i);
                    float y = get_y(i);
                    double t_val = get_time(i);
                    uint8_t p_val = get_p(i);
                    double bx = 0.0, by = 0.0;
                    undistort_point(x, y, intr, bx, by, 8);
                    win_.events[i].t = t_val;
                    win_.events[i].px = x;
                    win_.events[i].py = y;
                    win_.events[i].bearing = Vec3{bx, by, 1.0};
                    win_.events[i].p = p_val;
                    te_[i] = t_val;
                    pol_[i] = p_val;
                }
            };
            if (pool_ptr && n >= 1024) pool_ptr->parallel_for(n, run_undist_iter);
            else run_undist_iter(0, n);
        }

        int nst = std::max(2, static_cast<int>(std::round(win_wlen / 0.001)));
        win_.grid.resize(static_cast<size_t>(nst) + 1);
        double dt_step = win_wlen / static_cast<double>(nst);
        for (int k = 0; k <= nst; ++k) {
            win_.grid[static_cast<size_t>(k)] = t_start_win + k * dt_step;
        }
        win_.kref = nst / 2;

        auto t1 = Clock::now();

        // 2. Warp SO(3) (równoległe na puli wątków, fuzja z całkowaniem IMU, bez alokacji tablicy macierzy M(n_ev))
        xs_.resize(n);
        ys_.resize(n);
        const double cur_lag = lag_s_.load(std::memory_order_acquire);

        // Telemetria zdrowia IMU / kompensacji rotacji (K3: brak cichej degradacji przy dziurze lub braku IMU)
        if (cfg_.no_comp) {
            out.health.rot_comp_valid = false;
            out.health.cmc_valid = false;
            out.health.imu_gap_ms = 0.0;
        } else if (n_imu == 0 || !imu_ts || !cal_w) {
            out.health.rot_comp_valid = false;
            out.health.cmc_valid = false;
            out.health.imu_gap_ms = std::max(win_wlen * 1000.0, 1000.0);
        } else {
            const double need_lo = t_start_win + cur_lag;
            const double need_hi = t_start_win + win_wlen + cur_lag;
            double max_gap_s = std::max(0.0, imu_ts[0] - need_lo);
            max_gap_s = std::max(max_gap_s, std::max(0.0, need_hi - imu_ts[n_imu - 1]));
            for (size_t i = 1; i < n_imu; ++i) {
                if (imu_ts[i] >= need_lo && imu_ts[i - 1] <= need_hi) {
                    max_gap_s = std::max(max_gap_s, imu_ts[i] - imu_ts[i - 1]);
                }
            }
            out.health.imu_gap_ms = max_gap_s * 1000.0;
            out.health.rot_comp_valid = (n_imu >= 2) && (out.health.imu_gap_ms <= 50.0);
            const double dt_prev = has_last_processed_tc_ ? (tc - last_processed_tc_) : 0.0;
            out.health.cmc_valid = out.health.rot_comp_valid &&
                                   (!has_last_processed_tc_ || (dt_prev > 0.0 && dt_prev <= 0.5));
        }
        has_last_processed_tc_ = true;
        last_processed_tc_ = tc;
        {
            std::lock_guard<std::mutex> lk(ingest_mu_);
            out.health.gyro_bias_valid = !cfg_.auto_gyro_bias_online || last_gyro_bias_est_.valid;
            out.health.uncalibrated_gyro_bias_warn =
                (!cfg_.no_comp && !cfg_.auto_gyro_bias_online && cfg_.sensor.imu.gyro_bias.norm() < 1e-12);
            out.health.lag_sync_valid = !cfg_.auto_lag_online || last_lag_sync_.valid;
        }

        double effective_lag = (cfg_.no_comp || n_imu == 0)
                                   ? std::numeric_limits<double>::quiet_NaN()
                                   : cur_lag;
        warp(win_, imu_ts, cal_w, n_imu, effective_lag, xs_.data(), ys_.data(), pool_ptr);

        auto t2 = Clock::now();

        // 3a. Moduł I: Mapa niespójności D_pol (4-kanałowy równoległy scatter + 2x box_blur + CCL)
        DetectParams win_det_params = det_params_;
        if (cfg_.use_adaptive_blur) {
            win_det_params.blur = adaptive_blur_radius(det_params_.blur, win_wlen);
        }
        out.used_short_blur = (win_det_params.blur < det_params_.blur);

        const double* sm_imu_ts = cfg_.no_comp ? nullptr : imu_ts;
        const Vec3* sm_cal_w = cfg_.no_comp ? nullptr : cal_w;
        const size_t sm_n_imu = cfg_.no_comp ? 0 : n_imu;

        const bool use_hailo = (hailo_refiner_ && hailo_refiner_->is_ready()) || static_cast<bool>(custom_refine_cb_);

        if (cfg_.detector_mode == "iwe_peak") {
            out.detect = detect_imo_iwe_peak(xs_.data(), ys_.data(), n, win_det_params, cfg_.peak_ratio, W, H);
            if (use_hailo) {
                hailo_buf_.D_map.clear();
                hailo_buf_.S_map.clear();
                hailo_buf_.s_mean = 0.0f;
            }
        } else {
            hailo_buf_.s_mean = 0.0f;
            out.detect = detect_imo(
                xs_.data(), ys_.data(), te_.data(), n, tc, win_det_params,
                nullptr, nullptr,
                W, H,
                cfg_.use_polarity ? pol_.data() : nullptr,
                pool_ptr,
                use_hailo ? &hailo_buf_.D_map : nullptr,
                use_hailo ? &hailo_buf_.S_map : nullptr,
                use_hailo ? &hailo_buf_.s_mean : nullptr
            );
        }
        auto t2_det_end = Clock::now();
        out.v1_clusters = out.detect.n_clusters;
        if (use_hailo) {
            snapshot_m1_candidate_mask(out.detect, W / CELL_SIZE, H / CELL_SIZE, hailo_buf_.m1_cand_mask);
        }

        // 3b. Moduł II: Filtr epipolarny FOE (Normal Flow Cheirality — równoległe SAE, S^2 scan, IRLS i klastry)
        PolarityTimeSurface par_pts;
        TimeSurface par_ts;
        double d_epi = 0.0;
        if (cfg_.epipolar) {
            auto t_epi_0 = Clock::now();
            FoeEstParams foe_params;
            foe_params.irls_iters = cfg_.irls_iters;
            foe_params.min_median_grad_t = cfg_.foe_min_median_grad_t;

            NormalFlowFilterParams nf_params;
            nf_params.min_speed = cfg_.epipolar_min_speed;
            nf_params.min_viol_frac = cfg_.nf_min_viol_frac;
            nf_params.max_mean_dot = cfg_.nf_max_mean_dot;
            nf_params.gate_max_dist_px = cfg_.gate_max_dist_px;
            nf_params.gate_cover_dist_px = cfg_.gate_cover_dist_px;
            nf_params.adaptive_thresholds = cfg_.use_adaptive_nf;
            nf_params.enabled = true;

            // Pętla zwrotna Moduł III -> Moduł II: niemutująca predykcja potwierdzonych ścieżek
            std::vector<TrackPrior> track_priors;
            const std::vector<TrackPrior>* priors_ptr = nullptr;
            if (cfg_.use_track && cfg_.use_track_gate) {
                track_priors = tracker_.predict_confirmed_priors(
                    tc, &intr, sm_imu_ts, sm_cal_w, sm_n_imu, cur_lag
                );
                if (!track_priors.empty()) {
                    priors_ptr = &track_priors;
                }
            }

            if (vcam_override != nullptr) {
                // Tryb Oracle / ręczne v_cam
                if (vcam_override->norm() >= cfg_.epipolar_min_speed) {
                    std::vector<ClusterCheiralityInfo> cinfo;
                    if (cfg_.use_polarity) {
                        par_pts = build_polarity_time_surfaces(
                            xs_.data(), ys_.data(), te_.data(), pol_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                        );
                        cinfo = filter_clusters_normal_flow(
                            out.detect, par_pts, *vcam_override, intr, nf_params, priors_ptr, nullptr, pool_ptr
                        );
                    } else {
                        par_ts = build_time_surface(
                            xs_.data(), ys_.data(), te_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                        );
                        cinfo = filter_clusters_normal_flow(
                            out.detect, par_ts, *vcam_override, intr, nf_params, priors_ptr, nullptr, pool_ptr
                        );
                    }
                    out.foe.valid = true;
                    out.foe.v_dir = (*vcam_override) / vcam_override->norm();
                    for (const auto& ci : cinfo) {
                        if (ci.track_rescued) ++out.foe.n_track_rescued;
                    }
                }
            } else {
                // Tryb autonomiczny (100% parytetu bitowego między 1T / 2T / 4T)
                bool imu_stat = (n_imu > 0 && raw_acc != nullptr)
                                    ? imu_is_stationary(imu_ts, cal_w, raw_acc, n_imu, tc)
                                    : false;
                FoePrediction par_pred;
                if (cfg_.use_foe_smooth) {
                    par_pred = foe_smoother_.predict(tc, sm_imu_ts, sm_cal_w, sm_n_imu, cur_lag);
                }
                const Vec3* vp = par_pred.has_pred ? &par_pred.v_pred : nullptr;

                FoeEstimate par_foe1;
                if (cfg_.use_polarity) {
                    par_pts = build_polarity_time_surfaces(
                        xs_.data(), ys_.data(), te_.data(), pol_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                    );
                    if (!par_pts.empty()) {
                        par_foe1 = estimate_foe_normal_flow(
                            par_pts, intr, foe_params, nullptr, 0, 0, vp, pool_ptr
                        );
                    }
                } else {
                    par_ts = build_time_surface(
                        xs_.data(), ys_.data(), te_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                    );
                    if (!par_ts.empty()) {
                        par_foe1 = estimate_foe_normal_flow(
                            par_ts, intr, foe_params, nullptr, 0, 0, vp, pool_ptr
                        );
                    }
                }

                // Hybrydowa bramka Visual-Inertial ZUPT (naprawa luki W1: stała prędkość translacji v=const)
                const bool par_zupt_override = imu_stat && visual_motion_overrides_zupt(par_foe1);
                const bool par_stationary = imu_stat && !par_zupt_override;

                out.imu_stationary = par_stationary;
                out.zupt_visual_override = par_zupt_override;
                if (!par_stationary) {
                    FoeTemporalSmoother* sm_ptr = cfg_.use_foe_smooth ? &foe_smoother_ : nullptr;
                    const FoePrediction* pred_ptr = cfg_.use_foe_smooth ? &par_pred : nullptr;

                    if (cfg_.use_polarity) {
                        if (!par_pts.empty()) {
                            out.foe = joint_foe_and_filter(
                                out.detect, par_pts, intr, foe_params, nf_params,
                                cfg_.use_joint_seg, cfg_.joint_min_imo_cells,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, cur_lag, priors_ptr,
                                nullptr, &par_foe1, pred_ptr, pool_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    } else {
                        if (!par_ts.empty()) {
                            out.foe = joint_foe_and_filter(
                                out.detect, par_ts, intr, foe_params, nf_params,
                                cfg_.use_joint_seg, cfg_.joint_min_imo_cells,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, cur_lag, priors_ptr,
                                nullptr, &par_foe1, pred_ptr, pool_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    }
                } else if (cfg_.use_foe_smooth) {
                    foe_smoother_.reset();
                }
            }
            auto t_epi_1 = Clock::now();
            d_epi = std::chrono::duration<double, std::milli>(t_epi_1 - t_epi_0).count();
        }

        // 3c. Opcjonalny etap hybrydowy Hailo-8 (PI-RefineNet .hef): 10-ch tensor -> PCIe DMA NPU -> maska dla M3
        double d_hailo = 0.0;
        if (use_hailo) {
            auto t_h0 = Clock::now();
            if (cfg_.use_polarity && par_pts.empty()) {
                par_pts = build_polarity_time_surfaces(
                    xs_.data(), ys_.data(), te_.data(), pol_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                );
            } else if (!cfg_.use_polarity && par_ts.empty()) {
                par_ts = build_time_surface(
                    xs_.data(), ys_.data(), te_.data(), n, tc, win_wlen, 2, W, H, pool_ptr
                );
            }
            const int gw = W / CELL_SIZE;
            const int gh = H / CELL_SIZE;
            bool ok_inf = false;
            if (custom_refine_cb_) {
                build_refine_features_nhwc(
                    xs_.data(), ys_.data(), te_.data(), n, tc,
                    hailo_buf_.D_map, hailo_buf_.S_map, hailo_buf_.m1_cand_mask,
                    out.detect, out.foe, out.imu_stationary,
                    cfg_.use_polarity ? &par_pts : nullptr,
                    cfg_.use_polarity ? nullptr : &par_ts,
                    intr, W, H, hailo_buf_,
                    0.0125f, 0.65f, -0.05, pool_ptr
                );
                ok_inf = custom_refine_cb_(hailo_buf_.feat_nhwc, gh, gw, hailo_buf_.prob_map);
            } else if (hailo_refiner_ && hailo_refiner_->is_ready()) {
                // Zero-copy: 4T fuzja 10-ch cech + kwantyzacja UINT8 wprost do 16 KB-wyrównanego bufora DMA PCIe
                build_refine_features_direct_u8(
                    xs_.data(), ys_.data(), te_.data(), n, tc,
                    hailo_buf_.D_map, hailo_buf_.S_map, hailo_buf_.m1_cand_mask,
                    out.detect, out.foe, out.imu_stationary,
                    cfg_.use_polarity ? &par_pts : nullptr,
                    cfg_.use_polarity ? nullptr : &par_ts,
                    intr, W, H, hailo_buf_,
                    hailo_refiner_->input_u8_data(),
                    hailo_refiner_->in_scale(),
                    hailo_refiner_->in_zp(),
                    0.0125f, 0.65f, -0.05, pool_ptr
                );
                ok_inf = hailo_refiner_->run_prequantized(hailo_buf_.prob_map);
            }
            if (ok_inf && hailo_buf_.prob_map.size() == static_cast<size_t>(gw) * static_cast<size_t>(gh)) {
                apply_prob_map_to_detect_result(
                    hailo_buf_.prob_map.data(), gw, gh,
                    cfg_.hailo_thr, cfg_.min_cells,
                    xs_.data(), ys_.data(), n, W, H,
                    hailo_buf_, out.detect
                );
                out.hailo_used = true;
            }
            auto t_h1 = Clock::now();
            d_hailo = std::chrono::duration<double, std::milli>(t_h1 - t_h0).count();
        }

        // 4a. Konsolidacja fragmentów klastrów PO Module II (przed trackerem M3; zero dodanych komórek;
        // pomijana w trybie PI-RefineNet, bo UNet produkuje już spójną, skonsolidowaną maskę)
        double d_merge = 0.0;
        if (!out.hailo_used && cfg_.use_consolidate && (cfg_.epipolar || cfg_.use_track) && cfg_.merge_gap_cells > 0) {
            auto t_m0 = Clock::now();
            int before_merge = out.detect.n_clusters;
            consolidate_imo_clusters(out.detect, xs_.data(), ys_.data(), n, cfg_.merge_gap_cells, W, H);
            if (before_merge > out.detect.n_clusters) {
                out.merged_fragments = before_merge - out.detect.n_clusters;
            }
            auto t_m1 = Clock::now();
            d_merge = std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
        }

        // 4b. Moduł III: Lekki tracker międzyklatkowy DVS-SORT (6-stanowy Kalman + Węgierski + IMU-CMC)
        double d_track = 0.0;
        if (cfg_.use_track) {
            auto t_tr_0 = Clock::now();
            out.tracking = tracker_.filter_detect_result(
                out.detect, xs_.data(), ys_.data(), n, tc, &intr,
                sm_imu_ts, sm_cal_w, sm_n_imu, cur_lag
            );
            // 4c. Domknięcie morfologiczne + wypełnienie dziur WYŁĄCZNIE dla potwierdzonych ścieżek M3
            // (pomijane w trybie PI-RefineNet — zgodność 1:1 z eval_hybrid_end2end.py)
            if (!out.hailo_used && cfg_.use_consolidate && (cfg_.refine_close > 0 || cfg_.refine_fill)) {
                refine_confirmed_mask(out.detect, xs_.data(), ys_.data(), n, cfg_.refine_close, cfg_.refine_fill, W, H);
            }
            auto t_tr_1 = Clock::now();
            d_track = d_merge + std::chrono::duration<double, std::milli>(t_tr_1 - t_tr_0).count();
        } else {
            d_epi += d_merge;
        }

        auto t_win_end = Clock::now();
        out.undist_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.warp_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        out.detect_ms   = std::chrono::duration<double, std::milli>(t2_det_end - t2).count();
        out.epipolar_ms = d_epi;
        out.hailo_ms    = d_hailo;
        out.track_ms    = d_track;
        out.total_ms    = std::chrono::duration<double, std::milli>(t_win_end - t0).count();

        if (cfg_.log_contrast) {
            out.iwe_stats = iwe_contrast_stats(xs_.data(), ys_.data(), n, W, H);
        }

        size_t imo_cnt = 0;
        for (bool b : out.detect.is_imo) imo_cnt += b;
        out.imo_event_count = imo_cnt;
        return out;
    }

private:
    size_t find_ev_lower_locked(double t_target) const {
        auto it = std::lower_bound(
            ev_buf_.begin(),
            ev_buf_.end(),
            t_target,
            [](const RawEvent& e, double val) { return e.t < val; }
        );
        return static_cast<size_t>(std::distance(ev_buf_.begin(), it));
    }

    void trim_imu_locked() {
        if (imu_ts_.size() < 64) return;
        double cutoff = imu_ts_.back() - cfg_.imu_buffer_horizon_s;
        if (imu_ts_.front() >= cutoff) return;
        auto it = std::lower_bound(imu_ts_.begin(), imu_ts_.end(), cutoff);
        size_t drop = static_cast<size_t>(std::distance(imu_ts_.begin(), it));
        if (drop >= 64) {
            imu_ts_.erase(imu_ts_.begin(), imu_ts_.begin() + static_cast<std::ptrdiff_t>(drop));
            imu_cal_w_.erase(imu_cal_w_.begin(), imu_cal_w_.begin() + static_cast<std::ptrdiff_t>(drop));
            imu_raw_acc_.erase(imu_raw_acc_.begin(), imu_raw_acc_.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }

    void apply_gyro_bias_locked(const Vec3& new_bias) {
        const Vec3 old_bias = cfg_.sensor.imu.gyro_bias;
        const Vec3 delta_cal = cfg_.sensor.imu.R_imu2cam * (new_bias - old_bias);
        cfg_.sensor.imu.gyro_bias = new_bias;
        for (auto& w : imu_cal_w_) {
            w = w - delta_cal;
        }
    }

    void clear_bias_init_buffers_locked() {
        bias_init_ts_.clear();
        bias_init_raw_w_.clear();
        bias_init_raw_acc_.clear();
        bias_init_ts_.shrink_to_fit();
        bias_init_raw_w_.shrink_to_fit();
        bias_init_raw_acc_.shrink_to_fit();
    }

    void clear_sync_buffers_locked() {
        sync_ev_buf_.clear();
        sync_ev_buf_.shrink_to_fit();
        sync_ev_head_ = 0;
        sync_ev_stride_ = 1;
        sync_ev_seen_ = 0;
        sync_first_ev_set_ = false;
        sync_first_ev_t_ = 0.0;
    }

    // Naprawa K1: ogranicza pamięć bufora synchronizacji przez równomierną decymację 2x zamiast obcinania głowy.
    // Gwarantuje zachowanie pełnego horyzontu czasowego (warmup + 0.25 s) nawet przy > 1-10 Mev/s!
    void trim_sync_events_locked() {
        if (sync_ev_head_ >= sync_ev_buf_.size()) {
            sync_ev_buf_.clear();
            sync_ev_head_ = 0;
            return;
        }
        const double horizon = std::max(1.2, cfg_.auto_lag_warmup_s + 0.25);
        const double cutoff = sync_ev_buf_.back().t - horizon;
        if (sync_ev_buf_[sync_ev_head_].t < cutoff) {
            auto it = std::lower_bound(
                sync_ev_buf_.begin() + static_cast<std::ptrdiff_t>(sync_ev_head_),
                sync_ev_buf_.end(),
                cutoff,
                [](const RawEvent& e, double val) { return e.t < val; }
            );
            sync_ev_head_ = static_cast<size_t>(std::distance(sync_ev_buf_.begin(), it));
        }
        if (sync_ev_head_ >= 32768 || sync_ev_head_ * 2 >= sync_ev_buf_.size()) {
            sync_ev_buf_.erase(sync_ev_buf_.begin(), sync_ev_buf_.begin() + static_cast<std::ptrdiff_t>(sync_ev_head_));
            sync_ev_head_ = 0;
        }

        // Dynamiczny limit liczby zdarzeń (>= 240k przy 1.25 s -> po decymacji 2x nadal >= 120k = ~5.8k / 60 ms > 4000!)
        const size_t max_sync_ev = std::clamp<size_t>(
            static_cast<size_t>(std::ceil(horizon * 200000.0)),
            static_cast<size_t>(240000),
            static_cast<size_t>(600000)
        );
        size_t active = sync_ev_buf_.size() - sync_ev_head_;
        while (active > max_sync_ev) {
            // Równomierne przerzedzenie 2x in-place z zachowaniem pierwszego i ostatniego znacznika czasu!
            size_t dst = 0;
            const size_t last_idx = sync_ev_buf_.size() - 1;
            for (size_t src = sync_ev_head_; src <= last_idx; src += 2) {
                sync_ev_buf_[dst++] = sync_ev_buf_[src];
            }
            if (((last_idx - sync_ev_head_) & 1u) != 0u) {
                sync_ev_buf_[dst++] = sync_ev_buf_[last_idx];
            }
            sync_ev_buf_.resize(dst);
            sync_ev_head_ = 0;
            sync_ev_stride_ = std::min<size_t>(sync_ev_stride_ * 2, 64);
            active = sync_ev_buf_.size();
        }
    }

    // Kopiuje migawkę bufora synchronizacji i IMU pod blokadą (wspólne dla ścieżki sync i async)
    void snapshot_sync_buffers_locked(double min_event_t,
                                      std::vector<RawEvent>& ev_snap,
                                      std::vector<double>& imu_t_snap,
                                      std::vector<Vec3>& imu_w_snap) const {
        if (sync_ev_head_ < sync_ev_buf_.size()) {
            auto it = std::lower_bound(
                sync_ev_buf_.begin() + static_cast<std::ptrdiff_t>(sync_ev_head_),
                sync_ev_buf_.end(),
                min_event_t,
                [](const RawEvent& e, double val) { return e.t < val; }
            );
            ev_snap.assign(it, sync_ev_buf_.end());
        } else if (!ev_buf_.empty()) {
            size_t start_idx = find_ev_lower_locked(min_event_t);
            if (start_idx < ev_buf_.size()) {
                ev_snap.assign(ev_buf_.begin() + static_cast<std::ptrdiff_t>(start_idx), ev_buf_.end());
            }
        }
        imu_t_snap = imu_ts_;
        imu_w_snap = imu_cal_w_;
    }

    // Naprawa W2: wyzwalacz ponowienia Auto-Sync sprawdza zarówno ||omega||, jak i przyspieszenie kątowe ||d(omega)/dt||
    bool has_imu_angular_excitation_locked(double t_lo, double min_omega, double min_alpha) const {
        if (imu_ts_.size() < 4) return false;
        auto it0 = std::lower_bound(imu_ts_.begin(), imu_ts_.end(), t_lo);
        size_t i0 = static_cast<size_t>(std::distance(imu_ts_.begin(), it0));
        if (i0 + 2 >= imu_ts_.size()) return false;

        double max_w = 0.0;
        double max_alpha = 0.0;
        size_t j = i0;
        for (size_t i = i0; i < imu_ts_.size(); ++i) {
            max_w = std::max(max_w, imu_cal_w_[i].norm());
            // Różnica na oknie ~20 ms (zgodna z informacją Fishera w estimate_imu_lag, odporna na szum 1 ms)
            while (j < i && (imu_ts_[i] - imu_ts_[j]) > 0.025) {
                ++j;
            }
            const double dt = imu_ts_[i] - imu_ts_[j];
            if (dt >= 0.010 && dt <= 0.050) {
                const double alpha = (imu_cal_w_[i] - imu_cal_w_[j]).norm() / dt;
                if (alpha > max_alpha) max_alpha = alpha;
            }
        }
        return (max_w >= min_omega) && (max_alpha >= min_alpha);
    }

    LagSyncResult compute_lag_sync_on_snapshot(const std::vector<RawEvent>& ev_snap,
                                               const std::vector<double>& imu_t_snap,
                                               const std::vector<Vec3>& imu_w_snap) const {
        LagSyncParams sp;
        sp.use_polarity = cfg_.use_polarity;
        sp.prior_lag_s = cfg_.sensor.imu.nominal_lag_s;
        sp.W = cfg_.sensor.width;
        sp.H = cfg_.sensor.height;
        const double area_ratio = (static_cast<double>(sp.W) * static_cast<double>(sp.H)) / (640.0 * 480.0);
        if (area_ratio < 0.99) {
            sp.min_events_per_win = std::max<size_t>(1000, static_cast<size_t>(std::llround(4000.0 * area_ratio)));
        }
        return estimate_imu_lag(
            ev_snap.size(),
            [&](size_t i) { return ev_snap[i].t; },
            [&](size_t i) { return static_cast<float>(ev_snap[i].x); },
            [&](size_t i) { return static_cast<float>(ev_snap[i].y); },
            [&](size_t i) { return ev_snap[i].p; },
            imu_t_snap.data(), imu_w_snap.data(), imu_t_snap.size(),
            cfg_.sensor.intrinsics,
            (cfg_.use_lut && !lut_.empty()) ? &lut_ : nullptr,
            sp
        );
    }

    void apply_sync_result_locked(const LagSyncResult& sr, double t_now_ev) {
        last_lag_sync_ = sr;
        lag_s_.store(sr.lag_s, std::memory_order_release);
        online_sync_in_flight_ = false;
        if (sr.valid) {
            online_sync_done_ = true;
            online_sync_nonblocking_ = false;
            clear_sync_buffers_locked();
        } else if (sr.reason == "low_excitation") {
            online_sync_done_ = false;
            online_sync_nonblocking_ = true;
            next_auto_lag_retry_t_ = t_now_ev + cfg_.auto_lag_retry_interval_s;
        } else {
            ++online_sync_motion_attempts_;
            if (online_sync_motion_attempts_ >= std::max(1, cfg_.auto_lag_max_retries)) {
                online_sync_done_ = true;
                online_sync_nonblocking_ = false;
                clear_sync_buffers_locked();
            } else {
                online_sync_done_ = false;
                online_sync_nonblocking_ = true;
                next_auto_lag_retry_t_ = t_now_ev + cfg_.auto_lag_retry_interval_s;
            }
        }
    }

    void reap_finished_sync_thread() {
        std::lock_guard<std::mutex> slk(sync_thread_mu_);
        if (sync_thread_.joinable() && sync_thread_done_.load(std::memory_order_acquire)) {
            sync_thread_.join();
        }
    }

    void join_sync_thread() {
        std::lock_guard<std::mutex> slk(sync_thread_mu_);
        if (sync_thread_.joinable()) {
            sync_thread_.join();
        }
    }

    void launch_async_sync_thread(std::vector<RawEvent> ev_snap,
                                  std::vector<double> imu_t_snap,
                                  std::vector<Vec3> imu_w_snap,
                                  double t_now_ev) {
        std::lock_guard<std::mutex> slk(sync_thread_mu_);
        if (sync_thread_.joinable()) {
            sync_thread_.join();
        }
        sync_thread_done_.store(false, std::memory_order_release);
        sync_thread_ = std::thread(
            [this, ev_s = std::move(ev_snap), it_s = std::move(imu_t_snap), iw_s = std::move(imu_w_snap), t_now_ev]() {
                LagSyncResult sr = compute_lag_sync_on_snapshot(ev_s, it_s, iw_s);
                {
                    std::lock_guard<std::mutex> lk(ingest_mu_);
                    apply_sync_result_locked(sr, t_now_ev);
                }
                sync_thread_done_.store(true, std::memory_order_release);
            }
        );
    }

    void finalize_online_gyro_bias_locked() {
        const double t_bias_end = bias_init_ts_.empty() ? 0.0 : bias_init_ts_.back();
        GyroBiasEstParams bp;
        bp.window_s = cfg_.auto_gyro_bias_window_s;
        bp.min_samples = cfg_.auto_gyro_bias_min_samples;
        bp.max_gyro_std = cfg_.auto_gyro_bias_max_gyro_std;
        bp.max_acc_std = cfg_.auto_gyro_bias_max_acc_std;
        bp.max_bias_norm = cfg_.auto_gyro_bias_max_norm;
        bp.check_acc = true;

        last_gyro_bias_est_ = estimate_static_gyro_bias(
            bias_init_ts_.data(),
            bias_init_raw_w_.data(),
            bias_init_raw_acc_.data(),
            bias_init_ts_.size(),
            bp
        );
        if (last_gyro_bias_est_.valid) {
            apply_gyro_bias_locked(last_gyro_bias_est_.bias);
        }
        // Zawsze zamykamy fazę startową po upływie okna, aby ruch przy rozruchu nigdy nie zablokował potoku
        online_bias_done_ = true;
        clear_bias_init_buffers_locked();
        // Zapobiegaj kolizji z auto_lag_online: okno rozgrzewki Auto-Sync zaczyna się dopiero PO estymacji biasu
        auto_lag_ready_after_t_ = t_bias_end;
        clear_sync_buffers_locked();
        // Oczyść stary backlog zdarzeń z fazy statycznego rozruchu (t < t_bias_end), aby nie przetwarzać starego ogona
        if (cfg_.auto_gyro_bias_flush_events && !ev_buf_.empty()) {
            size_t new_head = find_ev_lower_locked(t_bias_end);
            if (new_head > 0) {
                ev_buf_.erase(ev_buf_.begin(), ev_buf_.begin() + static_cast<std::ptrdiff_t>(new_head));
                if (!ev_buf_.empty()) {
                    stream_win_start_t_ = ev_buf_.front().t;
                    stream_win_start_set_ = true;
                } else {
                    stream_win_start_set_ = false;
                }
            }
        }
        // Jeśli zostały już świeże zdarzenia >= t_bias_end i włączono auto_lag_online, przenieś je do sync_ev_buf_
        if (cfg_.auto_lag_online && !online_sync_done_ && !cfg_.no_comp && !ev_buf_.empty()) {
            size_t start_sync = find_ev_lower_locked(auto_lag_ready_after_t_);
            if (start_sync < ev_buf_.size()) {
                sync_ev_buf_.assign(ev_buf_.begin() + static_cast<std::ptrdiff_t>(start_sync), ev_buf_.end());
                sync_ev_head_ = 0;
                sync_first_ev_t_ = sync_ev_buf_.front().t;
                sync_first_ev_set_ = true;
                trim_sync_events_locked();
            }
        }
    }

    PipelineConfig cfg_;
    Vec3 initial_gyro_bias_{0.0, 0.0, 0.0};
    std::atomic<double> lag_s_{LAG_CONST_S};
    bool online_sync_done_ = true;
    bool online_sync_nonblocking_ = false;
    bool online_sync_in_flight_ = false;
    int online_sync_motion_attempts_ = 0;
    double auto_lag_ready_after_t_ = -std::numeric_limits<double>::infinity();
    double next_auto_lag_retry_t_ = -std::numeric_limits<double>::infinity();
    bool online_bias_done_ = true;
    bool bias_wait_first_ev_set_ = false;
    double bias_wait_first_ev_t_ = 0.0;
    LagSyncResult last_lag_sync_;
    GyroBiasEstResult last_gyro_bias_est_;

    UndistortLUT lut_;
    DetectParams det_params_;
    DvsSortTracker tracker_;
    FoeTemporalSmoother foe_smoother_;
    std::unique_ptr<PersistentThreadPool> pool_;
    std::unique_ptr<HailoRefiner> hailo_refiner_;
    HailoRefineBuffers hailo_buf_;
    RefineCallback custom_refine_cb_;

    // Wątek tła dla nieblokującego Auto-Sync MAP-CMax (W2)
    std::mutex sync_thread_mu_;
    std::thread sync_thread_;
    std::atomic<bool> sync_thread_done_{true};

    // Bufory wielokrotnego użytku (zero alokacji sterty per okno w pętli głównej)
    EventWindow win_;
    std::vector<float> xs_, ys_;
    std::vector<double> te_;
    std::vector<uint8_t> pol_;
    std::vector<RawEvent> slice_ev_;
    std::vector<double> imu_t_snap_;
    std::vector<Vec3> imu_w_snap_;
    std::vector<Vec3> imu_a_snap_;
    bool has_last_processed_tc_ = false;
    double last_processed_tc_ = 0.0;

    // Wątkowo bezpieczne kolejki wejściowe dla trybu strumieniowego LIVE (MIPI DVS + IMU)
    mutable std::mutex ingest_mu_;
    std::deque<RawEvent> ev_buf_;
    std::vector<RawEvent> sync_ev_buf_;
    size_t sync_ev_head_ = 0;
    size_t sync_ev_stride_ = 1;
    size_t sync_ev_seen_ = 0;
    bool sync_first_ev_set_ = false;
    double sync_first_ev_t_ = 0.0;
    std::vector<double> imu_ts_;
    std::vector<Vec3> imu_cal_w_;
    std::vector<Vec3> imu_raw_acc_;
    std::vector<double> bias_init_ts_;
    std::vector<Vec3> bias_init_raw_w_;
    std::vector<Vec3> bias_init_raw_acc_;
    bool stream_win_start_set_ = false;
    double stream_win_start_t_ = 0.0;

    // Liczniki telemetrii zdrowia (K3)
    uint64_t pending_events_dropped_ = 0;
    uint64_t pending_events_nonmonotonic_ = 0;
    uint64_t pending_imu_dropped_ = 0;
    uint64_t pending_windows_skipped_ = 0;
    bool pending_clock_reset_ = false;
    bool need_temporal_reset_ = false;
    uint64_t total_events_dropped_ = 0;
    uint64_t total_events_nonmonotonic_ = 0;
    uint64_t total_imu_dropped_ = 0;
};

} // namespace evimo2
