// imo_detect: Standalone C++17 CLI & benchmark wrapper over evimo2::ImoPipeline (M1 + M2 + M3, ZERO GT)
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <cstdlib>
#include <cmath>

#include "pipeline.hpp"
#include "viz.hpp"
#include "npy.hpp"

using namespace evimo2;

struct AppArgs {
    std::string seq_dir;
    std::string config_path = "";        // Opcjonalny plik JSON z kalibracją sensora (np. configs/rpi5_genx320_mipi.json)
    int width_override = 0;              // Opcjonalne nadpisanie szerokości matrycy (0 = z konfiguracji / 640)
    int height_override = 0;             // Opcjonalne nadpisanie wysokości matrycy (0 = z konfiguracji / 480)

    double window_ms = 40.0;
    double step_ms = 40.0;
    int max_windows = 40;
    int blur = 3;
    float tau = 0.5f;
    float support = 1.0f;
    int min_cells = 8;
    double lag_ms = LAG_CONST_S * 1e3;
    bool lag_ms_explicit = false;
    bool auto_lag = true;                // Automatyczna synchronizacja czasowa IMU-DVS (CMax, ZERO GT)
    std::string out_dir = "";
    std::string json_path = "";
    int warmup = 0;
    bool use_lut = true;                 // Prekomputowana tablica LUT dla O(1) undistort (Raspberry Pi 5)
    bool use_polarity = true;            // Dwukanałowe przetwarzanie polaryzacji ON/OFF
    bool no_comp = false;                // Tryb referencyjny bez kompensacji rotacji (R(t) = I)
    bool log_contrast = false;           // Opcjonalne diagnostyczne liczenie statystyk IWE (wyłączone w runtime)
    int threads = 2;                     // Liczba wątków roboczych (2 = równoległe M1 || M2 Pass 1 pod ARM)
    std::string detector_mode = "residual"; // "residual" (Moduł I: D_pol) lub "iwe_peak" (Ref B: pik IWE)
    float peak_ratio = 1.5f;             // Mnożnik progu piku IWE dla trybu "iwe_peak"

    // Okienkowanie adaptacyjne hybrydowe (Bounded Adaptive Windowing - Gallego 2022, Gehrig 2020)
    std::string slice_mode = "fixed";    // "fixed" (domyślny czasowy), "adaptive" (Dual-Trigger)
    double dt_min_ms = 15.0;             // [ms] minimalny czas trwania okna (max ~67 FPS; optimum Pareto)
    double dt_max_ms = 40.0;             // [ms] maksymalny czas trwania okna (timeout min 25 FPS)
    size_t n_target = 60000;             // docelowa liczba zdarzeń w oknie
    size_t n_min = 5000;                 // minimalna liczba zdarzeń w oknie

    // Filtr epipolarny FOE (Moduł II: Normal Flow Cheirality — Fermüller & Aloimonos IJCV 1995; Ren ECCV 2024; insp. Hua arXiv:2507.14500)
    bool epipolar = false;
    std::string foe_source = "events";   // "events" (autonomiczny SOTA bez Vicona!) lub "oracle" (GT upper bound)
    double epipolar_min_speed = 0.05;    // [m/s] (dla trybu oracle)
    double nf_min_viol_frac = 0.12;      // Min. odsetek naruszeń cheiralności (n . u_epi < -0.05) -> IMO
    double nf_max_mean_dot = 0.37;       // Max średni iloczyn n . u_epi dla IMO (tło ma E=2/pi ≈ 0.637)
    double foe_min_median_grad_t = 0.015;// Min. mediana ||grad T_norm|| (bramka obserwowalności W3)
    double gate_max_dist_px = 36.0;      // Próg odległości centroidów bramki M3->M2 [px]
    double gate_cover_dist_px = 48.0;    // Próg pokrycia ścieżki w bramce M3->M2 [px]
    int irls_iters = 2;                  // Liczba iteracji Cauchy-IRLS w estymacji FOE (0 = 1-pass)
    bool use_joint_seg = true;           // Naprzemienny 2. przebieg Joint Segmentation (wykluczanie potwierdzonych IMO)
    int joint_min_imo_cells = 120;       // Próg aktywacji 2. przebiegu Joint Segmentation [komórki 4x4]
    bool use_foe_smooth = true;          // Czasowe wygładzanie FOE na sferze S^2 (SLERP + IMU dR)
    bool use_track_gate = true;          // Pętla zwrotna Moduł III -> Moduł II (Track-Assisted Epipolar Gating)
    bool use_adaptive_nf = true;         // Statystycznie adaptacyjne progi + strefa niepewności wokół FOE
    bool use_adaptive_blur = true;       // Adaptacyjny promień rozmycia dla krótkich okien (<25 ms: r=2)
    bool use_consolidate = true;         // Konsolidacja fragmentów po M2 (merge_gap) + domknięcie/fill po M3
    int merge_gap_cells = 2;             // Promień dylatacji łączenia fragmentów IMO po M2 [komórki 4x4]
    int refine_close = 1;                // Promień domknięcia morfologicznego potwierdzonych masek po M3
    bool refine_fill = true;             // Wypełnianie dziur wewnątrz potwierdzonych masek po M3
    bool has_vcam_override = false;
    Vec3 vcam_override{0.0, 0.0, 0.0};

    // Moduł III: Lekki tracker międzyklatkowy DVS-SORT (6-stanowy Kalman + Węgierski + IMU-CMC)
    bool use_track = false;
    int track_min_hits = 2;
    int track_max_age = 3;
    int track_instant_events = 3500;
    double track_max_dist_px = 48.0;
    double track_noise_scale = 1.0;

    // Opcjonalna rafinacja PI-RefineNet na akceleratorze Hailo-8 (libhailort C++)
    std::string hailo_hef_path = "";
    float hailo_thr = 0.35f;

    // Tryb ewaluacji strumieniowej N8 (ImoPipeline push_imu + push_events co 2 ms + online Auto-Sync)
    std::string stream_eval_path = "";
    bool auto_bias_online = false;

    // Wizualizacja (natywny zapis PPM + bezstratny PNG w czystym C++17 STL, zero std::system)
    std::string viz_dir = "";
    std::string viz_mode = "both";       // "both", "sensor", "warped"
    std::string viz_theme = "dark";      // "dark", "light"
    std::string viz_color = "unified";   // "unified" (jednolity wyrazisty kolor IMO), "clusters"
    std::string viz_boxes = "major";     // "major" (tylko duże obiekty), "none" (czysta maska), "all"
    int viz_min_box_events = 2500;       // Min. liczba zdarzeń w klastrze, by narysować ramkę
    int viz_max_boxes = 5;               // Maks. liczba rysowanych ramek w trybie major
    int viz_stride = 1;
    bool viz_only_imo = false;
    bool png = true;
};

static void apply_sensor_defaults_to_args(const SensorConfig& scfg, AppArgs& a) {
    a.lag_ms = scfg.imu.nominal_lag_s * 1e3;
    const auto& d = scfg.pipeline_defaults;
    if (d.has_slice_mode) a.slice_mode = d.slice_mode;
    if (d.has_window_ms) a.window_ms = d.window_ms;
    if (d.has_step_ms) a.step_ms = d.step_ms;
    if (d.has_dt_min_ms) a.dt_min_ms = d.dt_min_ms;
    if (d.has_dt_max_ms) a.dt_max_ms = d.dt_max_ms;
    if (d.has_n_target) a.n_target = d.n_target;
    if (d.has_n_min) a.n_min = d.n_min;
    if (d.has_blur) a.blur = d.blur;
    if (d.has_tau) a.tau = d.tau;
    if (d.has_support) a.support = d.support;
    if (d.has_min_cells) a.min_cells = d.min_cells;
    if (d.has_joint_min_imo_cells) a.joint_min_imo_cells = d.joint_min_imo_cells;
    if (d.has_foe_min_median_grad_t) a.foe_min_median_grad_t = d.foe_min_median_grad_t;
    if (d.has_gate_max_dist_px) a.gate_max_dist_px = d.gate_max_dist_px;
    if (d.has_gate_cover_dist_px) a.gate_cover_dist_px = d.gate_cover_dist_px;
    if (d.has_track_instant_events) a.track_instant_events = d.track_instant_events;
    if (d.has_track_max_dist_px) a.track_max_dist_px = d.track_max_dist_px;
    if (d.has_track_noise_scale) a.track_noise_scale = d.track_noise_scale;
    if (d.has_merge_gap_cells) a.merge_gap_cells = d.merge_gap_cells;
    if (d.has_threads) a.threads = std::max(1, d.threads);
    if (d.has_auto_lag) a.auto_lag = d.auto_lag;
    if (d.has_use_lut) a.use_lut = d.use_lut;
    if (d.has_use_polarity) a.use_polarity = d.use_polarity;
    if (d.has_epipolar) a.epipolar = d.epipolar;
    if (d.has_use_track) a.use_track = d.use_track;
}

static bool parse_args(int argc, char** argv, AppArgs& a, SensorConfig& sensor_cfg, std::string& err_msg) {
    if (argc < 2) return false;
    a.seq_dir = argv[1];

    // Przebieg 1: jeśli podano --config, najpierw wczytaj konfigurację sensora jako bazę (flagi CLI ją nadpiszą)
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            a.config_path = argv[i + 1];
        }
    }
    if (!a.config_path.empty()) {
        if (!load_sensor_config_json(a.config_path, sensor_cfg, &err_msg)) {
            return false;
        }
        apply_sensor_defaults_to_args(sensor_cfg, a);
    }

    // Przebieg 2: parsowanie flag CLI (zawsze mają pierwszeństwo nad domyślnymi z --config)
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&](int k) { return i + k < argc; };
        if (s == "--config" && need(1)) { ++i; }
        else if (s == "--width" && need(1)) a.width_override = std::atoi(argv[++i]);
        else if (s == "--height" && need(1)) a.height_override = std::atoi(argv[++i]);
        else if (s == "--window-ms" && need(1)) a.window_ms = std::atof(argv[++i]);
        else if (s == "--step-ms" && need(1)) a.step_ms = std::atof(argv[++i]);
        else if (s == "--max-windows" && need(1)) a.max_windows = std::atoi(argv[++i]);
        else if (s == "--blur" && need(1)) a.blur = std::atoi(argv[++i]);
        else if (s == "--tau" && need(1)) a.tau = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--support" && need(1)) a.support = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--min-cells" && need(1)) a.min_cells = std::atoi(argv[++i]);
        else if (s == "--lag-ms" && need(1)) { a.lag_ms = std::atof(argv[++i]); a.auto_lag = false; a.lag_ms_explicit = true; }
        else if (s == "--auto-lag") a.auto_lag = true;
        else if (s == "--no-auto-lag") a.auto_lag = false;
        else if (s == "--json" && need(1)) a.json_path = argv[++i];
        else if (s == "--warmup" && need(1)) a.warmup = std::atoi(argv[++i]);
        else if (s == "--out" && need(1)) a.out_dir = argv[++i];
        else if (s == "--epipolar") a.epipolar = true;
        else if (s == "--no-epipolar") a.epipolar = false;
        else if (s == "--foe-source" && need(1)) a.foe_source = argv[++i];
        else if (s == "--nf-viol-frac" && need(1)) a.nf_min_viol_frac = std::atof(argv[++i]);
        else if (s == "--nf-max-dot" && need(1)) a.nf_max_mean_dot = std::atof(argv[++i]);
        else if (s == "--irls-iters" && need(1)) a.irls_iters = std::atoi(argv[++i]);
        else if (s == "--no-joint-seg") a.use_joint_seg = false;
        else if (s == "--joint-seg") a.use_joint_seg = true;
        else if (s == "--joint-min-cells" && need(1)) a.joint_min_imo_cells = std::atoi(argv[++i]);
        else if (s == "--foe-smooth") a.use_foe_smooth = true;
        else if (s == "--no-foe-smooth") a.use_foe_smooth = false;
        else if (s == "--track-gate") a.use_track_gate = true;
        else if (s == "--no-track-gate") a.use_track_gate = false;
        else if (s == "--adaptive-nf") a.use_adaptive_nf = true;
        else if (s == "--no-adaptive-nf") a.use_adaptive_nf = false;
        else if (s == "--adaptive-blur") a.use_adaptive_blur = true;
        else if (s == "--no-adaptive-blur") a.use_adaptive_blur = false;
        else if (s == "--consolidate") a.use_consolidate = true;
        else if (s == "--no-consolidate") a.use_consolidate = false;
        else if (s == "--merge-gap-cells" && need(1)) a.merge_gap_cells = std::atoi(argv[++i]);
        else if (s == "--refine-close" && need(1)) a.refine_close = std::atoi(argv[++i]);
        else if (s == "--refine-fill") a.refine_fill = true;
        else if (s == "--no-refine-fill") a.refine_fill = false;
        else if (s == "--track") a.use_track = true;
        else if (s == "--no-track") a.use_track = false;
        else if (s == "--track-min-hits" && need(1)) a.track_min_hits = std::atoi(argv[++i]);
        else if (s == "--track-max-age" && need(1)) a.track_max_age = std::atoi(argv[++i]);
        else if (s == "--track-instant-events" && need(1)) a.track_instant_events = std::atoi(argv[++i]);
        else if (s == "--epipolar-min-speed" && need(1)) a.epipolar_min_speed = std::atof(argv[++i]);
        else if (s == "--vcam" && need(3)) {
            a.has_vcam_override = true;
            a.epipolar = true;
            a.vcam_override.x = std::atof(argv[++i]);
            a.vcam_override.y = std::atof(argv[++i]);
            a.vcam_override.z = std::atof(argv[++i]);
        }
        else if (s == "--viz" && need(1)) a.viz_dir = argv[++i];
        else if (s == "--viz-mode" && need(1)) a.viz_mode = argv[++i];
        else if (s == "--viz-theme" && need(1)) a.viz_theme = argv[++i];
        else if (s == "--viz-color" && need(1)) a.viz_color = argv[++i];
        else if (s == "--viz-boxes" && need(1)) a.viz_boxes = argv[++i];
        else if (s == "--viz-min-box-events" && need(1)) a.viz_min_box_events = std::atoi(argv[++i]);
        else if (s == "--viz-max-boxes" && need(1)) a.viz_max_boxes = std::atoi(argv[++i]);
        else if (s == "--viz-stride" && need(1)) a.viz_stride = std::atoi(argv[++i]);
        else if (s == "--viz-only-imo") a.viz_only_imo = true;
        else if (s == "--no-boxes") a.viz_boxes = "none";
        else if (s == "--png") a.png = true;
        else if (s == "--no-png") a.png = false;
        else if (s == "--no-lut") a.use_lut = false;
        else if (s == "--lut") a.use_lut = true;
        else if (s == "--no-polarity") a.use_polarity = false;
        else if (s == "--polarity") a.use_polarity = true;
        else if (s == "--no-comp") a.no_comp = true;
        else if (s == "--log-contrast") a.log_contrast = true;
        else if (s == "--no-log-contrast") a.log_contrast = false;
        else if (s == "--threads" && need(1)) a.threads = std::max(1, std::atoi(argv[++i]));
        else if (s == "--detector" && need(1)) a.detector_mode = argv[++i];
        else if (s == "--peak-ratio" && need(1)) a.peak_ratio = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--slice-mode" && need(1)) a.slice_mode = argv[++i];
        else if (s == "--dt-min-ms" && need(1)) a.dt_min_ms = std::atof(argv[++i]);
        else if (s == "--dt-max-ms" && need(1)) a.dt_max_ms = std::atof(argv[++i]);
        else if (s == "--n-target" && need(1)) a.n_target = static_cast<size_t>(std::atol(argv[++i]));
        else if (s == "--n-min" && need(1)) a.n_min = static_cast<size_t>(std::atol(argv[++i]));
        else if (s == "--hailo-hef" && need(1)) a.hailo_hef_path = argv[++i];
        else if (s == "--hailo-thr" && need(1)) a.hailo_thr = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--stream-eval" && need(1)) a.stream_eval_path = argv[++i];
        else if (s == "--auto-bias-online") a.auto_bias_online = true;
        else {
            err_msg = "Nieznana lub niekompletna opcja CLI: " + s;
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    AppArgs a;
    SensorConfig sensor_cfg = SensorConfig::evimo2_default();
    std::string parse_err;
    if (!parse_args(argc, argv, a, sensor_cfg, parse_err)) {
        if (!parse_err.empty()) {
            std::cerr << "Błąd konfiguracji/CLI: " << parse_err << "\n\n";
        }
        std::cerr << "Użycie: " << argv[0] << " <katalog_sekwencji> [opcje]\n"
                  << "  --config FILE   Plik JSON z parametrami sensora i IMU (np. configs/rpi5_genx320_mipi.json)\n"
                  << "  --width N       Nadpisz szerokość matrycy [px] (domyślnie z --config lub 640)\n"
                  << "  --height N      Nadpisz wysokość matrycy [px] (domyślnie z --config lub 480)\n"
                  << "  --window-ms N   Długość okna w ms (domyślnie 40.0)\n"
                  << "  --step-ms N     Krok przesuwania okna w ms (domyślnie 40.0)\n"
                  << "  --max-windows N Maksymalna liczba okien (domyślnie 40)\n"
                  << "  --slice-mode M  Okienkowanie: fixed lub adaptive (Dual-Trigger)\n"
                  << "  --dt-min-ms F   Min. czas okna adaptacyjnego [ms] (domyślnie 15.0)\n"
                  << "  --dt-max-ms F   Max. czas okna adaptacyjnego [ms] (domyślnie 40.0)\n"
                  << "  --n-target N    Docelowa liczba zdarzeń okna adaptacyjnego (domyślnie 60000)\n"
                  << "  --n-min N       Minimalna liczba zdarzeń okna (domyślnie 5000)\n"
                  << "  --blur N        Promień filtru pudełkowego (domyślnie 3)\n"
                  << "  --tau F         Próg niespójności D (domyślnie 0.5)\n"
                  << "  --support F     Mnożnik progu wsparcia S (domyślnie 1.0)\n"
                  << "  --min-cells N   Min. liczba komórek 4x4 w klastrze (domyślnie 8)\n"
                  << "  --lag-ms F      Opóźnienie IMU w ms (wyłącza Auto-Sync)\n"
                  << "  --no-comp       Tryb referencyjny bez kompensacji rotacji (R(t) = I)\n"
                  << "  --detector M    Tryb detektora: residual (Moduł I) lub iwe_peak (Ref B)\n"
                  << "  --peak-ratio F  Próg piku dla --detector iwe_peak (domyślnie 1.5)\n"
                  << "  --no-polarity   Wyłącz separację kanałów ON/OFF\n"
                  << "  --epipolar      Włącz filtr epipolarny Normal Flow Cheirality (Moduł II)\n"
                  << "  --foe-source S  Źródło FOE: events (bez GT!) lub oracle (GT velocity)\n"
                  << "  --track         Włącz tracker międzyklatkowy DVS-SORT (Moduł III)\n"
                  << "  --hailo-hef F   Opcjonalny plik .hef PI-RefineNet dla Hailo-8 (wymaga libhailort)\n"
                  << "  --hailo-thr T   Próg prawdopodobieństwa PI-RefineNet (domyślnie 0.35)\n"
                  << "  --threads N     Liczba wątków roboczych puli C++17 (np. 1, 2 lub 4 na RPi 5)\n"
                  << "  --json FILE     Zapisz podsumowanie metryk do pliku JSON\n"
                  << "  --viz DIR       Katalog zapisu wizualizacji (włącza rendering klatek)\n"
                  << "  --viz-mode M    Tryb: both (2*W x H), sensor (W x H), warped (W x H)\n"
                  << "  --viz-theme T   Motyw: dark (domyślny), light\n"
                  << "  --viz-color C   Kolorowanie IMO: unified (domyślny), clusters\n"
                  << "  --viz-boxes B   Ramki Bounding Box: major (domyślny), none, all\n"
                  << "  --png / --no-png Natywny bezstratny zapis PNG obok PPM (czysty C++17 STL, 0 zależności)\n";
        return 1;
    }

    namespace fs = std::filesystem;
    fs::path seq_p(a.seq_dir);

    // 1. Intrinsics i rozdzielczość sensora: dataset_intrinsics.json z sekwencji (lub fallback do --config)
    fs::path intr_p = seq_p / "dataset_intrinsics.json";
    if (fs::exists(intr_p)) {
        int json_w = 0, json_h = 0;
        std::string intr_err;
        if (!load_intrinsics_json(intr_p.string(), sensor_cfg.intrinsics, &json_w, &json_h, &intr_err)) {
            std::cerr << "Błąd wczytywania intrinsics: " << intr_err << "\n";
            return 2;
        }
        sensor_cfg.has_intrinsics = true;
        if (a.config_path.empty()) {
            if (json_w > 0) sensor_cfg.width = json_w;
            if (json_h > 0) sensor_cfg.height = json_h;
        }
    } else if (!sensor_cfg.has_intrinsics) {
        std::cerr << "Błąd: Nie znaleziono " << intr_p
                  << " ani sekcji camera.intrinsics w --config. Uruchom scripts/tools/prepare_cpp_data.py\n";
        return 2;
    }

    if (a.width_override > 0) sensor_cfg.width = a.width_override;
    if (a.height_override > 0) sensor_cfg.height = a.height_override;

    std::string cfg_err;
    if (!sensor_cfg.validate(&cfg_err)) {
        std::cerr << "Błąd walidacji konfiguracji sensora: " << cfg_err << "\n";
        return 2;
    }
    const int W = sensor_cfg.width;
    const int H = sensor_cfg.height;
    const bool inv_pol = sensor_cfg.invert_polarity;

    // 2. Wczytanie zdarzeń przez mmap
    NpyArray npy_t((seq_p / "dataset_events_t.npy").string());
    NpyArray npy_xy((seq_p / "dataset_events_xy.npy").string());
    NpyArray npy_p((seq_p / "dataset_events_p.npy").string());

    size_t total_events = npy_t.size();
    if (npy_t.kind() != 'f' || (npy_t.itemsize() != 4 && npy_t.itemsize() != 8)) {
        std::cerr << "Błąd: Nieobsługiwany typ danych dataset_events_t.npy (oczekiwano f4 lub f8)\n";
        return 4;
    }
    const float* ev_t_f = (npy_t.itemsize() == 4) ? static_cast<const float*>(npy_t.data()) : nullptr;
    const double* ev_t_d = (npy_t.itemsize() == 8) ? static_cast<const double*>(npy_t.data()) : nullptr;

    auto get_time = [&](size_t idx) -> double {
        return ev_t_f ? static_cast<double>(ev_t_f[idx]) : ev_t_d[idx];
    };

    if (npy_xy.size() != 2 * total_events) {
        std::cerr << "Błąd: Niespójny rozmiar dataset_events_xy.npy (oczekiwano " << 2 * total_events
                  << " elementów, otrzymano " << npy_xy.size() << ")\n";
        return 5;
    }
    const uint16_t* xy_u16 = (npy_xy.kind() == 'u' && npy_xy.itemsize() == 2) ? static_cast<const uint16_t*>(npy_xy.data()) : nullptr;
    const int32_t*  xy_i32 = (npy_xy.kind() == 'i' && npy_xy.itemsize() == 4) ? static_cast<const int32_t*>(npy_xy.data())  : nullptr;
    const int16_t*  xy_i16 = (npy_xy.kind() == 'i' && npy_xy.itemsize() == 2) ? static_cast<const int16_t*>(npy_xy.data())  : nullptr;
    const uint32_t* xy_u32 = (npy_xy.kind() == 'u' && npy_xy.itemsize() == 4) ? static_cast<const uint32_t*>(npy_xy.data()) : nullptr;

    if (!xy_u16 && !xy_i32 && !xy_i16 && !xy_u32) {
        std::cerr << "Błąd: Nieobsługiwany typ danych dataset_events_xy.npy (kind=" << npy_xy.kind()
                  << ", itemsize=" << npy_xy.itemsize() << ")\n";
        return 6;
    }

    auto get_x = [&](size_t idx) -> float {
        if (xy_u16) return static_cast<float>(xy_u16[2 * idx + 0]);
        if (xy_i32) return static_cast<float>(xy_i32[2 * idx + 0]);
        if (xy_u32) return static_cast<float>(xy_u32[2 * idx + 0]);
        return static_cast<float>(xy_i16[2 * idx + 0]);
    };
    auto get_y = [&](size_t idx) -> float {
        if (xy_u16) return static_cast<float>(xy_u16[2 * idx + 1]);
        if (xy_i32) return static_cast<float>(xy_i32[2 * idx + 1]);
        if (xy_u32) return static_cast<float>(xy_u32[2 * idx + 1]);
        return static_cast<float>(xy_i16[2 * idx + 1]);
    };

    if (npy_p.size() != total_events) {
        std::cerr << "Błąd: Niespójny rozmiar dataset_events_p.npy (oczekiwano " << total_events
                  << " elementów, otrzymano " << npy_p.size() << ")\n";
        return 7;
    }
    const uint8_t* p_u8  = (npy_p.itemsize() == 1) ? static_cast<const uint8_t*>(npy_p.data()) : nullptr;
    const int32_t* p_i32 = (npy_p.itemsize() == 4) ? static_cast<const int32_t*>(npy_p.data()) : nullptr;
    auto get_p = [&](size_t idx) -> uint8_t {
        uint8_t v = 1;
        if (p_u8) v = (p_u8[idx] != 0) ? 1 : 0;
        else if (p_i32) v = (p_i32[idx] != 0) ? 1 : 0;
        return inv_pol ? (v ? 0 : 1) : v;
    };

    // 3. Wczytanie IMU + kalibracja z SensorConfig::imu (R_imu2cam, gyro_bias)
    fs::path imu_p = seq_p / "dataset_imu.npy";
    if (!fs::exists(imu_p)) {
        std::cerr << "Błąd: Brak pliku " << imu_p << ". Uruchom scripts/tools/prepare_cpp_data.py\n";
        return 3;
    }
    NpyArray npy_imu(imu_p.string());
    size_t n_imu = npy_imu.shape()[0];
    const double* imu_raw = static_cast<const double*>(npy_imu.data());

    std::vector<double> imu_ts(n_imu);
    std::vector<Vec3> cal_w(n_imu);
    std::vector<Vec3> raw_acc(n_imu);

    for (size_t i = 0; i < n_imu; ++i) {
        imu_ts[i] = imu_raw[i * 7 + 0];
        Vec3 raw_gyro{imu_raw[i * 7 + 1], imu_raw[i * 7 + 2], imu_raw[i * 7 + 3]};
        cal_w[i] = sensor_cfg.imu.calibrate_gyro(raw_gyro);
        raw_acc[i] = Vec3{imu_raw[i * 7 + 4], imu_raw[i * 7 + 5], imu_raw[i * 7 + 6]};
    }

    // 3b. Wczytanie prędkości liniowej kamery z Vicona WYŁĄCZNIE w trybie referencyjnym --foe-source oracle
    fs::path vel_p = seq_p / "dataset_cam_velocity.npy";
    std::vector<double> cam_vel_ts;
    std::vector<Vec3> cam_vel_v;
    bool has_cam_vel = false;
    if (a.epipolar && a.foe_source == "oracle" && fs::exists(vel_p)) {
        try {
            NpyArray npy_vel(vel_p.string());
            size_t n_vel = npy_vel.shape()[0];
            cam_vel_ts.resize(n_vel);
            cam_vel_v.resize(n_vel);
            npy_vel.visit([&](auto* ptr) {
                for (size_t i = 0; i < n_vel; ++i) {
                    cam_vel_ts[i] = static_cast<double>(ptr[i * 4 + 0]);
                    cam_vel_v[i]  = Vec3{static_cast<double>(ptr[i * 4 + 1]),
                                         static_cast<double>(ptr[i * 4 + 2]),
                                         static_cast<double>(ptr[i * 4 + 3])};
                }
            });
            has_cam_vel = true;
        } catch (...) {
            has_cam_vel = false;
        }
    }

    // 4. Konfiguracja i inicjalizacja wydzielonej klasy ImoPipeline (M1 + M2 + M3)
    PipelineConfig pcfg;
    pcfg.sensor = sensor_cfg;
    pcfg.slice_mode = (a.slice_mode == "adaptive") ? SliceMode::Adaptive : SliceMode::Fixed;
    pcfg.window_s = a.window_ms * 1e-3;
    pcfg.step_s = a.step_ms * 1e-3;
    pcfg.dt_min_s = a.dt_min_ms * 1e-3;
    pcfg.dt_max_s = a.dt_max_ms * 1e-3;
    pcfg.n_target = a.n_target;
    pcfg.n_min = a.n_min;
    pcfg.blur = a.blur;
    pcfg.tau = a.tau;
    pcfg.support = a.support;
    pcfg.min_cells = a.min_cells;
    pcfg.use_lut = a.use_lut;
    pcfg.use_polarity = a.use_polarity;
    pcfg.no_comp = a.no_comp;
    pcfg.use_adaptive_blur = a.use_adaptive_blur;
    pcfg.log_contrast = a.log_contrast;
    pcfg.detector_mode = a.detector_mode;
    pcfg.peak_ratio = a.peak_ratio;
    pcfg.auto_lag = a.auto_lag;
    pcfg.lag_s = a.lag_ms * 1e-3;
    pcfg.epipolar = a.epipolar;
    pcfg.epipolar_min_speed = a.epipolar_min_speed;
    pcfg.nf_min_viol_frac = a.nf_min_viol_frac;
    pcfg.nf_max_mean_dot = a.nf_max_mean_dot;
    pcfg.foe_min_median_grad_t = a.foe_min_median_grad_t;
    pcfg.gate_max_dist_px = a.gate_max_dist_px;
    pcfg.gate_cover_dist_px = a.gate_cover_dist_px;
    pcfg.irls_iters = a.irls_iters;
    pcfg.use_joint_seg = a.use_joint_seg;
    pcfg.joint_min_imo_cells = a.joint_min_imo_cells;
    pcfg.use_foe_smooth = a.use_foe_smooth;
    pcfg.use_adaptive_nf = a.use_adaptive_nf;
    pcfg.use_track_gate = a.use_track_gate;
    pcfg.use_track = a.use_track;
    pcfg.track_min_hits = a.track_min_hits;
    pcfg.track_max_age = a.track_max_age;
    pcfg.track_instant_events = a.track_instant_events;
    pcfg.track_max_dist_px = a.track_max_dist_px;
    pcfg.track_noise_scale = a.track_noise_scale;
    pcfg.use_consolidate = a.use_consolidate;
    pcfg.merge_gap_cells = a.merge_gap_cells;
    pcfg.refine_close = a.refine_close;
    pcfg.refine_fill = a.refine_fill;
    pcfg.hailo_hef_path = a.hailo_hef_path;
    pcfg.hailo_thr = a.hailo_thr;
    pcfg.threads = a.threads;

    // Specjalna ścieżka audytu N8: deterministyczny streaming przez prawdziwy ImoPipeline (push_imu + push_events co 2 ms)
    if (!a.stream_eval_path.empty()) {
        pcfg.auto_lag_online = (!a.no_comp && a.auto_lag);
        pcfg.auto_lag_async = false; // Deterministyczna powtarzalność w audycie jakości
        pcfg.auto_gyro_bias_online = a.auto_bias_online;
        if (a.auto_bias_online) {
            pcfg.sensor.imu.gyro_bias = Vec3{0.0, 0.0, 0.0};
        }
        ImoPipeline spipe(pcfg);

        std::ofstream fout(a.stream_eval_path, std::ios::binary);
        if (!fout) {
            std::cerr << "Błąd: nie można otworzyć pliku --stream-eval: " << a.stream_eval_path << "\n";
            return 8;
        }
        const char magic[4] = {'E', 'V', 'S', 'E'};
        const uint32_t uW = static_cast<uint32_t>(W);
        const uint32_t uH = static_cast<uint32_t>(H);
        const uint32_t gw = static_cast<uint32_t>(W / CELL_SIZE);
        const uint32_t gh = static_cast<uint32_t>(H / CELL_SIZE);
        uint32_t n_win_written = 0;
        fout.write(magic, 4);
        fout.write(reinterpret_cast<const char*>(&uW), 4);
        fout.write(reinterpret_cast<const char*>(&uH), 4);
        fout.write(reinterpret_cast<const char*>(&gw), 4);
        fout.write(reinterpret_cast<const char*>(&gh), 4);
        const std::streampos count_pos = fout.tellp();
        fout.write(reinterpret_cast<const char*>(&n_win_written), 4);

        const double t0_stream = std::max(get_time(0), imu_ts[0]);
        const double t1_stream = std::min(get_time(total_events - 1), imu_ts[n_imu - 1]);
        const double chunk_dt = 0.002; // 2 ms paczki MIPI + 1 kHz IMU
        size_t ev_cursor = 0;
        size_t imu_cursor = 0;
        std::vector<RawEvent> batch;
        batch.reserve(4096);
        std::vector<uint8_t> cmask(static_cast<size_t>(gh) * static_cast<size_t>(gw));
        std::vector<uint32_t> packed_ev;

        for (double t_cur = t0_stream; t_cur <= t1_stream + chunk_dt; t_cur += chunk_dt) {
            while (imu_cursor < n_imu && imu_ts[imu_cursor] <= t_cur) {
                Vec3 rg{imu_raw[imu_cursor * 7 + 1], imu_raw[imu_cursor * 7 + 2], imu_raw[imu_cursor * 7 + 3]};
                Vec3 ra{imu_raw[imu_cursor * 7 + 4], imu_raw[imu_cursor * 7 + 5], imu_raw[imu_cursor * 7 + 6]};
                spipe.push_imu(ImuSample{imu_ts[imu_cursor], rg, ra});
                ++imu_cursor;
            }
            batch.clear();
            while (ev_cursor < total_events && get_time(ev_cursor) <= t_cur) {
                batch.push_back(RawEvent{
                    get_time(ev_cursor),
                    static_cast<uint16_t>(get_x(ev_cursor)),
                    static_cast<uint16_t>(get_y(ev_cursor)),
                    get_p(ev_cursor)
                });
                ++ev_cursor;
            }
            if (!batch.empty()) {
                spipe.push_events(batch.data(), batch.size());
            }
            PipelineOutput out;
            while (spipe.try_pop_window(out)) {
                const auto& w = spipe.last_window();
                const uint32_t nev = static_cast<uint32_t>(w.events.size());
                const double lag_now = spipe.lag_s();
                const size_t ncells = cmask.size();
                for (size_t c = 0; c < ncells; ++c) {
                    cmask[c] = (c < out.detect.cell_cluster.size() && out.detect.cell_cluster[c] > 0) ? 1 : 0;
                }
                packed_ev.resize(nev);
                for (uint32_t k = 0; k < nev; ++k) {
                    uint32_t px = static_cast<uint32_t>(std::max(0, std::min(W - 1, static_cast<int>(w.events[k].px))));
                    uint32_t py = static_cast<uint32_t>(std::max(0, std::min(H - 1, static_cast<int>(w.events[k].py))));
                    uint32_t pr = (k < out.detect.is_imo.size() && out.detect.is_imo[k]) ? 1u : 0u;
                    packed_ev[k] = (px << 16) | (py << 1) | pr;
                }
                fout.write(reinterpret_cast<const char*>(&out.tc), 8);
                fout.write(reinterpret_cast<const char*>(&out.wlen), 8);
                fout.write(reinterpret_cast<const char*>(&lag_now), 8);
                fout.write(reinterpret_cast<const char*>(&nev), 4);
                fout.write(reinterpret_cast<const char*>(cmask.data()), static_cast<std::streamsize>(ncells));
                fout.write(reinterpret_cast<const char*>(packed_ev.data()), static_cast<std::streamsize>(nev * 4));
                ++n_win_written;
            }
        }
        fout.seekp(count_pos);
        fout.write(reinterpret_cast<const char*>(&n_win_written), 4);
        fout.close();

        const Vec3 fb = spipe.gyro_bias();
        std::cout << "[STREAM-EVAL] " << seq_p.filename().string()
                  << " | okien=" << n_win_written
                  << " | lag=" << std::fixed << std::setprecision(2) << (spipe.lag_s() * 1e3) << " ms"
                  << " | bias=[" << std::setprecision(4) << fb.x << "," << fb.y << "," << fb.z << "]"
                  << " | drops_ev=" << spipe.total_events_dropped()
                  << " -> " << a.stream_eval_path << "\n";
        return 0;
    }

    ImoPipeline pipeline(pcfg);

    // Automatyczna synchronizacja czasowa IMU-DVS metodą MAP-CMax (ZERO GT!)
    LagSyncResult lag_sync;
    lag_sync.lag_s = a.lag_ms * 1e-3;
    lag_sync.lag_ms = a.lag_ms;
    lag_sync.reason = a.no_comp ? "disabled" : "manual";
    if (!a.no_comp && a.auto_lag) {
        lag_sync = pipeline.run_auto_sync(
            total_events, get_time, get_x, get_y, get_p,
            imu_ts.data(), cal_w.data(), n_imu
        );
        a.lag_ms = lag_sync.lag_ms;
    }

    double wlen = a.window_ms * 1e-3;
    double step = a.step_ms * 1e-3;
    double t_first_ev = get_time(0);
    double t_last_ev  = get_time(total_events - 1);
    double max_window_span = (a.slice_mode == "adaptive") ? (a.dt_max_ms * 1e-3) : wlen;
    double t_start = std::max(t_first_ev, imu_ts[0]) + max_window_span / 2.0 + 0.06;
    double t_end   = std::min(t_last_ev, imu_ts[n_imu - 1]) - max_window_span / 2.0 - 0.06;

    std::vector<WindowSlice> slices;
    if (a.slice_mode == "adaptive") {
        AdaptiveWindowConfig cfg;
        cfg.dt_min = a.dt_min_ms * 1e-3;
        cfg.dt_max = a.dt_max_ms * 1e-3;
        cfg.n_target = a.n_target;
        cfg.n_min = a.n_min;
        if (ev_t_f) {
            slices = generate_adaptive_windows(ev_t_f, ev_t_f + total_events, t_start, t_end, cfg, a.max_windows);
        } else {
            slices = generate_adaptive_windows(ev_t_d, ev_t_d + total_events, t_start, t_end, cfg, a.max_windows);
        }
    } else {
        if (ev_t_f) {
            slices = generate_fixed_windows(ev_t_f, ev_t_f + total_events, t_start, t_end, wlen, step, a.max_windows, a.n_min);
        } else {
            slices = generate_fixed_windows(ev_t_d, ev_t_d + total_events, t_start, t_end, wlen, step, a.max_windows, a.n_min);
        }
    }

    const int active_threads = pipeline.num_threads();

    std::cout << "================================================================================\n";
    std::cout << "  IMO DETECTOR (ImoPipeline C++17) | Sekwencja: " << seq_p.filename().string() << "\n";
    std::cout << "  Sensor          : " << sensor_cfg.name << " (" << W << "x" << H << ")"
              << (a.config_path.empty() ? " [EVIMO2 domyślny]" : (" [config: " + a.config_path + "]")) << "\n";
    std::cout << "  Zdarzeń w pliku : " << total_events << " (" << std::fixed << std::setprecision(2)
              << (t_last_ev - t_first_ev) << " s)\n";
    std::cout << "  Próbek IMU      : " << n_imu;
    if (a.no_comp) {
        std::cout << " | KOMPENSACJA: WYŁĄCZONA (referencja R=I)";
    } else if (a.auto_lag) {
        std::cout << " | Auto-Sync IMU-DVS: d = " << std::fixed << std::setprecision(2) << a.lag_ms << " ms"
                  << " (" << (lag_sync.valid ? "CMax OK" : ("fallback: " + lag_sync.reason))
                  << ", " << std::setprecision(1) << lag_sync.elapsed_ms << " ms)";
    } else {
        std::cout << " | Opóźnienie d = " << std::fixed << std::setprecision(2) << a.lag_ms << " ms (ręczne)";
    }
    std::cout << " | Detektor: " << a.detector_mode << "\n";
    std::cout << "  Okienkowanie    : tryb " << a.slice_mode;
    if (a.slice_mode == "adaptive") {
        std::cout << " (N_target=" << a.n_target << ", dt=[" << a.dt_min_ms << ".." << a.dt_max_ms << "] ms)";
    } else {
        std::cout << " (okno " << a.window_ms << " ms, krok " << a.step_ms << " ms)";
    }
    std::cout << ", okien do przetworzenia: " << slices.size() << "\n";
    std::cout << "  Parametry       : blur " << a.blur << " (2x), tau " << a.tau
              << ", support " << a.support << ", min_cells " << a.min_cells;
    if (a.epipolar) {
        std::cout << " | FOE (Normal Flow Cheirality): viol>=" << a.nf_min_viol_frac
                  << ", mdot<" << a.nf_max_mean_dot;
        if (a.has_vcam_override) std::cout << " [v_cam override]";
        else if (a.foe_source == "oracle") std::cout << (has_cam_vel ? " [ORACLE GT v_cam]" : " [oracle: no data]");
        else std::cout << " [SELF-CONTAINED IRLS=" << a.irls_iters
                       << (a.use_joint_seg ? "+JointSeg" : "")
                       << (a.use_foe_smooth ? "+S2Smooth" : "")
                       << (a.use_adaptive_nf ? "+AdaptNF" : "")
                       << ((a.use_track && a.use_track_gate) ? "+M3Gate" : "")
                       << " bez GT!]";
    }
    std::cout << " | Polaryzacja: " << (a.use_polarity ? "ON/OFF Dual-Channel" : "Wyłączona (agnostyczna)");
    std::cout << " | LUT: " << (a.use_lut ? "Włączona (O(1))" : "Wyłączona (8 iters)") << "\n";
    if (pipeline.is_hailo_enabled()) {
        std::cout << "  Hailo-8 NPU     : WŁĄCZONY (" << a.hailo_hef_path << ", thr=" << a.hailo_thr << ", UINT8 DMA)\n";
    }
    std::cout << "================================================================================\n";
    std::cout << std::setw(6)  << "Okno"
              << std::setw(12) << "t_c [s]"
              << std::setw(10) << "wlen [ms]"
              << std::setw(12) << "Zdarzeń"
              << std::setw(8)  << "Tryb"
              << std::setw(10) << "Klastry"
              << std::setw(12) << "Zdarz. IMO"
              << std::setw(12) << "Undistort"
              << std::setw(10) << "Warp"
              << std::setw(10) << "Detect";
    if (a.epipolar) {
        std::cout << std::setw(10) << "Epipolar";
    }
    std::cout << std::setw(12) << "Suma [ms]" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    double total_time_ms = 0.0;
    double total_undist_ms = 0.0;
    double total_warp_ms = 0.0;
    double total_det_ms = 0.0;
    double total_epi_ms = 0.0;
    double total_hailo_ms = 0.0;
    double total_track_ms = 0.0;
    double total_iwe_var = 0.0;
    double total_iwe_peak = 0.0;
    size_t total_imo_events = 0;
    size_t total_clusters = 0;
    size_t total_suppressed_flicker = 0;
    size_t total_tracked_objects = 0;
    size_t processed_events = 0;
    int processed_windows = 0;
    int joint_refined_windows = 0;
    int foe_smoothed_windows = 0;
    int foe_coasted_windows = 0;
    int total_track_rescued = 0;
    int short_blur_windows = 0;
    int total_merged_fragments = 0;

    for (size_t win_idx = 0; win_idx < slices.size(); ++win_idx) {
        const auto& slice = slices[win_idx];
        double tc = slice.tc;
        double win_wlen = slice.wlen;
        size_t n = slice.count;
        size_t i0 = slice.i0;

        // Opcjonalny wektor prędkości Oracle / --vcam
        Vec3 vcam_val{0.0, 0.0, 0.0};
        const Vec3* vcam_ptr = nullptr;
        if (a.epipolar && a.has_vcam_override) {
            vcam_val = a.vcam_override;
            vcam_ptr = &vcam_val;
        } else if (a.epipolar && a.foe_source == "oracle" && has_cam_vel && !cam_vel_ts.empty()) {
            auto it = std::lower_bound(cam_vel_ts.begin(), cam_vel_ts.end(), tc);
            size_t idx = static_cast<size_t>(std::distance(cam_vel_ts.begin(), it));
            if (idx == 0) vcam_val = cam_vel_v[0];
            else if (idx >= cam_vel_ts.size()) vcam_val = cam_vel_v.back();
            else {
                double dt = cam_vel_ts[idx] - cam_vel_ts[idx - 1];
                double alpha = (dt > 1e-6) ? (tc - cam_vel_ts[idx - 1]) / dt : 0.0;
                vcam_val = cam_vel_v[idx - 1] * (1.0 - alpha) + cam_vel_v[idx] * alpha;
            }
            vcam_ptr = &vcam_val;
        }

        // Wywołanie wspólnego jądra ImoPipeline (zero-copy z mmap!)
        PipelineOutput out = pipeline.process_raw_slice(
            n,
            [&](size_t i) { return get_time(i0 + i); },
            [&](size_t i) { return get_x(i0 + i); },
            [&](size_t i) { return get_y(i0 + i); },
            [&](size_t i) { return get_p(i0 + i); },
            slice.t_start, tc, win_wlen, slice.triggered_by_count,
            imu_ts.data(), cal_w.data(), raw_acc.data(), n_imu,
            vcam_ptr
        );

        bool is_warmup = (static_cast<int>(win_idx) < a.warmup);
        if (!is_warmup) {
            total_undist_ms += out.undist_ms;
            total_warp_ms   += out.warp_ms;
            total_det_ms    += out.detect_ms;
            total_epi_ms    += out.epipolar_ms;
            total_hailo_ms  += out.hailo_ms;
            total_track_ms  += out.track_ms;
            total_time_ms   += out.total_ms;
            total_iwe_var   += out.iwe_stats.variance;
            total_iwe_peak  += out.iwe_stats.max_peak;
            total_imo_events += out.imo_event_count;
            total_clusters  += static_cast<size_t>(out.detect.n_clusters);
            total_suppressed_flicker += static_cast<size_t>(out.tracking.n_suppressed_clusters);
            total_tracked_objects += out.tracking.tracks.size();
            processed_events += n;
            ++processed_windows;
            if (out.foe.joint_refined) ++joint_refined_windows;
            if (out.foe.smoothed) ++foe_smoothed_windows;
            if (out.foe.coasted) ++foe_coasted_windows;
            total_track_rescued += out.foe.n_track_rescued;
            if (out.used_short_blur) ++short_blur_windows;
            total_merged_fragments += out.merged_fragments;
        }

        std::cout << std::setw(6)  << (is_warmup ? "warm" : std::to_string(processed_windows))
                  << std::setw(12) << std::fixed << std::setprecision(4) << tc
                  << std::setw(10) << std::fixed << std::setprecision(1) << (win_wlen * 1000.0)
                  << std::setw(12) << n
                  << std::setw(8)  << (a.slice_mode == "adaptive" ? (slice.triggered_by_count ? "[N]" : "[dt]") : "[fix]");
        if (a.epipolar) {
            std::string cl_str = std::to_string(out.v1_clusters) + "->" + std::to_string(out.detect.n_clusters);
            std::cout << std::setw(10) << cl_str;
        } else {
            std::cout << std::setw(10) << out.detect.n_clusters;
        }
        std::cout << std::setw(12) << out.imo_event_count
                  << std::setw(11) << std::setprecision(2) << out.undist_ms << " ms"
                  << std::setw(9)  << std::setprecision(2) << out.warp_ms << " ms"
                  << std::setw(9)  << std::setprecision(2) << out.detect_ms << " ms";
        if (a.epipolar) {
            std::cout << std::setw(7) << std::setprecision(2) << out.epipolar_ms << " ms";
        }
        std::cout << std::setw(11) << std::setprecision(2) << out.total_ms << " ms" << "\n";

        // 5. Wizualizacja klastrów IMO (jeśli podano --viz; natywny PPM + PNG w czystym C++17 STL!)
        if (!a.viz_dir.empty()) {
            bool should_save = true;
            if (a.viz_only_imo && out.detect.n_clusters == 0) should_save = false;
            if (processed_windows <= 0 || ((processed_windows - 1) % a.viz_stride != 0)) should_save = false;

            if (should_save) {
                const auto& win = pipeline.last_window();
                const auto& xs = pipeline.last_xs();
                const auto& ys = pipeline.last_ys();
                const auto& res = out.detect;

                // Wyznaczenie bounding boxów klastrów we współrzędnych sensora
                std::vector<ClusterInfo> sensor_clusters = res.clusters;
                int max_sc_id = 0;
                for (auto& cl : sensor_clusters) {
                    cl.x_min = W; cl.y_min = H;
                    cl.x_max = -1; cl.y_max = -1;
                    if (cl.id > max_sc_id) max_sc_id = cl.id;
                }
                std::vector<int> sc_idx(static_cast<size_t>(max_sc_id) + 1, -1);
                for (size_t k = 0; k < sensor_clusters.size(); ++k) {
                    if (sensor_clusters[k].id > 0) sc_idx[static_cast<size_t>(sensor_clusters[k].id)] = static_cast<int>(k);
                }
                for (size_t i = 0; i < n; ++i) {
                    int cid = res.event_cluster[i];
                    if (cid > 0 && cid <= max_sc_id && sc_idx[static_cast<size_t>(cid)] >= 0) {
                        int px = static_cast<int>(std::round(win.events[i].px));
                        int py = static_cast<int>(std::round(win.events[i].py));
                        auto& cl = sensor_clusters[static_cast<size_t>(sc_idx[static_cast<size_t>(cid)])];
                        cl.x_min = std::min(cl.x_min, px);
                        cl.y_min = std::min(cl.y_min, py);
                        cl.x_max = std::max(cl.x_max, px);
                        cl.y_max = std::max(cl.y_max, py);
                    }
                }

                std::vector<float> orig_px(n), orig_py(n);
                std::vector<uint8_t> pol(n);
                for (size_t i = 0; i < n; ++i) {
                    orig_px[i] = win.events[i].px;
                    orig_py[i] = win.events[i].py;
                    pol[i] = win.events[i].p;
                }

                std::ostringstream ss_info;
                ss_info << "WIN #" << processed_windows
                        << " | T: " << std::fixed << std::setprecision(3) << tc << "S"
                        << " | IMO: " << out.imo_event_count << " EV (" << std::setprecision(1) << (100.0 * out.imo_event_count / n) << "%)"
                        << " | KLASTRY: " << res.n_clusters;

                VizOptions opt;
                opt.theme = a.viz_theme;
                opt.color_mode = a.viz_color;
                opt.boxes = a.viz_boxes;
                opt.min_box_events = a.viz_min_box_events;
                opt.max_boxes = a.viz_max_boxes;

                ImageRGB out_img;
                if (a.viz_mode == "sensor") {
                    out_img = render_imo_frame(orig_px.data(), orig_py.data(), pol.data(),
                                               res.is_imo, res.event_cluster.data(), n,
                                               sensor_clusters, "WIDOK SENSORA (RAW EVENTS + IMO)",
                                               ss_info.str(), opt, W, H);
                } else if (a.viz_mode == "warped") {
                    out_img = render_imo_frame(xs.data(), ys.data(), pol.data(),
                                               res.is_imo, res.event_cluster.data(), n,
                                               res.clusters, "KOMPENSACJA ROTACJI (SO3 WARPED)",
                                               ss_info.str(), opt, W, H);
                } else { // "both"
                    ImageRGB left = render_imo_frame(orig_px.data(), orig_py.data(), pol.data(),
                                                     res.is_imo, res.event_cluster.data(), n,
                                                     sensor_clusters, "WIDOK SENSORA (RAW EVENTS)",
                                                     ss_info.str(), opt, W, H);
                    ImageRGB right = render_imo_frame(xs.data(), ys.data(), pol.data(),
                                                      res.is_imo, res.event_cluster.data(), n,
                                                      res.clusters, "KOMPENSACJA ROTACJI SO(3)",
                                                      ss_info.str(), opt, W, H);
                    out_img = make_side_by_side(left, right);
                }

                fs::path ppm_dir = fs::path(a.viz_dir) / "ppm";
                fs::path png_dir = fs::path(a.viz_dir) / "png";
                fs::create_directories(ppm_dir);
                if (a.png) {
                    fs::create_directories(png_dir);
                }

                std::ostringstream fn_ppm, fn_png;
                fn_ppm << ppm_dir.string() << "/frame_" << std::setfill('0') << std::setw(4) << processed_windows
                       << "_t" << std::fixed << std::setprecision(4) << tc << "_imo.ppm";
                fn_png << png_dir.string() << "/frame_" << std::setfill('0') << std::setw(4) << processed_windows
                       << "_t" << std::fixed << std::setprecision(4) << tc << "_imo.png";

                out_img.write_ppm(fn_ppm.str());
                if (a.png) {
                    // Natywny bezstratny zapis PNG (ISO/IEC 15948, ZERO std::system / ImageMagick!)
                    out_img.write_png(fn_png.str());
                }
            }
        }
    }

    std::cout << "================================================================================\n";
    std::cout << "  PODSUMOWANIE BENCHMARKU WYDAJNOŚCI C++:\n";
    std::cout << "  Przetworzonych okien     : " << processed_windows << "\n";
    std::cout << "  Przetworzonych zdarzeń   : " << processed_events << "\n";
    std::cout << "  Łączny czas obliczeń     : " << std::fixed << std::setprecision(2) << total_time_ms << " ms\n";
    if (processed_windows > 0) {
        std::cout << "  Średni czas per okno     : " << (total_time_ms / processed_windows) << " ms "
                  << " (undistort: " << (total_undist_ms / processed_windows) << " ms, "
                  << "warp: " << (total_warp_ms / processed_windows) << " ms, "
                  << "detect: " << (total_det_ms / processed_windows) << " ms";
        if (a.epipolar) {
            std::cout << ", epipolar: " << (total_epi_ms / processed_windows) << " ms";
        }
        if (pipeline.is_hailo_enabled()) {
            std::cout << ", hailo: " << (total_hailo_ms / processed_windows) << " ms";
        }
        if (a.use_track) {
            std::cout << ", track: " << std::setprecision(3) << (total_track_ms / processed_windows) << " ms"
                      << std::setprecision(2);
        }
        std::cout << ")\n";
    }
    if (a.use_track) {
        std::cout << "  Tracker DVS-SORT (M3)    : wycięto " << total_suppressed_flicker
                  << " migotań 1-klatkowych, aktywnych ścieżek (suma): " << total_tracked_objects
                  << ", podtrzymań bramki M3->M2: " << total_track_rescued << "\n";
    }
    if (a.epipolar && a.use_foe_smooth) {
        std::cout << "  Wygładzanie FOE (S^2)    : wygładzone okna: " << foe_smoothed_windows
                  << " (w tym coasting: " << foe_coasted_windows << ")\n";
    }

    double total_simulated_s = 0.0;
    int count_trig = 0;
    int timeout_trig = 0;
    for (size_t i = static_cast<size_t>(a.warmup); i < slices.size(); ++i) {
        total_simulated_s += slices[i].wlen;
        if (slices[i].triggered_by_count) count_trig++;
        else timeout_trig++;
    }

    double throughput_mev = (total_time_ms > 0.0) ? ((processed_events / (total_time_ms * 1e-3)) * 1e-6) : 0.0;
    double avg_iwe_var = processed_windows ? (total_iwe_var / processed_windows) : 0.0;
    double avg_iwe_peak = processed_windows ? (total_iwe_peak / processed_windows) : 0.0;
    if (a.log_contrast) {
        std::cout << "  Kontrast IWE (śr.)       : Var = " << std::setprecision(4) << avg_iwe_var
                  << ", Max Peak = " << std::setprecision(1) << avg_iwe_peak << " ev/px\n";
    }
    std::cout << "  Wątki obliczeniowe       : " << active_threads
              << (active_threads > 1 ? " (równoległa pula C++17: undist/warp/M1/M2)" : " (sekwencyjnie)") << "\n";
    std::cout << "  Średnia przepustowość     : " << std::setprecision(2) << throughput_mev << " Mev/s\n";
    double rt_factor = (total_simulated_s * 1000.0) / std::max(total_time_ms, 1e-6);
    std::cout << "  Współczynnik czasu rzecz.: " << std::setprecision(2) << rt_factor
              << "x czasu rzeczywistego (przetwarza " << total_simulated_s << "s danych w " << (total_time_ms * 1e-3) << "s)\n";
    if (a.slice_mode == "adaptive") {
        std::cout << "  Wyzwalacze okien (Dual)  : " << count_trig << " z liczby zdarzen [N], " << timeout_trig << " z limitu czasu [dt]\n";
    }
    if (!a.viz_dir.empty()) {
        std::cout << "  Wizualizacje zapisano do : " << a.viz_dir << "/ (tryb: " << a.viz_mode
                  << ", motyw: " << a.viz_theme << (a.png ? ", format: PPM + PNG [native C++17]" : ", format: PPM") << ")\n";
    }
    std::cout << "================================================================================\n";

    if (!a.json_path.empty()) {
        std::ofstream jf(a.json_path);
        if (jf.is_open()) {
            jf << "{\n"
               << "  \"sequence\": \"" << seq_p.filename().string() << "\",\n"
               << "  \"sensor_name\": \"" << sensor_cfg.name << "\",\n"
               << "  \"width\": " << W << ",\n"
               << "  \"height\": " << H << ",\n"
               << "  \"slice_mode\": \"" << a.slice_mode << "\",\n"
               << "  \"count_triggered\": " << count_trig << ",\n"
               << "  \"timeout_triggered\": " << timeout_trig << ",\n"
               << "  \"window_ms\": " << a.window_ms << ",\n"
               << "  \"step_ms\": " << a.step_ms << ",\n"
               << "  \"blur\": " << a.blur << ",\n"
               << "  \"tau\": " << a.tau << ",\n"
               << "  \"support\": " << a.support << ",\n"
               << "  \"min_cells\": " << a.min_cells << ",\n"
               << "  \"lag_ms\": " << a.lag_ms << ",\n"
               << "  \"auto_lag\": " << (a.auto_lag ? "true" : "false") << ",\n"
               << "  \"lag_sync_valid\": " << (lag_sync.valid ? "true" : "false") << ",\n"
               << "  \"lag_sync_reason\": \"" << lag_sync.reason << "\",\n"
               << "  \"lag_sync_time_ms\": " << lag_sync.elapsed_ms << ",\n"
               << "  \"no_comp\": " << (a.no_comp ? "true" : "false") << ",\n"
               << "  \"threads\": " << active_threads << ",\n"
               << "  \"log_contrast\": " << (a.log_contrast ? "true" : "false") << ",\n"
               << "  \"use_polarity\": " << (a.use_polarity ? "true" : "false") << ",\n"
               << "  \"detector_mode\": \"" << a.detector_mode << "\",\n"
               << "  \"peak_ratio\": " << a.peak_ratio << ",\n"
               << "  \"warmup_windows\": " << a.warmup << ",\n"
               << "  \"epipolar_enabled\": " << (a.epipolar ? "true" : "false") << ",\n"
               << "  \"foe_source\": \"" << a.foe_source << "\",\n"
               << "  \"nf_min_viol_frac\": " << a.nf_min_viol_frac << ",\n"
               << "  \"nf_max_mean_dot\": " << a.nf_max_mean_dot << ",\n"
               << "  \"irls_iters\": " << a.irls_iters << ",\n"
               << "  \"joint_seg\": " << (a.use_joint_seg ? "true" : "false") << ",\n"
               << "  \"joint_min_imo_cells\": " << a.joint_min_imo_cells << ",\n"
               << "  \"joint_refined_windows\": " << joint_refined_windows << ",\n"
               << "  \"foe_smooth\": " << (a.use_foe_smooth ? "true" : "false") << ",\n"
               << "  \"foe_smoothed_windows\": " << foe_smoothed_windows << ",\n"
               << "  \"foe_coasted_windows\": " << foe_coasted_windows << ",\n"
               << "  \"track_gate\": " << (a.use_track_gate ? "true" : "false") << ",\n"
               << "  \"adaptive_nf\": " << (a.use_adaptive_nf ? "true" : "false") << ",\n"
               << "  \"adaptive_blur\": " << (a.use_adaptive_blur ? "true" : "false") << ",\n"
               << "  \"short_blur_windows\": " << short_blur_windows << ",\n"
               << "  \"consolidate\": " << (a.use_consolidate ? "true" : "false") << ",\n"
               << "  \"merge_gap_cells\": " << a.merge_gap_cells << ",\n"
               << "  \"refine_close\": " << a.refine_close << ",\n"
               << "  \"refine_fill\": " << (a.refine_fill ? "true" : "false") << ",\n"
               << "  \"merged_fragments_total\": " << total_merged_fragments << ",\n"
               << "  \"track_rescued_clusters\": " << total_track_rescued << ",\n"
               << "  \"epipolar_min_speed\": " << a.epipolar_min_speed << ",\n"
               << "  \"processed_windows\": " << processed_windows << ",\n"
               << "  \"processed_events\": " << processed_events << ",\n"
               << "  \"total_imo_events\": " << total_imo_events << ",\n"
               << "  \"total_clusters\": " << total_clusters << ",\n"
               << "  \"avg_iwe_var\": " << avg_iwe_var << ",\n"
               << "  \"avg_iwe_max_peak\": " << avg_iwe_peak << ",\n"
               << "  \"total_time_ms\": " << total_time_ms << ",\n"
               << "  \"avg_window_ms\": " << (processed_windows ? (total_time_ms / processed_windows) : 0.0) << ",\n"
               << "  \"avg_undist_ms\": " << (processed_windows ? (total_undist_ms / processed_windows) : 0.0) << ",\n"
               << "  \"avg_warp_ms\": " << (processed_windows ? (total_warp_ms / processed_windows) : 0.0) << ",\n"
               << "  \"avg_detect_ms\": " << (processed_windows ? (total_det_ms / processed_windows) : 0.0) << ",\n"
               << "  \"avg_epipolar_ms\": " << (processed_windows ? (total_epi_ms / processed_windows) : 0.0) << ",\n"
               << "  \"hailo_enabled\": " << (pipeline.is_hailo_enabled() ? "true" : "false") << ",\n"
               << "  \"hailo_hef\": \"" << a.hailo_hef_path << "\",\n"
               << "  \"hailo_thr\": " << a.hailo_thr << ",\n"
               << "  \"avg_hailo_ms\": " << (processed_windows ? (total_hailo_ms / processed_windows) : 0.0) << ",\n"
               << "  \"tracking_enabled\": " << (a.use_track ? "true" : "false") << ",\n"
               << "  \"avg_track_ms\": " << (processed_windows ? (total_track_ms / processed_windows) : 0.0) << ",\n"
               << "  \"suppressed_flicker_clusters\": " << total_suppressed_flicker << ",\n"
               << "  \"tracked_objects_total\": " << total_tracked_objects << ",\n"
               << "  \"throughput_mev\": " << throughput_mev << ",\n"
               << "  \"rt_factor\": " << rt_factor << "\n"
               << "}\n";
        }
    }

    return 0;
}
