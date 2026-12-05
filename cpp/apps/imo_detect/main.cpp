// imo_detect: Standalone C++ IMO detection and performance benchmark on EVIMO2 sequences
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <memory>

#include "camera.hpp"
#include "calibration.hpp"
#include "rotcomp.hpp"
#include "detector.hpp"
#include "epipolar.hpp"
#include "tracker.hpp"
#include "viz.hpp"
#include "npy.hpp"

using namespace evimo2;

// Lekki trwały wątek roboczy (czysty C++17 STL, zero narzutu spawn/join per okno — idealny pod 4-rdzeniowe ARM RPi 5)
class PersistentWorker {
public:
    PersistentWorker() : th_([this]() { loop(); }) {}
    ~PersistentWorker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_one();
        if (th_.joinable()) th_.join();
    }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = std::move(fn);
            busy_ = true;
        }
        cv_work_.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return !busy_; });
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this]() { return stop_ || busy_; });
                if (stop_ && !busy_) return;
                task = std::move(fn_);
            }
            if (task) task();
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void()> fn_;
    bool busy_ = false;
    bool stop_ = false;
    std::thread th_;
};

struct AppArgs {
    std::string seq_dir;
    double window_ms = 40.0;
    double step_ms = 40.0;
    int max_windows = 40;
    int blur = 3;
    float tau = 0.5f;
    float support = 1.0f;
    int min_cells = 8;
    double lag_ms = LAG_CONST_S * 1e3;
    bool auto_lag = true;                // Automatyczna synchronizacja czasowa IMU-DVS (CMax, ZERO GT)
    std::string out_dir = "";
    std::string json_path = "";
    int warmup = 0;
    bool use_lut = true;                 // Prekomputowana tablica LUT dla O(1) undistort (Raspberry Pi 5)
    bool use_polarity = true;            // Dwukanałowe przetwarzanie polaryzacji ON/OFF (Gallego 2022, Hua 2025)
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

    // Filtr epipolarny FOE (Moduł II: Normal Flow Cheirality — Hua CVPR 2025 / Ren ECCV 2024)
    bool epipolar = false;
    std::string foe_source = "events";   // "events" (autonomiczny SOTA bez Vicona!) lub "oracle" (GT upper bound)
    double epipolar_min_speed = 0.05;    // [m/s] (dla trybu oracle)
    double nf_min_viol_frac = 0.12;      // Min. odsetek naruszeń cheiralności (n . u_epi < -0.05) -> IMO
    double nf_max_mean_dot = 0.37;       // Max średni iloczyn n . u_epi dla IMO (tło ma E=2/pi ≈ 0.637)
    int irls_iters = 2;                  // Liczba iteracji Cauchy-IRLS w estymacji FOE (0 = 1-pass)
    bool use_joint_seg = true;           // Naprzemienny 2. przebieg Joint Segmentation (wykluczanie potwierdzonych IMO)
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

    // Wizualizacja
    std::string viz_dir = "";
    std::string viz_mode = "both";       // "both", "sensor", "warped"
    std::string viz_theme = "dark";      // "dark", "light"
    std::string viz_color = "unified";   // "unified" (jednolity wyrazisty kolor IMO), "clusters"
    std::string viz_boxes = "major";     // "major" (tylko duże obiekty), "none" (czysta maska), "all"
    int viz_min_box_events = 2500;       // Min. zdarzeń w klastrze, by narysować ramkę
    int viz_max_boxes = 5;               // Maks. liczba rysowanych ramek w trybie major
    int viz_stride = 1;
    bool viz_only_imo = false;
    bool png = true;
};

static bool parse_args(int argc, char** argv, AppArgs& a) {
    if (argc < 2) return false;
    a.seq_dir = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&](int k) { return i + k < argc; };
        if (s == "--window-ms" && need(1)) a.window_ms = std::atof(argv[++i]);
        else if (s == "--step-ms" && need(1)) a.step_ms = std::atof(argv[++i]);
        else if (s == "--max-windows" && need(1)) a.max_windows = std::atoi(argv[++i]);
        else if (s == "--blur" && need(1)) a.blur = std::atoi(argv[++i]);
        else if (s == "--tau" && need(1)) a.tau = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--support" && need(1)) a.support = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--min-cells" && need(1)) a.min_cells = std::atoi(argv[++i]);
        else if (s == "--lag-ms" && need(1)) { a.lag_ms = std::atof(argv[++i]); a.auto_lag = false; }
        else if (s == "--auto-lag") a.auto_lag = true;
        else if (s == "--no-auto-lag") a.auto_lag = false;
        else if (s == "--json" && need(1)) a.json_path = argv[++i];
        else if (s == "--warmup" && need(1)) a.warmup = std::atoi(argv[++i]);
        else if (s == "--out" && need(1)) a.out_dir = argv[++i];
        else if (s == "--epipolar") a.epipolar = true;
        else if (s == "--foe-source" && need(1)) a.foe_source = argv[++i];
        else if (s == "--nf-viol-frac" && need(1)) a.nf_min_viol_frac = std::atof(argv[++i]);
        else if (s == "--nf-max-dot" && need(1)) a.nf_max_mean_dot = std::atof(argv[++i]);
        else if (s == "--irls-iters" && need(1)) a.irls_iters = std::atoi(argv[++i]);
        else if (s == "--no-joint-seg") a.use_joint_seg = false;
        else if (s == "--joint-seg") a.use_joint_seg = true;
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
        else return false;
    }
    return true;
}

// Prosty parser JSON dla pliku dataset_intrinsics.json
static bool load_intrinsics(const std::string& path, CameraIntrinsics& intr) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string line;
    auto extract_val = [](const std::string& l) -> double {
        size_t colon = l.find(':');
        if (colon == std::string::npos) return 0.0;
        size_t comma = l.find(',', colon);
        std::string s = l.substr(colon + 1, comma - colon - 1);
        return std::stod(s);
    };
    while (std::getline(f, line)) {
        if (line.find("\"fx\"") != std::string::npos) intr.fx = extract_val(line);
        else if (line.find("\"fy\"") != std::string::npos) intr.fy = extract_val(line);
        else if (line.find("\"cx\"") != std::string::npos) intr.cx = extract_val(line);
        else if (line.find("\"cy\"") != std::string::npos) intr.cy = extract_val(line);
        else if (line.find("\"k1\"") != std::string::npos) intr.k1 = extract_val(line);
        else if (line.find("\"k2\"") != std::string::npos) intr.k2 = extract_val(line);
        else if (line.find("\"k3\"") != std::string::npos) intr.k3 = extract_val(line);
        else if (line.find("\"p1\"") != std::string::npos) intr.p1 = extract_val(line);
        else if (line.find("\"p2\"") != std::string::npos) intr.p2 = extract_val(line);
    }
    return true;
}

int main(int argc, char** argv) {
    AppArgs a;
    if (!parse_args(argc, argv, a)) {
        std::cerr << "Użycie: " << argv[0] << " <katalog_sekwencji> [opcje]\n"
                  << "  --window-ms N   Długość okna w ms (domyślnie 40.0)\n"
                  << "  --step-ms N     Krok przesuwania okna w ms (domyślnie 40.0)\n"
                  << "  --max-windows N Maksymalna liczba okien (domyślnie 40)\n"
                  << "  --blur N        Promień filtru pudełkowego (domyślnie 3)\n"
                  << "  --tau F         Próg niespójności D (domyślnie 0.5)\n"
                  << "  --support F     Mnożnik progu wsparcia S (domyślnie 1.0)\n"
                  << "  --min-cells N   Min. liczba komórek 4x4 w klastrze (domyślnie 8)\n"
                  << "  --lag-ms F      Opóźnienie IMU w ms (domyślnie -15.7)\n"
                  << "  --no-comp       Tryb referencyjny bez kompensacji rotacji (R(t) = I)\n"
                  << "  --detector M    Tryb detektora: residual (domyślny, Moduł I) lub iwe_peak (kontrast IWE)\n"
                  << "  --peak-ratio F  Próg piku dla --detector iwe_peak (domyślnie 1.5)\n"
                  << "  --no-polarity   Wyłącz separację kanałów ON/OFF (tryb agnostyczny do ablacji)\n"
                  << "  --epipolar      Włącz filtr epipolarny Normal Flow Cheirality (Moduł II)\n"
                  << "  --foe-source S  Źródło FOE: events (domyślne, bez GT!) lub oracle (GT velocity)\n"
                  << "  --nf-viol-frac F Min. odsetek naruszeń cheiralności dla IMO (domyślnie 0.12)\n"
                  << "  --nf-max-dot F  Max średni rzut n.u_epi dla IMO (domyślnie 0.37)\n"
                  << "  --irls-iters N  Iteracje Cauchy-IRLS w estymacji FOE (domyślnie 2, 0=1-pass)\n"
                  << "  --no-joint-seg  Wyłącz 2. przebieg Joint Segmentation (wykluczanie potwierdzonych IMO)\n"
                  << "  --no-foe-smooth Wyłącz czasowe wygładzanie FOE na sferze S^2 z kompensacją IMU\n"
                  << "  --no-track-gate Wyłącz pętlę zwrotną Moduł III -> Moduł II (Track-Assisted Gating)\n"
                  << "  --no-adaptive-nf Wyłącz adaptacyjne progi statystyczne + strefę FOE (sztywne 0.12/0.37)\n"
                  << "  --epipolar-min-speed V Min. prędkość kamery w trybie oracle (domyślnie 0.05)\n"
                  << "  --vcam VX VY VZ Wymuszenie wektora prędkości kamery w m/s\n"
                  << "  --out DIR       Katalog wyjściowy wyników numerycznych\n"
                  << "  --json FILE     Zapisz podsumowanie metryk do pliku JSON\n"
                  << "  --viz DIR       Katalog zapisu wizualizacji (włącza rendering klatek)\n"
                  << "  --viz-mode M    Tryb: both (1280x480, domyślny), sensor (640x480), warped (640x480)\n"
                  << "  --viz-theme T   Motyw: dark (neonowy, domyślny), light (papierowy)\n"
                  << "  --viz-color C   Kolorowanie IMO: unified (jednolity neonowy czerwony, domyślny), clusters (tęcza)\n"
                  << "  --viz-boxes B   Ramki Bounding Box: major (tylko duże obiekty, domyślny), none (czysta maska), all\n"
                  << "  --viz-min-box-events N Min. liczba zdarzeń w obiekcie, by narysować ramkę (domyślnie 2500)\n"
                  << "  --no-boxes      Wyłącz całkowicie rysowanie ramek (pokazuj czystą mapę zdarzeń)\n"
                  << "  --viz-stride N  Zapisuj co N-te okno czasowe (domyślnie 1)\n"
                  << "  --viz-only-imo  Zapisuj tylko okna, w których wykryto klastry IMO\n"
                  << "  --png           Generuj pliki PNG obok PPM (domyślnie włączone)\n"
                  << "  --no-png        Pomiń automatyczną konwersję ImageMagick PPM do PNG\n";
        return 1;
    }

    namespace fs = std::filesystem;
    fs::path seq_p(a.seq_dir);

    // 1. Intrinsics
    CameraIntrinsics intr;
    fs::path intr_p = seq_p / "dataset_intrinsics.json";
    if (!load_intrinsics(intr_p.string(), intr)) {
        std::cerr << "Błąd: Nie znaleziono " << intr_p << ". Uruchom scripts/tools/prepare_cpp_data.py\n";
        return 2;
    }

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
        if (p_u8) return p_u8[idx] != 0 ? 1 : 0;
        if (p_i32) return p_i32[idx] != 0 ? 1 : 0;
        return 1;
    };

    // 3. Wczytanie IMU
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
    Mat3 R = default_R_imu2cam();
    Vec3 bias = default_gyro_bias();

    for (size_t i = 0; i < n_imu; ++i) {
        imu_ts[i] = imu_raw[i * 7 + 0];
        Vec3 raw_gyro{imu_raw[i * 7 + 1], imu_raw[i * 7 + 2], imu_raw[i * 7 + 3]};
        cal_w[i] = calibrated_gyro(raw_gyro, R, bias);
        raw_acc[i] = Vec3{imu_raw[i * 7 + 4], imu_raw[i * 7 + 5], imu_raw[i * 7 + 6]};
    }

    // 3b. Wczytanie prędkości liniowej kamery z Vicona WYŁĄCZNIE w trybie referencyjnym --foe-source oracle
    // W domyślnym trybie autonomicznym ("events") plik GT nie jest nawet otwierany z dysku!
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

    double wlen = a.window_ms * 1e-3;
    double step = a.step_ms * 1e-3;

    // Inicjalizacja tablicy LUT dla odwracania dystorsji w czasie rzeczywistym O(1) (Raspberry Pi 5)
    UndistortLUT lut;
    if (a.use_lut) {
        lut.init(intr, DEFAULT_W, DEFAULT_H, 8);
    }

    // Automatyczna synchronizacja czasowa IMU-DVS metodą MAP-CMax (ZERO GT!)
    LagSyncResult lag_sync;
    lag_sync.lag_s = a.lag_ms * 1e-3;
    lag_sync.lag_ms = a.lag_ms;
    lag_sync.reason = a.no_comp ? "disabled" : "manual";
    if (!a.no_comp && a.auto_lag) {
        LagSyncParams sync_p;
        sync_p.use_polarity = a.use_polarity;
        sync_p.prior_lag_s = LAG_CONST_S; // Nominalna stała kalibracji sprzętowej zestawu DVS+IMU (-15.7 ms)
        lag_sync = estimate_imu_lag(
            total_events, get_time, get_x, get_y, get_p,
            imu_ts.data(), cal_w.data(), n_imu,
            intr, a.use_lut ? &lut : nullptr, sync_p
        );
        a.lag_ms = lag_sync.lag_ms;
    }
    double lag_s = a.lag_ms * 1e-3;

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

    std::cout << "================================================================================\n";
    std::cout << "  EVIMO2 IMO DETECTOR v0 (C++ Engine) | Sekwencja: " << seq_p.filename().string() << "\n";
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
    std::cout << " | LUT: " << (a.use_lut ? "Włączona (O(1))" : "Wyłączona (8 iters)");
    std::cout << "\n";
    std::cout << "================================================================================\n";
    std::cout << std::setw(6)  << "Okno"
              << std::setw(12) << "t_c [s]"
              << std::setw(10) << "wlen [ms]"
              << std::setw(12) << "Zdarzeń"
              << std::setw(8)  << "Tryb"
              << std::setw(10) << (a.epipolar ? "Klastry" : "Klastry")
              << std::setw(12) << "Zdarz. IMO"
              << std::setw(12) << "Undistort"
              << std::setw(10) << "Warp"
              << std::setw(10) << "Detect";
    if (a.epipolar) {
        std::cout << std::setw(10) << "Epipolar";
    }
    std::cout << std::setw(12) << "Suma [ms]" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    DetectParams det_params;
    det_params.blur = a.blur;
    det_params.tau = a.tau;
    det_params.support = a.support;
    det_params.min_cells = a.min_cells;

    double total_time_ms = 0.0;
    double total_undist_ms = 0.0;
    double total_warp_ms = 0.0;
    double total_det_ms = 0.0;
    double total_epi_ms = 0.0;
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

    TrackerParams tr_params;
    tr_params.min_hits = a.track_min_hits;
    tr_params.max_age = a.track_max_age;
    tr_params.instant_confirm_events = a.track_instant_events;
    DvsSortTracker tracker(tr_params);
    FoeTemporalSmoother foe_smoother;

    // Tablica LUT została zainicjalizowana przed opcjonalną synchronizacją Auto-Lag powyżej.

    // Bufory wielokrotnego użytku per okno (eliminują zbędne alokacje sterty między oknami)
    EventWindow win;
    win.intr = intr;
    std::vector<float> xs, ys;
    std::vector<double> te;
    std::vector<uint8_t> pol;

    const bool parallel_m1_m2 = (a.threads >= 2 && a.epipolar &&
                                 !a.has_vcam_override && a.foe_source != "oracle");
    std::unique_ptr<PersistentWorker> worker;
    if (parallel_m1_m2) {
        worker = std::make_unique<PersistentWorker>();
    }

    for (size_t win_idx = 0; win_idx < slices.size(); ++win_idx) {
        const auto& slice = slices[win_idx];
        double tc = slice.tc;
        double win_wlen = slice.wlen;
        size_t n = slice.count;
        size_t i0 = slice.i0;

        // 1. Undistort & prep_window (1 przebieg: uzupełnia win.events, te, pol jednocześnie)
        auto t0 = std::chrono::high_resolution_clock::now();

        win.tc = tc;
        win.wlen = win_wlen;
        win.events.resize(n);
        te.resize(n);
        pol.resize(n);

        if (a.use_lut) {
            for (size_t i = 0; i < n; ++i) {
                size_t src = i0 + i;
                float x = get_x(src);
                float y = get_y(src);
                double t_val = get_time(src);
                uint8_t p_val = get_p(src);
                win.events[i].t = t_val;
                win.events[i].px = x;
                win.events[i].py = y;
                win.events[i].bearing = lut.lookup(static_cast<int>(x), static_cast<int>(y));
                win.events[i].p = p_val;
                te[i] = t_val;
                pol[i] = p_val;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                size_t src = i0 + i;
                float x = get_x(src);
                float y = get_y(src);
                double t_val = get_time(src);
                uint8_t p_val = get_p(src);
                double bx = 0.0, by = 0.0;
                undistort_point(x, y, intr, bx, by, 8);
                win.events[i].t = t_val;
                win.events[i].px = x;
                win.events[i].py = y;
                win.events[i].bearing = Vec3{bx, by, 1.0};
                win.events[i].p = p_val;
                te[i] = t_val;
                pol[i] = p_val;
            }
        }

        int nst = std::max(2, static_cast<int>(std::round(win_wlen / 0.001)));
        win.grid.resize(nst + 1);
        double dt_step = win_wlen / static_cast<double>(nst);
        for (int k = 0; k <= nst; ++k) win.grid[k] = slice.t_start + k * dt_step;
        win.kref = nst / 2;

        auto t1 = std::chrono::high_resolution_clock::now();

        // 2. Warp (fuzja z całkowaniem SO(3), bez alokacji M(n_ev))
        xs.resize(n);
        ys.resize(n);
        double effective_lag = a.no_comp ? std::numeric_limits<double>::quiet_NaN() : lag_s;
        warp(win, imu_ts.data(), cal_w.data(), n_imu, effective_lag, xs.data(), ys.data());

        auto t2 = std::chrono::high_resolution_clock::now();

        // 3. Moduł I (+ równoległy Moduł II Pass 1 na 2. wątku roboczym, gdy --threads >= 2)
        DetectParams win_det_params = det_params;
        if (a.use_adaptive_blur) {
            win_det_params.blur = adaptive_blur_radius(det_params.blur, win_wlen);
        }
        bool used_short_blur = (win_det_params.blur < det_params.blur);

        // Stan współdzielony z wątkiem roboczym (zapisywany wyłącznie przez worker przed wait())
        bool par_stationary = false;
        PolarityTimeSurface par_pts;
        TimeSurface par_ts;
        FoePrediction par_pred;
        FoeEstimate par_foe1;
        FoeEstParams par_foe_params;
        par_foe_params.irls_iters = a.irls_iters;

        if (worker) {
            const double* sm_imu_ts = a.no_comp ? nullptr : imu_ts.data();
            const Vec3* sm_cal_w = a.no_comp ? nullptr : cal_w.data();
            const size_t sm_n_imu = a.no_comp ? 0 : n_imu;
            worker->submit([&, sm_imu_ts, sm_cal_w, sm_n_imu]() {
                par_stationary = imu_is_stationary(imu_ts.data(), cal_w.data(), raw_acc.data(), n_imu, tc);
                if (par_stationary) return;
                if (a.use_foe_smooth) {
                    par_pred = foe_smoother.predict(tc, sm_imu_ts, sm_cal_w, sm_n_imu, lag_s);
                }
                const Vec3* vp = par_pred.has_pred ? &par_pred.v_pred : nullptr;
                if (a.use_polarity) {
                    par_pts = build_polarity_time_surfaces(
                        xs.data(), ys.data(), te.data(), pol.data(), n, tc, win_wlen, 2
                    );
                    if (!par_pts.empty()) {
                        par_foe1 = estimate_foe_normal_flow(
                            par_pts, intr, par_foe_params, nullptr, 0, 0, vp
                        );
                    }
                } else {
                    par_ts = build_time_surface(xs.data(), ys.data(), te.data(), n, tc, win_wlen, 2);
                    if (!par_ts.empty()) {
                        par_foe1 = estimate_foe_normal_flow(
                            par_ts, intr, par_foe_params, nullptr, 0, 0, vp
                        );
                    }
                }
            });
        }

        DetectResult res;
        if (a.detector_mode == "iwe_peak") {
            res = detect_imo_iwe_peak(xs.data(), ys.data(), n, win_det_params, a.peak_ratio);
        } else {
            res = detect_imo(xs.data(), ys.data(), te.data(), n, tc, win_det_params,
                             nullptr, nullptr, DEFAULT_W, DEFAULT_H,
                             a.use_polarity ? pol.data() : nullptr);
        }
        auto t2_det_end = std::chrono::high_resolution_clock::now();

        // 3b. Epipolar filter FOE (v2)
        int v1_clusters = res.n_clusters;
        double d_epi = 0.0;
        bool win_joint_refined = false;
        bool win_foe_smoothed = false;
        bool win_foe_coasted = false;
        int win_track_rescued = 0;
        if (a.epipolar) {
            auto t_epi_0 = std::chrono::high_resolution_clock::now();
            NormalFlowFilterParams nf_params;
            nf_params.min_speed = a.epipolar_min_speed;
            nf_params.min_viol_frac = a.nf_min_viol_frac;
            nf_params.max_mean_dot = a.nf_max_mean_dot;
            nf_params.adaptive_thresholds = a.use_adaptive_nf;
            nf_params.enabled = true;

            // Pętla zwrotna Moduł III -> Moduł II: niemutująca predykcja potwierdzonych ścieżek
            std::vector<TrackPrior> track_priors;
            const std::vector<TrackPrior>* priors_ptr = nullptr;
            if (a.use_track && a.use_track_gate) {
                track_priors = tracker.predict_confirmed_priors(
                    tc, &intr,
                    a.no_comp ? nullptr : imu_ts.data(),
                    a.no_comp ? nullptr : cal_w.data(),
                    a.no_comp ? 0 : n_imu, lag_s
                );
                if (!track_priors.empty()) {
                    priors_ptr = &track_priors;
                }
            }

            if (worker) {
                worker->wait();
                if (!par_stationary) {
                    FoeEstimate foe_est;
                    FoeTemporalSmoother* sm_ptr = a.use_foe_smooth ? &foe_smoother : nullptr;
                    const double* sm_imu_ts = a.no_comp ? nullptr : imu_ts.data();
                    const Vec3* sm_cal_w = a.no_comp ? nullptr : cal_w.data();
                    size_t sm_n_imu = a.no_comp ? 0 : n_imu;
                    const FoePrediction* pred_ptr = a.use_foe_smooth ? &par_pred : nullptr;

                    if (a.use_polarity) {
                        if (!par_pts.empty()) {
                            foe_est = joint_foe_and_filter(
                                res, par_pts, intr, par_foe_params, nf_params, a.use_joint_seg, 120,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, lag_s, priors_ptr,
                                nullptr, &par_foe1, pred_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    } else {
                        if (!par_ts.empty()) {
                            foe_est = joint_foe_and_filter(
                                res, par_ts, intr, par_foe_params, nf_params, a.use_joint_seg, 120,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, lag_s, priors_ptr,
                                nullptr, &par_foe1, pred_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    }
                    win_joint_refined = foe_est.joint_refined;
                    win_foe_smoothed = foe_est.smoothed;
                    win_foe_coasted = foe_est.coasted;
                    win_track_rescued = foe_est.n_track_rescued;
                } else if (a.use_foe_smooth) {
                    foe_smoother.reset();
                }
            } else if (a.has_vcam_override || a.foe_source == "oracle") {
                Vec3 v_cam{0.0, 0.0, 0.0};
                bool foe_ready = false;
                if (a.has_vcam_override) {
                    v_cam = a.vcam_override;
                    foe_ready = true;
                } else if (has_cam_vel && !cam_vel_ts.empty()) {
                    auto it = std::lower_bound(cam_vel_ts.begin(), cam_vel_ts.end(), tc);
                    size_t idx = std::distance(cam_vel_ts.begin(), it);
                    if (idx == 0) v_cam = cam_vel_v[0];
                    else if (idx >= cam_vel_ts.size()) v_cam = cam_vel_v.back();
                    else {
                        double dt = cam_vel_ts[idx] - cam_vel_ts[idx - 1];
                        double alpha = (dt > 1e-6) ? (tc - cam_vel_ts[idx - 1]) / dt : 0.0;
                        v_cam = cam_vel_v[idx - 1] * (1.0 - alpha) + cam_vel_v[idx] * alpha;
                    }
                    foe_ready = (v_cam.norm() >= a.epipolar_min_speed);
                }
                if (foe_ready) {
                    std::vector<ClusterCheiralityInfo> cinfo;
                    if (a.use_polarity) {
                        PolarityTimeSurface pts = build_polarity_time_surfaces(
                            xs.data(), ys.data(), te.data(), pol.data(), n, tc, win_wlen, 2
                        );
                        cinfo = filter_clusters_normal_flow(res, pts, v_cam, intr, nf_params, priors_ptr);
                    } else {
                        TimeSurface ts = build_time_surface(xs.data(), ys.data(), te.data(), n, tc, win_wlen, 2);
                        cinfo = filter_clusters_normal_flow(res, ts, v_cam, intr, nf_params, priors_ptr);
                    }
                    for (const auto& ci : cinfo) if (ci.track_rescued) ++win_track_rescued;
                }
            } else {
                // TRYB AUTONOMICZNY 1-WĄTKOWY (identyczny bit-do-bitu z trybem 2-wątkowym)
                if (!imu_is_stationary(imu_ts.data(), cal_w.data(), raw_acc.data(), n_imu, tc)) {
                    FoeEstimate foe_est;
                    FoeTemporalSmoother* sm_ptr = a.use_foe_smooth ? &foe_smoother : nullptr;
                    const double* sm_imu_ts = a.no_comp ? nullptr : imu_ts.data();
                    const Vec3* sm_cal_w = a.no_comp ? nullptr : cal_w.data();
                    size_t sm_n_imu = a.no_comp ? 0 : n_imu;

                    if (a.use_polarity) {
                        PolarityTimeSurface pts = build_polarity_time_surfaces(
                            xs.data(), ys.data(), te.data(), pol.data(), n, tc, win_wlen, 2
                        );
                        if (!pts.empty()) {
                            foe_est = joint_foe_and_filter(
                                res, pts, intr, par_foe_params, nf_params, a.use_joint_seg, 120,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, lag_s, priors_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    } else {
                        TimeSurface ts = build_time_surface(xs.data(), ys.data(), te.data(), n, tc, win_wlen, 2);
                        if (!ts.empty()) {
                            foe_est = joint_foe_and_filter(
                                res, ts, intr, par_foe_params, nf_params, a.use_joint_seg, 120,
                                sm_ptr, tc, sm_imu_ts, sm_cal_w, sm_n_imu, lag_s, priors_ptr
                            );
                        } else if (sm_ptr) {
                            sm_ptr->reset();
                        }
                    }
                    win_joint_refined = foe_est.joint_refined;
                    win_foe_smoothed = foe_est.smoothed;
                    win_foe_coasted = foe_est.coasted;
                    win_track_rescued = foe_est.n_track_rescued;
                } else if (a.use_foe_smooth) {
                    foe_smoother.reset();
                }
            }
            auto t_epi_1 = std::chrono::high_resolution_clock::now();
            d_epi = std::chrono::duration<double, std::milli>(t_epi_1 - t_epi_0).count();
        }

        // 4a. Konsolidacja fragmentów klastrów PO Module II (przed trackerem M3; zero dodanych komórek)
        int win_merged_frags = 0;
        double d_merge = 0.0;
        if (a.use_consolidate && (a.epipolar || a.use_track) && a.merge_gap_cells > 0) {
            auto t_m0 = std::chrono::high_resolution_clock::now();
            int before_merge = res.n_clusters;
            consolidate_imo_clusters(res, xs.data(), ys.data(), n, a.merge_gap_cells);
            if (before_merge > res.n_clusters) {
                win_merged_frags = before_merge - res.n_clusters;
            }
            auto t_m1 = std::chrono::high_resolution_clock::now();
            d_merge = std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
        }

        // 4b. Moduł III: Lekki tracker międzyklatkowy DVS-SORT (6-stanowy Kalman + Węgierski + IMU-CMC)
        double d_track = 0.0;
        TrackStepResult tr_res;
        if (a.use_track) {
            auto t_tr_0 = std::chrono::high_resolution_clock::now();
            tr_res = tracker.filter_detect_result(
                res, xs.data(), ys.data(), n, tc, &intr,
                a.no_comp ? nullptr : imu_ts.data(),
                a.no_comp ? nullptr : cal_w.data(),
                a.no_comp ? 0 : n_imu, lag_s
            );
            // 4c. Domknięcie morfologiczne + wypełnienie dziur WYŁĄCZNIE dla potwierdzonych ścieżek M3
            if (a.use_consolidate && (a.refine_close > 0 || a.refine_fill)) {
                refine_confirmed_mask(res, xs.data(), ys.data(), n, a.refine_close, a.refine_fill);
            }
            auto t_tr_1 = std::chrono::high_resolution_clock::now();
            d_track = d_merge + std::chrono::duration<double, std::milli>(t_tr_1 - t_tr_0).count();
        } else {
            d_epi += d_merge;
        }

        auto t_win_end = std::chrono::high_resolution_clock::now();
        double d_undist = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double d_warp   = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double d_det    = std::chrono::duration<double, std::milli>(t2_det_end - t2).count();
        double d_sum    = std::chrono::duration<double, std::milli>(t_win_end - t0).count();

        IweContrastStats iwe_st;
        if (a.log_contrast) {
            iwe_st = iwe_contrast_stats(xs.data(), ys.data(), n);
        }

        size_t imo_count = 0;
        for (bool b : res.is_imo) imo_count += b;

        bool is_warmup = (static_cast<int>(win_idx) < a.warmup);
        if (!is_warmup) {
            total_undist_ms += d_undist;
            total_warp_ms   += d_warp;
            total_det_ms    += d_det;
            total_epi_ms    += d_epi;
            total_track_ms  += d_track;
            total_time_ms   += d_sum;
            total_iwe_var   += iwe_st.variance;
            total_iwe_peak  += iwe_st.max_peak;
            total_imo_events += imo_count;
            total_clusters  += static_cast<size_t>(res.n_clusters);
            total_suppressed_flicker += static_cast<size_t>(tr_res.n_suppressed_clusters);
            total_tracked_objects += tr_res.tracks.size();
            processed_events += n;
            ++processed_windows;
            if (win_joint_refined) ++joint_refined_windows;
            if (win_foe_smoothed) ++foe_smoothed_windows;
            if (win_foe_coasted) ++foe_coasted_windows;
            total_track_rescued += win_track_rescued;
            if (used_short_blur) ++short_blur_windows;
            total_merged_fragments += win_merged_frags;
        }

        std::cout << std::setw(6)  << (is_warmup ? "warm" : std::to_string(processed_windows))
                  << std::setw(12) << std::fixed << std::setprecision(4) << tc
                  << std::setw(10) << std::fixed << std::setprecision(1) << (win_wlen * 1000.0)
                  << std::setw(12) << n
                  << std::setw(8)  << (a.slice_mode == "adaptive" ? (slice.triggered_by_count ? "[N]" : "[dt]") : "[fix]");
        if (a.epipolar) {
            std::string cl_str = std::to_string(v1_clusters) + "->" + std::to_string(res.n_clusters);
            std::cout << std::setw(10) << cl_str;
        } else {
            std::cout << std::setw(10) << res.n_clusters;
        }
        std::cout << std::setw(12) << imo_count
                  << std::setw(11) << std::setprecision(2) << d_undist << " ms"
                  << std::setw(9)  << std::setprecision(2) << d_warp << " ms"
                  << std::setw(9)  << std::setprecision(2) << d_det << " ms";
        if (a.epipolar) {
            std::cout << std::setw(7) << std::setprecision(2) << d_epi << " ms";
        }
        std::cout << std::setw(11) << std::setprecision(2) << d_sum << " ms" << "\n";

        // 4. Wizualizacja klastrów IMO (jeśli podano --viz)
        if (!a.viz_dir.empty()) {
            bool should_save = true;
            if (a.viz_only_imo && res.n_clusters == 0) should_save = false;
            if ((processed_windows - 1) % a.viz_stride != 0) should_save = false;

            if (should_save) {
                // Wyznaczenie bounding boxów klastrów we współrzędnych sensora
                std::vector<ClusterInfo> sensor_clusters = res.clusters;
                int max_sc_id = 0;
                for (auto& cl : sensor_clusters) {
                    cl.x_min = DEFAULT_W; cl.y_min = DEFAULT_H;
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
                        << " | IMO: " << imo_count << " EV (" << std::setprecision(1) << (100.0 * imo_count / n) << "%)"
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
                                               ss_info.str(), opt);
                } else if (a.viz_mode == "warped") {
                    out_img = render_imo_frame(xs.data(), ys.data(), pol.data(),
                                               res.is_imo, res.event_cluster.data(), n,
                                               res.clusters, "KOMPENSACJA ROTACJI (SO3 WARPED)",
                                               ss_info.str(), opt);
                } else { // "both"
                    ImageRGB left = render_imo_frame(orig_px.data(), orig_py.data(), pol.data(),
                                                     res.is_imo, res.event_cluster.data(), n,
                                                     sensor_clusters, "WIDOK SENSORA (RAW EVENTS)",
                                                     ss_info.str(), opt);
                    ImageRGB right = render_imo_frame(xs.data(), ys.data(), pol.data(),
                                                      res.is_imo, res.event_cluster.data(), n,
                                                      res.clusters, "KOMPENSACJA ROTACJI SO(3)",
                                                      ss_info.str(), opt);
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
                    std::string conv_cmd = "convert \"" + fn_ppm.str() + "\" \"" + fn_png.str() + "\" 2>/dev/null";
                    int rc = std::system(conv_cmd.c_str());
                    (void)rc;
                }
            }
        }
    }

    std::cout << "================================================================================\n";
    std::cout << "  PODSUMOWANIE BENCHMARKU WYDAJNOŚCI C++:\n";
    std::cout << "  Przetworzonych okien     : " << processed_windows << "\n";
    std::cout << "  Przetworzonych zdarzeń   : " << processed_events << "\n";
    std::cout << "  Łączny czas obliczeń     : " << std::fixed << std::setprecision(2) << total_time_ms << " ms\n";
    std::cout << "  Średni czas per okno     : " << (total_time_ms / processed_windows) << " ms "
              << " (undistort: " << (total_undist_ms / processed_windows) << " ms, "
              << "warp: " << (total_warp_ms / processed_windows) << " ms, "
              << "detect: " << (total_det_ms / processed_windows) << " ms";
    if (a.epipolar) {
        std::cout << ", epipolar: " << (total_epi_ms / processed_windows) << " ms";
    }
    if (a.use_track) {
        std::cout << ", track: " << std::setprecision(3) << (total_track_ms / processed_windows) << " ms"
                  << std::setprecision(2);
    }
    std::cout << ")\n";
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

    double throughput_mev = (processed_events / (total_time_ms * 1e-3)) * 1e-6;
    double avg_iwe_var = processed_windows ? (total_iwe_var / processed_windows) : 0.0;
    double avg_iwe_peak = processed_windows ? (total_iwe_peak / processed_windows) : 0.0;
    if (a.log_contrast) {
        std::cout << "  Kontrast IWE (śr.)       : Var = " << std::setprecision(4) << avg_iwe_var
                  << ", Max Peak = " << std::setprecision(1) << avg_iwe_peak << " ev/px\n";
    }
    std::cout << "  Wątki obliczeniowe       : " << (parallel_m1_m2 ? "2 (równoległe M1 || M2 Pass 1)" : "1 (sekwencyjnie)") << "\n";
    std::cout << "  Średnia przepustowość     : " << std::setprecision(2) << throughput_mev << " Mev/s\n";
    double rt_factor = (total_simulated_s * 1000.0) / std::max(total_time_ms, 1e-6);
    std::cout << "  Współczynnik czasu rzecz.: " << std::setprecision(2) << rt_factor
              << "x czasu rzeczywistego (przetwarza " << total_simulated_s << "s danych w " << (total_time_ms * 1e-3) << "s)\n";
    if (a.slice_mode == "adaptive") {
        std::cout << "  Wyzwalacze okien (Dual)  : " << count_trig << " z liczby zdarzen [N], " << timeout_trig << " z limitu czasu [dt]\n";
    }
    if (!a.viz_dir.empty()) {
        std::cout << "  Wizualizacje zapisano do : " << a.viz_dir << "/ (tryb: " << a.viz_mode
                  << ", motyw: " << a.viz_theme << (a.png ? ", format: PPM + PNG" : ", format: PPM") << ")\n";
    }
    std::cout << "================================================================================\n";

    if (!a.json_path.empty()) {
        std::ofstream jf(a.json_path);
        if (jf.is_open()) {
            jf << "{\n"
               << "  \"sequence\": \"" << seq_p.filename().string() << "\",\n"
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
               << "  \"threads\": " << (parallel_m1_m2 ? 2 : 1) << ",\n"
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
