// hil_replay: Hardware-in-the-Loop (HIL) Real-Time Streaming Benchmark over evimo2::ImoPipeline (C++17 STL).
//
// Emulates live sensor streams on Raspberry Pi 5 (or PC x86) using 3 concurrent threads:
//   - Thread 1 (MIPI DVS Producer): paces RawEvent batches every --packet-ms (default 2.0 ms) at wall-clock 1.0x.
//   - Thread 2 (IMU 1 kHz Producer): paces raw 6-axis ImuSample batches at wall-clock 1.0x.
//   - Thread 3 (Consumer + PersistentThreadPool): drains ImoPipeline::try_pop_window() via condition_variable.
//
// Supports 3 physically faithful sensor profiles (exact RadTan + SO(3) camera-IMU geometry preserved):
//   - vga           : full 640x480 EVIMO2 Prophesee Gen3 VGA stream
//   - genx320_crop  : central 320x320 FOV crop (realistic GenX320 pixel density, cx'=cx-160, cy'=cy-80)
//   - genx320_scale : uniform 0.5x scale into 320x320 (worst-case stress test: 100% VGA events on 320x320)
//
// Measures:
//   - Pure ImoPipeline anonymous heap RAM (RssAnon [MB], free of mmap .npy cache) + total VmRSS / VmHWM
//   - Real-time CPU utilization (getrusage %CPU across cores + % of total SoC)
//   - Compute latency (mean / p50 / p95 / p99 / max + stage breakdown) AND End-to-End streaming latency
//   - Streaming PipelineHealth (0 drops, queue depth peak, online async Auto-Sync convergence)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "npy.hpp"
#include "pipeline.hpp"

using namespace evimo2;
namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

namespace {

struct ProcMemStats {
    double vm_rss_mb = 0.0;
    double vm_hwm_mb = 0.0;
    double rss_anon_mb = 0.0;
    double rss_file_mb = 0.0;
};

ProcMemStats read_proc_mem() {
    ProcMemStats st;
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    auto parse_kb = [](const std::string& s) -> double {
        size_t pos = s.find(':');
        if (pos == std::string::npos) return 0.0;
        std::istringstream iss(s.substr(pos + 1));
        double kb = 0.0;
        iss >> kb;
        return kb / 1024.0;
    };
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) st.vm_rss_mb = parse_kb(line);
        else if (line.rfind("VmHWM:", 0) == 0) st.vm_hwm_mb = parse_kb(line);
        else if (line.rfind("RssAnon:", 0) == 0) st.rss_anon_mb = parse_kb(line);
        else if (line.rfind("RssFile:", 0) == 0) st.rss_file_mb = parse_kb(line);
    }
#endif
    return st;
}

struct CpuUsageSnapshot {
    double user_s = 0.0;
    double sys_s = 0.0;
};

CpuUsageSnapshot read_cpu_usage() {
    CpuUsageSnapshot s;
#if defined(__linux__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        s.user_s = static_cast<double>(ru.ru_utime.tv_sec) + static_cast<double>(ru.ru_utime.tv_usec) * 1e-6;
        s.sys_s  = static_cast<double>(ru.ru_stime.tv_sec) + static_cast<double>(ru.ru_stime.tv_usec) * 1e-6;
    }
#endif
    return s;
}

struct DistStats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max_v = 0.0;
};

DistStats compute_dist_stats(std::vector<double> vals) {
    DistStats s;
    if (vals.empty()) return s;
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / static_cast<double>(vals.size());
    std::sort(vals.begin(), vals.end());
    auto pct = [&](double q) -> double {
        const size_t idx = std::min(vals.size() - 1,
            static_cast<size_t>(std::floor(q * static_cast<double>(vals.size() - 1))));
        return vals[idx];
    };
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    s.max_v = vals.back();
    return s;
}

bool load_evimo2_intrinsics(const fs::path& intr_p, CameraIntrinsics& out_intr, int& out_w, int& out_h) {
    if (!fs::exists(intr_p)) return false;
    std::ifstream f(intr_p);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();
    auto parse_key = [&](const std::string& key, double def_val) -> double {
        std::string needle = "\"" + key + "\"";
        size_t pos = content.find(needle);
        if (pos == std::string::npos) return def_val;
        size_t colon = content.find(':', pos + needle.size());
        if (colon == std::string::npos) return def_val;
        try {
            return std::stod(content.substr(colon + 1));
        } catch (...) {
            return def_val;
        }
    };
    out_intr.fx = parse_key("fx", out_intr.fx);
    out_intr.fy = parse_key("fy", out_intr.fy);
    out_intr.cx = parse_key("cx", out_intr.cx);
    out_intr.cy = parse_key("cy", out_intr.cy);
    out_intr.k1 = parse_key("k1", 0.0);
    out_intr.k2 = parse_key("k2", 0.0);
    out_intr.k3 = parse_key("k3", 0.0);
    out_intr.p1 = parse_key("p1", 0.0);
    out_intr.p2 = parse_key("p2", 0.0);
    out_w = static_cast<int>(std::llround(parse_key("res_x", 640.0)));
    out_h = static_cast<int>(std::llround(parse_key("res_y", 480.0)));
    return true;
}

struct HilArgs {
    std::string seq_dir;
    std::string config_path;
    std::string profile = "auto";      // "auto", "vga", "genx320_crop", "genx320_scale"
    std::string json_path;
    int threads_override = 0;          // 0 = use config default
    double packet_ms = 2.0;            // MIPI CSI-2 batch cadence [ms]
    double rate = 1.0;                 // 1.0 = wall-clock real-time; 0.0 = max speed
    double dt_min_ms_override = 0.0;   // 0 = z --config; >0 nadpisuje dt_min_s [ms] (np. 20.0 = 50 Hz)
    int loops = 1;                     // Repeat sequence L times with monotonic timestamps
    int warmup_windows = 5;            // Warmup windows excluded from steady-state latency stats
    int auto_lag_online_override = -1; // -1 = config default, 0 = false, 1 = true
    int auto_lag_async_override = -1;  // -1 = config default, 0 = false, 1 = true
    std::string hailo_hef_path = "";   // Puste = 0 NN CPU; ścieżka .hef = pełny HIL CPU + Hailo-8
    float hailo_thr = 0.35f;           // Próg prawdopodobieństwa PI-RefineNet (DEV-10 Val: 0.35)
    bool quiet = false;
};

void print_usage(const char* prog) {
    std::cerr
        << "Użycie: " << prog << " <seq_dir> [opcje]\n"
        << "Opcje:\n"
        << "  --config <json>         Plik konfiguracji sensora (np. configs/evimo2_prophesee_gen3.json\n"
        << "                          lub configs/rpi5_genx320_mipi.json)\n"
        << "  --profile <tryb>        vga | genx320_crop | genx320_scale | auto (domyślnie: auto)\n"
        << "  --threads <N>           Nadpisz liczbę wątków roboczych (domyślnie z --config)\n"
        << "  --packet-ms <ms>        Odstęp paczek DVS MIPI CSI-2 [ms] (domyślnie: 2.0)\n"
        << "  --dt-min-ms <ms>        Nadpisz minimalne okno Dual-Trigger [ms] (np. 20.0 dla 50 Hz)\n"
        << "  --rate <mnożnik>        Tempo odtwarzania: 1.0 = czas rzeczywisty, 0 = max (domyślnie: 1.0)\n"
        << "  --loops <L>             Liczba powtórzeń sekwencji z monotonicznym zegarem (domyślnie: 1)\n"
        << "  --warmup <W>            Liczba okien rozgrzewki pomijanych w steady-state (domyślnie: 5)\n"
        << "  --auto-lag-online / --no-auto-lag-online\n"
        << "  --auto-lag-async  / --no-auto-lag-async\n"
        << "  --hailo-hef <plik.hef>  Opcjonalny model PI-RefineNet na Hailo-8 (wymaga libhailort)\n"
        << "  --hailo-thr <float>     Próg prawdopodobieństwa PI-RefineNet (domyślnie: 0.35)\n"
        << "  --json <plik>           Zapisz pełną telemetrię HIL do JSON\n"
        << "  --quiet                 Wyłącz wypisywanie co-oknowe\n";
}

bool parse_args(int argc, char** argv, HilArgs& a) {
    if (argc < 2) return false;
    a.seq_dir = argv[1];
    if (a.seq_dir == "-h" || a.seq_dir == "--help") return false;
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&](int k) { return i + k < argc; };
        if (s == "--config" && need(1)) a.config_path = argv[++i];
        else if (s == "--profile" && need(1)) a.profile = argv[++i];
        else if (s == "--threads" && need(1)) a.threads_override = std::atoi(argv[++i]);
        else if (s == "--packet-ms" && need(1)) a.packet_ms = std::atof(argv[++i]);
        else if (s == "--dt-min-ms" && need(1)) a.dt_min_ms_override = std::atof(argv[++i]);
        else if (s == "--rate" && need(1)) a.rate = std::atof(argv[++i]);
        else if (s == "--loops" && need(1)) a.loops = std::max(1, std::atoi(argv[++i]));
        else if (s == "--warmup" && need(1)) a.warmup_windows = std::max(0, std::atoi(argv[++i]));
        else if (s == "--auto-lag-online") a.auto_lag_online_override = 1;
        else if (s == "--no-auto-lag-online") a.auto_lag_online_override = 0;
        else if (s == "--auto-lag-async") a.auto_lag_async_override = 1;
        else if (s == "--no-auto-lag-async") a.auto_lag_async_override = 0;
        else if (s == "--hailo-hef" && need(1)) a.hailo_hef_path = argv[++i];
        else if (s == "--hailo-thr" && need(1)) a.hailo_thr = static_cast<float>(std::atof(argv[++i]));
        else if (s == "--json" && need(1)) a.json_path = argv[++i];
        else if (s == "--quiet") a.quiet = true;
        else {
            std::cerr << "Nieznana opcja: " << s << "\n";
            return false;
        }
    }
    return true;
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    HilArgs args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }

    fs::path seq_p(args.seq_dir);
    if (!fs::exists(seq_p)) {
        std::cerr << "Błąd: Katalog sekwencji nie istnieje: " << args.seq_dir << "\n";
        return 2;
    }

    // 1. Konfiguracja sensora i potoku (z JSON lub domyślna EVIMO2)
    PipelineConfig pcfg;
    if (!args.config_path.empty()) {
        std::string err;
        if (!load_sensor_config_json(args.config_path, pcfg.sensor, &err)) {
            std::cerr << "Błąd wczytywania --config: " << err << "\n";
            return 2;
        }
        pcfg.apply_sensor_defaults();
    } else {
        pcfg.sensor = SensorConfig::evimo2_default();
        pcfg.apply_sensor_defaults();
    }

    if (args.profile == "auto") {
        if (pcfg.sensor.width == 320 && pcfg.sensor.height == 320) {
            args.profile = "genx320_crop";
        } else {
            args.profile = "vga";
        }
    }
    if (args.profile != "vga" && args.profile != "genx320_crop" && args.profile != "genx320_scale") {
        std::cerr << "Błąd: Nieobsługiwany --profile: " << args.profile
                  << " (oczekiwano vga | genx320_crop | genx320_scale)\n";
        return 2;
    }

    // Wczytaj rzeczywistą kalibrację EVIMO2 (intrinsics + IMU), aby warp SO(3) i FOE były w 100% fizyczne
    // również dla emulacji GenX320 (320x320) z pliku EVIMO2 VGA (640x480).
    CameraIntrinsics ev_intr;
    int ev_w = 640, ev_h = 480;
    if (!load_evimo2_intrinsics(seq_p / "dataset_intrinsics.json", ev_intr, ev_w, ev_h)) {
        std::cerr << "Błąd: Brak pliku " << (seq_p / "dataset_intrinsics.json") << "\n";
        return 2;
    }

    const SensorConfig ev_cal_ref = SensorConfig::evimo2_default();
    pcfg.sensor.imu.R_imu2cam = ev_cal_ref.imu.R_imu2cam;
    pcfg.sensor.imu.gyro_bias = ev_cal_ref.imu.gyro_bias;
    pcfg.auto_gyro_bias_online = false; // EVIMO2 replay ma już załadowany skalibrowany bias (nie czekaj na spoczynek)
    pcfg.sensor.imu.nominal_lag_s = ev_cal_ref.imu.nominal_lag_s;
    pcfg.lag_s = ev_cal_ref.imu.nominal_lag_s;
    pcfg.sensor.has_intrinsics = true;

    if (args.profile == "vga") {
        pcfg.sensor.width = ev_w;
        pcfg.sensor.height = ev_h;
        pcfg.sensor.intrinsics = ev_intr;
    } else if (args.profile == "genx320_crop") {
        // Dokładny wycinek środkowy 320x320 z VGA 640x480: (x', y') = (x - 160, y - 80),
        // (cx', cy') = (cx - 160, cy - 80) -> promienie znormalizowane (x'-cx')/fx == (x-cx)/fx są DOKŁADNIE równe!
        pcfg.sensor.width = 320;
        pcfg.sensor.height = 320;
        pcfg.sensor.intrinsics = ev_intr;
        pcfg.sensor.intrinsics.cx = ev_intr.cx - static_cast<double>((ev_w - 320) / 2);
        pcfg.sensor.intrinsics.cy = ev_intr.cy - static_cast<double>((ev_h - 320) / 2);
    } else { // genx320_scale
        // Jednorodne skalowanie 0.5x całej klatki 640x480 -> 320x240 wyśrodkowane w 320x320 (offset y +40):
        // 100% zdarzeń VGA wciśnięte w matrycę 320x320 (ekstremalny test obciążeniowy), z dokładną geometrią RadTan!
        pcfg.sensor.width = 320;
        pcfg.sensor.height = 320;
        pcfg.sensor.intrinsics = ev_intr;
        pcfg.sensor.intrinsics.fx = ev_intr.fx * 0.5;
        pcfg.sensor.intrinsics.fy = ev_intr.fy * 0.5;
        pcfg.sensor.intrinsics.cx = ev_intr.cx * 0.5;
        pcfg.sensor.intrinsics.cy = ev_intr.cy * 0.5 + 40.0;
    }

    if (args.threads_override > 0) pcfg.threads = args.threads_override;
    if (args.dt_min_ms_override > 0.0) pcfg.dt_min_s = args.dt_min_ms_override * 1e-3;
    if (args.auto_lag_online_override >= 0) pcfg.auto_lag_online = (args.auto_lag_online_override == 1);
    if (args.auto_lag_async_override >= 0) pcfg.auto_lag_async = (args.auto_lag_async_override == 1);
    if (!args.hailo_hef_path.empty()) {
        pcfg.hailo_hef_path = args.hailo_hef_path;
        pcfg.hailo_thr = args.hailo_thr;
    }

    // 2. Pomiar czystego śladu pamięciowego (RAM) samego ImoPipeline ZANIM podmapujemy pliki .npy!
    const ProcMemStats mem_before_pipe = read_proc_mem();
    ImoPipeline pipe(pcfg);
    const ProcMemStats mem_after_init = read_proc_mem();

    // 3. Zero-copy mmap plików EVIMO2 (nie zaśmieca RssAnon — trafia do RssFile!)
    NpyArray npy_t((seq_p / "dataset_events_t.npy").string());
    NpyArray npy_xy((seq_p / "dataset_events_xy.npy").string());
    NpyArray npy_p((seq_p / "dataset_events_p.npy").string());
    NpyArray npy_imu((seq_p / "dataset_imu.npy").string());

    const size_t total_file_events = npy_t.size();
    const float* ev_t_f = (npy_t.kind() == 'f' && npy_t.itemsize() == 4) ? static_cast<const float*>(npy_t.data()) : nullptr;
    const double* ev_t_d = (npy_t.kind() == 'f' && npy_t.itemsize() == 8) ? static_cast<const double*>(npy_t.data()) : nullptr;
    if (!ev_t_f && !ev_t_d) {
        std::cerr << "Błąd: Nieobsługiwany typ dataset_events_t.npy\n";
        return 3;
    }
    auto get_t = [&](size_t i) -> double { return ev_t_f ? static_cast<double>(ev_t_f[i]) : ev_t_d[i]; };

    const uint16_t* xy_u16 = (npy_xy.kind() == 'u' && npy_xy.itemsize() == 2) ? static_cast<const uint16_t*>(npy_xy.data()) : nullptr;
    const int32_t*  xy_i32 = (npy_xy.kind() == 'i' && npy_xy.itemsize() == 4) ? static_cast<const int32_t*>(npy_xy.data())  : nullptr;
    const int16_t*  xy_i16 = (npy_xy.kind() == 'i' && npy_xy.itemsize() == 2) ? static_cast<const int16_t*>(npy_xy.data())  : nullptr;
    const uint32_t* xy_u32 = (npy_xy.kind() == 'u' && npy_xy.itemsize() == 4) ? static_cast<const uint32_t*>(npy_xy.data()) : nullptr;
    if (!xy_u16 && !xy_i32 && !xy_i16 && !xy_u32) {
        std::cerr << "Błąd: Nieobsługiwany typ dataset_events_xy.npy\n";
        return 3;
    }
    auto get_xy = [&](size_t i, int& x, int& y) {
        if (xy_u16)      { x = xy_u16[2 * i]; y = xy_u16[2 * i + 1]; }
        else if (xy_i32) { x = xy_i32[2 * i]; y = xy_i32[2 * i + 1]; }
        else if (xy_u32) { x = static_cast<int>(xy_u32[2 * i]); y = static_cast<int>(xy_u32[2 * i + 1]); }
        else             { x = xy_i16[2 * i]; y = xy_i16[2 * i + 1]; }
    };

    const uint8_t* p_u8 = (npy_p.itemsize() == 1) ? static_cast<const uint8_t*>(npy_p.data()) : nullptr;
    const int32_t* p_i32 = (npy_p.itemsize() == 4) ? static_cast<const int32_t*>(npy_p.data()) : nullptr;
    auto get_p = [&](size_t i) -> uint8_t {
        if (p_u8) return p_u8[i] != 0 ? 1 : 0;
        if (p_i32) return p_i32[i] != 0 ? 1 : 0;
        return 1;
    };

    const size_t n_imu_file = npy_imu.shape()[0];
    const double* imu_raw = static_cast<const double*>(npy_imu.data());

    // Wspólny zakres czasowy DVS i IMU w pliku
    const double t_ev_first = get_t(0);
    const double t_ev_last = get_t(total_file_events - 1);
    const double t_imu_first = imu_raw[0];
    const double t_imu_last = imu_raw[(n_imu_file - 1) * 7 + 0];

    const double t_stream_begin = std::max(t_ev_first, t_imu_first) + 0.020;
    const double t_stream_end = std::min(t_ev_last, t_imu_last) - 0.020;
    const double seq_span_s = t_stream_end - t_stream_begin;
    if (seq_span_s <= 0.1) {
        std::cerr << "Błąd: Zbyt krótki wspólny zakres DVS i IMU (" << seq_span_s << " s)\n";
        return 4;
    }

    // Indeksy startowe i końcowe w mmap (wyszukiwanie binarne O(log N))
    auto lower_ev = [&](double target) -> size_t {
        size_t lo = 0, hi = total_file_events;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (get_t(mid) < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    const size_t ev_idx_begin = lower_ev(t_stream_begin);
    const size_t ev_idx_end = lower_ev(t_stream_end);

    size_t imu_idx_begin = 0;
    while (imu_idx_begin < n_imu_file && imu_raw[imu_idx_begin * 7] < t_stream_begin - 0.020) ++imu_idx_begin;
    size_t imu_idx_loop_begin = imu_idx_begin;
    while (imu_idx_loop_begin < n_imu_file && imu_raw[imu_idx_loop_begin * 7] < t_stream_begin) ++imu_idx_loop_begin;
    size_t imu_idx_end = imu_idx_loop_begin;
    while (imu_idx_end < n_imu_file && imu_raw[imu_idx_end * 7] <= t_stream_end) ++imu_idx_end;

    const int crop_x0 = (ev_w - 320) / 2;
    const int crop_y0 = (ev_h - 320) / 2;
    const double pkt_dt_s = std::max(0.0005, args.packet_ms * 1e-3);
    const double loop_stride_s = seq_span_s + 0.004; // 4 ms bezpieczny odstęp między pętlami

    const int n_hw_cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    std::cout << "================================================================================\n";
    std::cout << "  HIL REAL-TIME REPLAY (ImoPipeline C++17 STL) | Sekwencja: " << seq_p.filename().string() << "\n";
    std::cout << "  Profil sensora  : " << args.profile << " (" << pcfg.sensor.width << "x" << pcfg.sensor.height << ")"
              << (args.config_path.empty() ? "" : (" [" + args.config_path + "]")) << "\n";
    std::cout << "  Wątki / Rdzenie : " << pipe.num_threads() << "T compute (na " << n_hw_cores << " rdzeniach CPU)"
              << " + 2 wątki I/O (MIPI DVS " << std::fixed << std::setprecision(1) << args.packet_ms << " ms + IMU 1 kHz)\n";
    std::cout << "  Tryb HIL        : tempo " << std::setprecision(2) << args.rate << "x RT"
              << " | pętle: " << args.loops << " (" << (seq_span_s * args.loops) << " s strumienia)"
              << " | Auto-Sync online: " << (pcfg.auto_lag_online ? (pcfg.auto_lag_async ? "ASYNC" : "SYNC") : "OFF") << "\n";
    std::cout << "  Okienkowanie    : " << (pcfg.slice_mode == SliceMode::Adaptive ? "adaptive" : "fixed")
              << " (N_target=" << pcfg.n_target << ", dt=[" << (pcfg.dt_min_s * 1e3)
              << ".." << (pcfg.dt_max_s * 1e3) << "] ms, blur=" << pcfg.blur << ")\n";
    std::cout << "================================================================================\n";

    // 4. Synchronizacja 3 wątków HIL: MIPI DVS + IMU 1 kHz -> CV (data_seq, zero lost wakeup) -> Consumer
    std::mutex cv_mu;
    std::condition_variable cv_data;
    uint64_t data_seq = 0;
    std::atomic<bool> dvs_done{false};
    std::atomic<bool> imu_done{false};
    std::atomic<uint64_t> pushed_events{0};
    std::atomic<uint64_t> pushed_packets{0};
    std::atomic<uint64_t> pushed_imu{0};

    auto notify_consumer = [&]() {
        {
            std::lock_guard<std::mutex> lk(cv_mu);
            ++data_seq;
        }
        cv_data.notify_one();
    };

    // Wspólny punkt startu czasu rzeczywistego (daje 20 ms na uruchomienie wątków)
    const auto t_wall_0 = SteadyClock::now() + std::chrono::milliseconds(20);
    const CpuUsageSnapshot cpu_before = read_cpu_usage();

    auto pace_until_stream_t = [&](double rel_t_s) {
        if (args.rate <= 0.0) return;
        const auto offset = std::chrono::duration_cast<SteadyClock::duration>(
            std::chrono::duration<double>(rel_t_s / args.rate)
        );
        const auto target = t_wall_0 + offset;
        if (SteadyClock::now() < target) {
            std::this_thread::sleep_until(target);
        }
    };

    // Wątek 1: Emulacja strumienia kamery DVS MIPI CSI-2 (paczki co packet_ms)
    std::thread th_dvs([&]() {
        std::vector<RawEvent> batch;
        batch.reserve(16384);
        for (int lp = 0; lp < args.loops; ++lp) {
            const double t_off = static_cast<double>(lp) * loop_stride_s;
            size_t i = ev_idx_begin;
            while (i < ev_idx_end) {
                const double t_pkt_start = get_t(i);
                const double t_pkt_limit = std::min(t_stream_end, t_pkt_start + pkt_dt_s);
                batch.clear();
                while (i < ev_idx_end) {
                    const double ti = get_t(i);
                    if (ti > t_pkt_limit && !batch.empty()) break;
                    int x = 0, y = 0;
                    get_xy(i, x, y);
                    const double t_mono = (ti - t_stream_begin) + t_off;
                    if (args.profile == "vga") {
                        if (x >= 0 && x < pcfg.sensor.width && y >= 0 && y < pcfg.sensor.height) {
                            batch.push_back(RawEvent{t_mono, static_cast<uint16_t>(x), static_cast<uint16_t>(y), get_p(i)});
                        }
                    } else if (args.profile == "genx320_crop") {
                        const int cx = x - crop_x0;
                        const int cy = y - crop_y0;
                        if (cx >= 0 && cx < 320 && cy >= 0 && cy < 320) {
                            batch.push_back(RawEvent{t_mono, static_cast<uint16_t>(cx), static_cast<uint16_t>(cy), get_p(i)});
                        }
                    } else { // genx320_scale
                        const int sx = x >> 1;
                        const int sy = (y >> 1) + 40;
                        if (sx >= 0 && sx < 320 && sy >= 0 && sy < 320) {
                            batch.push_back(RawEvent{t_mono, static_cast<uint16_t>(sx), static_cast<uint16_t>(sy), get_p(i)});
                        }
                    }
                    ++i;
                }
                const double rel_end = (t_pkt_limit - t_stream_begin) + t_off;
                pace_until_stream_t(rel_end);
                if (!batch.empty()) {
                    pipe.push_events(batch.data(), batch.size());
                    pushed_events.fetch_add(batch.size(), std::memory_order_relaxed);
                    pushed_packets.fetch_add(1, std::memory_order_relaxed);
                    notify_consumer();
                }
            }
        }
        dvs_done.store(true, std::memory_order_release);
        notify_consumer();
    });

    // Wątek 2: Emulacja strumienia 6-osiowego IMU ~1000 Hz (paczki co 2 ms po ~2 próbki)
    std::thread th_imu([&]() {
        std::vector<ImuSample> batch;
        batch.reserve(16);
        for (int lp = 0; lp < args.loops; ++lp) {
            const double t_off = static_cast<double>(lp) * loop_stride_s;
            size_t i = (lp == 0) ? imu_idx_begin : imu_idx_loop_begin;
            while (i < imu_idx_end) {
                const double t0 = imu_raw[i * 7 + 0];
                const double t_lim = t0 + 0.002; // 2 ms kadencja I2C/SPI burst (~2 próbki)
                batch.clear();
                while (i < imu_idx_end && imu_raw[i * 7 + 0] <= t_lim) {
                    const double ti = imu_raw[i * 7 + 0];
                    const double t_mono = (ti - t_stream_begin) + t_off;
                    ImuSample s;
                    s.t = t_mono;
                    s.gyro = Vec3{imu_raw[i * 7 + 1], imu_raw[i * 7 + 2], imu_raw[i * 7 + 3]};
                    s.acc  = Vec3{imu_raw[i * 7 + 4], imu_raw[i * 7 + 5], imu_raw[i * 7 + 6]};
                    batch.push_back(s);
                    ++i;
                }
                if (!batch.empty()) {
                    const double rel_t = std::max(0.0, batch.back().t);
                    pace_until_stream_t(rel_t);
                    pipe.push_imu(batch.data(), batch.size());
                    pushed_imu.fetch_add(batch.size(), std::memory_order_relaxed);
                    notify_consumer();
                }
            }
        }
        imu_done.store(true, std::memory_order_release);
        notify_consumer();
    });

    // Wątek 3 (główny): Konsument ImoPipeline::try_pop_window() + pełna telemetria czasu rzeczywistego
    std::vector<double> compute_all_ms, compute_ss_ms;
    std::vector<double> e2e_all_ms, e2e_ss_ms;
    double sum_undist = 0.0, sum_warp = 0.0, sum_det = 0.0, sum_epi = 0.0, sum_hailo = 0.0, sum_track = 0.0;
    double sum_wlen_s = 0.0;
    uint64_t processed_windows = 0;
    uint64_t steady_windows = 0;
    uint64_t within_wlen_all = 0;
    uint64_t within_wlen_ss = 0;
    uint64_t processed_events_ss = 0;
    uint64_t total_imo_events = 0;
    uint64_t total_tracks_sum = 0;
    uint64_t degraded_windows = 0;
    double max_imu_gap_ms = 0.0;
    size_t peak_buffered_events = 0;
    double peak_rss_anon_mb = mem_after_init.rss_anon_mb;
    double peak_vm_rss_mb = mem_after_init.vm_rss_mb;
    const double steady_min_tc = pcfg.auto_lag_online ? (pcfg.auto_lag_warmup_s + 0.5) : 0.0;

    PipelineOutput out;
    while (true) {
        uint64_t seen_seq = 0;
        {
            std::lock_guard<std::mutex> lk(cv_mu);
            seen_seq = data_seq;
        }
        bool got_any = false;
        while (pipe.try_pop_window(out)) {
            got_any = true;
            const auto t_done = SteadyClock::now();
            ++processed_windows;

            const size_t cur_buf = pipe.buffered_events();
            if (cur_buf > peak_buffered_events) peak_buffered_events = cur_buf;

            const double t_end_win = out.tc + 0.5 * out.wlen;
            double e2e_ms = out.total_ms;
            if (args.rate > 0.0) {
                const auto expected_end_wall = t_wall_0 + std::chrono::duration_cast<SteadyClock::duration>(
                    std::chrono::duration<double>(t_end_win / args.rate)
                );
                e2e_ms = std::chrono::duration<double, std::milli>(t_done - expected_end_wall).count();
            }

            compute_all_ms.push_back(out.total_ms);
            e2e_all_ms.push_back(e2e_ms);
            const bool ok_rt = (out.total_ms <= out.wlen * 1000.0);
            if (ok_rt) ++within_wlen_all;

            if (out.health.degraded()) ++degraded_windows;
            if (out.health.imu_gap_ms > max_imu_gap_ms) max_imu_gap_ms = out.health.imu_gap_ms;
            total_imo_events += out.imo_event_count;
            total_tracks_sum += out.tracking.tracks.size();

            if (static_cast<int>(processed_windows) > args.warmup_windows && out.tc >= steady_min_tc) {
                ++steady_windows;
                compute_ss_ms.push_back(out.total_ms);
                e2e_ss_ms.push_back(e2e_ms);
                if (ok_rt) ++within_wlen_ss;
                sum_undist += out.undist_ms;
                sum_warp += out.warp_ms;
                sum_det += out.detect_ms;
                sum_epi += out.epipolar_ms;
                sum_hailo += out.hailo_ms;
                sum_track += out.track_ms;
                sum_wlen_s += out.wlen;
                processed_events_ss += out.n_events;
            }

            if ((processed_windows % 10) == 0) {
                const ProcMemStats pm = read_proc_mem();
                if (pm.rss_anon_mb > peak_rss_anon_mb) peak_rss_anon_mb = pm.rss_anon_mb;
                if (pm.vm_rss_mb > peak_vm_rss_mb) peak_vm_rss_mb = pm.vm_rss_mb;
            }

            if (!args.quiet && (processed_windows <= 5 || (processed_windows % 25) == 0)) {
                std::cout << "  win " << std::setw(4) << processed_windows
                          << " | t_c=" << std::setw(6) << std::fixed << std::setprecision(3) << out.tc << " s"
                          << " | wlen=" << std::setw(5) << std::setprecision(1) << (out.wlen * 1e3) << " ms"
                          << " | N=" << std::setw(6) << out.n_events
                          << " | comp=" << std::setw(5) << std::setprecision(2) << out.total_ms << " ms"
                          << " | e2e=" << std::setw(6) << e2e_ms << " ms"
                          << " | q=" << std::setw(5) << cur_buf
                          << " | trk=" << out.tracking.tracks.size() << "\n";
            }
        }

        if (dvs_done.load(std::memory_order_acquire) && imu_done.load(std::memory_order_acquire)) {
            if (!got_any) break;
        } else if (!got_any) {
            std::unique_lock<std::mutex> lk(cv_mu);
            cv_data.wait_for(lk, std::chrono::milliseconds(2), [&]() {
                return data_seq != seen_seq ||
                       (dvs_done.load(std::memory_order_acquire) && imu_done.load(std::memory_order_acquire));
            });
        }
    }

    th_dvs.join();
    th_imu.join();
    pipe.wait_auto_lag();

    const auto t_wall_end = SteadyClock::now();
    const CpuUsageSnapshot cpu_after = read_cpu_usage();
    const ProcMemStats mem_end = read_proc_mem();
    if (mem_end.rss_anon_mb > peak_rss_anon_mb) peak_rss_anon_mb = mem_end.rss_anon_mb;
    if (mem_end.vm_rss_mb > peak_vm_rss_mb) peak_vm_rss_mb = mem_end.vm_rss_mb;

    const double wall_s = std::max(1e-6, std::chrono::duration<double>(t_wall_end - t_wall_0).count());
    const double cpu_user_s = std::max(0.0, cpu_after.user_s - cpu_before.user_s);
    const double cpu_sys_s  = std::max(0.0, cpu_after.sys_s - cpu_before.sys_s);
    const double cpu_total_s = cpu_user_s + cpu_sys_s;
    const double cpu_pct_cores = 100.0 * cpu_total_s / wall_s;
    const double cpu_pct_soc = cpu_pct_cores / static_cast<double>(n_hw_cores);

    const DistStats comp_ss = compute_dist_stats(compute_ss_ms.empty() ? compute_all_ms : compute_ss_ms);
    const DistStats e2e_ss = compute_dist_stats(e2e_ss_ms.empty() ? e2e_all_ms : e2e_ss_ms);
    const double n_ss = static_cast<double>(std::max<uint64_t>(1, steady_windows));
    const double avg_comp_ms = comp_ss.mean;
    const double avg_wlen_ms = (steady_windows > 0) ? (sum_wlen_s * 1000.0 / n_ss) : 0.0;
    const double compute_rt_factor = (avg_comp_ms > 1e-6 && avg_wlen_ms > 0.0) ? (avg_wlen_ms / avg_comp_ms) : 0.0;
    const double compute_mev_s = (steady_windows > 0 && comp_ss.mean > 1e-6)
        ? (static_cast<double>(processed_events_ss) / (comp_ss.mean * 1e-3 * n_ss) / 1e6) : 0.0;
    const double stream_mev_s = (static_cast<double>(pushed_events.load()) / (seq_span_s * args.loops)) / 1e6;
    const double within_pct_ss = (steady_windows > 0)
        ? (100.0 * static_cast<double>(within_wlen_ss) / static_cast<double>(steady_windows)) : 0.0;

    const double pipe_init_anon_mb = std::max(0.0, mem_after_init.rss_anon_mb - mem_before_pipe.rss_anon_mb);
    const double pipe_peak_anon_mb = std::max(0.0, peak_rss_anon_mb - mem_before_pipe.rss_anon_mb);
    const LagSyncResult sync_res = pipe.last_lag_sync();

    std::cout << "================================================================================\n";
    std::cout << "  PODSUMOWANIE HIL REAL-TIME STREAMING (" << args.profile << ", " << pipe.num_threads() << "T"
              << (pipe.is_hailo_enabled() ? " + HAILO-8 NPU" : " CPU 0 NN") << ")\n";
    if (pipe.is_hailo_enabled()) {
        std::cout << "  Akcelerator Hailo-8      : " << args.hailo_hef_path << " (thr=" << args.hailo_thr << ", UINT8 DMA)\n";
    }
    std::cout << "  Czas ściany / strumienia : " << std::fixed << std::setprecision(2) << wall_s
              << " s / " << (seq_span_s * args.loops) << " s | Przepływ strumienia: " << stream_mev_s << " Mev/s\n";
    std::cout << "  Okna (steady / łącznie)  : " << steady_windows << " / " << processed_windows
              << " | Zdarzeń wciśnięto: " << pushed_events.load() << " (" << pushed_packets.load() << " paczek)\n";
    std::cout << "  Czas obliczeń (steady)   : śr. " << avg_comp_ms << " ms | p50=" << comp_ss.p50
              << " | p95=" << comp_ss.p95 << " | p99=" << comp_ss.p99 << " | max=" << comp_ss.max_v << " ms\n";
    std::cout << "    Rozbicie etapów [ms]   : undist=" << (sum_undist / n_ss)
              << ", warp=" << (sum_warp / n_ss)
              << ", detect=" << (sum_det / n_ss)
              << ", epipolar=" << (sum_epi / n_ss);
    if (pipe.is_hailo_enabled()) {
        std::cout << ", hailo=" << (sum_hailo / n_ss);
    }
    std::cout << ", track=" << (sum_track / n_ss) << "\n";
    std::cout << "  Latencja End-to-End (ss) : śr. " << e2e_ss.mean << " ms | p50=" << e2e_ss.p50
              << " | p95=" << e2e_ss.p95 << " | p99=" << e2e_ss.p99 << " | max=" << e2e_ss.max_v << " ms\n";
    std::cout << "  Wydajność compute        : " << compute_rt_factor << "x RT (okna <= wlen: "
              << within_wlen_ss << "/" << steady_windows << " = " << std::setprecision(1) << within_pct_ss
              << "%) | " << std::setprecision(2) << compute_mev_s << " Mev/s\n";
    std::cout << "  Obciążenie CPU (getrusage): " << std::setprecision(1) << cpu_pct_cores
              << "% (rdzeni) = " << cpu_pct_soc << "% całego SoC (" << n_hw_cores << " rdzenie; user="
              << std::setprecision(2) << cpu_user_s << "s, sys=" << cpu_sys_s << "s)\n";
    std::cout << "  Pamięć RAM (czysta heap) : ImoPipeline init=" << std::setprecision(2) << pipe_init_anon_mb
              << " MB | szczyt RssAnon=" << peak_rss_anon_mb << " MB (delta=" << pipe_peak_anon_mb
              << " MB) | VmHWM=" << mem_end.vm_hwm_mb << " MB\n";
    std::cout << "  Zdrowie strumienia (HIL) : drops_ev=" << pipe.total_events_dropped()
              << " | drops_imu=" << pipe.total_imu_samples_dropped()
              << " | nonmono=" << pipe.total_events_nonmonotonic()
              << " | degraded_win=" << degraded_windows
              << " | max_queue=" << peak_buffered_events
              << " | max_imu_gap=" << std::setprecision(2) << max_imu_gap_ms << " ms\n";
    if (pcfg.auto_lag_online) {
        std::cout << "  Online Auto-Sync (HIL)   : done=" << (pipe.is_auto_lag_done() ? "TAK" : "NIE")
                  << " | d=" << std::setprecision(2) << (pipe.lag_s() * 1e3) << " ms"
                  << " (" << (sync_res.valid ? "CMax OK" : ("fallback: " + sync_res.reason)) << ")\n";
    }
    std::cout << "================================================================================\n";

    if (!args.json_path.empty()) {
        fs::path jp(args.json_path);
        if (jp.has_parent_path()) fs::create_directories(jp.parent_path());
        std::ofstream jf(args.json_path);
        jf << std::fixed << std::setprecision(4);
        jf << "{\n"
           << "  \"sequence\": \"" << json_escape(seq_p.filename().string()) << "\",\n"
           << "  \"profile\": \"" << json_escape(args.profile) << "\",\n"
           << "  \"config\": \"" << json_escape(args.config_path) << "\",\n"
           << "  \"width\": " << pcfg.sensor.width << ",\n"
           << "  \"height\": " << pcfg.sensor.height << ",\n"
           << "  \"threads\": " << pipe.num_threads() << ",\n"
           << "  \"hw_cores\": " << n_hw_cores << ",\n"
           << "  \"packet_ms\": " << args.packet_ms << ",\n"
           << "  \"rate\": " << args.rate << ",\n"
           << "  \"loops\": " << args.loops << ",\n"
           << "  \"stream_duration_s\": " << (seq_span_s * args.loops) << ",\n"
           << "  \"wall_duration_s\": " << wall_s << ",\n"
           << "  \"stream_mev_s\": " << stream_mev_s << ",\n"
           << "  \"pushed_events\": " << pushed_events.load() << ",\n"
           << "  \"pushed_packets\": " << pushed_packets.load() << ",\n"
           << "  \"pushed_imu\": " << pushed_imu.load() << ",\n"
           << "  \"processed_windows\": " << processed_windows << ",\n"
           << "  \"steady_windows\": " << steady_windows << ",\n"
           << "  \"within_wlen_ss\": " << within_wlen_ss << ",\n"
           << "  \"within_wlen_pct_ss\": " << within_pct_ss << ",\n"
           << "  \"avg_wlen_ms\": " << avg_wlen_ms << ",\n"
           << "  \"compute_rt_factor\": " << compute_rt_factor << ",\n"
           << "  \"compute_mev_s\": " << compute_mev_s << ",\n"
           << "  \"compute_ms\": {\"mean\": " << comp_ss.mean << ", \"p50\": " << comp_ss.p50
           << ", \"p95\": " << comp_ss.p95 << ", \"p99\": " << comp_ss.p99 << ", \"max\": " << comp_ss.max_v << "},\n"
           << "  \"stages_ms\": {\"undist\": " << (sum_undist / n_ss) << ", \"warp\": " << (sum_warp / n_ss)
           << ", \"detect\": " << (sum_det / n_ss) << ", \"epipolar\": " << (sum_epi / n_ss)
           << ", \"hailo\": " << (sum_hailo / n_ss) << ", \"track\": " << (sum_track / n_ss) << "},\n"
           << "  \"hailo\": {\"enabled\": " << (pipe.is_hailo_enabled() ? "true" : "false")
           << ", \"hef\": \"" << json_escape(args.hailo_hef_path) << "\", \"thr\": " << args.hailo_thr << "},\n"
           << "  \"e2e_ms\": {\"mean\": " << e2e_ss.mean << ", \"p50\": " << e2e_ss.p50
           << ", \"p95\": " << e2e_ss.p95 << ", \"p99\": " << e2e_ss.p99 << ", \"max\": " << e2e_ss.max_v << "},\n"
           << "  \"cpu\": {\"pct_cores\": " << cpu_pct_cores << ", \"pct_soc\": " << cpu_pct_soc
           << ", \"user_s\": " << cpu_user_s << ", \"sys_s\": " << cpu_sys_s << "},\n"
           << "  \"memory_mb\": {\"before_pipe_anon\": " << mem_before_pipe.rss_anon_mb
           << ", \"after_init_anon\": " << mem_after_init.rss_anon_mb
           << ", \"pipe_init_delta_anon\": " << pipe_init_anon_mb
           << ", \"peak_rss_anon\": " << peak_rss_anon_mb
           << ", \"pipe_peak_delta_anon\": " << pipe_peak_anon_mb
           << ", \"peak_vm_rss\": " << peak_vm_rss_mb
           << ", \"vm_hwm\": " << mem_end.vm_hwm_mb << "},\n"
           << "  \"health\": {\"events_dropped\": " << pipe.total_events_dropped()
           << ", \"imu_dropped\": " << pipe.total_imu_samples_dropped()
           << ", \"events_nonmonotonic\": " << pipe.total_events_nonmonotonic()
           << ", \"degraded_windows\": " << degraded_windows
           << ", \"peak_buffered_events\": " << peak_buffered_events
           << ", \"max_imu_gap_ms\": " << max_imu_gap_ms << "},\n"
           << "  \"auto_lag\": {\"online\": " << (pcfg.auto_lag_online ? "true" : "false")
           << ", \"async\": " << (pcfg.auto_lag_async ? "true" : "false")
           << ", \"done\": " << (pipe.is_auto_lag_done() ? "true" : "false")
           << ", \"valid\": " << (sync_res.valid ? "true" : "false")
           << ", \"lag_ms\": " << (pipe.lag_s() * 1e3)
           << ", \"reason\": \"" << json_escape(sync_res.reason) << "\"},\n"
           << "  \"total_imo_events\": " << total_imo_events << ",\n"
           << "  \"total_tracks_sum\": " << total_tracks_sum << "\n"
           << "}\n";
    }
    return 0;
}
