// Standalone EVIMO2v2 benchmark runner for unmodified upstream EMSGC
// (Zhou et al., IEEE TNNLS 2021/2023, HKUST-Aerial-Robotics/EMSGC).
//
// Executes the exact official EMSGC pipeline per event window without ROS,
// measures wall-clock runtime with std::chrono::high_resolution_clock,
// and exports per-event cluster labels for apples-to-apples evaluation.

#include <glog/logging.h>
#include <emsgc/core/event_motion_segmentation.h>

#include "config.hpp"
#include "npy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

struct WindowSpec {
  int win_id = 0;
  size_t i0 = 0;
  size_t i1 = 0;
  double t_start = 0.0;
  double t_end = 0.0;
};

static std::vector<WindowSpec> load_windows_file(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("Cannot open windows file: " + path);
  }
  std::vector<WindowSpec> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    WindowSpec w;
    if (iss >> w.win_id >> w.i0 >> w.i1 >> w.t_start >> w.t_end) {
      out.push_back(w);
    }
  }
  return out;
}

static void write_emsgc_calib_yaml(const fs::path& calib_yaml_path,
                                   const evimo2::CameraIntrinsics& intr,
                                   int width, int height) {
  std::ofstream f(calib_yaml_path);
  if (!f.is_open()) {
    throw std::runtime_error("Cannot write calib.yaml: " + calib_yaml_path.string());
  }
  f << std::setprecision(12);
  f << "image_width: " << width << "\n";
  f << "image_height: " << height << "\n";
  f << "camera_name: EVIMO2_Prophesee_Gen3_VGA\n";
  f << "camera_matrix:\n";
  f << "  rows: 3\n";
  f << "  cols: 3\n";
  f << "  data: [" << intr.fx << ", 0.0, " << intr.cx << ", "
    << "0.0, " << intr.fy << ", " << intr.cy << ", "
    << "0.0, 0.0, 1.0]\n";
  f << "distortion_model: radtan\n";
  f << "distortion_coefficients:\n";
  f << "  rows: 1\n";
  f << "  cols: 4\n";
  f << "  data: [" << intr.k1 << ", " << intr.k2 << ", " << intr.p1 << ", " << intr.p2 << "]\n";
}

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  FLAGS_minloglevel = 2;  // Suppress verbose LOG(INFO) spam during timed benchmark
  FLAGS_logtostderr = true;

  if (argc < 2) {
    std::cerr << "Usage: emsgc_evimo2_runner <seq_dir> --windows <file> --cfg <yaml> --out <dir> "
                 "[--max-events 30000] [--width 640] [--height 480]\n";
    return 1;
  }

  std::string seq_dir = argv[1];
  std::string windows_path;
  std::string cfg_path;
  std::string out_dir;
  size_t max_events = 30000;
  int width = 640;
  int height = 480;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--windows" && i + 1 < argc) windows_path = argv[++i];
    else if (a == "--cfg" && i + 1 < argc) cfg_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--max-events" && i + 1 < argc) max_events = static_cast<size_t>(std::stoul(argv[++i]));
    else if (a == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
    else if (a == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
  }

  if (windows_path.empty() || cfg_path.empty() || out_dir.empty()) {
    std::cerr << "Missing required --windows, --cfg, or --out argument.\n";
    return 1;
  }

  fs::create_directories(out_dir);

  // Load EVIMO2 intrinsics and write EMSGC calib.yaml
  evimo2::CameraIntrinsics intr{};
  int jw = 0, jh = 0;
  std::string intr_err;
  if (!evimo2::load_intrinsics_json((fs::path(seq_dir) / "dataset_intrinsics.json").string(),
                                    intr, &jw, &jh, &intr_err)) {
    std::cerr << "Failed to load intrinsics: " << intr_err << "\n";
    return 2;
  }
  write_emsgc_calib_yaml(fs::path(out_dir) / "calib.yaml", intr, width, height);

  // Memory-map .npy events directly
  NpyArray npy_t((fs::path(seq_dir) / "dataset_events_t.npy").string());
  NpyArray npy_xy((fs::path(seq_dir) / "dataset_events_xy.npy").string());
  NpyArray npy_p((fs::path(seq_dir) / "dataset_events_p.npy").string());

  const size_t total_events = npy_t.size();
  std::vector<double> t_ev(total_events);
  std::vector<uint16_t> xy_ev(2 * total_events);
  std::vector<uint8_t> p_ev(total_events);

  npy_t.visit([&](const auto* ptr) {
    for (size_t i = 0; i < total_events; ++i) t_ev[i] = static_cast<double>(ptr[i]);
  });
  npy_xy.visit([&](const auto* ptr) {
    for (size_t i = 0; i < 2 * total_events; ++i) xy_ev[i] = static_cast<uint16_t>(ptr[i]);
  });
  npy_p.visit([&](const auto* ptr) {
    for (size_t i = 0; i < total_events; ++i) p_ev[i] = (ptr[i] != 0) ? 1 : 0;
  });

  auto windows = load_windows_file(windows_path);

  // Initialize official EMSGC core
  emsgc::core::EventMotionSegmentation ems;
  ems.loadCalibInfo(out_dir, false);
  ems.loadBaseOptions(cfg_path);

  std::ofstream summary_f(fs::path(out_dir) / "summary.json");
  summary_f << "{\n  \"max_events\": " << max_events << ",\n  \"windows\": [\n";

  for (size_t wi = 0; wi < windows.size(); ++wi) {
    const auto& w = windows[wi];
    const size_t n_full = (w.i1 > w.i0) ? (w.i1 - w.i0) : 0;

    // Select events (all if n_full <= max_events or max_events == 0, else uniform stride)
    ems.events_.clear();
    const double t_base = (n_full > 0) ? t_ev[w.i0] : w.t_start;
    const double t_shift = 1.0;  // keep ros::Time strictly positive

    if (n_full > 0) {
      if (max_events == 0 || n_full <= max_events) {
        for (size_t k = 0; k < n_full; ++k) {
          size_t idx = w.i0 + k;
          int ex = static_cast<int>(xy_ev[2 * idx]);
          int ey = static_cast<int>(xy_ev[2 * idx + 1]);
          if (ex < 0 || ex >= width || ey < 0 || ey >= height) continue;
          dvs_msgs::Event ev;
          ev.x = static_cast<uint16_t>(ex);
          ev.y = static_cast<uint16_t>(ey);
          ev.ts = ros::Time(t_shift + (t_ev[idx] - t_base));
          ev.polarity = (p_ev[idx] != 0);
          ev.orig_idx = static_cast<uint32_t>(k);
          ems.events_.push_back(ev);
        }
      } else {
        for (size_t j = 0; j < max_events; ++j) {
          size_t k = (j * n_full) / max_events;
          size_t idx = w.i0 + k;
          int ex = static_cast<int>(xy_ev[2 * idx]);
          int ey = static_cast<int>(xy_ev[2 * idx + 1]);
          if (ex < 0 || ex >= width || ey < 0 || ey >= height) continue;
          dvs_msgs::Event ev;
          ev.x = static_cast<uint16_t>(ex);
          ev.y = static_cast<uint16_t>(ey);
          ev.ts = ros::Time(t_shift + (t_ev[idx] - t_base));
          ev.polarity = (p_ev[idx] != 0);
          ev.orig_idx = static_cast<uint32_t>(k);
          ems.events_.push_back(ev);
        }
      }
    }

    const size_t n_used = ems.events_.size();
    std::vector<int32_t> labels(n_full, 0);
    double t_graph_ms = 0.0, t_gmm_ms = 0.0, t_seg_ms = 0.0, t_total_ms = 0.0;
    int n_clusters = 0;
    std::map<int, size_t> cluster_counts;

    if (n_used >= 50) {
      ros::Time t_ref(t_shift);
      ros::Time t_end(ems.events_.back().ts.toSec() + 1e-4);

      ems.loadSpatioTemporalVolume(t_ref, t_end, true);

      auto clk0 = std::chrono::high_resolution_clock::now();
      ems.initGeneralGraphSites(true);
      ems.delaunayTriangulation();
      ems.createEventGeneralGraph_newInit();
      auto clk1 = std::chrono::high_resolution_clock::now();

      ems.divideSTVolume();
      // Thread-safe equivalent of ems.initGmmPoolUndistortion_hyperthread(t_ref):
      // Upstream createGmmThread() inserts into job.pmGmmPool_ (std::map) without a mutex,
      // which occasionally triggers SIGABRT on concurrent red-black tree mutation.
      // Giving each worker its own local map and merging after join() executes the exact
      // same upstream createGmmThread() code with identical parallelism and zero data race.
      {
        ems.mGmmPool_.clear();
        const size_t num_vols = ems.mST_vols_.size();
        std::vector<std::map<int, emsgc::tools::GeneralMotionModel>> local_pools(num_vols);
        std::vector<emsgc::core::gmmFittingJob> jobs;
        jobs.reserve(num_vols);
        size_t vi = 0;
        for (auto& kv : ems.mST_vols_) {
          emsgc::core::gmmFittingJob job;
          job.pST_vol_ = &kv.second;
          job.ts_ = t_ref;
          job.labelID_ = kv.first;
          job.pMask_ = &kv.second.mask_;
          job.pmGmmPool_ = &local_pools[vi++];
          jobs.push_back(job);
        }
        std::vector<std::thread> threads;
        threads.reserve(num_vols);
        for (size_t i = 0; i < num_vols; ++i) {
          threads.emplace_back([&ems, job = jobs[i]]() mutable {
            ems.createGmmThread(job);
          });
        }
        for (auto& th : threads) {
          if (th.joinable()) th.join();
        }
        for (auto& lp : local_pools) {
          for (auto& kv : lp) {
            ems.mGmmPool_.emplace(kv.first, std::move(kv.second));
          }
        }
      }
      ems.initEventClustersSitewisely();
      auto clk2 = std::chrono::high_resolution_clock::now();

      ems.applySegmentation_GMM(t_ref, t_end);
      auto clk3 = std::chrono::high_resolution_clock::now();

      t_graph_ms = std::chrono::duration<double, std::milli>(clk1 - clk0).count();
      t_gmm_ms = std::chrono::duration<double, std::milli>(clk2 - clk1).count();
      t_seg_ms = std::chrono::duration<double, std::milli>(clk3 - clk2).count();
      t_total_ms = std::chrono::duration<double, std::milli>(clk3 - clk0).count();

      // Map EMSGC cluster labels back to exact input event indices
      std::fill(labels.begin(), labels.end(), -1);
      std::vector<int32_t> pix_label(static_cast<size_t>(width * height), -1);
      int dominant_lbl = 0;
      size_t dominant_cnt = 0;

      for (const auto& kv : ems.mEvtClustersGMM_) {
        int lbl = kv.first;
        const auto& sites = kv.second.dqEvtSites_;
        if (sites.empty()) continue;
        cluster_counts[lbl] = sites.size();
        if (sites.size() > dominant_cnt) {
          dominant_cnt = sites.size();
          dominant_lbl = lbl;
        }
        for (const auto& es : sites) {
          if (es.ev_.orig_idx < n_full) {
            labels[es.ev_.orig_idx] = lbl;
          }
          if (es.ev_.x < width && es.ev_.y < height) {
            pix_label[static_cast<size_t>(es.ev_.y) * width + es.ev_.x] = lbl;
          }
        }
      }
      n_clusters = static_cast<int>(cluster_counts.size());

      // Propagate labels to any subsampled or same-timestamp deduplicated events
      // via exact pixel lookup -> neighborhood -> dominant cluster fallback.
      for (size_t k = 0; k < n_full; ++k) {
        if (labels[k] >= 0) continue;
        int ex = static_cast<int>(xy_ev[2 * (w.i0 + k)]);
        int ey = static_cast<int>(xy_ev[2 * (w.i0 + k) + 1]);
        if (ex < 0 || ex >= width || ey < 0 || ey >= height) {
          labels[k] = dominant_lbl;
          continue;
        }
        int32_t pl = pix_label[static_cast<size_t>(ey) * width + ex];
        if (pl >= 0) {
          labels[k] = pl;
          continue;
        }
        int32_t found = -1;
        for (int rad : {1, 2, 3, 5}) {
          int y0 = std::max(0, ey - rad);
          int y1 = std::min(height - 1, ey + rad);
          int x0 = std::max(0, ex - rad);
          int x1 = std::min(width - 1, ex + rad);
          for (int yy = y0; yy <= y1 && found < 0; ++yy) {
            for (int xx = x0; xx <= x1; ++xx) {
              int32_t v = pix_label[static_cast<size_t>(yy) * width + xx];
              if (v >= 0) {
                found = v;
                break;
              }
            }
          }
          if (found >= 0) break;
        }
        labels[k] = (found >= 0) ? found : dominant_lbl;
      }

      ems.deleteEventGeneralGraph();
      ems.recycleData();
    }

    // Write binary int32 labels for fast exact reading in Python
    std::ostringstream lpath;
    lpath << "win_" << std::setw(4) << std::setfill('0') << w.win_id << "_labels.bin";
    std::ofstream lf(fs::path(out_dir) / lpath.str(), std::ios::binary);
    lf.write(reinterpret_cast<const char*>(labels.data()),
             static_cast<std::streamsize>(labels.size() * sizeof(int32_t)));
    lf.close();

    summary_f << "    {\"win_id\": " << w.win_id
              << ", \"n_full\": " << n_full
              << ", \"n_used\": " << n_used
              << ", \"n_clusters\": " << n_clusters
              << ", \"graph_ms\": " << std::fixed << std::setprecision(2) << t_graph_ms
              << ", \"gmm_ms\": " << t_gmm_ms
              << ", \"seg_ms\": " << t_seg_ms
              << ", \"total_ms\": " << t_total_ms
              << "}" << (wi + 1 < windows.size() ? "," : "") << "\n";

    std::cerr << "[EMSGC] win " << w.win_id << " (" << (wi + 1) << "/" << windows.size()
              << ") N=" << n_used << "/" << n_full
              << " clusters=" << n_clusters
              << " time=" << std::fixed << std::setprecision(1) << t_total_ms << " ms"
              << " (graph=" << t_graph_ms << ", gmm=" << t_gmm_ms << ", seg=" << t_seg_ms << ")\n";
  }

  summary_f << "  ]\n}\n";
  summary_f.close();
  return 0;
}
