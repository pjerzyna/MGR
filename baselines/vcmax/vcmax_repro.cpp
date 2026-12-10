// Faithful C++17 reproduction of VCMax:
//   Yamaki, Shiba, Gallego & Aoki, "Event-based Motion Segmentation via Variational
//   Contrast Maximization", IEEE/CVF CVPRW 2025 (arXiv:2504.18447).
//
// Note: The official repository (aoki-media-lab/event_based_segmentation_vcmax)
// currently contains only README.md (no released source code). This standalone C++17
// implementation reproduces Algorithm 1, Eq. (3)-(8), and Sec. 8 (MVI Gaussian
// denoising + Otsu thresholding) using exact analytical differentiation of the
// smoothed bilinear IWE variance (mathematically identical to PyTorch autograd).
//
// Two sensor/motion modes are supported:
//   --mode cmax : Pure event-only 4-DoF CMax (vx, vy, scale, roll) via Adam (lr=0.5), 0 IMU, 0 GT
//   --mode imu  : Calibrated IMU SO(3) rotation warp (Sec. 3.3 / Alg. 1 line 3), 0 GT depth

#include "camera.hpp"
#include "calibration.hpp"
#include "config.hpp"
#include "rotcomp.hpp"
#include "npy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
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
  if (!f.is_open()) throw std::runtime_error("Cannot open windows file: " + path);
  std::vector<WindowSpec> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    WindowSpec w;
    if (iss >> w.win_id >> w.i0 >> w.i1 >> w.t_start >> w.t_end) out.push_back(w);
  }
  return out;
}

// Separable Gaussian blur with zero boundary padding (exact self-adjoint: G^T = G).
static void gaussian_blur_zero_pad(const std::vector<float>& src,
                                   std::vector<float>& dst,
                                   std::vector<float>& tmp,
                                   int W, int H, double sigma) {
  const size_t np = static_cast<size_t>(W) * H;
  dst.resize(np);
  if (sigma <= 1e-6) {
    dst = src;
    return;
  }
  const int r = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
  std::vector<float> ker(2 * r + 1);
  double ksum = 0.0;
  for (int d = -r; d <= r; ++d) {
    double v = std::exp(-0.5 * (d * d) / (sigma * sigma));
    ker[d + r] = static_cast<float>(v);
    ksum += v;
  }
  for (float& v : ker) v = static_cast<float>(v / ksum);

  tmp.assign(np, 0.0f);
  // Horizontal pass
  for (int y = 0; y < H; ++y) {
    const float* srow = &src[static_cast<size_t>(y) * W];
    float* trow = &tmp[static_cast<size_t>(y) * W];
    for (int x = 0; x < W; ++x) {
      float acc = 0.0f;
      int d0 = std::max(-r, -x);
      int d1 = std::min(r, W - 1 - x);
      for (int d = d0; d <= d1; ++d) {
        acc += srow[x + d] * ker[d + r];
      }
      trow[x] = acc;
    }
  }
  // Vertical pass
  std::fill(dst.begin(), dst.end(), 0.0f);
  for (int y = 0; y < H; ++y) {
    float* drow = &dst[static_cast<size_t>(y) * W];
    int d0 = std::max(-r, -y);
    int d1 = std::min(r, H - 1 - y);
    for (int d = d0; d <= d1; ++d) {
      const float* trow = &tmp[static_cast<size_t>(y + d) * W];
      float kv = ker[d + r];
      for (int x = 0; x < W; ++x) {
        drow[x] += trow[x] * kv;
      }
    }
  }
}

// Evaluate smoothed bilinear IWE variance L = Var(G_sigma * IWE) and exact adjoint A = G_sigma * (2/Np * (Is - mu)).
struct IweEvalBuffers {
  std::vector<float> iwe;
  std::vector<float> iwe_s;
  std::vector<float> d_is;
  std::vector<float> adj;
  std::vector<float> tmp;
};

static double eval_iwe_and_adjoint(const std::vector<float>& wx,
                                   const std::vector<float>& wy,
                                   int W, int H, double sigma_iwe,
                                   IweEvalBuffers& buf) {
  const size_t np = static_cast<size_t>(W) * H;
  buf.iwe.assign(np, 0.0f);
  const size_t n = wx.size();
  const float max_x = static_cast<float>(W - 1) - 1e-4f;
  const float max_y = static_cast<float>(H - 1) - 1e-4f;

  for (size_t k = 0; k < n; ++k) {
    float x = wx[k];
    float y = wy[k];
    if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    float fx = x - static_cast<float>(ix);
    float fy = y - static_cast<float>(iy);
    size_t row0 = static_cast<size_t>(iy) * W + ix;
    size_t row1 = row0 + W;
    buf.iwe[row0]     += (1.0f - fx) * (1.0f - fy);
    buf.iwe[row0 + 1] += fx * (1.0f - fy);
    buf.iwe[row1]     += (1.0f - fx) * fy;
    buf.iwe[row1 + 1] += fx * fy;
  }

  gaussian_blur_zero_pad(buf.iwe, buf.iwe_s, buf.tmp, W, H, sigma_iwe);

  double sum = 0.0;
  for (size_t p = 0; p < np; ++p) sum += static_cast<double>(buf.iwe_s[p]);
  const double mean = sum / static_cast<double>(np);

  double var_acc = 0.0;
  buf.d_is.resize(np);
  const float scale = static_cast<float>(2.0 / static_cast<double>(np));
  for (size_t p = 0; p < np; ++p) {
    double diff = static_cast<double>(buf.iwe_s[p]) - mean;
    var_acc += diff * diff;
    buf.d_is[p] = static_cast<float>(diff) * scale;
  }
  const double var = var_acc / static_cast<double>(np);

  gaussian_blur_zero_pad(buf.d_is, buf.adj, buf.tmp, W, H, sigma_iwe);
  return var;
}

// Compute exact Otsu threshold on a non-negative scalar vector (256 bins over [0, p99.5]).
static float otsu_threshold(const std::vector<float>& vals) {
  if (vals.empty()) return 0.0f;
  std::vector<float> nonzero;
  nonzero.reserve(vals.size());
  for (float v : vals) {
    if (v > 0.0f && std::isfinite(v)) nonzero.push_back(v);
  }
  if (nonzero.size() < 16) return 0.0f;

  // Clip upper tail at 99.5th percentile for robust 256-bin histogram scaling (Sec. 7.2)
  size_t p995_idx = static_cast<size_t>(0.995 * static_cast<double>(nonzero.size() - 1));
  std::nth_element(nonzero.begin(), nonzero.begin() + p995_idx, nonzero.end());
  float vmax = nonzero[p995_idx];
  if (vmax <= 1e-20f) return 0.0f;

  constexpr int BINS = 256;
  std::array<double, BINS> hist{};
  const double inv_vmax = static_cast<double>(BINS - 1) / static_cast<double>(vmax);
  double total = 0.0;
  for (float v : vals) {
    if (!std::isfinite(v)) continue;
    int b = static_cast<int>(std::clamp(v * inv_vmax, 0.0, static_cast<double>(BINS - 1)));
    hist[b] += 1.0;
    total += 1.0;
  }
  if (total <= 0.0) return 0.0f;

  double sum_all = 0.0;
  for (int i = 0; i < BINS; ++i) sum_all += i * hist[i];

  double wB = 0.0;
  double sumB = 0.0;
  double max_var = -1.0;
  int best_t = 0;
  for (int t = 0; t < BINS - 1; ++t) {
    wB += hist[t];
    if (wB <= 0.0) continue;
    double wF = total - wB;
    if (wF <= 0.0) break;
    sumB += t * hist[t];
    double mB = sumB / wB;
    double mF = (sum_all - sumB) / wF;
    double diff = mB - mF;
    double between = wB * wF * diff * diff;
    if (between > max_var) {
      max_var = between;
      best_t = t;
    }
  }
  return static_cast<float>((static_cast<double>(best_t) + 0.5) * static_cast<double>(vmax) / static_cast<double>(BINS - 1));
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: vcmax_repro <seq_dir> --windows <file> --mode <cmax|imu> --out <dir> "
                 "[--lag-ms F] [--sigma-iwe 1.0] [--sec8-sigma 5.0] [--sec8-thr 0.6] [--sec8-norm 0.0] "
                 "[--iters 80] [--lr 0.5]\n";
    return 1;
  }

  std::string seq_dir = argv[1];
  std::string windows_path;
  std::string mode = "cmax";
  std::string out_dir;
  double lag_ms = 0.0;
  bool has_lag = false;
  double sigma_iwe = 1.0;
  double sec8_sigma = 5.0;  // Yamaki CVPRW'25 Sec. 8 / Fig. 9: Gaussian denoising sigma on IWE(E_res)
  double sec8_thr = 0.6;    // Yamaki CVPRW'25 Fig. 9 sweet spot: threshold = 0.6 (if sec8_norm <= 0)
  double sec8_norm = 0.0;   // Optional relative threshold fraction of max(G_sigma * IWE(E_res))
  int adam_iters = 80;
  double adam_lr = 0.5;     // Yamaki CVPRW'25 Sec. 4.2: Adam(lr=0.5)
  int width = 640;
  int height = 480;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--windows" && i + 1 < argc) windows_path = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--lag-ms" && i + 1 < argc) { lag_ms = std::stod(argv[++i]); has_lag = true; }
    else if (a == "--sigma-iwe" && i + 1 < argc) sigma_iwe = std::stod(argv[++i]);
    else if (a == "--sec8-sigma" && i + 1 < argc) sec8_sigma = std::stod(argv[++i]);
    else if (a == "--sec8-thr" && i + 1 < argc) sec8_thr = std::stod(argv[++i]);
    else if (a == "--sec8-norm" && i + 1 < argc) sec8_norm = std::stod(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) adam_iters = std::stoi(argv[++i]);
    else if (a == "--lr" && i + 1 < argc) adam_lr = std::stod(argv[++i]);
    else if (a == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
    else if (a == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
  }

  if (windows_path.empty() || out_dir.empty() || (mode != "cmax" && mode != "imu")) {
    std::cerr << "Invalid arguments.\n";
    return 1;
  }
  fs::create_directories(out_dir);

  // Load intrinsics + build UndistortLUT
  evimo2::CameraIntrinsics intr{};
  int jw = 0, jh = 0;
  std::string intr_err;
  if (!evimo2::load_intrinsics_json((fs::path(seq_dir) / "dataset_intrinsics.json").string(),
                                    intr, &jw, &jh, &intr_err)) {
    std::cerr << "Failed to load intrinsics: " << intr_err << "\n";
    return 2;
  }
  evimo2::UndistortLUT lut(intr, width, height);

  // Load events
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

  // Load IMU if mode == "imu"
  std::vector<double> cal_ts;
  std::vector<evimo2::Vec3> cal_w;
  if (mode == "imu") {
    NpyArray npy_imu((fs::path(seq_dir) / "dataset_imu.npy").string());
    const size_t n_imu = npy_imu.shape()[0];
    const size_t cols = npy_imu.shape()[1];
    cal_ts.resize(n_imu);
    cal_w.resize(n_imu);
    evimo2::ImuCalibration imu_cal = evimo2::ImuCalibration::evimo2_default();
    npy_imu.visit([&](const auto* ptr) {
      for (size_t i = 0; i < n_imu; ++i) {
        cal_ts[i] = static_cast<double>(ptr[i * cols + 0]);
        evimo2::Vec3 raw_g{
          static_cast<double>(ptr[i * cols + 1]),
          static_cast<double>(ptr[i * cols + 2]),
          static_cast<double>(ptr[i * cols + 3])
        };
        cal_w[i] = evimo2::calibrated_gyro(raw_g, imu_cal);
      }
    });
    if (!has_lag) {
      lag_ms = evimo2::LAG_CONST_S * 1e3;
    }
  }

  auto windows = load_windows_file(windows_path);
  IweEvalBuffers buf;

  std::ofstream summary_f(fs::path(out_dir) / "summary.json");
  summary_f << "{\n  \"mode\": \"" << mode << "\",\n"
            << "  \"sigma_iwe\": " << sigma_iwe << ",\n"
            << "  \"sec8_sigma\": " << sec8_sigma << ",\n"
            << "  \"sec8_thr\": " << sec8_thr << ",\n"
            << "  \"sec8_norm\": " << sec8_norm << ",\n"
            << "  \"windows\": [\n";

  const float max_x = static_cast<float>(width - 1) - 1e-4f;
  const float max_y = static_cast<float>(height - 1) - 1e-4f;
  const size_t np = static_cast<size_t>(width) * height;

  for (size_t wi = 0; wi < windows.size(); ++wi) {
    const auto& w = windows[wi];
    const size_t n = (w.i1 > w.i0) ? (w.i1 - w.i0) : 0;

    auto clk0 = std::chrono::high_resolution_clock::now();

    std::vector<float> ux(n), uy(n), tau_s(n);
    const double t_ref = 0.5 * (w.t_start + w.t_end);
    const double dt_half = std::max(0.5 * (w.t_end - w.t_start), 1e-4);

    for (size_t k = 0; k < n; ++k) {
      size_t idx = w.i0 + k;
      int ex = std::clamp(static_cast<int>(xy_ev[2 * idx]), 0, width - 1);
      int ey = std::clamp(static_cast<int>(xy_ev[2 * idx + 1]), 0, height - 1);
      evimo2::Vec3 b = lut.lookup(ex, ey);
      ux[k] = static_cast<float>(intr.fx * b.x + intr.cx);
      uy[k] = static_cast<float>(intr.fy * b.y + intr.cy);
      tau_s[k] = static_cast<float>(t_ev[idx] - t_ref);
    }

    std::vector<float> wx(n), wy(n);
    double var0 = eval_iwe_and_adjoint(ux, uy, width, height, sigma_iwe, buf);
    double var_opt = var0;

    // Warp Jacobian scaling for chain rule dL/dx_k = J_k^T dL/dx'_k
    double best_vx = 0.0, best_vy = 0.0, best_s = 0.0, best_wz = 0.0;
    int iters_done = 0;

    if (mode == "cmax") {
      // 4-DoF CMax optimization via Adam (lr = 0.5 in normalized pixel-shift units)
      constexpr double R0 = 200.0;
      std::array<double, 4> th{0.0, 0.0, 0.0, 0.0};  // [vx*dt_h, vy*dt_h, s*dt_h*R0, wz*dt_h*R0]
      std::array<double, 4> best_th = th;
      std::array<double, 4> m_adam{0.0, 0.0, 0.0, 0.0};
      std::array<double, 4> v_adam{0.0, 0.0, 0.0, 0.0};
      const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
      double best_var = var0;
      int no_improve = 0;

      const float cx_f = static_cast<float>(intr.cx);
      const float cy_f = static_cast<float>(intr.cy);

      for (int it = 1; it <= adam_iters; ++it) {
        iters_done = it;
        const double vx = th[0] / dt_half;
        const double vy = th[1] / dt_half;
        const double sc = th[2] / (dt_half * R0);
        const double wz = th[3] / (dt_half * R0);

        for (size_t k = 0; k < n; ++k) {
          float dt = tau_s[k];
          float du = ux[k] - cx_f;
          float dv = uy[k] - cy_f;
          float ang = static_cast<float>(wz * dt);
          float ca = std::cos(ang);
          float sa = std::sin(ang);
          float cs = static_cast<float>(1.0 + sc * dt);
          float rx = ca * du - sa * dv;
          float ry = sa * du + ca * dv;
          wx[k] = cx_f + cs * rx + static_cast<float>(vx * dt);
          wy[k] = cy_f + cs * ry + static_cast<float>(vy * dt);
        }

        double var = eval_iwe_and_adjoint(wx, wy, width, height, sigma_iwe, buf);
        if (var > best_var) {
          best_var = var;
          best_th = th;
          no_improve = 0;
        } else {
          ++no_improve;
        }

        // Compute exact analytical gradient dL / d(th)
        std::array<double, 4> g{0.0, 0.0, 0.0, 0.0};
        const float* A = buf.adj.data();
        for (size_t k = 0; k < n; ++k) {
          float x = wx[k];
          float y = wy[k];
          if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
          int ix = static_cast<int>(x);
          int iy = static_cast<int>(y);
          float fx = x - static_cast<float>(ix);
          float fy = y - static_cast<float>(iy);
          size_t r0 = static_cast<size_t>(iy) * width + ix;
          size_t r1 = r0 + width;
          double gx = (1.0 - fy) * (A[r0 + 1] - A[r0]) + fy * (A[r1 + 1] - A[r1]);
          double gy = (1.0 - fx) * (A[r1] - A[r0]) + fx * (A[r1 + 1] - A[r0 + 1]);

          double dt = tau_s[k];
          double dt_norm = dt / dt_half;
          double du = static_cast<double>(ux[k]) - intr.cx;
          double dv = static_cast<double>(uy[k]) - intr.cy;
          double ang = wz * dt;
          double ca = std::cos(ang);
          double sa = std::sin(ang);
          double cs = 1.0 + sc * dt;
          double rx = ca * du - sa * dv;
          double ry = sa * du + ca * dv;

          g[0] += gx * dt_norm;
          g[1] += gy * dt_norm;
          g[2] += (gx * rx + gy * ry) * (dt_norm / R0);
          g[3] += (-gx * ry + gy * rx) * (cs * dt_norm / R0);
        }

        // Adam ascent step (maximize variance)
        double b1c = 1.0 - std::pow(beta1, it);
        double b2c = 1.0 - std::pow(beta2, it);
        double step_norm = 0.0;
        for (int j = 0; j < 4; ++j) {
          m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * g[j];
          v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * g[j] * g[j];
          double mhat = m_adam[j] / b1c;
          double vhat = v_adam[j] / b2c;
          double step = adam_lr * mhat / (std::sqrt(vhat) + eps);
          th[j] += step;
          step_norm += step * step;
        }
        // Keep scale/rotation well-behaved (prevent event collapse, Shiba et al. 2022)
        th[0] = std::clamp(th[0], -120.0, 120.0);
        th[1] = std::clamp(th[1], -120.0, 120.0);
        th[2] = std::clamp(th[2], -40.0, 40.0);
        th[3] = std::clamp(th[3], -40.0, 40.0);

        if (it >= 25 && (no_improve >= 12 || step_norm < 1e-6)) break;
      }

      // Final warp with best_th
      best_vx = best_th[0] / dt_half;
      best_vy = best_th[1] / dt_half;
      best_s  = best_th[2] / (dt_half * R0);
      best_wz = best_th[3] / (dt_half * R0);
      for (size_t k = 0; k < n; ++k) {
        float dt = tau_s[k];
        float du = ux[k] - cx_f;
        float dv = uy[k] - cy_f;
        float ang = static_cast<float>(best_wz * dt);
        float ca = std::cos(ang);
        float sa = std::sin(ang);
        float cs = static_cast<float>(1.0 + best_s * dt);
        float rx = ca * du - sa * dv;
        float ry = sa * du + ca * dv;
        wx[k] = cx_f + cs * rx + static_cast<float>(best_vx * dt);
        wy[k] = cy_f + cs * ry + static_cast<float>(best_vy * dt);
      }
      var_opt = eval_iwe_and_adjoint(wx, wy, width, height, sigma_iwe, buf);
    } else {
      // mode == "imu": calibrated SO(3) IMU rotation warp (Alg. 1 line 3, 0 GT depth)
      evimo2::EventWindow win;
      win.tc = t_ref;
      win.wlen = std::max(w.t_end - w.t_start, 1e-4);
      win.intr = intr;
      win.events.resize(n);
      for (size_t k = 0; k < n; ++k) {
        size_t idx = w.i0 + k;
        int ex = std::clamp(static_cast<int>(xy_ev[2 * idx]), 0, width - 1);
        int ey = std::clamp(static_cast<int>(xy_ev[2 * idx + 1]), 0, height - 1);
        win.events[k].t = t_ev[idx];
        win.events[k].px = static_cast<float>(ex);
        win.events[k].py = static_cast<float>(ey);
        win.events[k].bearing = lut.lookup(ex, ey);
        win.events[k].p = p_ev[idx];
      }
      int nst = std::max(2, static_cast<int>(std::round(win.wlen / 0.001)));
      win.grid.resize(nst + 1);
      for (int g = 0; g <= nst; ++g) {
        win.grid[g] = w.t_start + (win.wlen * g) / static_cast<double>(nst);
      }
      win.kref = nst / 2;

      evimo2::warp(win, cal_ts.data(), cal_w.data(), cal_ts.size(), lag_ms * 1e-3, wx.data(), wy.data());
      var_opt = eval_iwe_and_adjoint(wx, wy, width, height, sigma_iwe, buf);
    }

    // Eq. (6): First variation magnitude ||dL(x_k; theta*) / dx_k||_2 for every event
    std::vector<float> var_mag(n, 0.0f);
    const float* A = buf.adj.data();
    for (size_t k = 0; k < n; ++k) {
      float x = wx[k];
      float y = wy[k];
      if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
      int ix = static_cast<int>(x);
      int iy = static_cast<int>(y);
      float fx = x - static_cast<float>(ix);
      float fy = y - static_cast<float>(iy);
      size_t r0 = static_cast<size_t>(iy) * width + ix;
      size_t r1 = r0 + width;
      float gx = (1.0f - fy) * (A[r0 + 1] - A[r0]) + fy * (A[r1 + 1] - A[r1]);
      float gy = (1.0f - fx) * (A[r1] - A[r0]) + fx * (A[r1 + 1] - A[r0 + 1]);
      if (mode == "cmax") {
        // Chain rule with similarity warp Jacobian J_k = (1 + s*dt) R(wz*dt) -> ||J^T g|| = |1+s*dt| * ||g||
        float cs = std::abs(static_cast<float>(1.0 + best_s * tau_s[k]));
        var_mag[k] = cs * std::hypot(gx, gy);
      } else {
        var_mag[k] = std::hypot(gx, gy);
      }
    }

    // Algorithm 1 lines 6 & 8: Otsu threshold T separating aligned BG (var_mag >= T)
    // from residual candidate events E_res (var_mag < T).
    const float T = otsu_threshold(var_mag);
    std::vector<uint8_t> pred_imo(n, 0);
    size_t n_imo = 0;

    if (sec8_sigma > 0.0) {
      // Sec. 8 / Fig. 9 (Yamaki et al., CVPRW'25):
      // Render IWE of residual events E_res, apply Gaussian denoising filter (sigma ~ 5.0),
      // and threshold to suppress scattered background variation remnants.
      std::vector<float> iwe_res(np, 0.0f);
      for (size_t k = 0; k < n; ++k) {
        if (var_mag[k] >= T) continue;
        int ix = static_cast<int>(std::lround(wx[k]));
        int iy = static_cast<int>(std::lround(wy[k]));
        if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;
        iwe_res[static_cast<size_t>(iy) * width + ix] += 1.0f;
      }
      std::vector<float> iwe_res_s, tmp_b;
      gaussian_blur_zero_pad(iwe_res, iwe_res_s, tmp_b, width, height, sec8_sigma);

      float eff_thr = static_cast<float>(sec8_thr);
      if (sec8_norm > 0.0) {
        float vmax = 0.0f;
        for (float v : iwe_res_s) if (v > vmax) vmax = v;
        eff_thr = static_cast<float>(sec8_norm) * vmax;
      }

      for (size_t k = 0; k < n; ++k) {
        int ix = static_cast<int>(std::lround(wx[k]));
        int iy = static_cast<int>(std::lround(wy[k]));
        if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;
        if (iwe_res_s[static_cast<size_t>(iy) * width + ix] >= eff_thr && eff_thr > 0.0f) {
          pred_imo[k] = 1;
          ++n_imo;
        }
      }
    } else {
      for (size_t k = 0; k < n; ++k) {
        if (var_mag[k] < T) {
          pred_imo[k] = 1;
          ++n_imo;
        }
      }
    }

    auto clk1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(clk1 - clk0).count();
    const double fwl = var_opt / std::max(var0, 1e-20);

    std::ostringstream mpath;
    mpath << "win_" << std::setw(4) << std::setfill('0') << w.win_id << "_pred.bin";
    std::ofstream mf(fs::path(out_dir) / mpath.str(), std::ios::binary);
    mf.write(reinterpret_cast<const char*>(pred_imo.data()),
             static_cast<std::streamsize>(pred_imo.size()));
    mf.close();

    summary_f << "    {\"win_id\": " << w.win_id
              << ", \"n_events\": " << n
              << ", \"n_imo\": " << n_imo
              << ", \"fwl\": " << std::fixed << std::setprecision(4) << fwl
              << ", \"iters\": " << iters_done
              << ", \"total_ms\": " << std::setprecision(2) << total_ms
              << "}" << (wi + 1 < windows.size() ? "," : "") << "\n";
  }

  summary_f << "  ]\n}\n";
  summary_f.close();
  return 0;
}
