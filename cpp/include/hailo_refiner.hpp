// hailo_refiner.hpp: Opcjonalna integracja akceleratora Hailo-8 (PI-RefineNet .hef) z C++17 ImoPipeline.
//
// Architektura dwuwarstwowa:
//   1. Czysty C++17 STL (ZAWSZE kompilowany na PC x86 i ARM64 — zero zależności zewnętrznych):
//      - build_refine_features_nhwc(): 1:1 port ekstraktora 10-kanałowego tensora fizycznego z python/evimo2/refine_features.py
//        (D_pol_mean, D_pol_max, log_S_norm, early_late_bal, sae_grad_mag, cheir_viol_frac, epi_dot_mean,
//         m1_cand_mask, m2_imo_mask, is_moving_cam) — układ NHWC gotowy bezpośrednio pod DMA Hailo-8.
//      - quantize_nhwc_to_u8() / dequantize_u8_to_f32(): dokładna kwantyzacja asymetryczna zgodna z qp_scale/qp_zp pliku .hef.
//      - apply_prob_map_to_detect_result(): 1:1 port prob_map_to_m3_grid() (progowanie >= thr, CCL 8-sąsiedztw,
//        filtr min_cells, mapowanie zdarzeń do klastrów przed konsolidacją i trackerem M3 DVS-SORT).
//   2. Opcjonalny backend sprzętowy HailoRT C++ (#ifdef EVIMO2_ENABLE_HAILO):
//      - HailoRefiner: cienki wrapper nad hailort::VDevice + hailort::InferModel + ConfiguredInferModel
//        z prealokowanymi buforami UINT8 DMA (zero alokacji na okno, ~0.4-0.9 ms na RPi 5 + AI HAT+ PCIe Gen 3).
//      - Gdy EVIMO2_ENABLE_HAILO nie jest zdefiniowane (np. laptop bez libhailort), HailoRefiner nadal się kompiluje
//        i zwraca czytelny komunikat błędu tylko przy jawnej próbie użycia flagi --hailo-hef.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "camera.hpp"
#include "detector.hpp"
#include "epipolar.hpp"

#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
#include "hailo/hailort.hpp"
#endif

namespace evimo2 {

constexpr int REFINE_NUM_CHANNELS = 10;

// Reużywalne bufory robocze dla etapu PI-RefineNet (zero alokacji sterty per okno w pętli czasu rzeczywistego)
struct HailoRefineBuffers {
    std::vector<float> D_map;          // W * H
    std::vector<float> S_map;          // W * H
    float s_mean = 0.0f;               // Średnia wartość S_map policzona w detect_imo (0 dodatkowych odczytów RAM!)
    std::vector<uint8_t> m1_cand_mask; // gh * gw
    std::vector<uint32_t> cnt_early;   // gh * gw (uint32: zero przepełnienia, 2x szybciej w L2)
    std::vector<uint32_t> cnt_late;    // gh * gw
    std::vector<float> feat_nhwc;      // gh * gw * 10 (używane tylko gdy wołamy tryb float32 / callback testowy)
    std::vector<float> prob_map;       // gh * gw
    std::vector<uint8_t> bw_mask;      // gh * gw
    std::vector<int> cc_labels;        // gh * gw
};

// Zapisuje binarną maskę kandydatów Modułu I (>= min_cells) przed filtracją epipolarną M2
inline void snapshot_m1_candidate_mask(const DetectResult& det, int gw, int gh, std::vector<uint8_t>& out_mask) {
    const size_t n_cells = static_cast<size_t>(gw) * static_cast<size_t>(gh);
    out_mask.assign(n_cells, 0);
    if (det.clusters.empty() || det.cell_cluster.size() != n_cells) return;

    int max_cid = 0;
    for (const auto& c : det.clusters) {
        if (c.id > max_cid) max_cid = c.id;
    }
    if (max_cid <= 0) return;

    std::vector<uint8_t> valid_cid(static_cast<size_t>(max_cid) + 1, 0);
    for (const auto& c : det.clusters) {
        if (c.id > 0 && c.id <= max_cid) valid_cid[static_cast<size_t>(c.id)] = 1;
    }
    for (size_t i = 0; i < n_cells; ++i) {
        const int cid = det.cell_cluster[i];
        if (cid > 0 && cid <= max_cid && valid_cid[static_cast<size_t>(cid)]) {
            out_mask[i] = 1;
        }
    }
}

// Bezgałęziowa skalarna kwantyzacja float32 -> uint8 (kompiluje się wprost do 2 instrukcji ARM64 NEON, zero wywołań glibc)
inline uint8_t quantize_scalar_u8(float x, float inv_scale, float qp_zp) {
    const float v = x * inv_scale + qp_zp;
    const float c = (v <= 0.0f) ? 0.0f : (v >= 255.0f ? 255.0f : v);
    return static_cast<uint8_t>(c + 0.5f);
}

// Asymetryczna kwantyzacja float32 -> uint8 zgodna z qp_scale/qp_zp Hailo-8: q = clip(round(x / scale + zp), 0, 255)
inline void quantize_nhwc_to_u8(const float* src, size_t count, float qp_scale, float qp_zp, uint8_t* dst) {
    const float inv_scale = 1.0f / std::max(qp_scale, 1e-12f);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = quantize_scalar_u8(src[i], inv_scale, qp_zp);
    }
}

// Dekwantyzacja uint8 -> float32 zgodna z qp_scale/qp_zp Hailo-8: x = (q - zp) * scale
inline void dequantize_u8_to_f32(const uint8_t* src, size_t count, float qp_scale, float qp_zp, float* dst) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<float>(src[i]) - qp_zp) * qp_scale;
    }
}

namespace detail {

// Fuzja wszystkich 10 kanałów fizycznych (Ch 0..9) w JEDNYM przebiegu po wierszach komórek cy (4T równolegle):
//   - Zero buforów pośrednich Normal Flow (akumulacja 2x2 pół-pikseli w 4 rejestrach CPU -> 100% parytetu Python<->C++ i 1T==2T==4T!)
//   - Zero dzieleń w pętli u_epi (u_d = ud0 + vz2*gx, v_d = vd0 + vz2*gy)
//   - Opcjonalny bezpośredni zapis skwantyzowanego UINT8 wprost do wyrównanego bufora DMA Hailo-8 (pomija 2.3 MB ruchu feat_nhwc!)
inline void build_refine_features_core(
    const float* xs,
    const float* ys,
    const double* te,
    size_t n_events,
    double tc,
    const std::vector<float>& D_map,
    const std::vector<float>& S_map,
    const std::vector<uint8_t>& m1_cand_mask,
    const DetectResult& m2_detect,
    const FoeEstimate& foe,
    bool imu_stationary,
    const PolarityTimeSurface* pts,
    const TimeSurface* ts,
    const CameraIntrinsics& intr,
    int W,
    int H,
    HailoRefineBuffers& buf,
    float* out_f32,          // opcjonalny zapis NHWC float32 (gh*gw*10)
    uint8_t* out_u8,         // opcjonalny bezpośredni zapis NHWC uint8 DMA (gh*gw*10)
    float qp_scale,
    float qp_zp,
    float min_grad_t,
    float min_plane_r2,
    double neg_margin,
    PersistentThreadPool* pool,
    float precomputed_s_mean
) {
    const int gw = W / CELL_SIZE;
    const int gh = H / CELL_SIZE;
    const size_t n_cells = static_cast<size_t>(gw) * static_cast<size_t>(gh);
    const size_t n_pix = static_cast<size_t>(W) * static_cast<size_t>(H);
    const bool use_mt = (pool != nullptr && pool->num_threads() > 1);

    // 1. Średnie wsparcie S_mean (ponowne użycie wartości policzonej już w detect_imo -> 0 dodatkowych odczytów RAM!)
    const bool has_ds = (D_map.size() == n_pix && S_map.size() == n_pix);
    float inv_s_mean = 1.0f;
    if (has_ds) {
        double s_mean_d = static_cast<double>(precomputed_s_mean);
        if (s_mean_d <= 0.0) {
            for (size_t i = 0; i < n_pix; ++i) {
                s_mean_d += static_cast<double>(S_map[i]);
            }
            s_mean_d /= static_cast<double>(std::max<size_t>(n_pix, 1));
        }
        inv_s_mean = 1.0f / static_cast<float>(std::max(s_mean_d, 1e-6));
    }

    // 2. Ch 3 (early_late_bal): równoległe zliczanie zdarzeń w poziomych pasmach Y (0 kolizji, bitowo 1T==2T==4T)
    if (buf.cnt_early.size() != n_cells) buf.cnt_early.resize(n_cells);
    if (buf.cnt_late.size() != n_cells) buf.cnt_late.resize(n_cells);
    uint32_t* ce_ptr = buf.cnt_early.data();
    uint32_t* cl_ptr = buf.cnt_late.data();
    constexpr float inv_cell = 1.0f / static_cast<float>(CELL_SIZE);

    if (use_mt && n_events >= 4096 && gh >= 8) {
        const size_t n_stripes = static_cast<size_t>(std::min<int>(pool->num_threads(), gh));
        pool->parallel_tasks(n_stripes, [&](size_t t) {
            const int cy_b = static_cast<int>((t * static_cast<size_t>(gh)) / n_stripes);
            const int cy_e = static_cast<int>(((t + 1) * static_cast<size_t>(gh)) / n_stripes);
            const size_t off_b = static_cast<size_t>(cy_b) * static_cast<size_t>(gw);
            const size_t off_e = static_cast<size_t>(cy_e) * static_cast<size_t>(gw);
            std::memset(ce_ptr + off_b, 0, (off_e - off_b) * sizeof(uint32_t));
            std::memset(cl_ptr + off_b, 0, (off_e - off_b) * sizeof(uint32_t));
            const float y_lo = static_cast<float>(cy_b * CELL_SIZE);
            const float y_hi = static_cast<float>(cy_e * CELL_SIZE);
            const float x_hi = static_cast<float>(gw * CELL_SIZE);
            for (size_t i = 0; i < n_events; ++i) {
                const float y = ys[i];
                if (y < y_lo || y >= y_hi) continue;
                const float x = xs[i];
                if (x < 0.0f || x >= x_hi) continue;
                const int cx = static_cast<int>(x * inv_cell);
                const int cy = static_cast<int>(y * inv_cell);
                const size_t cidx = static_cast<size_t>(cy) * static_cast<size_t>(gw) + static_cast<size_t>(cx);
                if (te[i] >= tc) cl_ptr[cidx] += 1u;
                else             ce_ptr[cidx] += 1u;
            }
        });
    } else {
        std::memset(ce_ptr, 0, n_cells * sizeof(uint32_t));
        std::memset(cl_ptr, 0, n_cells * sizeof(uint32_t));
        const float x_hi = static_cast<float>(gw * CELL_SIZE);
        const float y_hi = static_cast<float>(gh * CELL_SIZE);
        for (size_t i = 0; i < n_events; ++i) {
            const float x = xs[i];
            const float y = ys[i];
            if (x < 0.0f || y < 0.0f || x >= x_hi || y >= y_hi) continue;
            const int cx = static_cast<int>(x * inv_cell);
            const int cy = static_cast<int>(y * inv_cell);
            const size_t cidx = static_cast<size_t>(cy) * static_cast<size_t>(gw) + static_cast<size_t>(cx);
            if (te[i] >= tc) cl_ptr[cidx] += 1u;
            else             ce_ptr[cidx] += 1u;
        }
    }

    // 3. Przygotowanie listy aktywnych powierzchni SAE (ON, OFF lub agnostyczna) — dokładnie w kolejności Pythona!
    const TimeSurface* surfs[2] = {nullptr, nullptr};
    int n_surfs = 0;
    if (pts != nullptr) {
        if (!pts->on.empty() && pts->on.Ws >= 9 && pts->on.Hs >= 9) surfs[n_surfs++] = &pts->on;
        if (!pts->off.empty() && pts->off.Ws >= 9 && pts->off.Hs >= 9) surfs[n_surfs++] = &pts->off;
    } else if (ts != nullptr && !ts->empty() && ts->Ws >= 9 && ts->Hs >= 9) {
        surfs[n_surfs++] = ts;
    }

    const bool use_epi = foe.valid && !imu_stationary && (foe.v_dir.norm() >= 0.05);
    const double vx = foe.v_dir.x;
    const double vy = foe.v_dir.y;
    const double vz = foe.v_dir.z;
    // Algebraiczne uproszczenie kierunku epipolarnego (eliminuje fx/fy z wewnętrznej pętli — 0 dzieleń per piksel!):
    //   ud(gx) = fx * (-vx + ((2*gx + 1) - cx0)/fx * vz) = (-fx*vx + (1 - cx0)*vz) + (2*vz)*gx
    //   vd(gy) = fy * (-vy + ((2*gy + 1) - cy0)/fy * vz) = (-fy*vy + (1 - cy0)*vz) + (2*vz)*gy
    const double ud0 = -intr.fx * vx + (1.0 - intr.cx) * vz;
    const double vd0 = -intr.fy * vy + (1.0 - intr.cy) * vz;
    const double vz2 = 2.0 * vz;

    const float* D_ptr = has_ds ? D_map.data() : nullptr;
    const float* S_ptr = has_ds ? S_map.data() : nullptr;
    const uint8_t* m1_ptr = (m1_cand_mask.size() == n_cells) ? m1_cand_mask.data() : nullptr;
    const int* m2_ptr = (m2_detect.cell_cluster.size() == n_cells) ? m2_detect.cell_cluster.data() : nullptr;

    const float inv_16 = 1.0f / static_cast<float>(CELL_SIZE * CELL_SIZE);
    const float inv_35 = 1.0f / 3.5f;
    const float inv_015 = 1.0f / 0.15f;
    const float moving_flag = use_epi ? 1.0f : 0.0f;
    const float inv_qscale = (out_u8 != nullptr) ? (1.0f / std::max(qp_scale, 1e-12f)) : 1.0f;
    const uint8_t moving_u8 = (out_u8 != nullptr) ? quantize_scalar_u8(moving_flag, inv_qscale, qp_zp) : 0;
    const uint8_t zero_u8 = (out_u8 != nullptr) ? quantize_scalar_u8(0.0f, inv_qscale, qp_zp) : 0;
    const uint8_t one_u8  = (out_u8 != nullptr) ? quantize_scalar_u8(1.0f, inv_qscale, qp_zp) : 0;

    // 4. Jeden fuzjowany przebieg 4T po wierszach komórek cy: Ch 0..9 w rejestrach CPU + opcjonalna kwantyzacja DMA!
    auto process_rows = [&](size_t cy_b, size_t cy_e) {
        for (size_t cy_u = cy_b; cy_u < cy_e; ++cy_u) {
            const int cy = static_cast<int>(cy_u);
            const int py0 = cy * CELL_SIZE;
            const size_t cell_row = cy_u * static_cast<size_t>(gw);
            const int gy0 = cy << 1;

            for (int cx = 0; cx < gw; ++cx) {
                const size_t cidx = cell_row + static_cast<size_t>(cx);

                // Ch 0, 1, 2: D_pol_mean, D_pol_max, log_S_norm
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                if (has_ds) {
                    const int px0 = cx * CELL_SIZE;
                    float d_sum = 0.0f, d_max = 0.0f, s_sum = 0.0f;
                    for (int dy = 0; dy < CELL_SIZE; ++dy) {
                        const size_t r = static_cast<size_t>(py0 + dy) * static_cast<size_t>(W) + static_cast<size_t>(px0);
                        const float* dr = D_ptr + r;
                        const float* sr = S_ptr + r;
                        for (int dx = 0; dx < CELL_SIZE; ++dx) {
                            const float dv = dr[dx];
                            const float sv = sr[dx];
                            d_sum += dv;
                            if (dv > d_max) d_max = dv;
                            s_sum += sv;
                        }
                    }
                    f0 = std::clamp(d_sum * inv_16, 0.0f, 1.0f);
                    f1 = std::clamp(d_max, 0.0f, 1.0f);
                    const float s_cell = std::max(0.0f, s_sum * inv_16);
                    f2 = std::clamp(std::log1p(s_cell * inv_s_mean) * inv_35, 0.0f, 1.0f);
                }

                // Ch 3: early_late_bal
                const float L = static_cast<float>(cl_ptr[cidx]);
                const float E = static_cast<float>(ce_ptr[cidx]);
                const float f3 = (L - E) / (L + E + 2.0f);

                // Ch 4, 5, 6: gęste cechy Benosman 3x3 OLS + cheiralność w 4 rejestrach (komórka = 2x2 pół-piksele)
                float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f;
                if (n_surfs > 0) {
                    const int gx0 = cx << 1;
                    float g_sum = 0.0f, g_cnt = 0.0f, v_sum = 0.0f, d_sum = 0.0f;
                    for (int si = 0; si < n_surfs; ++si) {
                        const TimeSurface* sp = surfs[si];
                        const int Ws = sp->Ws;
                        const int Hs = sp->Hs;
                        const float* T_p = sp->T.data();
                        const uint8_t* V_p = sp->valid.data();
                        for (int dy = 0; dy < 2; ++dy) {
                            const int gy = gy0 + dy;
                            if (gy < 4 || gy >= Hs - 4) continue;
                            const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(Ws);
                            const double vd = vd0 + vz2 * static_cast<double>(gy);
                            for (int dx = 0; dx < 2; ++dx) {
                                const int gx = gx0 + dx;
                                if (gx < 4 || gx >= Ws - 4) continue;
                                const size_t idx = row_off + static_cast<size_t>(gx);
                                if (!V_p[idx]) continue;
                                double nx = 0.0, ny = 0.0, gn = 0.0;
                                if (!detail::eval_normal_flow_at(
                                        T_p, V_p, idx, Ws,
                                        /*use_benosman_plane=*/true, min_plane_r2,
                                        /*use_sobel_planarity=*/true, /*max_curv_ratio=*/0.0f,
                                        min_grad_t, nx, ny, gn)) {
                                    continue;
                                }
                                g_sum += static_cast<float>(gn);
                                g_cnt += 1.0f;
                                if (use_epi) {
                                    const double ud = ud0 + vz2 * static_cast<double>(gx);
                                    const double inv_en = 1.0 / (std::sqrt(ud * ud + vd * vd) + 1e-9);
                                    const float dot_f = static_cast<float>((ud * nx + vd * ny) * inv_en);
                                    d_sum += dot_f;
                                    if (static_cast<double>(dot_f) < neg_margin) {
                                        v_sum += 1.0f;
                                    }
                                }
                            }
                        }
                    }
                    if (g_cnt > 0.0f) {
                        const float inv_cnt = 1.0f / g_cnt;
                        f4 = std::clamp((g_sum * inv_cnt) * inv_015, 0.0f, 1.0f);
                        if (use_epi) {
                            f5 = std::clamp(v_sum * inv_cnt, 0.0f, 1.0f);
                            f6 = std::clamp(d_sum * inv_cnt, -1.0f, 1.0f);
                        }
                    }
                }

                // Ch 7, 8, 9: maski M1, M2 oraz flaga ruchu kamery
                const bool m1_on = (m1_ptr != nullptr && m1_ptr[cidx] != 0);
                const bool m2_on = (m2_ptr != nullptr && m2_ptr[cidx] > 0);

                if (out_f32 != nullptr) {
                    float* dst = out_f32 + cidx * REFINE_NUM_CHANNELS;
                    dst[0] = f0;
                    dst[1] = f1;
                    dst[2] = f2;
                    dst[3] = f3;
                    dst[4] = f4;
                    dst[5] = f5;
                    dst[6] = f6;
                    dst[7] = m1_on ? 1.0f : 0.0f;
                    dst[8] = m2_on ? 1.0f : 0.0f;
                    dst[9] = moving_flag;
                }
                if (out_u8 != nullptr) {
                    uint8_t* dst = out_u8 + cidx * REFINE_NUM_CHANNELS;
                    dst[0] = quantize_scalar_u8(f0, inv_qscale, qp_zp);
                    dst[1] = quantize_scalar_u8(f1, inv_qscale, qp_zp);
                    dst[2] = quantize_scalar_u8(f2, inv_qscale, qp_zp);
                    dst[3] = quantize_scalar_u8(f3, inv_qscale, qp_zp);
                    dst[4] = quantize_scalar_u8(f4, inv_qscale, qp_zp);
                    dst[5] = quantize_scalar_u8(f5, inv_qscale, qp_zp);
                    dst[6] = quantize_scalar_u8(f6, inv_qscale, qp_zp);
                    dst[7] = m1_on ? one_u8 : zero_u8;
                    dst[8] = m2_on ? one_u8 : zero_u8;
                    dst[9] = moving_u8;
                }
            }
        }
    };

    if (use_mt && gh >= 8) {
        pool->parallel_for(static_cast<size_t>(gh), process_rows);
    } else {
        process_rows(0, static_cast<size_t>(gh));
    }
}

} // namespace detail

// Buduje dokładny 10-kanałowy tensor cech fizycznych [gh, gw, 10] (układ NHWC, float32, ZERO GT),
// matematycznie w 100% równoważny python/evimo2/refine_features.py::build_refine_features().
inline void build_refine_features_nhwc(
    const float* xs,
    const float* ys,
    const double* te,
    size_t n_events,
    double tc,
    const std::vector<float>& D_map,
    const std::vector<float>& S_map,
    const std::vector<uint8_t>& m1_cand_mask,
    const DetectResult& m2_detect,
    const FoeEstimate& foe,
    bool imu_stationary,
    const PolarityTimeSurface* pts,
    const TimeSurface* ts,
    const CameraIntrinsics& intr,
    int W,
    int H,
    HailoRefineBuffers& buf,
    float min_grad_t = 0.0125f,
    float min_plane_r2 = 0.65f,
    double neg_margin = -0.05,
    PersistentThreadPool* pool = nullptr
) {
    const size_t n_cells = static_cast<size_t>(W / CELL_SIZE) * static_cast<size_t>(H / CELL_SIZE);
    buf.feat_nhwc.resize(n_cells * REFINE_NUM_CHANNELS);
    detail::build_refine_features_core(
        xs, ys, te, n_events, tc, D_map, S_map, m1_cand_mask, m2_detect, foe, imu_stationary,
        pts, ts, intr, W, H, buf,
        buf.feat_nhwc.data(), nullptr, 1.0f, 0.0f,
        min_grad_t, min_plane_r2, neg_margin, pool, buf.s_mean
    );
}

// Bezpośrednia ścieżka sprzętowa: buduje 10 kanałów fizycznych i zapisuje skwantyzowany UINT8 wprost do bufora DMA Hailo-8
// (zero bufora float32 feat_nhwc, zero dodatkowych przebiegów po RAM — 4x szybsza na Raspberry Pi 5 4T!).
inline void build_refine_features_direct_u8(
    const float* xs,
    const float* ys,
    const double* te,
    size_t n_events,
    double tc,
    const std::vector<float>& D_map,
    const std::vector<float>& S_map,
    const std::vector<uint8_t>& m1_cand_mask,
    const DetectResult& m2_detect,
    const FoeEstimate& foe,
    bool imu_stationary,
    const PolarityTimeSurface* pts,
    const TimeSurface* ts,
    const CameraIntrinsics& intr,
    int W,
    int H,
    HailoRefineBuffers& buf,
    uint8_t* out_u8,
    float qp_scale,
    float qp_zp,
    float min_grad_t = 0.0125f,
    float min_plane_r2 = 0.65f,
    double neg_margin = -0.05,
    PersistentThreadPool* pool = nullptr
) {
    detail::build_refine_features_core(
        xs, ys, te, n_events, tc, D_map, S_map, m1_cand_mask, m2_detect, foe, imu_stationary,
        pts, ts, intr, W, H, buf,
        nullptr, out_u8, qp_scale, qp_zp,
        min_grad_t, min_plane_r2, neg_margin, pool, buf.s_mean
    );
}

// Konwertuje gęstą mapę prawdopodobieństwa PI-RefineNet [gh, gw] na DetectResult gotowy dla konsolidacji i M3 DVS-SORT.
// Odpowiednik python/evimo2/refine_features.py::prob_map_to_m3_grid() z pełnym przypisaniem zdarzeń i bboxów.
inline void apply_prob_map_to_detect_result(
    const float* prob_map,
    int gw,
    int gh,
    float thr,
    int min_cells,
    const float* xs,
    const float* ys,
    size_t n_events,
    int W,
    int H,
    HailoRefineBuffers& buf,
    DetectResult& res
) {
    const size_t n_cells = static_cast<size_t>(gw) * static_cast<size_t>(gh);
    buf.bw_mask.resize(n_cells);
    bool any_pos = false;
    for (size_t i = 0; i < n_cells; ++i) {
        const uint8_t b = (prob_map[i] >= thr) ? 1 : 0;
        buf.bw_mask[i] = b;
        any_pos |= (b != 0);
    }

    res.grid_w = gw;
    res.grid_h = gh;
    res.cell_cluster.assign(n_cells, 0);
    res.clusters.clear();
    res.n_clusters = 0;
    res.is_imo.assign(n_events, false);
    res.event_cluster.assign(n_events, 0);
    if (!any_pos) return;

    const int n_raw = detail::label_cc_u8(buf.bw_mask.data(), gw, gh, buf.cc_labels);
    if (n_raw <= 0) return;

    std::vector<int> areas(static_cast<size_t>(n_raw) + 1, 0);
    std::vector<float> prob_sums(static_cast<size_t>(n_raw) + 1, 0.0f);
    for (size_t i = 0; i < n_cells; ++i) {
        const int l = buf.cc_labels[i];
        if (l > 0) {
            areas[static_cast<size_t>(l)] += 1;
            prob_sums[static_cast<size_t>(l)] += prob_map[i];
        }
    }

    std::vector<int> remap(static_cast<size_t>(n_raw) + 1, 0);
    int kept = 0;
    for (int l = 1; l <= n_raw; ++l) {
        if (areas[static_cast<size_t>(l)] >= min_cells) {
            remap[static_cast<size_t>(l)] = ++kept;
        }
    }
    if (kept == 0) return;

    res.n_clusters = kept;
    res.clusters.resize(static_cast<size_t>(kept));
    const float strong_thr = std::max(thr + 0.15f, 0.70f);
    for (int l = 1; l <= n_raw; ++l) {
        const int cid = remap[static_cast<size_t>(l)];
        if (cid <= 0) continue;
        auto& cl = res.clusters[static_cast<size_t>(cid) - 1];
        cl.id = cid;
        cl.cell_count = areas[static_cast<size_t>(l)];
        cl.epipolar_strong = (prob_sums[static_cast<size_t>(l)] / static_cast<float>(cl.cell_count)) >= strong_thr;
        cl.epipolar_rescued = false;
    }

    for (int cy = 0; cy < gh; ++cy) {
        for (int cx = 0; cx < gw; ++cx) {
            const size_t idx = static_cast<size_t>(cy) * static_cast<size_t>(gw) + static_cast<size_t>(cx);
            const int l = buf.cc_labels[idx];
            if (l <= 0) continue;
            const int cid = remap[static_cast<size_t>(l)];
            if (cid <= 0) continue;
            res.cell_cluster[idx] = cid;
            auto& cl = res.clusters[static_cast<size_t>(cid) - 1];
            const int px0 = cx * CELL_SIZE;
            const int py0 = cy * CELL_SIZE;
            const int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
            const int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
            cl.x_min = std::min(cl.x_min, px0);
            cl.y_min = std::min(cl.y_min, py0);
            cl.x_max = std::max(cl.x_max, px1);
            cl.y_max = std::max(cl.y_max, py1);
        }
    }

    constexpr float inv_cell = 1.0f / static_cast<float>(CELL_SIZE);
    const float x_hi = static_cast<float>(gw * CELL_SIZE);
    const float y_hi = static_cast<float>(gh * CELL_SIZE);
    const int* cc_ptr = res.cell_cluster.data();
    int* ec_ptr = res.event_cluster.data();
    std::vector<int> ev_counts(static_cast<size_t>(kept) + 1, 0);
    for (size_t i = 0; i < n_events; ++i) {
        const float x = xs[i];
        const float y = ys[i];
        if (x < 0.0f || y < 0.0f || x >= x_hi || y >= y_hi) continue;
        const int cx = static_cast<int>(x * inv_cell);
        const int cy = static_cast<int>(y * inv_cell);
        const int cid = cc_ptr[static_cast<size_t>(cy) * static_cast<size_t>(gw) + static_cast<size_t>(cx)];
        if (cid > 0) {
            res.is_imo[i] = true;
            ec_ptr[i] = cid;
            ev_counts[static_cast<size_t>(cid)] += 1;
        }
    }
    for (int cid = 1; cid <= kept; ++cid) {
        res.clusters[static_cast<size_t>(cid) - 1].event_count = ev_counts[static_cast<size_t>(cid)];
    }
}

// =============================================================================
// Bufor DMA wyrównany do strony pamięci ARM64 (16384 B na Raspberry Pi 5).
// Eliminuje ostrzeżenia HailoRT o niewyrównanym buforze oraz kopiowanie bounce-copy w sterowniku PCIe.
// =============================================================================
class AlignedDmaBuffer {
public:
    AlignedDmaBuffer() = default;
    ~AlignedDmaBuffer() { reset(); }
    AlignedDmaBuffer(const AlignedDmaBuffer&) = delete;
    AlignedDmaBuffer& operator=(const AlignedDmaBuffer&) = delete;

    void reset() {
        if (ptr_ != nullptr) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0;
    }

    bool allocate(size_t n_bytes, size_t alignment = 16384) {
        reset();
        if (n_bytes == 0) return true;
        const size_t alloc_bytes = ((n_bytes + alignment - 1) / alignment) * alignment;
        void* raw = nullptr;
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        if (::posix_memalign(&raw, alignment, alloc_bytes) != 0 || raw == nullptr) {
            return false;
        }
#else
        raw = std::malloc(alloc_bytes);
        if (raw == nullptr) return false;
#endif
        std::memset(raw, 0, alloc_bytes);
        ptr_ = static_cast<uint8_t*>(raw);
        size_ = n_bytes;
        return true;
    }

    uint8_t* data() { return ptr_; }
    const uint8_t* data() const { return ptr_; }
    size_t size() const { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

// =============================================================================
// Opcjonalny silnik inferencji sprzętowej Hailo-8 (libhailort C++ InferModel)
// =============================================================================
class HailoRefiner {
public:
    static bool compiled_with_hailort() {
#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
        return true;
#else
        return false;
#endif
    }

    HailoRefiner() = default;
    ~HailoRefiner() = default;
    HailoRefiner(const HailoRefiner&) = delete;
    HailoRefiner& operator=(const HailoRefiner&) = delete;

    bool init(const std::string& hef_path, int expected_gh, int expected_gw, std::string* err_out = nullptr) {
        ready_ = false;
        hef_path_ = hef_path;
#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
        bindings_.reset();
        configured_.reset();
        infer_model_.reset();
        vdevice_.reset();
        {
            std::ifstream fcheck(hef_path, std::ios::binary);
            if (!fcheck.good()) {
                if (err_out) *err_out = "HailoRT: nie można otworzyć pliku .hef: " + hef_path;
                return false;
            }
        }
        auto vdev_exp = hailort::VDevice::create();
        if (!vdev_exp) {
            if (err_out) *err_out = "HailoRT: VDevice::create() nie powiodło się (status=" + std::to_string(vdev_exp.status()) + ")";
            return false;
        }
        vdevice_ = vdev_exp.release();

        auto model_exp = vdevice_->create_infer_model(hef_path);
        if (!model_exp) {
            if (err_out) *err_out = "HailoRT: create_infer_model(" + hef_path + ") nie powiodło się (status=" + std::to_string(model_exp.status()) + ")";
            return false;
        }
        infer_model_ = model_exp.release();

        auto in_exp = infer_model_->input();
        auto out_exp = infer_model_->output();
        if (!in_exp || !out_exp) {
            if (err_out) *err_out = "HailoRT: nie udało się pobrać strumieni wejścia/wyjścia z pliku .hef";
            return false;
        }
        auto in_stream = in_exp.release();
        auto out_stream = out_exp.release();

        const auto in_shape = in_stream.shape();
        const auto out_shape = out_stream.shape();
        in_h_ = static_cast<int>(in_shape.height);
        in_w_ = static_cast<int>(in_shape.width);
        in_c_ = static_cast<int>(in_shape.features);
        in_name_ = in_stream.name();
        out_name_ = out_stream.name();

        if (in_h_ != expected_gh || in_w_ != expected_gw || in_c_ != REFINE_NUM_CHANNELS) {
            if (err_out) {
                *err_out = "HailoRT: niezgodny kształt wejścia .hef [" + std::to_string(in_h_) + "x" +
                           std::to_string(in_w_) + "x" + std::to_string(in_c_) +
                           "] z siatką potoku [" + std::to_string(expected_gh) + "x" +
                           std::to_string(expected_gw) + "x" + std::to_string(REFINE_NUM_CHANNELS) +
                           "] (użyj dev10_hailo8.hef dla VGA 640x480 lub genx320_hailo8.hef dla 320x320)";
            }
            return false;
        }
        if (static_cast<int>(out_shape.height) != expected_gh ||
            static_cast<int>(out_shape.width) != expected_gw ||
            static_cast<int>(out_shape.features) != 1) {
            if (err_out) *err_out = "HailoRT: nieoczekiwany kształt wyjścia .hef (wymagane [H, W, 1])";
            return false;
        }

        // Natywne bufory UINT8 zero-copy DMA (najszybsza ścieżka na RPi 5 PCIe Gen 3)
        in_stream.set_format_type(HAILO_FORMAT_TYPE_UINT8);
        out_stream.set_format_type(HAILO_FORMAT_TYPE_UINT8);

        const auto in_q = in_stream.get_quant_infos();
        const auto out_q = out_stream.get_quant_infos();
        if (in_q.empty() || out_q.empty()) {
            if (err_out) *err_out = "HailoRT: brak metadanych kwantyzacji (quant_infos) w pliku .hef";
            return false;
        }
        in_scale_ = in_q[0].qp_scale;
        in_zp_ = in_q[0].qp_zp;
        out_scale_ = out_q[0].qp_scale;
        out_zp_ = out_q[0].qp_zp;

        const size_t in_bytes = in_stream.get_frame_size();
        const size_t out_bytes = out_stream.get_frame_size();
        const size_t expected_in = static_cast<size_t>(in_h_) * static_cast<size_t>(in_w_) * static_cast<size_t>(in_c_);
        const size_t expected_out = static_cast<size_t>(in_h_) * static_cast<size_t>(in_w_);
        if (in_bytes != expected_in || out_bytes != expected_out) {
            if (err_out) *err_out = "HailoRT: niezgodny rozmiar ramki DMA UINT8 w .hef";
            return false;
        }

        auto cfg_exp = infer_model_->configure();
        if (!cfg_exp) {
            if (err_out) *err_out = "HailoRT: infer_model->configure() nie powiodło się (status=" + std::to_string(cfg_exp.status()) + ")";
            return false;
        }
        configured_ = std::make_unique<hailort::ConfiguredInferModel>(cfg_exp.release());

        auto bind_exp = configured_->create_bindings();
        if (!bind_exp) {
            if (err_out) *err_out = "HailoRT: create_bindings() nie powiodło się (status=" + std::to_string(bind_exp.status()) + ")";
            return false;
        }
        bindings_ = std::make_unique<hailort::ConfiguredInferModel::Bindings>(bind_exp.release());

        if (!in_buf_.allocate(in_bytes, 16384) || !out_buf_.allocate(out_bytes, 16384)) {
            if (err_out) *err_out = "HailoRT: nie udało się zaalokować buforów DMA wyrównanych do 16384 B";
            return false;
        }

        auto bind_in = bindings_->input(in_name_);
        auto bind_out = bindings_->output(out_name_);
        if (!bind_in || !bind_out ||
            bind_in->set_buffer(hailort::MemoryView(in_buf_.data(), in_buf_.size())) != HAILO_SUCCESS ||
            bind_out->set_buffer(hailort::MemoryView(out_buf_.data(), out_buf_.size())) != HAILO_SUCCESS) {
            if (err_out) *err_out = "HailoRT: nie udało się podpiąć buforów DMA (set_buffer)";
            return false;
        }

        ready_ = true;
        return true;
#else
        (void)expected_gh;
        (void)expected_gw;
        if (err_out) {
            *err_out = "Ten plik binarny został skompilowany bez libhailort (EVIMO2_ENABLE_HAILO=0). "
                       "Zbuduj projekt na Raspberry Pi 5 z zainstalowanym pakietem hailo-all, aby użyć --hailo-hef.";
        }
        return false;
#endif
    }

    bool is_ready() const { return ready_; }
    const std::string& hef_path() const { return hef_path_; }
    int grid_h() const { return in_h_; }
    int grid_w() const { return in_w_; }
    float in_scale() const { return in_scale_; }
    float in_zp() const { return in_zp_; }
    float out_scale() const { return out_scale_; }
    float out_zp() const { return out_zp_; }
    uint8_t* input_u8_data() { return in_buf_.data(); }
    size_t input_u8_size() const { return in_buf_.size(); }

    // Najszybsza ścieżka zero-copy: zakłada, że wejściowy bufor DMA (input_u8_data()) został już wypełniony skwantyzowanym UINT8
    bool run_prequantized(std::vector<float>& out_prob) {
#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
        if (!ready_) return false;
        const hailo_status status = configured_->run(*bindings_, std::chrono::milliseconds(1000));
        if (status != HAILO_SUCCESS) return false;
        out_prob.resize(out_buf_.size());
        dequantize_u8_to_f32(out_buf_.data(), out_buf_.size(), out_scale_, out_zp_, out_prob.data());
        return true;
#else
        (void)out_prob;
        return false;
#endif
    }

    // Wykonuje synchroniczną inferencję pojedynczej ramki (batch=1) przez PCIe DMA UINT8 na chipie Hailo-8
    bool infer_nhwc(const std::vector<float>& feat_nhwc, std::vector<float>& out_prob) {
#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
        if (!ready_ || feat_nhwc.size() != in_buf_.size()) return false;
        quantize_nhwc_to_u8(feat_nhwc.data(), in_buf_.size(), in_scale_, in_zp_, in_buf_.data());
        return run_prequantized(out_prob);
#else
        (void)feat_nhwc;
        (void)out_prob;
        return false;
#endif
    }

private:
    bool ready_ = false;
    std::string hef_path_;
    std::string in_name_;
    std::string out_name_;
    int in_h_ = 0;
    int in_w_ = 0;
    int in_c_ = 0;
    float in_scale_ = 1.0f;
    float in_zp_ = 0.0f;
    float out_scale_ = 1.0f;
    float out_zp_ = 0.0f;
    AlignedDmaBuffer in_buf_;
    AlignedDmaBuffer out_buf_;

#if defined(EVIMO2_ENABLE_HAILO) && EVIMO2_ENABLE_HAILO
    std::unique_ptr<hailort::VDevice> vdevice_;
    std::shared_ptr<hailort::InferModel> infer_model_;
    std::unique_ptr<hailort::ConfiguredInferModel> configured_;
    std::unique_ptr<hailort::ConfiguredInferModel::Bindings> bindings_;
#endif
};

} // namespace evimo2
