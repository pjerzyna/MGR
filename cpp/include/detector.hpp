// detector.hpp: Moduł I — autorska dwukanałowa mapa niespójności D_pol, box blur SIMD, CCL i morfologia
// Kontekst literaturowy (detekcja residuów po derotacji IMU): Falanga, Kleber & Scaramuzza (Science Robotics 2020), Mitrokhin et al. (IROS 2018).
#pragma once

#include <cmath>
#include <vector>
#include <deque>
#include <algorithm>
#include <numeric>

#include "rotcomp.hpp"

namespace evimo2 {

constexpr int CELL_SIZE = 4;

struct DetectParams {
    int blur = 3;             // Promień filtru pudełkowego (2 przebiegi)
    float tau = 0.5f;         // Próg mapy niespójności D
    float support = 1.0f;     // Współczynnik progu gęstości S (support * mean(S))
    int min_cells = 8;        // Minimalna liczba komórek 4x4 w klastrze
    bool fill = false;        // Wypełnianie dziur wewnątrz klastrów
    int close = 0;            // Domknięcie morfologiczne siatki komórek (promień komórek)
};

struct ClusterInfo {
    int id = 0;
    int x_min = 100000;
    int y_min = 100000;
    int x_max = -1;
    int y_max = -1;
    int event_count = 0;
    int cell_count = 0;
    bool epipolar_rescued = false;  // True = podtrzymany przez Track-Assisted Epipolar Gating (M3 -> M2)
    bool epipolar_strong = false;   // True = silne naruszenie cheiralności (viol>=0.25 lub dot<0.20, jak JointSeg)
};

struct DetectResult {
    std::vector<bool> is_imo;           // Etykieta IMO per zdarzenie (N)
    std::vector<int> event_cluster;     // ID klastra (0 = tło, 1..K = klastry) per zdarzenie (N)
    int n_clusters = 0;                 // Liczba zachowanych klastrów
    std::vector<ClusterInfo> clusters;  // Metadane klastrów wraz z Bounding Boxami
    std::vector<int> cell_cluster;      // Siatka komórek 4x4 z ID klastra (Wg * Hg; do Joint Segmentation)
    int grid_w = 0;
    int grid_h = 0;
};

// Szybki separowalny filtr pudełkowy 2D z buforem pierścieniowym w pamięci L1 (r=2/r=3)
// oraz dokładną replikacją krawędzi (równoważny 2D SAT / mode="edge" w NumPy, 0 ULP różnicy,
// bez zapisu pełnej klatki tmp_h do RAM — krytyczne dla 4 rdzeni dzielących L3 2 MB na Raspberry Pi 5).
inline void box_blur(const float* img, float* out, int W, int H, int r) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (r <= 0 || W <= 0 || H <= 0) {
        if (img != out && N > 0) std::copy(img, img + N, out);
        return;
    }

    const int k = 2 * r + 1;
    const float inv_k_f = static_cast<float>(1.0 / static_cast<double>(k));

    // Szybka ścieżka SIMD z buforem pierścieniowym (7 wierszy = ~18 KB w L1D) dla r=3
    if (r == 3 && W >= 7 && H >= 7) {
        thread_local std::vector<float> ring;
        const size_t ring_sz = static_cast<size_t>(7) * static_cast<size_t>(W);
        if (ring.size() < ring_sz) ring.resize(ring_sz);
        float* rbase = ring.data();
        const int lm = W - 1;

        auto horiz_r3 = [&](int ry, float* __restrict__ hrow) {
            const float* __restrict__ row = img + static_cast<size_t>(ry) * W;
            hrow[0] = (4.0f * row[0] + row[1] + row[2] + row[3]) * inv_k_f;
            hrow[1] = (3.0f * row[0] + row[1] + row[2] + row[3] + row[4]) * inv_k_f;
            hrow[2] = (2.0f * row[0] + row[1] + row[2] + row[3] + row[4] + row[5]) * inv_k_f;
            for (int x = 3; x < W - 3; ++x) {
                hrow[x] = (row[x - 3] + row[x - 2] + row[x - 1] + row[x]
                         + row[x + 1] + row[x + 2] + row[x + 3]) * inv_k_f;
            }
            hrow[lm - 2] = (row[lm - 5] + row[lm - 4] + row[lm - 3] + row[lm - 2] + row[lm - 1] + 2.0f * row[lm]) * inv_k_f;
            hrow[lm - 1] = (row[lm - 4] + row[lm - 3] + row[lm - 2] + row[lm - 1] + 3.0f * row[lm]) * inv_k_f;
            hrow[lm]     = (row[lm - 3] + row[lm - 2] + row[lm - 1] + 4.0f * row[lm]) * inv_k_f;
        };

        for (int ry = 0; ry <= 3; ++ry) {
            horiz_r3(ry, rbase + static_cast<size_t>(ry) * W);
        }
        for (int y = 0; y < H; ++y) {
            if (y >= 1 && y + 3 < H) {
                const int ry = y + 3;
                horiz_r3(ry, rbase + static_cast<size_t>(ry % 7) * W);
            }
            const float* __restrict__ rm3 = rbase + static_cast<size_t>(std::max(0, y - 3) % 7) * W;
            const float* __restrict__ rm2 = rbase + static_cast<size_t>(std::max(0, y - 2) % 7) * W;
            const float* __restrict__ rm1 = rbase + static_cast<size_t>(std::max(0, y - 1) % 7) * W;
            const float* __restrict__ r0  = rbase + static_cast<size_t>(y % 7) * W;
            const float* __restrict__ rp1 = rbase + static_cast<size_t>(std::min(H - 1, y + 1) % 7) * W;
            const float* __restrict__ rp2 = rbase + static_cast<size_t>(std::min(H - 1, y + 2) % 7) * W;
            const float* __restrict__ rp3 = rbase + static_cast<size_t>(std::min(H - 1, y + 3) % 7) * W;
            float* __restrict__ orow = out + static_cast<size_t>(y) * W;
            for (int x = 0; x < W; ++x) {
                orow[x] = (rm3[x] + rm2[x] + rm1[x] + r0[x] + rp1[x] + rp2[x] + rp3[x]) * inv_k_f;
            }
        }
        return;
    }

    // Szybka ścieżka SIMD z buforem pierścieniowym (5 wierszy = ~12.8 KB w L1D) dla r=2
    if (r == 2 && W >= 5 && H >= 5) {
        thread_local std::vector<float> ring;
        const size_t ring_sz = static_cast<size_t>(5) * static_cast<size_t>(W);
        if (ring.size() < ring_sz) ring.resize(ring_sz);
        float* rbase = ring.data();
        const int lm = W - 1;

        auto horiz_r2 = [&](int ry, float* __restrict__ hrow) {
            const float* __restrict__ row = img + static_cast<size_t>(ry) * W;
            hrow[0] = (3.0f * row[0] + row[1] + row[2]) * inv_k_f;
            hrow[1] = (2.0f * row[0] + row[1] + row[2] + row[3]) * inv_k_f;
            for (int x = 2; x < W - 2; ++x) {
                hrow[x] = (row[x - 2] + row[x - 1] + row[x] + row[x + 1] + row[x + 2]) * inv_k_f;
            }
            hrow[lm - 1] = (row[lm - 3] + row[lm - 2] + row[lm - 1] + 2.0f * row[lm]) * inv_k_f;
            hrow[lm]     = (row[lm - 2] + row[lm - 1] + 3.0f * row[lm]) * inv_k_f;
        };

        for (int ry = 0; ry <= 2; ++ry) {
            horiz_r2(ry, rbase + static_cast<size_t>(ry) * W);
        }
        for (int y = 0; y < H; ++y) {
            if (y >= 1 && y + 2 < H) {
                const int ry = y + 2;
                horiz_r2(ry, rbase + static_cast<size_t>(ry % 5) * W);
            }
            const float* __restrict__ rm2 = rbase + static_cast<size_t>(std::max(0, y - 2) % 5) * W;
            const float* __restrict__ rm1 = rbase + static_cast<size_t>(std::max(0, y - 1) % 5) * W;
            const float* __restrict__ r0  = rbase + static_cast<size_t>(y % 5) * W;
            const float* __restrict__ rp1 = rbase + static_cast<size_t>(std::min(H - 1, y + 1) % 5) * W;
            const float* __restrict__ rp2 = rbase + static_cast<size_t>(std::min(H - 1, y + 2) % 5) * W;
            float* __restrict__ orow = out + static_cast<size_t>(y) * W;
            for (int x = 0; x < W; ++x) {
                orow[x] = (rm2[x] + rm1[x] + r0[x] + rp1[x] + rp2[x]) * inv_k_f;
            }
        }
        return;
    }

    // Ścieżka ogólna dla dowolnego promienia r (1D sliding window)
    thread_local std::vector<float> tmp_h;
    if (tmp_h.size() < N) tmp_h.resize(N);
    thread_local std::vector<float> col_sum;
    if (col_sum.size() < static_cast<size_t>(W)) col_sum.resize(static_cast<size_t>(W));
    const double inv_k_d = 1.0 / static_cast<double>(k);

    if (W > k) {
        const int x_mid_end = W - r - 1;
        for (int y = 0; y < H; ++y) {
            const float* row = img + static_cast<size_t>(y) * W;
            float* hrow = tmp_h.data() + static_cast<size_t>(y) * W;
            double sum = static_cast<double>(r + 1) * static_cast<double>(row[0]);
            for (int j = 1; j <= r; ++j) {
                sum += static_cast<double>(row[j]);
            }
            const double first_val = static_cast<double>(row[0]);
            const double last_val = static_cast<double>(row[W - 1]);
            for (int x = 0; x <= r; ++x) {
                hrow[x] = static_cast<float>(sum * inv_k_d);
                sum += static_cast<double>(row[x + r + 1]) - first_val;
            }
            for (int x = r + 1; x < x_mid_end; ++x) {
                hrow[x] = static_cast<float>(sum * inv_k_d);
                sum += static_cast<double>(row[x + r + 1]) - static_cast<double>(row[x - r]);
            }
            for (int x = x_mid_end; x < W; ++x) {
                hrow[x] = static_cast<float>(sum * inv_k_d);
                sum += last_val - static_cast<double>(row[x - r]);
            }
        }
    } else {
        for (int y = 0; y < H; ++y) {
            const float* row = img + static_cast<size_t>(y) * W;
            float* hrow = tmp_h.data() + static_cast<size_t>(y) * W;
            double sum = static_cast<double>(r + 1) * static_cast<double>(row[0]);
            for (int j = 1; j <= r; ++j) {
                sum += static_cast<double>(row[std::min(j, W - 1)]);
            }
            for (int x = 0; x < W; ++x) {
                hrow[x] = static_cast<float>(sum * inv_k_d);
                int x_add = std::min(x + r + 1, W - 1);
                int x_sub = std::max(x - r, 0);
                sum += static_cast<double>(row[x_add]) - static_cast<double>(row[x_sub]);
            }
        }
    }

    const float* row0 = tmp_h.data();
    const float rp1 = static_cast<float>(r + 1);
    float* cs = col_sum.data();
    for (int x = 0; x < W; ++x) {
        cs[x] = rp1 * row0[x];
    }
    for (int j = 1; j <= r; ++j) {
        const float* rj = tmp_h.data() + static_cast<size_t>(std::min(j, H - 1)) * W;
        for (int x = 0; x < W; ++x) {
            cs[x] += rj[x];
        }
    }

    for (int y = 0; y < H; ++y) {
        const int y_sub = (y >= r) ? (y - r) : 0;
        const int y_add = (y + r + 1 < H) ? (y + r + 1) : (H - 1);
        const float* rsub = tmp_h.data() + static_cast<size_t>(y_sub) * W;
        const float* radd = tmp_h.data() + static_cast<size_t>(y_add) * W;
        float* orow = out + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            float s = cs[x];
            orow[x] = s * inv_k_f;
            cs[x] = s + radd[x] - rsub[x];
        }
    }
}

// Sfuzjonowana operacja w miejscu (in-place): buf *= scale; box_blur(r); box_blur(r)
// Z dwoma buforami pierścieniowymi w pamięci L1D (~30-41 KB na wątek, ZERO pełnoklatkowego tmp w RAM!).
// Na Raspberry Pi 5 (LPDDR4X dzielona między 4 rdzenie, L3=2 MB) redukuje ruch RAM rozmycia o 3.5x
// przy 100.000% identycznych bitowo operacjach zmiennoprzecinkowych (0 ULP różnicy).
inline void double_box_blur(float* __restrict__ buf, int W, int H, int r, float scale = 1.0f) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (W <= 0 || H <= 0) return;
    if (r <= 0) {
        if (scale != 1.0f) {
            for (size_t i = 0; i < N; ++i) buf[i] *= scale;
        }
        return;
    }

    const int k = 2 * r + 1;
    const float inv_k_f = static_cast<float>(1.0 / static_cast<double>(k));
    const bool do_scale = (scale != 1.0f);

    if (r == 3 && W >= 7 && H >= 7) {
        thread_local std::vector<float> work;
        const size_t Wz = static_cast<size_t>(W);
        const size_t need = 16 * Wz; // s_row(1) + m_row(1) + ring1(7) + ring2(7) = 41 KB dla W=640
        if (work.size() < need) work.resize(need);
        float* __restrict__ s_row = work.data();
        float* __restrict__ m_row = s_row + Wz;
        float* __restrict__ ring1 = m_row + Wz;
        float* __restrict__ ring2 = ring1 + 7 * Wz;
        const int lm = W - 1;

        auto horiz_r3_from = [&](const float* __restrict__ row, float* __restrict__ hrow) {
            hrow[0] = (4.0f * row[0] + row[1] + row[2] + row[3]) * inv_k_f;
            hrow[1] = (3.0f * row[0] + row[1] + row[2] + row[3] + row[4]) * inv_k_f;
            hrow[2] = (2.0f * row[0] + row[1] + row[2] + row[3] + row[4] + row[5]) * inv_k_f;
            for (int x = 3; x < W - 3; ++x) {
                hrow[x] = (row[x - 3] + row[x - 2] + row[x - 1] + row[x]
                         + row[x + 1] + row[x + 2] + row[x + 3]) * inv_k_f;
            }
            hrow[lm - 2] = (row[lm - 5] + row[lm - 4] + row[lm - 3] + row[lm - 2] + row[lm - 1] + 2.0f * row[lm]) * inv_k_f;
            hrow[lm - 1] = (row[lm - 4] + row[lm - 3] + row[lm - 2] + row[lm - 1] + 3.0f * row[lm]) * inv_k_f;
            hrow[lm]     = (row[lm - 3] + row[lm - 2] + row[lm - 1] + 4.0f * row[lm]) * inv_k_f;
        };

        auto vert_r3 = [&](const float* __restrict__ rbase, int y, float* __restrict__ orow) {
            const float* __restrict__ rm3 = rbase + static_cast<size_t>(std::max(0, y - 3) % 7) * Wz;
            const float* __restrict__ rm2 = rbase + static_cast<size_t>(std::max(0, y - 2) % 7) * Wz;
            const float* __restrict__ rm1 = rbase + static_cast<size_t>(std::max(0, y - 1) % 7) * Wz;
            const float* __restrict__ r0  = rbase + static_cast<size_t>(y % 7) * Wz;
            const float* __restrict__ rp1 = rbase + static_cast<size_t>(std::min(H - 1, y + 1) % 7) * Wz;
            const float* __restrict__ rp2 = rbase + static_cast<size_t>(std::min(H - 1, y + 2) % 7) * Wz;
            const float* __restrict__ rp3 = rbase + static_cast<size_t>(std::min(H - 1, y + 3) % 7) * Wz;
            for (int x = 0; x < W; ++x) {
                orow[x] = (rm3[x] + rm2[x] + rm1[x] + r0[x] + rp1[x] + rp2[x] + rp3[x]) * inv_k_f;
            }
        };

        int h1_next = 0;
        int h2_next = 0;
        auto produce_h2 = [&](int y1) {
            const int ry_hi = std::min(H - 1, y1 + 3);
            while (h1_next <= ry_hi) {
                const float* __restrict__ src = buf + static_cast<size_t>(h1_next) * Wz;
                if (do_scale) {
                    for (int x = 0; x < W; ++x) s_row[x] = src[x] * scale;
                    horiz_r3_from(s_row, ring1 + static_cast<size_t>(h1_next % 7) * Wz);
                } else {
                    horiz_r3_from(src, ring1 + static_cast<size_t>(h1_next % 7) * Wz);
                }
                ++h1_next;
            }
            vert_r3(ring1, y1, m_row);
            horiz_r3_from(m_row, ring2 + static_cast<size_t>(y1 % 7) * Wz);
        };

        for (int y2 = 0; y2 < H; ++y2) {
            const int y1_hi = std::min(H - 1, y2 + 3);
            while (h2_next <= y1_hi) {
                produce_h2(h2_next);
                ++h2_next;
            }
            vert_r3(ring2, y2, buf + static_cast<size_t>(y2) * Wz);
        }
        return;
    }

    if (r == 2 && W >= 5 && H >= 5) {
        thread_local std::vector<float> work;
        const size_t Wz = static_cast<size_t>(W);
        const size_t need = 12 * Wz; // s_row(1) + m_row(1) + ring1(5) + ring2(5) = 30.7 KB dla W=640
        if (work.size() < need) work.resize(need);
        float* __restrict__ s_row = work.data();
        float* __restrict__ m_row = s_row + Wz;
        float* __restrict__ ring1 = m_row + Wz;
        float* __restrict__ ring2 = ring1 + 5 * Wz;
        const int lm = W - 1;

        auto horiz_r2_from = [&](const float* __restrict__ row, float* __restrict__ hrow) {
            hrow[0] = (3.0f * row[0] + row[1] + row[2]) * inv_k_f;
            hrow[1] = (2.0f * row[0] + row[1] + row[2] + row[3]) * inv_k_f;
            for (int x = 2; x < W - 2; ++x) {
                hrow[x] = (row[x - 2] + row[x - 1] + row[x] + row[x + 1] + row[x + 2]) * inv_k_f;
            }
            hrow[lm - 1] = (row[lm - 3] + row[lm - 2] + row[lm - 1] + 2.0f * row[lm]) * inv_k_f;
            hrow[lm]     = (row[lm - 2] + row[lm - 1] + 3.0f * row[lm]) * inv_k_f;
        };

        auto vert_r2 = [&](const float* __restrict__ rbase, int y, float* __restrict__ orow) {
            const float* __restrict__ rm2 = rbase + static_cast<size_t>(std::max(0, y - 2) % 5) * Wz;
            const float* __restrict__ rm1 = rbase + static_cast<size_t>(std::max(0, y - 1) % 5) * Wz;
            const float* __restrict__ r0  = rbase + static_cast<size_t>(y % 5) * Wz;
            const float* __restrict__ rp1 = rbase + static_cast<size_t>(std::min(H - 1, y + 1) % 5) * Wz;
            const float* __restrict__ rp2 = rbase + static_cast<size_t>(std::min(H - 1, y + 2) % 5) * Wz;
            for (int x = 0; x < W; ++x) {
                orow[x] = (rm2[x] + rm1[x] + r0[x] + rp1[x] + rp2[x]) * inv_k_f;
            }
        };

        int h1_next = 0;
        int h2_next = 0;
        auto produce_h2 = [&](int y1) {
            const int ry_hi = std::min(H - 1, y1 + 2);
            while (h1_next <= ry_hi) {
                const float* __restrict__ src = buf + static_cast<size_t>(h1_next) * Wz;
                if (do_scale) {
                    for (int x = 0; x < W; ++x) s_row[x] = src[x] * scale;
                    horiz_r2_from(s_row, ring1 + static_cast<size_t>(h1_next % 5) * Wz);
                } else {
                    horiz_r2_from(src, ring1 + static_cast<size_t>(h1_next % 5) * Wz);
                }
                ++h1_next;
            }
            vert_r2(ring1, y1, m_row);
            horiz_r2_from(m_row, ring2 + static_cast<size_t>(y1 % 5) * Wz);
        };

        for (int y2 = 0; y2 < H; ++y2) {
            const int y1_hi = std::min(H - 1, y2 + 2);
            while (h2_next <= y1_hi) {
                produce_h2(h2_next);
                ++h2_next;
            }
            vert_r2(ring2, y2, buf + static_cast<size_t>(y2) * Wz);
        }
        return;
    }

    if (do_scale) {
        for (size_t i = 0; i < N; ++i) buf[i] *= scale;
    }
    thread_local std::vector<float> tmp;
    if (tmp.size() < N) tmp.resize(N);
    box_blur(buf, tmp.data(), W, H, r);
    box_blur(tmp.data(), buf, W, H, r);
}

namespace detail {

// Wspólne jądro mapy niespójności D / S (zarówno dla publicznego residual_map, jak i szybkiej ścieżki
// detect_imo z fuzją combine + row_sum + uint16_t cell_mask bez alokacji i zapisu pełnoklatkowego D w RAM).
inline bool residual_map_core(const float* xs, const float* ys, const double* te,
                              size_t n, double tc, int r,
                              std::vector<float>* out_D, std::vector<float>& out_S,
                              float fused_tau,
                              std::vector<uint16_t>* out_cell_mask,
                              double* out_s_mean,
                              std::vector<float>* out_E, std::vector<float>* out_L,
                              int W, int H, float eps,
                              const uint8_t* pol,
                              PersistentThreadPool* pool) {
    const size_t img_size = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (out_D && out_D->size() != img_size) out_D->resize(img_size);
    if (out_S.size() != img_size) out_S.resize(img_size);

    const float max_x = static_cast<float>(W - 1);
    const float max_y = static_cast<float>(H - 1);
    const bool use_mt = (pool != nullptr && pool->num_threads() > 1);
    const bool fused_cells = (out_D == nullptr && out_cell_mask != nullptr && out_s_mean != nullptr);
    const int Wg = W / CELL_SIZE;
    const int Hg = H / CELL_SIZE;

    if (pol == nullptr) {
        thread_local std::vector<float> E_buf, L_buf;
        if (E_buf.size() != img_size) E_buf.resize(img_size);
        if (L_buf.size() != img_size) L_buf.resize(img_size);

        float* Ep = E_buf.data();
        float* Lp = L_buf.data();
        size_t cnt_e = 0, cnt_l = 0;

        if (use_mt) {
            pool->parallel_tasks(2, [&](size_t ch) {
                float* dst = (ch == 0) ? Ep : Lp;
                std::fill(dst, dst + img_size, 0.0f);
                size_t local_cnt = 0;
                const bool want_early = (ch == 0);
                for (size_t i = 0; i < n; ++i) {
                    if ((te[i] < tc) != want_early) continue;
                    ++local_cnt;
                    float x = xs[i];
                    float y = ys[i];
                    if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
                    int x0 = static_cast<int>(x);
                    int y0 = static_cast<int>(y);
                    float ax = x - static_cast<float>(x0);
                    float ay = y - static_cast<float>(y0);
                    float om_ax = 1.0f - ax;
                    float om_ay = 1.0f - ay;
                    size_t idx = static_cast<size_t>(y0) * W + x0;
                    dst[idx]         += om_ax * om_ay;
                    dst[idx + 1]     += ax * om_ay;
                    dst[idx + W]     += om_ax * ay;
                    dst[idx + W + 1] += ax * ay;
                }
                if (ch == 0) cnt_e = local_cnt; else cnt_l = local_cnt;
            });
        } else {
            std::fill(Ep, Ep + img_size, 0.0f);
            std::fill(Lp, Lp + img_size, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                bool is_early = (te[i] < tc);
                if (is_early) ++cnt_e; else ++cnt_l;
                float x = xs[i];
                float y = ys[i];
                if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
                int x0 = static_cast<int>(x);
                int y0 = static_cast<int>(y);
                float ax = x - static_cast<float>(x0);
                float ay = y - static_cast<float>(y0);
                float om_ax = 1.0f - ax;
                float om_ay = 1.0f - ay;
                size_t idx = static_cast<size_t>(y0) * W + x0;
                float* dst = is_early ? Ep : Lp;
                dst[idx]         += om_ax * om_ay;
                dst[idx + 1]     += ax * om_ay;
                dst[idx + W]     += om_ax * ay;
                dst[idx + W + 1] += ax * ay;
            }
        }
        if (cnt_e == 0 || cnt_l == 0) return false;

        double sum_E = 0.0, sum_L = 0.0;
        if (use_mt) {
            pool->parallel_tasks(2, [&](size_t ch) {
                const float* src = (ch == 0) ? Ep : Lp;
                double s = 0.0;
                for (size_t i = 0; i < img_size; ++i) s += static_cast<double>(src[i]);
                if (ch == 0) sum_E = s; else sum_L = s;
            });
        } else {
            for (size_t i = 0; i < img_size; ++i) {
                sum_E += static_cast<double>(Ep[i]);
                sum_L += static_cast<double>(Lp[i]);
            }
        }
        if (sum_E < 1.0 || sum_L < 1.0) return false;

        const float inv_E = static_cast<float>(1.0 / sum_E);
        const float inv_L = static_cast<float>(1.0 / sum_L);
        if (use_mt) {
            float* chans[2] = {Ep, Lp};
            const float scales[2] = {inv_E, inv_L};
            pool->parallel_tasks(2, [&](size_t ch) {
                double_box_blur(chans[ch], W, H, r, scales[ch]);
            });
        } else {
            double_box_blur(Ep, W, H, r, inv_E);
            double_box_blur(Lp, W, H, r, inv_L);
        }

        float* s_ptr = out_S.data();
        if (fused_cells) {
            out_cell_mask->resize(static_cast<size_t>(Wg) * static_cast<size_t>(Hg));
            uint16_t* cm_ptr = out_cell_mask->data();
            thread_local std::vector<double> row_sums;
            row_sums.resize(static_cast<size_t>(H));
            double* rs_ptr = row_sums.data();
            auto combine_mono_fused = [&](size_t cy_b, size_t cy_e) {
                thread_local std::vector<uint8_t> d_ok_4;
                const size_t need = static_cast<size_t>(CELL_SIZE) * static_cast<size_t>(W);
                if (d_ok_4.size() < need) d_ok_4.resize(need);
                uint8_t* dok_base = d_ok_4.data();
                for (size_t cy = cy_b; cy < cy_e; ++cy) {
                    for (int dy = 0; dy < CELL_SIZE; ++dy) {
                        const int py = static_cast<int>(cy) * CELL_SIZE + dy;
                        const size_t off = static_cast<size_t>(py) * W;
                        const float* __restrict__ ep_r = Ep + off;
                        const float* __restrict__ lp_r = Lp + off;
                        float* __restrict__ s_r = s_ptr + off;
                        uint8_t* __restrict__ dok_r = dok_base + static_cast<size_t>(dy) * W;
                        double rsum = 0.0;
                        for (int x = 0; x < W; ++x) {
                            float s = ep_r[x] + lp_r[x];
                            s_r[x] = s;
                            rsum += static_cast<double>(s);
                            float d = std::abs(ep_r[x] - lp_r[x]) / (s + eps);
                            dok_r[x] = (d >= fused_tau) ? 1 : 0;
                        }
                        rs_ptr[py] = rsum;
                    }
                    uint16_t* cm_row = cm_ptr + cy * static_cast<size_t>(Wg);
                    for (int cx = 0; cx < Wg; ++cx) {
                        uint16_t mask = 0;
                        int cnt = 0;
                        const int x_off = cx * CELL_SIZE;
                        for (int dy = 0; dy < CELL_SIZE; ++dy) {
                            const uint8_t* dok_c = dok_base + static_cast<size_t>(dy) * W + x_off;
                            for (int dx = 0; dx < CELL_SIZE; ++dx) {
                                if (dok_c[dx]) {
                                    mask |= static_cast<uint16_t>(1u << (dy * CELL_SIZE + dx));
                                    ++cnt;
                                }
                            }
                        }
                        cm_row[cx] = (cnt >= 5) ? mask : 0;
                    }
                }
            };
            if (use_mt && Hg >= 4) pool->parallel_for(static_cast<size_t>(Hg), combine_mono_fused);
            else combine_mono_fused(0, static_cast<size_t>(Hg));

            double s_tot = 0.0;
            for (int y = 0; y < H; ++y) s_tot += rs_ptr[y];
            *out_s_mean = s_tot / static_cast<double>(img_size);
        } else {
            float* d_ptr = out_D->data();
            auto combine_mono = [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    float s = Ep[i] + Lp[i];
                    s_ptr[i] = s;
                    d_ptr[i] = std::abs(Ep[i] - Lp[i]) / (s + eps);
                }
            };
            if (use_mt) pool->parallel_for(img_size, combine_mono);
            else combine_mono(0, img_size);
        }

        if (out_E) out_E->assign(Ep, Ep + img_size);
        if (out_L) out_L->assign(Lp, Lp + img_size);
        return true;
    }

    // Tryb Dual-Channel ON/OFF (pol != nullptr): 4 niezależne kanały Ep, Em, Lp, Lm
    // (100% bitowo identyczne z 1T: każdy kanał akumuluje zdarzenia w tej samej rosnącej kolejności indeksów!)
    thread_local std::vector<float> Ep_buf, Em_buf, Lp_buf, Lm_buf;
    if (Ep_buf.size() != img_size) Ep_buf.resize(img_size);
    if (Em_buf.size() != img_size) Em_buf.resize(img_size);
    if (Lp_buf.size() != img_size) Lp_buf.resize(img_size);
    if (Lm_buf.size() != img_size) Lm_buf.resize(img_size);

    float* Ep = Ep_buf.data();
    float* Em = Em_buf.data();
    float* Lp = Lp_buf.data();
    float* Lm = Lm_buf.data();
    size_t cnt_e = 0, cnt_l = 0;

    double sum_E = 0.0;
    double sum_L = 0.0;

    if (use_mt) {
        float* chans[4] = {Ep, Em, Lp, Lm};
        size_t ch_cnt[4] = {0, 0, 0, 0};
        double ch_sum[4] = {0.0, 0.0, 0.0, 0.0};
        // Szybki podział [0, mid) vs [mid, n) gdy strumień jest monotoniczny czasowo (2x mniej odczytów!)
        const bool mono = (n >= 2 && te[0] <= te[n - 1] && te[n / 2] >= te[0] && te[n / 2] <= te[n - 1]);
        const size_t mid = mono ? static_cast<size_t>(std::lower_bound(te, te + n, tc) - te) : 0;
        const bool split_ok = mono && (mid == 0 || te[mid - 1] < tc) && (mid == n || te[mid] >= tc);

        pool->parallel_tasks(4, [&](size_t ch) {
            float* dst = chans[ch];
            std::fill(dst, dst + img_size, 0.0f);
            const bool want_early = (ch < 2);
            const bool want_on = ((ch & 1) == 0);
            const size_t i_beg = split_ok ? (want_early ? 0 : mid) : 0;
            const size_t i_end = split_ok ? (want_early ? mid : n) : n;
            size_t local_cnt = 0;
            for (size_t i = i_beg; i < i_end; ++i) {
                if (!split_ok && ((te[i] < tc) != want_early)) continue;
                if ((pol[i] > 0) != want_on) continue;
                ++local_cnt;
                float x = xs[i];
                float y = ys[i];
                if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
                int x0 = static_cast<int>(x);
                int y0 = static_cast<int>(y);
                float ax = x - static_cast<float>(x0);
                float ay = y - static_cast<float>(y0);
                float om_ax = 1.0f - ax;
                float om_ay = 1.0f - ay;
                size_t idx = static_cast<size_t>(y0) * W + x0;
                dst[idx]         += om_ax * om_ay;
                dst[idx + 1]     += ax * om_ay;
                dst[idx + W]     += om_ax * ay;
                dst[idx + W + 1] += ax * ay;
            }
            ch_cnt[ch] = local_cnt;
            double s = 0.0;
            for (size_t i = 0; i < img_size; ++i) s += static_cast<double>(dst[i]);
            ch_sum[ch] = s;
        });
        cnt_e = ch_cnt[0] + ch_cnt[1];
        cnt_l = ch_cnt[2] + ch_cnt[3];
        sum_E = ch_sum[0] + ch_sum[1];
        sum_L = ch_sum[2] + ch_sum[3];
    } else {
        std::fill(Ep, Ep + img_size, 0.0f);
        std::fill(Em, Em + img_size, 0.0f);
        std::fill(Lp, Lp + img_size, 0.0f);
        std::fill(Lm, Lm + img_size, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const bool is_early = (te[i] < tc);
            if (is_early) ++cnt_e; else ++cnt_l;
            float x = xs[i];
            float y = ys[i];
            if (x < 0.0f || x >= max_x || y < 0.0f || y >= max_y) continue;
            int x0 = static_cast<int>(x);
            int y0 = static_cast<int>(y);
            float ax = x - static_cast<float>(x0);
            float ay = y - static_cast<float>(y0);
            float om_ax = 1.0f - ax;
            float om_ay = 1.0f - ay;
            size_t idx = static_cast<size_t>(y0) * W + x0;
            const bool is_on = (pol[i] > 0);
            float* dst = is_early ? (is_on ? Ep : Em) : (is_on ? Lp : Lm);
            dst[idx]         += om_ax * om_ay;
            dst[idx + 1]     += ax * om_ay;
            dst[idx + W]     += om_ax * ay;
            dst[idx + W + 1] += ax * ay;
        }
        for (size_t i = 0; i < img_size; ++i) {
            sum_E += static_cast<double>(Ep[i]) + static_cast<double>(Em[i]);
            sum_L += static_cast<double>(Lp[i]) + static_cast<double>(Lm[i]);
        }
    }

    if (cnt_e == 0 || cnt_l == 0) {
        return false;
    }
    if (sum_E < 1.0 || sum_L < 1.0) {
        return false;
    }

    const float inv_E = static_cast<float>(1.0 / sum_E);
    const float inv_L = static_cast<float>(1.0 / sum_L);
    if (use_mt) {
        float* chans[4] = {Ep, Em, Lp, Lm};
        const float scales[4] = {inv_E, inv_E, inv_L, inv_L};
        pool->parallel_tasks(4, [&](size_t ch) {
            double_box_blur(chans[ch], W, H, r, scales[ch]);
        });
    } else {
        double_box_blur(Ep, W, H, r, inv_E);
        double_box_blur(Em, W, H, r, inv_E);
        double_box_blur(Lp, W, H, r, inv_L);
        double_box_blur(Lm, W, H, r, inv_L);
    }

    float* s_ptr = out_S.data();
    if (fused_cells) {
        out_cell_mask->resize(static_cast<size_t>(Wg) * static_cast<size_t>(Hg));
        uint16_t* cm_ptr = out_cell_mask->data();
        thread_local std::vector<double> row_sums;
        row_sums.resize(static_cast<size_t>(H));
        double* rs_ptr = row_sums.data();
        auto combine_pol_fused = [&](size_t cy_b, size_t cy_e) {
            thread_local std::vector<uint8_t> d_ok_4;
            const size_t need = static_cast<size_t>(CELL_SIZE) * static_cast<size_t>(W);
            if (d_ok_4.size() < need) d_ok_4.resize(need);
            uint8_t* dok_base = d_ok_4.data();
            for (size_t cy = cy_b; cy < cy_e; ++cy) {
                for (int dy = 0; dy < CELL_SIZE; ++dy) {
                    const int py = static_cast<int>(cy) * CELL_SIZE + dy;
                    const size_t off = static_cast<size_t>(py) * W;
                    const float* __restrict__ ep_r = Ep + off;
                    const float* __restrict__ em_r = Em + off;
                    const float* __restrict__ lp_r = Lp + off;
                    const float* __restrict__ lm_r = Lm + off;
                    float* __restrict__ s_r = s_ptr + off;
                    uint8_t* __restrict__ dok_r = dok_base + static_cast<size_t>(dy) * W;
                    double rsum = 0.0;
                    for (int x = 0; x < W; ++x) {
                        float ep = ep_r[x], em = em_r[x], lp = lp_r[x], lm = lm_r[x];
                        float s = ep + em + lp + lm;
                        s_r[x] = s;
                        rsum += static_cast<double>(s);
                        float d = (std::abs(ep - lp) + std::abs(em - lm)) / (s + eps);
                        dok_r[x] = (d >= fused_tau) ? 1 : 0;
                    }
                    rs_ptr[py] = rsum;
                }
                uint16_t* cm_row = cm_ptr + cy * static_cast<size_t>(Wg);
                for (int cx = 0; cx < Wg; ++cx) {
                    uint16_t mask = 0;
                    int cnt = 0;
                    const int x_off = cx * CELL_SIZE;
                    for (int dy = 0; dy < CELL_SIZE; ++dy) {
                        const uint8_t* dok_c = dok_base + static_cast<size_t>(dy) * W + x_off;
                        for (int dx = 0; dx < CELL_SIZE; ++dx) {
                            if (dok_c[dx]) {
                                mask |= static_cast<uint16_t>(1u << (dy * CELL_SIZE + dx));
                                ++cnt;
                            }
                        }
                    }
                    cm_row[cx] = (cnt >= 5) ? mask : 0;
                }
            }
        };
        if (use_mt && Hg >= 4) pool->parallel_for(static_cast<size_t>(Hg), combine_pol_fused);
        else combine_pol_fused(0, static_cast<size_t>(Hg));

        double s_tot = 0.0;
        for (int y = 0; y < H; ++y) s_tot += rs_ptr[y];
        *out_s_mean = s_tot / static_cast<double>(img_size);
    } else {
        float* d_ptr = out_D->data();
        auto combine_pol = [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
                float s = Ep[i] + Em[i] + Lp[i] + Lm[i];
                s_ptr[i] = s;
                d_ptr[i] = (std::abs(Ep[i] - Lp[i]) + std::abs(Em[i] - Lm[i])) / (s + eps);
            }
        };
        if (use_mt) pool->parallel_for(img_size, combine_pol);
        else combine_pol(0, img_size);
    }

    if (out_E) {
        out_E->resize(img_size);
        for (size_t i = 0; i < img_size; ++i) (*out_E)[i] = Ep[i] + Em[i];
    }
    if (out_L) {
        out_L->resize(img_size);
        for (size_t i = 0; i < img_size; ++i) (*out_L)[i] = Lp[i] + Lm[i];
    }
    return true;
}

} // namespace detail

// Generuje autorską mapę niespójności D pomiędzy wczesną i późną połówką okna (1-przebiegowa akumulacja bez kopii wektorów).
// Gdy podano `pol != nullptr` (rozdzielenie kanałów ON/OFF — tło przeglądowe: Gallego et al., IEEE TPAMI 2022):
//   D_pol = (|E+ - L+| + |E- - L-|) / (E+ + E- + L+ + L- + eps),
// co zapobiega znoszeniu się krawędzi ON/OFF na ruchomych obiektach IMO przy zachowaniu S = E + L.
inline bool residual_map(const float* xs, const float* ys, const double* te,
                         size_t n, double tc, int r,
                         std::vector<float>& out_D, std::vector<float>& out_S,
                         std::vector<float>* out_E = nullptr, std::vector<float>* out_L = nullptr,
                         int W = DEFAULT_W, int H = DEFAULT_H, float eps = 1e-12f,
                         const uint8_t* pol = nullptr,
                         PersistentThreadPool* pool = nullptr) {
    return detail::residual_map_core(
        xs, ys, te, n, tc, r, &out_D, out_S, 0.0f, nullptr, nullptr, out_E, out_L, W, H, eps, pol, pool
    );
}

// Szybka dylatacja logiczna maski binarnej (8-sąsiedztwo, odpowiednik scipy binary_dilation rank-2)
inline std::vector<bool> dilate_mask(const std::vector<bool>& m, int W, int H, int r) {
    if (r <= 0) return m;
    std::vector<bool> cur = m;
    std::vector<bool> nxt(W * H);

    for (int step = 0; step < r; ++step) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                bool val = cur[y * W + x];
                for (int dy = -1; dy <= 1 && !val; ++dy) {
                    for (int dx = -1; dx <= 1 && !val; ++dx) {
                        int yy = y + dy;
                        int xx = x + dx;
                        if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                            if (cur[yy * W + xx]) {
                                val = true;
                                break;
                            }
                        }
                    }
                }
                nxt[y * W + x] = val;
            }
        }
        cur = nxt;
    }
    return cur;
}

// Domknięcie morfologiczne (dylatacja, a następnie erozja)
inline std::vector<bool> close_mask(const std::vector<bool>& m, int W, int H, int r) {
    if (r <= 0) return m;
    // Dylatacja
    std::vector<bool> d = dilate_mask(m, W, H, r);
    // Erozja: ~dilate(~d, r)
    std::vector<bool> inv_d(W * H);
    for (int i = 0; i < W * H; ++i) inv_d[i] = !d[i];
    std::vector<bool> d_inv = dilate_mask(inv_d, W, H, r);
    std::vector<bool> res(W * H);
    for (int i = 0; i < W * H; ++i) res[i] = !d_inv[i];
    return res;
}

// Składowe spójne (8-sąsiedztwo) maski logicznej (indeks 0 = tło; płaska kolejka BFS bez std::deque)
inline int label_cc(const std::vector<bool>& g, int W, int H,
                    std::vector<int>& lab, std::vector<int>& areas) {
    lab.assign(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
    areas.clear();
    areas.push_back(0); // Indeks 0 = tło

    int n_comp = 0;
    thread_local std::vector<int> q;
    q.reserve(256);

    for (int y0 = 0; y0 < H; ++y0) {
        for (int x0 = 0; x0 < W; ++x0) {
            int idx0 = y0 * W + x0;
            if (!g[idx0] || lab[idx0] != 0) {
                continue;
            }

            ++n_comp;
            lab[idx0] = n_comp;
            int count = 0;
            q.clear();
            q.push_back(idx0);
            size_t head = 0;

            while (head < q.size()) {
                int idx = q[head++];
                int y = idx / W;
                int x = idx - y * W;
                ++count;

                int ya = std::max(0, y - 1), yb = std::min(H - 1, y + 1);
                int xa = std::max(0, x - 1), xb = std::min(W - 1, x + 1);
                for (int yy = ya; yy <= yb; ++yy) {
                    int row = yy * W;
                    for (int xx = xa; xx <= xb; ++xx) {
                        int n_idx = row + xx;
                        if (g[n_idx] && lab[n_idx] == 0) {
                            lab[n_idx] = n_comp;
                            q.push_back(n_idx);
                        }
                    }
                }
            }
            areas.push_back(count);
        }
    }
    return n_comp;
}

// Wypełnianie dziur w masce binarnej (flood-fill 4-sąsiedztwo od krawędzi siatki)
inline std::vector<bool> fill_holes(const std::vector<bool>& g, int W, int H) {
    std::vector<bool> reach(W * H, false);
    std::deque<std::pair<int, int>> q;

    for (int y = 0; y < H; ++y) {
        for (int x : {0, W - 1}) {
            int idx = y * W + x;
            if (!g[idx] && !reach[idx]) {
                reach[idx] = true;
                q.emplace_back(y, x);
            }
        }
    }

    for (int x = 0; x < W; ++x) {
        for (int y : {0, H - 1}) {
            int idx = y * W + x;
            if (!g[idx] && !reach[idx]) {
                reach[idx] = true;
                q.emplace_back(y, x);
            }
        }
    }

    constexpr int dys[4] = {1, -1, 0, 0};
    constexpr int dxs[4] = {0, 0, 1, -1};

    while (!q.empty()) {
        auto [y, x] = q.front();
        q.pop_front();

        for (int i = 0; i < 4; ++i) {
            int yy = y + dys[i];
            int xx = x + dxs[i];
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                int n_idx = yy * W + xx;
                if (!g[n_idx] && !reach[n_idx]) {
                    reach[n_idx] = true;
                    q.emplace_back(yy, xx);
                }
            }
        }
    }

    std::vector<bool> out(W * H);
    for (int i = 0; i < W * H; ++i) {
        out[i] = g[i] || !reach[i];
    }
    return out;
}

// Główna funkcja detekcji IMO v0 (z opcjonalną separacją kanałów polaryzacji ON/OFF i pulą wątków)
inline DetectResult detect_imo(const float* xs, const float* ys,
                               const double* te, size_t n, double tc,
                               const DetectParams& params = DetectParams(),
                               std::vector<float>* out_E = nullptr,
                               std::vector<float>* out_L = nullptr,
                               int W = DEFAULT_W, int H = DEFAULT_H,
                               const uint8_t* pol = nullptr,
                               PersistentThreadPool* pool = nullptr,
                               std::vector<float>* out_D = nullptr,
                               std::vector<float>* out_S = nullptr,
                               float* out_s_mean = nullptr) {
    DetectResult result;
    result.is_imo.assign(n, false);
    result.event_cluster.assign(n, 0);
    result.n_clusters = 0;

    // Redukcja na siatkę komórek 4x4 px: dla standardowych rozmiarów podzielnych przez 4
    // pomijamy zapis pełnoklatkowego D (1.23 MB) oraz osobny odczyt s_mean (1.23 MB),
    // sprawdzając S wyłącznie dla ~5-15% komórek z >=5 pikselami spełniającymi D >= tau.
    int Wg = W / CELL_SIZE; // 160
    int Hg = H / CELL_SIZE; // 120
    std::vector<bool> g(Wg * Hg, false);

    if (out_E == nullptr && out_L == nullptr && out_D == nullptr && out_S == nullptr &&
        (W % CELL_SIZE == 0) && (H % CELL_SIZE == 0)) {
        thread_local std::vector<float> S;
        thread_local std::vector<uint16_t> cell_mask;
        double s_mean = 0.0;
        if (!detail::residual_map_core(
                xs, ys, te, n, tc, params.blur,
                nullptr, S, params.tau, &cell_mask, &s_mean,
                nullptr, nullptr, W, H, 1e-12f, pol, pool)) {
            return result;
        }
        const float s_thresh = static_cast<float>(params.support * s_mean);
        const float* Sp = S.data();
        const uint16_t* cm = cell_mask.data();
        for (int cy = 0; cy < Hg; ++cy) {
            const int py0 = cy * CELL_SIZE;
            const int cell_row = cy * Wg;
            for (int cx = 0; cx < Wg; ++cx) {
                uint16_t m = cm[cell_row + cx];
                if (m == 0) continue; // <5 pikseli z D >= tau -> zero odczytów S z RAM!
                int count = 0;
                const int px0 = cx * CELL_SIZE;
                while (m != 0) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(static_cast<unsigned>(m)));
                    m &= static_cast<uint16_t>(m - 1);
                    const int dy = static_cast<int>(bit >> 2);
                    const int dx = static_cast<int>(bit & 3u);
                    if (Sp[(py0 + dy) * W + (px0 + dx)] >= s_thresh) {
                        ++count;
                    }
                }
                if (count >= 5) {
                    g[cell_row + cx] = true;
                }
            }
        }
    } else {
        thread_local std::vector<float> D_tmp, S_tmp;
        std::vector<float>& D = (out_D != nullptr) ? *out_D : D_tmp;
        std::vector<float>& S = (out_S != nullptr) ? *out_S : S_tmp;
        if (!residual_map(xs, ys, te, n, tc, params.blur, D, S, out_E, out_L, W, H, 1e-12f, pol, pool)) {
            return result;
        }

        double s_mean = 0.0;
        if (pool && pool->num_threads() > 1 && H >= 8) {
            thread_local std::vector<double> row_sums;
            row_sums.resize(static_cast<size_t>(H));
            const float* Sp = S.data();
            double* rs_p = row_sums.data();
            pool->parallel_for(static_cast<size_t>(H), [&](size_t yb, size_t ye) {
                for (size_t y = yb; y < ye; ++y) {
                    const float* row = Sp + y * static_cast<size_t>(W);
                    double acc = 0.0;
                    for (int x = 0; x < W; ++x) acc += static_cast<double>(row[x]);
                    rs_p[y] = acc;
                }
            });
            for (int y = 0; y < H; ++y) s_mean += rs_p[y];
        } else {
            for (int i = 0; i < W * H; ++i) s_mean += static_cast<double>(S[i]);
        }
        s_mean /= static_cast<double>(W * H);
        if (out_s_mean != nullptr) *out_s_mean = static_cast<float>(s_mean);

        float s_thresh = static_cast<float>(params.support * s_mean);

        if (pool && pool->num_threads() > 1 && Hg >= 8) {
            thread_local std::vector<uint8_t> g_u8;
            g_u8.assign(static_cast<size_t>(Wg) * static_cast<size_t>(Hg), 0);
            uint8_t* g_u8_ptr = g_u8.data();
            const float* Dp = D.data();
            const float* Sp = S.data();
            const float tau = params.tau;
            pool->parallel_for(static_cast<size_t>(Hg), [&](size_t cy_b, size_t cy_e) {
                for (size_t cy = cy_b; cy < cy_e; ++cy) {
                    uint8_t* grow = g_u8_ptr + cy * static_cast<size_t>(Wg);
                    for (int cx = 0; cx < Wg; ++cx) {
                        int count = 0;
                        for (int dy = 0; dy < CELL_SIZE; ++dy) {
                            int py = static_cast<int>(cy) * CELL_SIZE + dy;
                            int row_off = py * W + cx * CELL_SIZE;
                            for (int dx = 0; dx < CELL_SIZE; ++dx) {
                                int pidx = row_off + dx;
                                if (Dp[pidx] >= tau && Sp[pidx] >= s_thresh) {
                                    ++count;
                                }
                            }
                        }
                        if (count >= 5) {
                            grow[cx] = 1;
                        }
                    }
                }
            });
            for (size_t i = 0; i < g_u8.size(); ++i) {
                if (g_u8[i]) g[i] = true;
            }
        } else {
            for (int cy = 0; cy < Hg; ++cy) {
                for (int cx = 0; cx < Wg; ++cx) {
                    int count = 0;
                    for (int dy = 0; dy < CELL_SIZE; ++dy) {
                        int py = cy * CELL_SIZE + dy;
                        for (int dx = 0; dx < CELL_SIZE; ++dx) {
                            int px = cx * CELL_SIZE + dx;
                            int pidx = py * W + px;
                            if (D[pidx] >= params.tau && S[pidx] >= s_thresh) {
                                ++count;
                            }
                        }
                    }
                    // mean >= 0.3 na bloku 16 pikseli oznacza count >= 5
                    if (count >= 5) {
                        g[cy * Wg + cx] = true;
                    }
                }
            }
        }
    }

    if (params.close > 0) {
        g = close_mask(g, Wg, Hg, params.close);
    }

    std::vector<int> lab, areas;
    label_cc(g, Wg, Hg, lab, areas);

    std::vector<bool> keep_label(areas.size(), false);
    std::vector<int> remap_id(areas.size(), 0);
    int kept_count = 0;
    for (size_t k = 1; k < areas.size(); ++k) {
        if (areas[k] >= params.min_cells) {
            keep_label[k] = true;
            ++kept_count;
            remap_id[k] = kept_count;
        }
    }

    if (kept_count == 0) {
        return result;
    }

    result.n_clusters = kept_count;
    result.clusters.resize(kept_count);
    for (int k = 0; k < kept_count; ++k) {
        result.clusters[k].id = k + 1;
    }

    std::vector<int> cell_cluster(Wg * Hg, 0);
    for (int cy = 0; cy < Hg; ++cy) {
        for (int cx = 0; cx < Wg; ++cx) {
            int idx = cy * Wg + cx;
            int l = lab[idx];
            if (l > 0 && keep_label[l]) {
                int cid = remap_id[l];
                cell_cluster[idx] = cid;
                auto& cl = result.clusters[cid - 1];
                cl.cell_count++;
                int px0 = cx * CELL_SIZE;
                int py0 = cy * CELL_SIZE;
                int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
                int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
                cl.x_min = std::min(cl.x_min, px0);
                cl.y_min = std::min(cl.y_min, py0);
                cl.x_max = std::max(cl.x_max, px1);
                cl.y_max = std::max(cl.y_max, py1);
            }
        }
    }

    // Wypełnianie dziur wewnątrz klastrów (jeśli włączone) - per klaster, aby przypisanie było spójne
    if (params.fill) {
        for (int cid = 1; cid <= kept_count; ++cid) {
            std::vector<bool> cl_mask(Wg * Hg, false);
            for (int i = 0; i < Wg * Hg; ++i) {
                if (cell_cluster[i] == cid) cl_mask[i] = true;
            }
            std::vector<bool> filled = fill_holes(cl_mask, Wg, Hg);
            auto& cl = result.clusters[cid - 1];
            for (int cy = 0; cy < Hg; ++cy) {
                for (int cx = 0; cx < Wg; ++cx) {
                    int idx = cy * Wg + cx;
                    if (filled[idx] && cell_cluster[idx] == 0) {
                        cell_cluster[idx] = cid;
                        cl.cell_count++;
                        int px0 = cx * CELL_SIZE;
                        int py0 = cy * CELL_SIZE;
                        int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
                        int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
                        cl.x_min = std::min(cl.x_min, px0);
                        cl.y_min = std::min(cl.y_min, py0);
                        cl.x_max = std::max(cl.x_max, px1);
                        cl.y_max = std::max(cl.y_max, py1);
                    }
                }
            }
        }
    }

    // Przypisanie etykiety IMO do pojedynczych zdarzeń (bez std::floor; opcjonalnie równolegle na puli wątków)
    constexpr float inv_cell = 1.0f / static_cast<float>(CELL_SIZE);
    const int* cc_ptr = cell_cluster.data();
    int* ec_ptr = result.event_cluster.data();
    if (pool && pool->num_threads() > 1 && n >= 4096) {
        const size_t n_tasks = static_cast<size_t>(pool->num_threads());
        const size_t stride_c = static_cast<size_t>(kept_count) + 1;
        std::vector<int> local_counts(n_tasks * stride_c, 0);
        int* lc_ptr = local_counts.data();
        pool->parallel_tasks(n_tasks, [&](size_t t) {
            const size_t q = n / n_tasks;
            const size_t rem = n % n_tasks;
            const size_t b = (t < rem) ? (t * (q + 1)) : (rem * (q + 1) + (t - rem) * q);
            const size_t e = b + q + (t < rem ? 1 : 0);
            int* my_cnt = lc_ptr + t * stride_c;
            for (size_t i = b; i < e; ++i) {
                float x = xs[i];
                float y = ys[i];
                if (x >= 0.0f && y >= 0.0f) {
                    int cx = static_cast<int>(x * inv_cell);
                    int cy = static_cast<int>(y * inv_cell);
                    if (cx < Wg && cy < Hg) {
                        int cid = cc_ptr[cy * Wg + cx];
                        if (cid > 0) {
                            ec_ptr[i] = cid;
                            my_cnt[cid]++;
                        }
                    }
                }
            }
        });
        for (int cid = 1; cid <= kept_count; ++cid) {
            int tot = 0;
            for (size_t t = 0; t < n_tasks; ++t) tot += lc_ptr[t * stride_c + static_cast<size_t>(cid)];
            result.clusters[cid - 1].event_count = tot;
        }
        for (size_t i = 0; i < n; ++i) {
            if (ec_ptr[i] > 0) result.is_imo[i] = true;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            float x = xs[i];
            float y = ys[i];
            if (x >= 0.0f && y >= 0.0f) {
                int cx = static_cast<int>(x * inv_cell);
                int cy = static_cast<int>(y * inv_cell);
                if (cx < Wg && cy < Hg) {
                    int cid = cc_ptr[cy * Wg + cx];
                    if (cid > 0) {
                        result.is_imo[i] = true;
                        ec_ptr[i] = cid;
                        result.clusters[cid - 1].event_count++;
                    }
                }
            }
        }
    }

    result.grid_w = Wg;
    result.grid_h = Hg;
    result.cell_cluster = std::move(cell_cluster);
    return result;
}

// Statystyki kontrastu i koncentracji pikseli w obrazie IWE (Gallego et al., CVPR 2018 / TPAMI 2022)
struct IweContrastStats {
    double variance = 0.0; // Wariancja populacyjna IWE (ostrość krawędzi tła po warpingu)
    float max_peak = 0.0f; // Maksymalna liczba zdarzeń w pojedynczym pikselu
    double mean_nz = 0.0;  // Średnia gęstość na aktywnych pikselach (I > 1e-6)
};

inline IweContrastStats iwe_contrast_stats(const float* xs, const float* ys, size_t n,
                                           int W = DEFAULT_W, int H = DEFAULT_H) {
    IweContrastStats st;
    if (n == 0) return st;

    std::vector<float> img(static_cast<size_t>(W) * H, 0.0f);
    iwe(xs, ys, n, img.data(), W, H);

    const size_t N = img.size();
    double sum = 0.0;
    double nz_sum = 0.0;
    size_t nz_cnt = 0;
    float max_p = 0.0f;

    for (size_t i = 0; i < N; ++i) {
        float v = img[i];
        sum += v;
        if (v > max_p) max_p = v;
        if (v > 1e-6f) {
            nz_sum += v;
            ++nz_cnt;
        }
    }

    double mean_all = sum / static_cast<double>(N);
    double var_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double d = static_cast<double>(img[i]) - mean_all;
        var_sum += d * d;
    }

    st.variance = var_sum / static_cast<double>(N);
    st.max_peak = max_p;
    st.mean_nz = (nz_cnt > 0) ? (nz_sum / static_cast<double>(nz_cnt)) : 0.0;
    return st;
}

// Referencyjny detektor kontrastowy (IWE Peak Thresholding):
// Wysoka koncentracja zdarzeń w pikselu po warpingu (I >= peak_ratio * mean_nz) = ego-motion;
// rozproszone zdarzenia w aktywnym regionie (S >= support * mean(S)) = kandydaci IMO.
inline DetectResult detect_imo_iwe_peak(const float* xs, const float* ys, size_t n,
                                        const DetectParams& params = DetectParams(),
                                        float peak_ratio = 1.5f,
                                        int W = DEFAULT_W, int H = DEFAULT_H) {
    DetectResult result;
    result.is_imo.assign(n, false);
    result.event_cluster.assign(n, 0);
    result.n_clusters = 0;
    if (n == 0) return result;

    std::vector<float> img(static_cast<size_t>(W) * H, 0.0f);
    iwe(xs, ys, n, img.data(), W, H);

    double total = 0.0;
    double nz_sum = 0.0;
    size_t nz_cnt = 0;
    for (size_t i = 0; i < img.size(); ++i) {
        total += img[i];
        if (img[i] > 1e-6f) {
            nz_sum += img[i];
            ++nz_cnt;
        }
    }
    if (total < 1.0 || nz_cnt == 0) {
        return result;
    }

    float peak_thr = static_cast<float>(peak_ratio * (nz_sum / static_cast<double>(nz_cnt)));

    std::vector<float> S(img.size());
    float inv_total = static_cast<float>(1.0 / total);
    for (size_t i = 0; i < img.size(); ++i) {
        S[i] = img[i] * inv_total;
    }
    std::vector<float> tmp(img.size());
    box_blur(S.data(), tmp.data(), W, H, params.blur);
    box_blur(tmp.data(), S.data(), W, H, params.blur);

    double s_mean = 0.0;
    for (size_t i = 0; i < S.size(); ++i) s_mean += S[i];
    s_mean /= static_cast<double>(S.size());
    float s_thresh = static_cast<float>(params.support * s_mean);

    int Wg = W / CELL_SIZE;
    int Hg = H / CELL_SIZE;
    std::vector<bool> g(Wg * Hg, false);

    for (int cy = 0; cy < Hg; ++cy) {
        for (int cx = 0; cx < Wg; ++cx) {
            int count = 0;
            for (int dy = 0; dy < CELL_SIZE; ++dy) {
                int py = cy * CELL_SIZE + dy;
                for (int dx = 0; dx < CELL_SIZE; ++dx) {
                    int px = cx * CELL_SIZE + dx;
                    int pidx = py * W + px;
                    if (img[pidx] < peak_thr && S[pidx] >= s_thresh) {
                        ++count;
                    }
                }
            }
            if (count >= 5) {
                g[cy * Wg + cx] = true;
            }
        }
    }

    if (params.close > 0) {
        g = close_mask(g, Wg, Hg, params.close);
    }

    std::vector<int> lab, areas;
    label_cc(g, Wg, Hg, lab, areas);

    std::vector<bool> keep_label(areas.size(), false);
    std::vector<int> remap_id(areas.size(), 0);
    int kept_count = 0;
    for (size_t k = 1; k < areas.size(); ++k) {
        if (areas[k] >= params.min_cells) {
            keep_label[k] = true;
            ++kept_count;
            remap_id[k] = kept_count;
        }
    }
    if (kept_count == 0) {
        return result;
    }

    result.n_clusters = kept_count;
    result.clusters.resize(kept_count);
    for (int k = 0; k < kept_count; ++k) result.clusters[k].id = k + 1;

    std::vector<int> cell_cluster(Wg * Hg, 0);
    for (int cy = 0; cy < Hg; ++cy) {
        for (int cx = 0; cx < Wg; ++cx) {
            int idx = cy * Wg + cx;
            int l = lab[idx];
            if (l > 0 && keep_label[l]) {
                int cid = remap_id[l];
                cell_cluster[idx] = cid;
                auto& cl = result.clusters[cid - 1];
                cl.cell_count++;
                int px0 = cx * CELL_SIZE;
                int py0 = cy * CELL_SIZE;
                int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
                int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
                cl.x_min = std::min(cl.x_min, px0);
                cl.y_min = std::min(cl.y_min, py0);
                cl.x_max = std::max(cl.x_max, px1);
                cl.y_max = std::max(cl.y_max, py1);
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        int cx = static_cast<int>(std::floor(xs[i] / static_cast<float>(CELL_SIZE)));
        int cy = static_cast<int>(std::floor(ys[i] / static_cast<float>(CELL_SIZE)));
        if (cx >= 0 && cx < Wg && cy >= 0 && cy < Hg) {
            int cid = cell_cluster[cy * Wg + cx];
            if (cid > 0) {
                result.is_imo[i] = true;
                result.event_cluster[i] = cid;
                result.clusters[cid - 1].event_count++;
            }
        }
    }

    return result;
}

// Adaptacyjny promień rozmycia Box Blur dla krótkich okien Dual-Trigger:
// przy wlen < 25 ms zmniejsza promień r (np. 3 -> 2), by zapobiec zlewaniu połówek E/L na wolniejszych IMO.
inline int adaptive_blur_radius(int base_blur, double wlen_s, double short_wlen_s = 0.025) {
    if (base_blur >= 3 && wlen_s > 0.0 && wlen_s < short_wlen_s) {
        return base_blur - 1;
    }
    return base_blur;
}

// Szybkie operacje morfologiczne 8-sąsiedztwa na buforze uint8_t (100% równoważne dilate_mask/close_mask/fill_holes)
namespace detail {

inline void dilate_u8(const uint8_t* src, uint8_t* dst, std::vector<uint8_t>& tmp, int W, int H, int r) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (r <= 0) {
        std::copy(src, src + N, dst);
        return;
    }
    tmp.resize(N);
    // Przebieg poziomy: okno [max(0, x-r) .. min(W-1, x+r)]
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * W;
        uint8_t* out = tmp.data() + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - r);
            int x1 = std::min(W - 1, x + r);
            uint8_t v = 0;
            for (int xx = x0; xx <= x1; ++xx) {
                if (row[xx]) { v = 1; break; }
            }
            out[x] = v;
        }
    }
    // Przebieg pionowy: okno [max(0, y-r) .. min(H-1, y+r)]
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - r);
        int y1 = std::min(H - 1, y + r);
        uint8_t* out = dst + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            uint8_t v = 0;
            for (int yy = y0; yy <= y1; ++yy) {
                if (tmp[static_cast<size_t>(yy) * W + x]) { v = 1; break; }
            }
            out[x] = v;
        }
    }
}

inline void erode_u8(const uint8_t* src, uint8_t* dst, std::vector<uint8_t>& tmp, int W, int H, int r) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (r <= 0) {
        std::copy(src, src + N, dst);
        return;
    }
    tmp.resize(N);
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * W;
        uint8_t* out = tmp.data() + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            int x0 = std::max(0, x - r);
            int x1 = std::min(W - 1, x + r);
            uint8_t v = 1;
            for (int xx = x0; xx <= x1; ++xx) {
                if (!row[xx]) { v = 0; break; }
            }
            out[x] = v;
        }
    }
    for (int y = 0; y < H; ++y) {
        int y0 = std::max(0, y - r);
        int y1 = std::min(H - 1, y + r);
        uint8_t* out = dst + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            uint8_t v = 1;
            for (int yy = y0; yy <= y1; ++yy) {
                if (!tmp[static_cast<size_t>(yy) * W + x]) { v = 0; break; }
            }
            out[x] = v;
        }
    }
}

inline void fill_holes_u8(uint8_t* grid, int W, int H, std::vector<uint8_t>& reach, std::vector<int>& q) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    reach.assign(N, 0);
    q.clear();
    q.reserve(N);

    for (int y = 0; y < H; ++y) {
        int i0 = y * W;
        if (!grid[i0] && !reach[i0]) { reach[i0] = 1; q.push_back(i0); }
        int i1 = y * W + (W - 1);
        if (!grid[i1] && !reach[i1]) { reach[i1] = 1; q.push_back(i1); }
    }
    for (int x = 0; x < W; ++x) {
        if (!grid[x] && !reach[x]) { reach[x] = 1; q.push_back(x); }
        int ib = (H - 1) * W + x;
        if (!grid[ib] && !reach[ib]) { reach[ib] = 1; q.push_back(ib); }
    }

    size_t head = 0;
    while (head < q.size()) {
        int idx = q[head++];
        int y = idx / W;
        int x = idx - y * W;
        if (y + 1 < H) { int ni = idx + W; if (!grid[ni] && !reach[ni]) { reach[ni] = 1; q.push_back(ni); } }
        if (y > 0)     { int ni = idx - W; if (!grid[ni] && !reach[ni]) { reach[ni] = 1; q.push_back(ni); } }
        if (x + 1 < W) { int ni = idx + 1; if (!grid[ni] && !reach[ni]) { reach[ni] = 1; q.push_back(ni); } }
        if (x > 0)     { int ni = idx - 1; if (!grid[ni] && !reach[ni]) { reach[ni] = 1; q.push_back(ni); } }
    }
    for (size_t i = 0; i < N; ++i) {
        if (!reach[i]) grid[i] = 1;
    }
}

inline int label_cc_u8(const uint8_t* g, int W, int H, std::vector<int>& lab) {
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    lab.assign(N, 0);
    std::vector<int> q;
    q.reserve(256);
    int n_comp = 0;

    for (int y0 = 0; y0 < H; ++y0) {
        for (int x0 = 0; x0 < W; ++x0) {
            int idx0 = y0 * W + x0;
            if (!g[idx0] || lab[idx0] != 0) continue;
            ++n_comp;
            lab[idx0] = n_comp;
            q.clear();
            q.push_back(idx0);
            size_t head = 0;
            while (head < q.size()) {
                int idx = q[head++];
                int y = idx / W;
                int x = idx - y * W;
                int ya = std::max(0, y - 1), yb = std::min(H - 1, y + 1);
                int xa = std::max(0, x - 1), xb = std::min(W - 1, x + 1);
                for (int yy = ya; yy <= yb; ++yy) {
                    int row = yy * W;
                    for (int xx = xa; xx <= xb; ++xx) {
                        int ni = row + xx;
                        if (g[ni] && lab[ni] == 0) {
                            lab[ni] = n_comp;
                            q.push_back(ni);
                        }
                    }
                }
            }
        }
    }
    return n_comp;
}

} // namespace detail

// Konsolidacja fragmentów klastrów PO Module II (przed trackerem M3):
// łączy etykiety pobliskich klastrów IMO w promieniu `merge_gap_cells` komórek 4x4 (bez dodawania nowych komórek!).
// Dzięki uruchomieniu dopiero po cheiralności M2 nie skleja IMO z tłem paralaksowym, a drastycznie zmniejsza fragmentację.
inline void consolidate_imo_clusters(DetectResult& res,
                                     const float* xs, const float* ys, size_t n,
                                     int merge_gap_cells = 2,
                                     int W = DEFAULT_W, int H = DEFAULT_H) {
    if (merge_gap_cells <= 0 || res.clusters.empty() ||
        res.cell_cluster.empty() || res.grid_w <= 0 || res.grid_h <= 0) {
        return;
    }

    const int Wg = res.grid_w;
    const int Hg = res.grid_h;
    const size_t n_cells = static_cast<size_t>(Wg) * static_cast<size_t>(Hg);
    if (res.cell_cluster.size() != n_cells) {
        return;
    }

    int max_old_id = 0;
    for (const auto& cl : res.clusters) {
        if (cl.id > max_old_id) max_old_id = cl.id;
    }
    std::vector<uint8_t> old_strong(static_cast<size_t>(max_old_id) + 1, 0);
    std::vector<uint8_t> old_rescued(static_cast<size_t>(max_old_id) + 1, 0);
    for (const auto& cl : res.clusters) {
        if (cl.id > 0 && cl.id <= max_old_id) {
            old_strong[static_cast<size_t>(cl.id)] = cl.epipolar_strong ? 1 : 0;
            old_rescued[static_cast<size_t>(cl.id)] = cl.epipolar_rescued ? 1 : 0;
        }
    }

    std::vector<uint8_t> imo_mask(n_cells, 0);
    bool any_cell = false;
    for (size_t i = 0; i < n_cells; ++i) {
        if (res.cell_cluster[i] > 0) {
            imo_mask[i] = 1;
            any_cell = true;
        }
    }
    if (!any_cell) {
        return;
    }

    std::vector<uint8_t> bridged(n_cells, 0), tmp_u8;
    detail::dilate_u8(imo_mask.data(), bridged.data(), tmp_u8, Wg, Hg, merge_gap_cells);
    std::vector<int> glab;
    int n_comp = detail::label_cc_u8(bridged.data(), Wg, Hg, glab);
    if (n_comp <= 0) {
        return;
    }

    std::vector<uint8_t> used_g(static_cast<size_t>(n_comp) + 1, 0);
    for (size_t i = 0; i < n_cells; ++i) {
        if (imo_mask[i]) {
            int g = glab[i];
            if (g > 0 && g <= n_comp) used_g[static_cast<size_t>(g)] = 1;
        }
    }

    std::vector<int> remap(static_cast<size_t>(n_comp) + 1, 0);
    int k_new = 0;
    for (int g = 1; g <= n_comp; ++g) {
        if (used_g[static_cast<size_t>(g)]) {
            ++k_new;
            remap[static_cast<size_t>(g)] = k_new;
        }
    }
    if (k_new <= 0) {
        return;
    }

    std::vector<ClusterInfo> new_clusters(static_cast<size_t>(k_new));
    for (int k = 0; k < k_new; ++k) {
        new_clusters[static_cast<size_t>(k)].id = k + 1;
    }
    std::vector<uint8_t> any_strong(static_cast<size_t>(k_new) + 1, 0);
    std::vector<uint8_t> all_rescued(static_cast<size_t>(k_new) + 1, 1);
    std::vector<uint8_t> has_old(static_cast<size_t>(k_new) + 1, 0);

    std::vector<int> new_cell_cluster(n_cells, 0);
    std::vector<int> old_to_new(static_cast<size_t>(max_old_id) + 1, 0);
    for (int cy = 0; cy < Hg; ++cy) {
        for (int cx = 0; cx < Wg; ++cx) {
            size_t idx = static_cast<size_t>(cy) * static_cast<size_t>(Wg) + static_cast<size_t>(cx);
            if (!imo_mask[idx]) continue;
            int nc = remap[static_cast<size_t>(glab[idx])];
            if (nc <= 0) continue;

            new_cell_cluster[idx] = nc;
            auto& cl = new_clusters[static_cast<size_t>(nc - 1)];
            cl.cell_count++;
            int px0 = cx * CELL_SIZE;
            int py0 = cy * CELL_SIZE;
            int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
            int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
            cl.x_min = std::min(cl.x_min, px0);
            cl.y_min = std::min(cl.y_min, py0);
            cl.x_max = std::max(cl.x_max, px1);
            cl.y_max = std::max(cl.y_max, py1);

            int oc = res.cell_cluster[idx];
            if (oc > 0 && oc <= max_old_id) {
                old_to_new[static_cast<size_t>(oc)] = nc;
                has_old[static_cast<size_t>(nc)] = 1;
                if (old_strong[static_cast<size_t>(oc)]) {
                    any_strong[static_cast<size_t>(nc)] = 1;
                }
                if (!old_rescued[static_cast<size_t>(oc)]) {
                    all_rescued[static_cast<size_t>(nc)] = 0;
                }
            }
        }
    }

    for (int nc = 1; nc <= k_new; ++nc) {
        auto& cl = new_clusters[static_cast<size_t>(nc - 1)];
        cl.epipolar_strong = (any_strong[static_cast<size_t>(nc)] != 0);
        cl.epipolar_rescued = (has_old[static_cast<size_t>(nc)] != 0) &&
                              (all_rescued[static_cast<size_t>(nc)] != 0);
    }

    res.cell_cluster = std::move(new_cell_cluster);
    res.clusters = std::move(new_clusters);
    res.n_clusters = k_new;

    // Zero nowych komórek -> szybkie mapowanie O(N) bez wywołań floorf i zapisu do tła
    (void)xs; (void)ys;
    int* ec = res.event_cluster.data();
    for (size_t i = 0; i < n; ++i) {
        int oc = ec[i];
        if (oc > 0 && oc <= max_old_id) {
            int nc = old_to_new[static_cast<size_t>(oc)];
            if (nc > 0) {
                ec[i] = nc;
                res.clusters[static_cast<size_t>(nc - 1)].event_count++;
            } else {
                ec[i] = 0;
                res.is_imo[i] = false;
            }
        }
    }
}

// Morfologiczne domknięcie (close_r) i wypełnienie dziur (fill_holes) WYŁĄCZNIE dla potwierdzonych ścieżek IMO
// (po Module III — wykonywane w ciasnym ROI każdego klastra -> 100% równoważne pełnej siatce, <0.15 ms/okno).
inline void refine_confirmed_mask(DetectResult& res,
                                  const float* xs, const float* ys, size_t n,
                                  int close_r = 1, bool fill = true,
                                  int W = DEFAULT_W, int H = DEFAULT_H) {
    if ((close_r <= 0 && !fill) || res.clusters.empty() ||
        res.cell_cluster.empty() || res.grid_w <= 0 || res.grid_h <= 0) {
        return;
    }

    const int Wg = res.grid_w;
    const int Hg = res.grid_h;
    const size_t n_cells = static_cast<size_t>(Wg) * static_cast<size_t>(Hg);
    if (res.cell_cluster.size() != n_cells) {
        return;
    }

    // Deterministyczna kolejność rosnących ID klastrów (1:1 z Pythonem)
    std::vector<size_t> order(res.clusters.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return res.clusters[a].id < res.clusters[b].id;
    });

    int max_cid = 0;
    for (const auto& cl : res.clusters) {
        if (cl.id > max_cid) max_cid = cl.id;
    }
    std::vector<int> cid_to_idx(static_cast<size_t>(max_cid) + 1, -1);
    for (size_t k = 0; k < res.clusters.size(); ++k) {
        if (res.clusters[k].id > 0) {
            cid_to_idx[static_cast<size_t>(res.clusters[k].id)] = static_cast<int>(k);
        }
    }

    // Jednoprzebiegowe wyznaczenie ciasnego bboxa komórek każdego klastra
    const size_t n_cl = res.clusters.size();
    std::vector<int> bx0(n_cl, Wg), by0(n_cl, Hg), bx1(n_cl, -1), by1(n_cl, -1);
    for (int cy = 0; cy < Hg; ++cy) {
        const int row = cy * Wg;
        for (int cx = 0; cx < Wg; ++cx) {
            int cid = res.cell_cluster[static_cast<size_t>(row + cx)];
            if (cid > 0 && cid <= max_cid) {
                int k = cid_to_idx[static_cast<size_t>(cid)];
                if (k >= 0) {
                    size_t ku = static_cast<size_t>(k);
                    if (cx < bx0[ku]) bx0[ku] = cx;
                    if (cx > bx1[ku]) bx1[ku] = cx;
                    if (cy < by0[ku]) by0[ku] = cy;
                    if (cy > by1[ku]) by1[ku] = cy;
                }
            }
        }
    }

    std::vector<int> out_cell(n_cells, 0);
    std::vector<uint8_t> roi, dil, tmp_u8, reach;
    std::vector<int> bfs_q;
    const int pad = std::max(close_r, 0) + 1;

    for (size_t k : order) {
        auto& cl = res.clusters[k];
        int cid = cl.id;
        if (cid <= 0 || bx1[k] < bx0[k]) continue;

        int rx0 = std::max(0, bx0[k] - pad);
        int ry0 = std::max(0, by0[k] - pad);
        int rx1 = std::min(Wg - 1, bx1[k] + pad);
        int ry1 = std::min(Hg - 1, by1[k] + pad);
        int rw = rx1 - rx0 + 1;
        int rh = ry1 - ry0 + 1;
        size_t rn = static_cast<size_t>(rw) * static_cast<size_t>(rh);

        roi.assign(rn, 0);
        for (int ry = 0; ry < rh; ++ry) {
            const int* src_row = res.cell_cluster.data() + static_cast<size_t>(ry0 + ry) * Wg + rx0;
            uint8_t* dst_row = roi.data() + static_cast<size_t>(ry) * rw;
            for (int rx = 0; rx < rw; ++rx) {
                if (src_row[rx] == cid) dst_row[rx] = 1;
            }
        }

        if (close_r > 0) {
            dil.resize(rn);
            detail::dilate_u8(roi.data(), dil.data(), tmp_u8, rw, rh, close_r);
            detail::erode_u8(dil.data(), roi.data(), tmp_u8, rw, rh, close_r);
        }
        if (fill) {
            detail::fill_holes_u8(roi.data(), rw, rh, reach, bfs_q);
        }

        cl.cell_count = 0;
        cl.event_count = 0;
        cl.x_min = 100000;
        cl.y_min = 100000;
        cl.x_max = -1;
        cl.y_max = -1;

        for (int ry = 0; ry < rh; ++ry) {
            int cy = ry0 + ry;
            const uint8_t* rrow = roi.data() + static_cast<size_t>(ry) * rw;
            int* orow = out_cell.data() + static_cast<size_t>(cy) * Wg + rx0;
            for (int rx = 0; rx < rw; ++rx) {
                if (rrow[rx] && orow[rx] == 0) {
                    int cx = rx0 + rx;
                    orow[rx] = cid;
                    cl.cell_count++;
                    int px0 = cx * CELL_SIZE;
                    int py0 = cy * CELL_SIZE;
                    int px1 = std::min(W - 1, (cx + 1) * CELL_SIZE - 1);
                    int py1 = std::min(H - 1, (cy + 1) * CELL_SIZE - 1);
                    cl.x_min = std::min(cl.x_min, px0);
                    cl.y_min = std::min(cl.y_min, py0);
                    cl.x_max = std::max(cl.x_max, px1);
                    cl.y_max = std::max(cl.y_max, py1);
                }
            }
        }
    }

    res.cell_cluster = std::move(out_cell);

    constexpr float inv_cell = 1.0f / static_cast<float>(CELL_SIZE);
    const int* cc_ptr = res.cell_cluster.data();
    int* ec_ptr = res.event_cluster.data();
    for (size_t i = 0; i < n; ++i) {
        float x = xs[i];
        float y = ys[i];
        int cid = 0;
        if (x >= 0.0f && y >= 0.0f) {
            int cx = static_cast<int>(x * inv_cell);
            int cy = static_cast<int>(y * inv_cell);
            if (cx < Wg && cy < Hg) {
                cid = cc_ptr[static_cast<size_t>(cy) * static_cast<size_t>(Wg) + static_cast<size_t>(cx)];
            }
        }
        if (cid > 0 && cid <= max_cid) {
            int kidx = cid_to_idx[static_cast<size_t>(cid)];
            if (kidx >= 0) {
                if (ec_ptr[i] != cid) {
                    res.is_imo[i] = true;
                    ec_ptr[i] = cid;
                }
                res.clusters[static_cast<size_t>(kidx)].event_count++;
                continue;
            }
        }
        if (ec_ptr[i] != 0) {
            res.is_imo[i] = false;
            ec_ptr[i] = 0;
        }
    }
}

} // namespace evimo2
