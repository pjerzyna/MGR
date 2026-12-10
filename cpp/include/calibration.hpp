// calibration.hpp: IMU calibration constants, runtime ImuCalibration struct, static startup gyro_bias estimator
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include "camera.hpp"

namespace evimo2 {

// Domyślne stałe kalibracyjne zestawu sensorów Prophesee Gen3 (EVIMO2, wyznaczone metodą Kabscha).
// Dla rzeczywistego robota / innych zestawów sprzętowych (np. Raspberry Pi 5 + GenX320 po MIPI)
// należy wczytywać konfigurację z pliku JSON (zob. config.hpp) oraz korzystać z automatycznej
// estymacji biasu żyroskopu z początkowego okna spoczynku (estimate_static_gyro_bias / auto_gyro_bias_online).
// Ekstrynsyka IMU -> Kamera: obrót o 180 deg wokół osi Z
constexpr double R_IMU2CAM_ARR[9] = {
    -1.0,  0.0, 0.0,
     0.0, -1.0, 0.0,
     0.0,  0.0, 1.0
};

// Sprzętowy bias żyroskopu [rad/s] w układzie IMU (EVIMO2, kalibracja stanowiskowa Kabscha wyłącznie na 10 sekwencjach DEV — zero wycieku hold-out)
constexpr double GYRO_BIAS_ARR[3] = {-0.0300, 0.0153, 0.0185};

// Nominalny prior opóźnienia zegara IMU względem zdarzeń [s] (EVIMO2, mediana wyłącznie po sekwencjach DEV; w ruchu estymowane autonomicznie przez CMax)
constexpr double LAG_CONST_S = -0.0193;

inline Mat3 default_R_imu2cam() {
    Mat3 R;
    for (int i = 0; i < 9; ++i) R.m[i] = R_IMU2CAM_ARR[i];
    return R;
}

inline Vec3 default_gyro_bias() {
    return Vec3{GYRO_BIAS_ARR[0], GYRO_BIAS_ARR[1], GYRO_BIAS_ARR[2]};
}

// Konfigurowalna w czasie wykonania kalibracja inercyjna IMU -> Kamera
struct ImuCalibration {
    Mat3 R_imu2cam = default_R_imu2cam();
    Vec3 gyro_bias = default_gyro_bias();
    double nominal_lag_s = LAG_CONST_S;

    static ImuCalibration evimo2_default() {
        return ImuCalibration{};
    }

    static ImuCalibration identity_default() {
        ImuCalibration c;
        c.R_imu2cam = Mat3::identity();
        c.gyro_bias = Vec3{0.0, 0.0, 0.0};
        c.nominal_lag_s = 0.0;
        return c;
    }

    inline Vec3 calibrate_gyro(const Vec3& raw_gyro) const {
        return R_imu2cam * (raw_gyro - gyro_bias);
    }

    // Sprawdza czy R_imu2cam należy do SO(3) (R^T * R == I oraz det(R) == +1 w granicach tol)
    inline bool is_rotation_valid(double tol = 1e-2) const {
        Mat3 RtR = R_imu2cam.transpose() * R_imu2cam;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                double expected = (r == c) ? 1.0 : 0.0;
                if (std::abs(RtR(r, c) - expected) > tol) return false;
            }
        }
        const double* m = R_imu2cam.m;
        double det = m[0] * (m[4] * m[8] - m[5] * m[7])
                   - m[1] * (m[3] * m[8] - m[5] * m[6])
                   + m[2] * (m[3] * m[7] - m[4] * m[6]);
        return std::abs(det - 1.0) <= tol;
    }
};

// Prędkość kątowa kamery [rad/s] z surowego żyroskopu: R * (omega_imu - bias)
inline Vec3 calibrated_gyro(const Vec3& raw_gyro,
                            const Mat3& R = default_R_imu2cam(),
                            const Vec3& bias = default_gyro_bias()) {
    return R * (raw_gyro - bias);
}

inline Vec3 calibrated_gyro(const Vec3& raw_gyro, const ImuCalibration& cal) {
    return cal.calibrate_gyro(raw_gyro);
}

// Parametry automatycznej estymacji biasu żyroskopu z początkowego okna spoczynku robota (0.5-1.0 s)
struct GyroBiasEstParams {
    double window_s = 1.0;          // Czas zbierania próbek spoczynku [s] (typowo 0.5-1.0 s)
    size_t min_samples = 20;        // Minimalna liczba próbek IMU w oknie kalibracji
    double max_gyro_std = 0.03;     // Maks. odchylenie std na każdej osi żyroskopu [rad/s] (bramka bezruchu)
    double max_acc_std = 0.15;      // Maks. odchylenie std normy ||a|| [m/s^2] (gdy podano akcelerometr)
    double max_bias_norm = 0.50;    // Bezpiecznik fizyczny przeciw stałemu obrotowi podczas rozruchu [rad/s]
    bool check_acc = true;          // Czy sprawdzać stabilność normy akcelerometru
};

// Wynik estymacji biasu żyroskopu w spoczynku (w układzie SUROWEGO IMU)
struct GyroBiasEstResult {
    bool valid = false;
    Vec3 bias{0.0, 0.0, 0.0};       // Wyestymowany bias w układzie surowego IMU [rad/s]
    Vec3 gyro_std{0.0, 0.0, 0.0};   // Odchylenie std na osiach (x, y, z) w oknie kalibracji [rad/s]
    double acc_norm_std = 0.0;      // Odchylenie std ||a|| w oknie kalibracji [m/s^2]
    size_t n_samples = 0;           // Liczba próbek użytych do estymacji
    double span_s = 0.0;            // Rzeczywista rozpiętość czasowa okna [s]
    std::string reason = "not_run"; // "ok", "insufficient_samples", "short_window", "motion_detected", "excessive_bias"
};

// Estymuje bias surowego żyroskopu IMU jako średnią w początkowym oknie spoczynku [t0, t0 + window_s]
// z dwustopniową bramką bezruchu (std osi żyroskopu + std ||a|| + limit fizyczny ||bias||).
// ZERO GT — przeznaczone do automatycznej kalibracji przy rozruchu fizycznego robota (np. RPi 5 + IMU).
inline GyroBiasEstResult estimate_static_gyro_bias(
    const double* ts,
    const Vec3* raw_gyro,
    const Vec3* raw_acc,
    size_t n,
    const GyroBiasEstParams& params = GyroBiasEstParams{}
) {
    GyroBiasEstResult res;
    if (!raw_gyro || n == 0) {
        res.reason = "insufficient_samples";
        return res;
    }

    size_t m = n;
    if (ts != nullptr && params.window_s > 0.0) {
        const double t_end = ts[0] + params.window_s + 1e-9;
        m = 0;
        while (m < n && ts[m] <= t_end) {
            ++m;
        }
    }
    res.n_samples = m;
    if (ts != nullptr && m >= 2) {
        res.span_s = ts[m - 1] - ts[0];
    }

    if (m < params.min_samples) {
        res.reason = "insufficient_samples";
        return res;
    }
    if (ts != nullptr && params.window_s > 0.0 && res.span_s < 0.95 * params.window_s) {
        res.reason = "short_window";
        return res;
    }

    // Przebieg 1: dokładna średnia w podwójnej precyzji
    double sx = 0.0, sy = 0.0, sz = 0.0;
    double sa = 0.0;
    for (size_t i = 0; i < m; ++i) {
        sx += raw_gyro[i].x;
        sy += raw_gyro[i].y;
        sz += raw_gyro[i].z;
        if (raw_acc != nullptr) {
            sa += raw_acc[i].norm();
        }
    }
    const double inv_m = 1.0 / static_cast<double>(m);
    const Vec3 mean_g{sx * inv_m, sy * inv_m, sz * inv_m};
    const double mean_a = sa * inv_m;

    // Przebieg 2: nieobciążone odchylenie standardowe (ochrona przed utratą precyzji)
    double vx = 0.0, vy = 0.0, vz = 0.0, va = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double dx = raw_gyro[i].x - mean_g.x;
        double dy = raw_gyro[i].y - mean_g.y;
        double dz = raw_gyro[i].z - mean_g.z;
        vx += dx * dx;
        vy += dy * dy;
        vz += dz * dz;
        if (raw_acc != nullptr) {
            double da = raw_acc[i].norm() - mean_a;
            va += da * da;
        }
    }
    const double denom = static_cast<double>(m > 1 ? (m - 1) : 1);
    res.gyro_std = Vec3{
        std::sqrt(std::max(0.0, vx / denom)),
        std::sqrt(std::max(0.0, vy / denom)),
        std::sqrt(std::max(0.0, vz / denom))
    };
    res.acc_norm_std = (raw_acc != nullptr) ? std::sqrt(std::max(0.0, va / denom)) : 0.0;

    // Bramka bezruchu: odrzuć, jeśli robot ruszał się lub drgał podczas rozruchu
    const double max_g_std = std::max({res.gyro_std.x, res.gyro_std.y, res.gyro_std.z});
    if (max_g_std > params.max_gyro_std) {
        res.reason = "motion_detected";
        return res;
    }
    if (params.check_acc && raw_acc != nullptr && res.acc_norm_std > params.max_acc_std) {
        res.reason = "motion_detected";
        return res;
    }
    if (params.max_bias_norm > 0.0 && mean_g.norm() > params.max_bias_norm) {
        res.reason = "excessive_bias";
        return res;
    }

    res.valid = true;
    res.bias = mean_g;
    res.reason = "ok";
    return res;
}

} // namespace evimo2
