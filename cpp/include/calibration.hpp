// calibration.hpp: IMU calibration constants, runtime ImuCalibration struct, and gyro transformation
#pragma once

#include <cmath>
#include "camera.hpp"

namespace evimo2 {

// Domyślne stałe kalibracyjne zestawu sensorów Prophesee Gen3 (z sekwencji EVIMO2 o wyraźnym ruchu).
// Dla innych zestawów sprzętowych (np. Raspberry Pi 5 + GenX320 po MIPI) należy wczytywać
// wartości z pliku konfiguracyjnego JSON (zob. config.hpp oraz configs/*.json).
// Ekstrynsyka IMU -> Kamera: obrót o 180 deg wokół osi Z
constexpr double R_IMU2CAM_ARR[9] = {
    -1.0,  0.0, 0.0,
     0.0, -1.0, 0.0,
     0.0,  0.0, 1.0
};

// Sprzętowy bias żyroskopu [rad/s] w układzie IMU (EVIMO2)
constexpr double GYRO_BIAS_ARR[3] = {-0.0295, 0.0154, 0.0180};

// Typowe opóźnienie zegara IMU względem zdarzeń [s] (EVIMO2, mediana z 19 sekwencji)
constexpr double LAG_CONST_S = -0.0157;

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

} // namespace evimo2
