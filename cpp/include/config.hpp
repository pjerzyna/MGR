// config.hpp: Pure C++17 STL JSON configuration loader for sensor intrinsics, IMU extrinsics, and pipeline profiles.
// Enables zero-dependency deployment across EVIMO2 (640x480), Raspberry Pi 5 + Prophesee GenX320 MIPI (320x320), and custom rigs.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "camera.hpp"
#include "calibration.hpp"
#include "rotcomp.hpp"

namespace evimo2 {

namespace detail {

// Lekki, bez-zależnościowy parser JSON (obsługuje obiekty, tablice, liczby, bool, stringi oraz komentarze // i /* */)
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_object() const { return type == Type::Object; }
    bool is_array()  const { return type == Type::Array; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_string() const { return type == Type::String; }

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(key);
        return (it != obj.end()) ? &it->second : nullptr;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string src) : s_(std::move(src)) {}

    bool parse(JsonValue& out, std::string* err = nullptr) {
        skip_ws_and_comments();
        if (!parse_value(out, err)) return false;
        skip_ws_and_comments();
        if (pos_ != s_.size()) {
            if (err) *err = "Niespodziewane znaki na końcu JSON (pozycja " + std::to_string(pos_) + ")";
            return false;
        }
        return true;
    }

private:
    void skip_ws_and_comments() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else if (c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '/') {
                pos_ += 2;
                while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
            } else if (c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '*') {
                pos_ += 2;
                while (pos_ + 1 < s_.size() && !(s_[pos_] == '*' && s_[pos_ + 1] == '/')) ++pos_;
                if (pos_ + 1 < s_.size()) pos_ += 2;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, std::string* err) {
        skip_ws_and_comments();
        if (pos_ >= s_.size()) {
            if (err) *err = "Nieoczekiwany koniec JSON";
            return false;
        }
        char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str, err);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.b = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.b = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || c == '+' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        if (err) *err = std::string("Nieprawidłowy token JSON '") + c + "' na pozycji " + std::to_string(pos_);
        return false;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            if (err) *err = "Oczekiwano '\"' na pozycji " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    if (err) *err = "Niekompletna sekwencja escape w stringu JSON";
                    return false;
                }
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "Niezamknięty string JSON";
        return false;
    }

    bool parse_number(JsonValue& out, std::string* err) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start || !std::isfinite(val)) {
            if (err) *err = "Nieprawidłowa liczba JSON na pozycji " + std::to_string(pos_);
            return false;
        }
        pos_ = static_cast<size_t>(end - s_.c_str());
        out.type = JsonValue::Type::Number;
        out.num = val;
        return true;
    }

    bool parse_array(JsonValue& out, std::string* err) {
        ++pos_; // '['
        out.type = JsonValue::Type::Array;
        out.arr.clear();
        skip_ws_and_comments();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws_and_comments();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                skip_ws_and_comments();
                if (pos_ < s_.size() && s_[pos_] == ']') { // toleruj trailing comma
                    ++pos_;
                    return true;
                }
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (err) *err = "Oczekiwano ',' lub ']' w tablicy JSON (pozycja " + std::to_string(pos_) + ")";
            return false;
        }
        if (err) *err = "Niezamknięta tablica JSON";
        return false;
    }

    bool parse_object(JsonValue& out, std::string* err) {
        ++pos_; // '{'
        out.type = JsonValue::Type::Object;
        out.obj.clear();
        skip_ws_and_comments();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws_and_comments();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws_and_comments();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                if (err) *err = "Oczekiwano ':' po kluczu '" + key + "'";
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            out.obj[key] = std::move(val);
            skip_ws_and_comments();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                skip_ws_and_comments();
                if (pos_ < s_.size() && s_[pos_] == '}') { // toleruj trailing comma
                    ++pos_;
                    return true;
                }
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (err) *err = "Oczekiwano ',' lub '}' w obiekcie JSON (pozycja " + std::to_string(pos_) + ")";
            return false;
        }
        if (err) *err = "Niezamknięty obiekt JSON";
        return false;
    }

    std::string s_;
    size_t pos_ = 0;
};

inline bool read_double_array(const JsonValue& v, std::vector<double>& out) {
    if (!v.is_array()) return false;
    out.clear();
    out.reserve(v.arr.size());
    for (const auto& elem : v.arr) {
        if (elem.is_number()) {
            out.push_back(elem.num);
        } else if (elem.is_array()) {
            // Obsługa zagnieżdżonej macierzy 3x3: [[r00,r01,r02],[r10,r11,r12],[r20,r21,r22]]
            for (const auto& sub : elem.arr) {
                if (!sub.is_number()) return false;
                out.push_back(sub.num);
            }
        } else {
            return false;
        }
    }
    return true;
}

} // namespace detail

// Opcjonalne domyślne nadpisania potoku wczytywane z sekcji "pipeline" pliku konfiguracyjnego sensora.
// Flagi CLI zawsze mają pierwszeństwo nad wartościami z pliku konfiguracyjnego.
struct PipelineConfigDefaults {
    bool has_slice_mode = false;       std::string slice_mode = "adaptive";
    bool has_window_ms = false;        double window_ms = 40.0;
    bool has_step_ms = false;          double step_ms = 40.0;
    bool has_dt_min_ms = false;        double dt_min_ms = 15.0;
    bool has_dt_max_ms = false;        double dt_max_ms = 40.0;
    bool has_n_target = false;         size_t n_target = 60000;
    bool has_n_min = false;            size_t n_min = 5000;
    bool has_blur = false;             int blur = 3;
    bool has_tau = false;              float tau = 0.3f;
    bool has_support = false;          float support = 1.0f;
    bool has_min_cells = false;        int min_cells = 8;
    bool has_joint_min_imo_cells = false; int joint_min_imo_cells = 120;
    bool has_foe_min_median_grad_t = false; double foe_min_median_grad_t = 0.015;
    bool has_gate_max_dist_px = false; double gate_max_dist_px = 36.0;
    bool has_gate_cover_dist_px = false; double gate_cover_dist_px = 48.0;
    bool has_track_instant_events = false; int track_instant_events = 3500;
    bool has_track_max_dist_px = false; double track_max_dist_px = 48.0;
    bool has_track_noise_scale = false; double track_noise_scale = 1.0;
    bool has_merge_gap_cells = false;  int merge_gap_cells = 2;
    bool has_threads = false;          int threads = 2;
    bool has_auto_lag = false;         bool auto_lag = true;
    bool has_auto_lag_online = false;  bool auto_lag_online = false;
    bool has_auto_lag_warmup_s = false; double auto_lag_warmup_s = 1.0;
    bool has_auto_lag_async = false;   bool auto_lag_async = false;
    bool has_auto_gyro_bias_online = false;   bool auto_gyro_bias_online = false;
    bool has_auto_gyro_bias_window_s = false; double auto_gyro_bias_window_s = 1.0;
    bool has_use_lut = false;          bool use_lut = true;
    bool has_use_polarity = false;     bool use_polarity = true;
    bool has_epipolar = false;         bool epipolar = true;
    bool has_use_track = false;        bool use_track = true;
};

// Kompletna konfiguracja fizycznego zestawu DVS + IMU (EVIMO2 640x480, RPi5+GenX320 MIPI 320x320, itp.)
struct SensorConfig {
    std::string name = "evimo2_prophesee_gen3_vga";
    int width = DEFAULT_W;
    int height = DEFAULT_H;
    bool invert_polarity = false;
    CameraIntrinsics intrinsics;
    bool has_intrinsics = false;
    ImuCalibration imu = ImuCalibration::evimo2_default();
    PipelineConfigDefaults pipeline_defaults;

    static SensorConfig evimo2_default() {
        SensorConfig cfg;
        cfg.name = "evimo2_prophesee_gen3_vga";
        cfg.width = 640;
        cfg.height = 480;
        cfg.invert_polarity = false;
        cfg.imu = ImuCalibration::evimo2_default();
        return cfg;
    }

    static SensorConfig genx320_default() {
        SensorConfig cfg;
        cfg.name = "rpi5_prophesee_genx320_mipi";
        cfg.width = 320;
        cfg.height = 320;
        cfg.invert_polarity = false;
        cfg.imu = ImuCalibration::identity_default();
        cfg.pipeline_defaults.has_n_target = true;
        cfg.pipeline_defaults.n_target = 20000;
        cfg.pipeline_defaults.has_n_min = true;
        cfg.pipeline_defaults.n_min = 1500;
        cfg.pipeline_defaults.has_blur = true;
        cfg.pipeline_defaults.blur = 2;
        cfg.pipeline_defaults.has_min_cells = true;
        cfg.pipeline_defaults.min_cells = 6;
        cfg.pipeline_defaults.has_joint_min_imo_cells = true;
        cfg.pipeline_defaults.joint_min_imo_cells = 40;
        cfg.pipeline_defaults.has_foe_min_median_grad_t = true;
        cfg.pipeline_defaults.foe_min_median_grad_t = 0.015;
        cfg.pipeline_defaults.has_gate_max_dist_px = true;
        cfg.pipeline_defaults.gate_max_dist_px = 18.0;
        cfg.pipeline_defaults.has_gate_cover_dist_px = true;
        cfg.pipeline_defaults.gate_cover_dist_px = 24.0;
        cfg.pipeline_defaults.has_track_instant_events = true;
        cfg.pipeline_defaults.track_instant_events = 1200;
        cfg.pipeline_defaults.has_track_max_dist_px = true;
        cfg.pipeline_defaults.track_max_dist_px = 24.0;
        cfg.pipeline_defaults.has_track_noise_scale = true;
        cfg.pipeline_defaults.track_noise_scale = 0.5;
        cfg.pipeline_defaults.has_merge_gap_cells = true;
        cfg.pipeline_defaults.merge_gap_cells = 1;
        cfg.pipeline_defaults.has_threads = true;
        cfg.pipeline_defaults.threads = 2; // 2 rdzenie compute (niemal identyczne z 3T) + 2 wolne rdzenie (MIPI CSI-2 + IMU 1 kHz + OS)
        cfg.pipeline_defaults.has_auto_lag_online = true;
        cfg.pipeline_defaults.auto_lag_online = true;
        cfg.pipeline_defaults.has_auto_lag_async = true;
        cfg.pipeline_defaults.auto_lag_async = true;
        return cfg;
    }

    // Walidacja spójności parametrów geometrycznych i kalibracyjnych przed uruchomieniem potoku
    bool validate(std::string* err = nullptr) const {
        if (width < 32 || height < 32) {
            if (err) *err = "Zbyt mała rozdzielczość sensora (" + std::to_string(width) + "x" + std::to_string(height) + ")";
            return false;
        }
        if ((width % 4) != 0 || (height % 4) != 0) {
            if (err) *err = "Rozdzielczość sensora (" + std::to_string(width) + "x" + std::to_string(height) +
                            ") musi być podzielna przez 4 (siatka komórek 4x4 i SAE pół-rozdzielczości)";
            return false;
        }
        if (has_intrinsics && (intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0)) {
            if (err) *err = "Nieprawidłowe ogniskowe kamery (fx, fy muszą być > 0)";
            return false;
        }
        if (!imu.is_rotation_valid(1e-2)) {
            if (err) *err = "Macierz R_imu2cam nie jest poprawną macierzą obrotu SO(3) (R^T R != I lub det != +1)";
            return false;
        }
        return true;
    }
};

// Wczytuje plik dataset_intrinsics.json (wspiera zarówno sam obiekt fx..p2, jak i opcjonalne width/height)
inline bool load_intrinsics_json(const std::string& path,
                                 CameraIntrinsics& intr,
                                 int* out_w = nullptr,
                                 int* out_h = nullptr,
                                 std::string* err = nullptr) {
    std::ifstream f(path);
    if (!f.is_open()) {
        if (err) *err = "Nie można otworzyć pliku intrinsics: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();

    detail::JsonValue root;
    detail::MiniJsonParser parser(ss.str());
    if (!parser.parse(root, err) || !root.is_object()) {
        if (err && err->empty()) *err = "Plik intrinsics nie zawiera obiektu JSON: " + path;
        return false;
    }

    auto read_num = [&](const detail::JsonValue& obj, const char* k, double& dst) -> bool {
        const auto* v = obj.find(k);
        if (v && v->is_number()) {
            dst = v->num;
            return true;
        }
        return false;
    };

    const detail::JsonValue* cam = root.find("camera");
    const detail::JsonValue& src = (cam && cam->is_object()) ? *cam : root;

    bool got_fx = read_num(src, "fx", intr.fx);
    bool got_fy = read_num(src, "fy", intr.fy);
    read_num(src, "cx", intr.cx);
    read_num(src, "cy", intr.cy);
    read_num(src, "k1", intr.k1);
    read_num(src, "k2", intr.k2);
    read_num(src, "k3", intr.k3);
    read_num(src, "p1", intr.p1);
    read_num(src, "p2", intr.p2);

    if (out_w) {
        if (const auto* wv = src.find("width"); wv && wv->is_number()) *out_w = static_cast<int>(std::llround(wv->num));
    }
    if (out_h) {
        if (const auto* hv = src.find("height"); hv && hv->is_number()) *out_h = static_cast<int>(std::llround(hv->num));
    }

    if (!got_fx || !got_fy || intr.fx <= 0.0 || intr.fy <= 0.0) {
        if (err) *err = "Brak poprawnych ogniskowych fx/fy w pliku: " + path;
        return false;
    }
    return true;
}

// Wczytuje pełną konfigurację sensora DVS+IMU z pliku JSON (zob. configs/evimo2_prophesee_gen3.json i configs/rpi5_genx320_mipi.json)
inline bool load_sensor_config_json(const std::string& path,
                                    SensorConfig& cfg,
                                    std::string* err = nullptr) {
    std::ifstream f(path);
    if (!f.is_open()) {
        if (err) *err = "Nie można otworzyć pliku konfiguracyjnego: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();

    detail::JsonValue root;
    detail::MiniJsonParser parser(ss.str());
    if (!parser.parse(root, err) || !root.is_object()) {
        if (err && err->empty()) *err = "Plik konfiguracyjny nie zawiera obiektu JSON: " + path;
        return false;
    }

    if (const auto* v = root.find("name"); v && v->is_string()) {
        cfg.name = v->str;
    }

    // Sekcja "camera" (lub pola bezpośrednio w root)
    const detail::JsonValue* cam = root.find("camera");
    const detail::JsonValue& cam_obj = (cam && cam->is_object()) ? *cam : root;
    if (const auto* v = cam_obj.find("width"); v && v->is_number()) {
        cfg.width = static_cast<int>(std::llround(v->num));
    }
    if (const auto* v = cam_obj.find("height"); v && v->is_number()) {
        cfg.height = static_cast<int>(std::llround(v->num));
    }
    if (const auto* v = cam_obj.find("invert_polarity"); v && v->is_bool()) {
        cfg.invert_polarity = v->b;
    }

    // Intrinsics z "camera.intrinsics" lub bezpośrednio z "camera"
    const detail::JsonValue* intr_node = cam_obj.find("intrinsics");
    const detail::JsonValue& intr_obj = (intr_node && intr_node->is_object()) ? *intr_node : cam_obj;
    auto read_intr_num = [&](const char* k, double& dst) -> bool {
        if (const auto* v = intr_obj.find(k); v && v->is_number()) {
            dst = v->num;
            return true;
        }
        return false;
    };
    bool has_fx = read_intr_num("fx", cfg.intrinsics.fx);
    bool has_fy = read_intr_num("fy", cfg.intrinsics.fy);
    read_intr_num("cx", cfg.intrinsics.cx);
    read_intr_num("cy", cfg.intrinsics.cy);
    read_intr_num("k1", cfg.intrinsics.k1);
    read_intr_num("k2", cfg.intrinsics.k2);
    read_intr_num("k3", cfg.intrinsics.k3);
    read_intr_num("p1", cfg.intrinsics.p1);
    read_intr_num("p2", cfg.intrinsics.p2);
    if (has_fx && has_fy && cfg.intrinsics.fx > 0.0 && cfg.intrinsics.fy > 0.0) {
        cfg.has_intrinsics = true;
    }

    // Sekcja "imu": R_imu2cam (9 liczb lub 3x3), gyro_bias (3 liczby), nominal_lag_ms / nominal_lag_s
    if (const auto* imu_node = root.find("imu"); imu_node && imu_node->is_object()) {
        if (const auto* r_node = imu_node->find("R_imu2cam")) {
            std::vector<double> vals;
            if (!detail::read_double_array(*r_node, vals) || vals.size() != 9) {
                if (err) *err = "Pole imu.R_imu2cam musi zawierać dokładnie 9 liczb (macierz 3x3 row-major)";
                return false;
            }
            for (int i = 0; i < 9; ++i) cfg.imu.R_imu2cam.m[i] = vals[static_cast<size_t>(i)];
        }
        if (const auto* b_node = imu_node->find("gyro_bias")) {
            std::vector<double> vals;
            if (!detail::read_double_array(*b_node, vals) || vals.size() != 3) {
                if (err) *err = "Pole imu.gyro_bias musi zawierać dokładnie 3 liczby [bx, by, bz] w rad/s";
                return false;
            }
            cfg.imu.gyro_bias = Vec3{vals[0], vals[1], vals[2]};
        }
        if (const auto* l_ms = imu_node->find("nominal_lag_ms"); l_ms && l_ms->is_number()) {
            cfg.imu.nominal_lag_s = l_ms->num * 1e-3;
        } else if (const auto* l_s = imu_node->find("nominal_lag_s"); l_s && l_s->is_number()) {
            cfg.imu.nominal_lag_s = l_s->num;
        }
    }

    // Opcjonalna sekcja "pipeline": domyślne progi dostosowane do rozdzielczości sensora
    if (const auto* pipe = root.find("pipeline"); pipe && pipe->is_object()) {
        auto& d = cfg.pipeline_defaults;
        if (const auto* v = pipe->find("slice_mode"); v && v->is_string()) { d.has_slice_mode = true; d.slice_mode = v->str; }
        if (const auto* v = pipe->find("window_ms"); v && v->is_number()) { d.has_window_ms = true; d.window_ms = v->num; }
        if (const auto* v = pipe->find("step_ms"); v && v->is_number()) { d.has_step_ms = true; d.step_ms = v->num; }
        if (const auto* v = pipe->find("dt_min_ms"); v && v->is_number()) { d.has_dt_min_ms = true; d.dt_min_ms = v->num; }
        if (const auto* v = pipe->find("dt_max_ms"); v && v->is_number()) { d.has_dt_max_ms = true; d.dt_max_ms = v->num; }
        if (const auto* v = pipe->find("n_target"); v && v->is_number()) { d.has_n_target = true; d.n_target = static_cast<size_t>(std::llround(v->num)); }
        if (const auto* v = pipe->find("n_min"); v && v->is_number()) { d.has_n_min = true; d.n_min = static_cast<size_t>(std::llround(v->num)); }
        if (const auto* v = pipe->find("blur"); v && v->is_number()) { d.has_blur = true; d.blur = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("tau"); v && v->is_number()) { d.has_tau = true; d.tau = static_cast<float>(v->num); }
        if (const auto* v = pipe->find("support"); v && v->is_number()) { d.has_support = true; d.support = static_cast<float>(v->num); }
        if (const auto* v = pipe->find("min_cells"); v && v->is_number()) { d.has_min_cells = true; d.min_cells = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("joint_min_imo_cells"); v && v->is_number()) { d.has_joint_min_imo_cells = true; d.joint_min_imo_cells = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("foe_min_median_grad_t"); v && v->is_number()) { d.has_foe_min_median_grad_t = true; d.foe_min_median_grad_t = v->num; }
        if (const auto* v = pipe->find("gate_max_dist_px"); v && v->is_number()) { d.has_gate_max_dist_px = true; d.gate_max_dist_px = v->num; }
        if (const auto* v = pipe->find("gate_cover_dist_px"); v && v->is_number()) { d.has_gate_cover_dist_px = true; d.gate_cover_dist_px = v->num; }
        if (const auto* v = pipe->find("track_instant_events"); v && v->is_number()) { d.has_track_instant_events = true; d.track_instant_events = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("track_max_dist_px"); v && v->is_number()) { d.has_track_max_dist_px = true; d.track_max_dist_px = v->num; }
        if (const auto* v = pipe->find("track_noise_scale"); v && v->is_number()) { d.has_track_noise_scale = true; d.track_noise_scale = v->num; }
        if (const auto* v = pipe->find("merge_gap_cells"); v && v->is_number()) { d.has_merge_gap_cells = true; d.merge_gap_cells = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("threads"); v && v->is_number()) { d.has_threads = true; d.threads = static_cast<int>(std::llround(v->num)); }
        if (const auto* v = pipe->find("auto_lag"); v && v->is_bool()) { d.has_auto_lag = true; d.auto_lag = v->b; }
        if (const auto* v = pipe->find("auto_lag_online"); v && v->is_bool()) { d.has_auto_lag_online = true; d.auto_lag_online = v->b; }
        if (const auto* v = pipe->find("auto_lag_warmup_s"); v && v->is_number()) { d.has_auto_lag_warmup_s = true; d.auto_lag_warmup_s = v->num; }
        else if (const auto* v_ms = pipe->find("auto_lag_warmup_ms"); v_ms && v_ms->is_number()) { d.has_auto_lag_warmup_s = true; d.auto_lag_warmup_s = v_ms->num * 1e-3; }
        if (const auto* v = pipe->find("auto_lag_async"); v && v->is_bool()) { d.has_auto_lag_async = true; d.auto_lag_async = v->b; }
        if (const auto* v = pipe->find("auto_gyro_bias_online"); v && v->is_bool()) { d.has_auto_gyro_bias_online = true; d.auto_gyro_bias_online = v->b; }
        if (const auto* v = pipe->find("auto_gyro_bias_window_s"); v && v->is_number()) { d.has_auto_gyro_bias_window_s = true; d.auto_gyro_bias_window_s = v->num; }
        else if (const auto* v_ms = pipe->find("auto_gyro_bias_window_ms"); v_ms && v_ms->is_number()) { d.has_auto_gyro_bias_window_s = true; d.auto_gyro_bias_window_s = v_ms->num * 1e-3; }
        if (const auto* v = pipe->find("use_lut"); v && v->is_bool()) { d.has_use_lut = true; d.use_lut = v->b; }
        if (const auto* v = pipe->find("use_polarity"); v && v->is_bool()) { d.has_use_polarity = true; d.use_polarity = v->b; }
        if (const auto* v = pipe->find("epipolar"); v && v->is_bool()) { d.has_epipolar = true; d.epipolar = v->b; }
        if (const auto* v = pipe->find("use_track"); v && v->is_bool()) { d.has_use_track = true; d.use_track = v->b; }
    }

    return cfg.validate(err);
}

} // namespace evimo2
