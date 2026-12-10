#pragma once
// Minimal header-only ROS Time shim so upstream HKUST-Aerial-Robotics/EMSGC C++ core
// compiles and runs identically without requiring a ROS installation.

#include <cmath>
#include <cstdint>
#include <iostream>

namespace ros {

inline void init(int&, char**, const char*) {}

struct Duration {
  int32_t sec = 0;
  int32_t nsec = 0;

  Duration() = default;
  explicit Duration(double t) { fromSec(t); }
  Duration(int32_t s, int32_t ns) : sec(s), nsec(ns) { normalize(); }

  void normalize() {
    int64_t total = static_cast<int64_t>(sec) * 1000000000LL + static_cast<int64_t>(nsec);
    sec = static_cast<int32_t>(total / 1000000000LL);
    nsec = static_cast<int32_t>(total % 1000000000LL);
    if (nsec < 0) {
      sec -= 1;
      nsec += 1000000000;
    }
  }

  void fromSec(double t) {
    int64_t total = static_cast<int64_t>(std::llround(t * 1e9));
    sec = static_cast<int32_t>(total / 1000000000LL);
    nsec = static_cast<int32_t>(total % 1000000000LL);
    if (nsec < 0) {
      sec -= 1;
      nsec += 1000000000;
    }
  }

  double toSec() const { return static_cast<double>(sec) + 1e-9 * static_cast<double>(nsec); }
  int64_t toNSec() const { return static_cast<int64_t>(sec) * 1000000000LL + static_cast<int64_t>(nsec); }
};

struct Time {
  uint32_t sec = 0;
  uint32_t nsec = 0;

  Time() = default;
  explicit Time(double t) { fromSec(t); }
  Time(uint32_t s, uint32_t ns) : sec(s), nsec(ns) {}

  void fromSec(double t) {
    if (t <= 0.0) {
      sec = 0;
      nsec = 0;
      return;
    }
    int64_t total = static_cast<int64_t>(std::llround(t * 1e9));
    if (total < 0) total = 0;
    sec = static_cast<uint32_t>(total / 1000000000LL);
    nsec = static_cast<uint32_t>(total % 1000000000LL);
  }

  void fromNSec(uint64_t ns) {
    sec = static_cast<uint32_t>(ns / 1000000000ULL);
    nsec = static_cast<uint32_t>(ns % 1000000000ULL);
  }

  double toSec() const { return static_cast<double>(sec) + 1e-9 * static_cast<double>(nsec); }
  uint64_t toNSec() const { return static_cast<uint64_t>(sec) * 1000000000ULL + static_cast<uint64_t>(nsec); }

  bool operator==(const Time& o) const { return sec == o.sec && nsec == o.nsec; }
  bool operator!=(const Time& o) const { return !(*this == o); }
  bool operator<(const Time& o) const { return (sec < o.sec) || (sec == o.sec && nsec < o.nsec); }
  bool operator<=(const Time& o) const { return !(o < *this); }
  bool operator>(const Time& o) const { return o < *this; }
  bool operator>=(const Time& o) const { return !(*this < o); }

  Duration operator-(const Time& o) const {
    int64_t diff = static_cast<int64_t>(toNSec()) - static_cast<int64_t>(o.toNSec());
    Duration d;
    d.sec = static_cast<int32_t>(diff / 1000000000LL);
    d.nsec = static_cast<int32_t>(diff % 1000000000LL);
    if (d.nsec < 0) {
      d.sec -= 1;
      d.nsec += 1000000000;
    }
    return d;
  }

  Time operator+(const Duration& d) const {
    int64_t sum = static_cast<int64_t>(toNSec()) + d.toNSec();
    Time out;
    if (sum > 0) out.fromNSec(static_cast<uint64_t>(sum));
    return out;
  }

  Time operator-(const Duration& d) const {
    int64_t diff = static_cast<int64_t>(toNSec()) - d.toNSec();
    Time out;
    if (diff > 0) out.fromNSec(static_cast<uint64_t>(diff));
    return out;
  }
};

inline std::ostream& operator<<(std::ostream& os, const Time& t) {
  return os << t.toSec();
}

}  // namespace ros
