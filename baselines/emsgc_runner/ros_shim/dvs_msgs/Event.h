#pragma once
// Minimal header-only dvs_msgs::Event shim for standalone EMSGC execution.

#include <cstdint>
#include <ros/ros.h>

namespace dvs_msgs {

struct Event {
  uint16_t x = 0;
  uint16_t y = 0;
  ros::Time ts;
  bool polarity = false;
  // Benchmark helper: preserves exact input event index across EMSGC containers
  // without affecting any EMSGC computation.
  uint32_t orig_idx = 0;
};

}  // namespace dvs_msgs
