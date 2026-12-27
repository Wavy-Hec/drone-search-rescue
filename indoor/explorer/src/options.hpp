// What the programs without ROS have in common: how they read their arguments.
#pragma once

#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>

namespace explorer {

constexpr int kWrongUsage = 2;  ///< exit code

/// The number this word is, or nothing if it is none.
inline std::optional<double> number(const std::string& word) {
  char* end = nullptr;
  const double value = std::strtod(word.c_str(), &end);
  if (word.empty() || *end != '\0' || !std::isfinite(value)) return std::nullopt;
  return value;
}

}  // namespace explorer
