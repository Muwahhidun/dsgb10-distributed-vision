// Rank zero chooses the transport once and sends the flags in kCmdImages.
// Flags match Jason RC2's command layout. The default here stays on host sockets.
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace srv {
enum : uint32_t { kImgRing = 1, kImgCheck = 2 };

inline std::optional<uint32_t> vision_transport(const char* setting) {
  if (!setting) return 0;
  const std::string_view mode(setting);
  if (mode == "0") return 0;
  if (mode == "1") return kImgRing;
  if (mode == "2") return kImgRing | kImgCheck;
  return {};
}

inline std::optional<bool> vision_toggle(const char* setting) {
  if (!setting || std::string_view(setting) == "0") return false;
  if (std::string_view(setting) == "1") return true;
  return {};
}

enum class Sp4 : uint32_t { Off, Auto, Verify };

enum class VisionOverlap : uint32_t { Off, Encode, Pages };

template<class Mode>
inline std::optional<Mode> data_mode(const char* setting, bool data, Mode one, Mode two) {
  if (!setting || std::string_view(setting) == "0") return Mode::Off;
  if (data && std::string_view(setting) == "1") return one;
  if (data && std::string_view(setting) == "2") return two;
  return {};
}

inline std::optional<Sp4> vision_sp4_mode(const char* setting, bool data) {
  return data_mode(setting, data, Sp4::Auto, Sp4::Verify);
}

inline std::optional<VisionOverlap> vision_overlap_mode(const char* setting, bool data) {
  return data_mode(setting, data, VisionOverlap::Encode, VisionOverlap::Pages);
}

struct ImageTiming {
  double encode_ms = 0, wait_ms = 0;
  double bounds_ms = 0, payload_ms = 0, set_ms = 0, check_ms = 0;
};
}  // namespace srv
