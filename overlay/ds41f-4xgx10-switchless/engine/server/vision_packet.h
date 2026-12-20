// Untrusted SUBMIT payload. Parse every descriptor, including those skipped by prefix reuse.
#pragma once
#include "common/frontend_protocol.h"
#include <cstring>
#include <span>
#include <vector>

namespace native_vision {
constexpr uint32_t kPaged = 1u << 30;
constexpr uint32_t kPatches = 1u << 31;
constexpr uint32_t kMaxPatches = 16384;
constexpr size_t kPatchElements = 3 * 14 * 14;

struct Grid {
  uint32_t h, w;
  size_t offset;  // bytes from the start of the payload after the span table
};

inline bool valid_grid(uint32_t h, uint32_t w, uint32_t rows) {
  return h && w && uint64_t(h) * w <= kMaxPatches && rows <= fe::kMaxImageRows &&
         rows == ((h + 2) / 3) * ((w + 2) / 3 + 1) + 2;
}

inline bool parse(std::span<const char> bytes, std::span<const fe::ImageSpan> spans,
                  std::vector<Grid>& grids) {
  if (spans.empty() || spans.size() > fe::kMaxImages) return false;
  std::vector<Grid> checked;
  size_t pos = 0;
  for (const auto& span : spans) {
    if (bytes.size() - pos < 8) return false;
    Grid g{};
    std::memcpy(&g.h, bytes.data() + pos, 4);
    std::memcpy(&g.w, bytes.data() + pos + 4, 4);
    pos += 8;
    g.offset = pos;
    const uint64_t count = uint64_t(g.h) * g.w;
    if (!valid_grid(g.h, g.w, span.rows)) return false;
    const size_t size = count * kPatchElements * sizeof(uint16_t);
    if (size > bytes.size() - pos) return false;
    pos += size;
    checked.push_back(g);
  }
  if (pos != bytes.size()) return false;
  grids.swap(checked);
  return true;
}
}  // namespace native_vision
