// Adapted from jasonchen18616/dsgb10 v1.6.0-rc.2 vision_cache.h (engine/vision/LICENSE.jason).
// Only the serving thread accesses this cache. Mia copies into its broadcast buffer, so entries
// never escape, need no leases, and cannot stay pinned after eviction.
#pragma once
#include "common/sha256.h"
#include "server/vision_packet.h"
#include <algorithm>
#include <charconv>
#include <compare>
#include <map>
#include <new>
#include <optional>
#include <string_view>

namespace native_vision {
constexpr size_t kMaxCacheRows = 55000;
constexpr size_t kMaxEntries = 4096;
constexpr size_t kRowBytes = fe::kImageDim * sizeof(uint16_t);

// Direct launches inherit RC2's cap. The launcher can lower it using Mia's existing budget.
inline std::optional<size_t> cache_rows(const char* mb) {
  if (!mb) return kMaxCacheRows;
  std::string_view value(mb);
  if (value.empty() || value.size() > 9) return {};
  uint32_t n = 0;
  const auto last = mb + value.size();
  auto result = std::from_chars(mb, last, n);
  if (result.ec != std::errc{} || result.ptr != last) return {};
  return std::min<size_t>(kMaxCacheRows, (uint64_t(n) << 20) / kRowBytes);
}

struct RowKey {
  std::array<uint8_t, 32> digest;
  uint32_t h, w;
  bool source = false;  // domain separation: versioned compressed input vs inline patch bytes
  auto operator<=>(const RowKey&) const = default;
};

class RowCache {
  struct Entry {
    std::vector<uint16_t> data;
    uint64_t used;
  };
  std::map<RowKey, Entry> entries_;
  const size_t limit_;
  size_t rows_ = 0;
  uint64_t clock_ = 0;

 public:
  explicit RowCache(size_t limit) : limit_(std::min(limit, kMaxCacheRows)) {}
  size_t rows() const { return rows_; }
  bool fits(size_t rows) const { return rows <= limit_; }

  bool copy(const RowKey& key, std::span<uint16_t> out) {
    return copy_slice(key, out.size() / fe::kImageDim, 0, out);
  }

  bool copy_slice(const RowKey& key, size_t rows, size_t first, std::span<uint16_t> out) {
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.data.size() != rows * fe::kImageDim ||
        first > rows || out.size() > (rows - first) * fe::kImageDim || out.size() % fe::kImageDim) return false;
    it->second.used = ++clock_;
    std::copy_n(it->second.data.begin() + first * fe::kImageDim, out.size(), out.begin());
    return true;
  }

  void remember(const RowKey& key, std::span<const uint16_t> out) {
    const size_t n = out.size() / fe::kImageDim;
    if (!n || !fits(n) || out.size() % fe::kImageDim) return;
    while (rows_ + n > limit_ || entries_.size() >= kMaxEntries) {
      auto victim = std::min_element(entries_.begin(), entries_.end(),
          [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
      rows_ -= victim->second.data.size() / fe::kImageDim;
      entries_.erase(victim);
    }
    try {
      if (entries_.emplace(key, Entry{{out.begin(), out.end()}, ++clock_}).second) rows_ += n;
    } catch (const std::bad_alloc&) {
      // The completed output is still in the request's buffer. Caching is optional.
    }
  }
};

struct RowStats {
  size_t hits = 0, hit_rows = 0, encoded = 0;
};

// Inputs come from parse() and Mia's prefix filter. The caller must discard the entire buffer
// on cancellation. Completed cache entries are immutable and independent of the text sequence.
template <class Cancelled, class Encode>
bool prepare_rows(RowCache& cache, std::span<const size_t> keep, std::span<const fe::ImageSpan> spans,
                  std::span<const Grid> grids, std::span<const uint16_t> img,
                  std::vector<uint16_t>& buf, RowStats& stats, Cancelled cancelled, Encode encode) {
  for (size_t i : keep) {
    if (cancelled()) return false;
    const auto& g = grids[i];
    const auto rows = spans[i].rows;
    const auto* patches = img.data() + g.offset / sizeof(uint16_t);
    const size_t count = size_t(rows) * fe::kImageDim;
    const size_t offset = buf.size();
    buf.resize(offset + count);
    auto out = std::span<uint16_t>(buf).subspan(offset, count);
    std::optional<RowKey> key;
    if (cache.fits(rows)) {
      // Hash the validated payload, never the truncated frontend identity or the prompt offset.
      const size_t bytes = size_t(g.h) * g.w * kPatchElements * sizeof(uint16_t);
      key = RowKey{fe::sha256(patches, bytes), g.h, g.w};
      if (cache.copy(*key, out)) {
        ++stats.hits;
        stats.hit_rows += rows;
        continue;
      }
    }
    if (cancelled()) return false;
    encode(g, patches, rows, out.data());
    ++stats.encoded;
    if (cancelled()) return false;
    if (key) cache.remember(*key, out);
  }
  return !cancelled();
}
}  // namespace native_vision
