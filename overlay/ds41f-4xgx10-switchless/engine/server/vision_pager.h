// Adapted from jasonchen18616/dsgb10 v1.6.0-rc.2 (engine/vision/LICENSE.jason).
// Host-only part of demand-paged vision. Page coordinates are absolute prompt positions.
#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "server/native_rows.h"

#include <utility>

namespace native_vision {


constexpr size_t kMaxSupply = sizeof(fe::VisionSupply) + kMaxPatches * kPatchElements * sizeof(uint16_t);

inline bool parse_sources(std::span<const char> payload, std::span<const fe::ImageSpan> spans,
                          std::vector<fe::VisionSource>& out) {
  if (spans.empty() || spans.size() > fe::kMaxImages || payload.size() != spans.size() * sizeof(fe::VisionSource))
    return false;
  std::vector<fe::VisionSource> checked(spans.size());
  std::memcpy(checked.data(), payload.data(), payload.size());
  for (size_t i = 0; i < spans.size(); ++i) {
    const auto& src = checked[i];
    if (!valid_grid(src.h, src.w, spans[i].rows) ||
        std::memcmp(&spans[i].hash, src.digest, sizeof(spans[i].hash)) ||
        std::none_of(std::begin(src.digest), std::end(src.digest), [](uint8_t b) { return b != 0; })) return false;
  }
  out.swap(checked);
  return true;
}

// Exactly one pull at a time per connection. Ticket, request and ordinal are all checked. A late
// reply after timeout/cancel is harmless (even when a new request uses the same image ordinal).
class VisionSupplySlot {
  std::mutex mu_;
  std::condition_variable cv_;
  fe::VisionNeed waiting_{};
  uint64_t serial_ = 0;
  size_t expected_ = 0;
  std::vector<char> reply_;

 public:
  bool deliver(std::vector<char>&& payload) {
    fe::VisionSupply h{};
    if (payload.size() < sizeof h) return false;
    std::memcpy(&h, payload.data(), sizeof h);
    const size_t n = payload.size() - sizeof h;
    if (h.index >= fe::kMaxImages || h.status > 1 || !n ||
        (h.status ? n > 1024 : (n % (kPatchElements * sizeof(uint16_t)) || payload.size() > kMaxSupply)))
      return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!waiting_.ticket || h.ticket != waiting_.ticket) return true;
    if (h.req_id != waiting_.req_id || h.index != waiting_.index || (!h.status && n != expected_) || !reply_.empty())
      return false;
    reply_ = std::move(payload);
    cv_.notify_one();
    return true;
  }

  template<class Send, class Cancel>
  bool pull(uint64_t req, uint32_t index, size_t bytes, std::vector<char>& out, std::string& error,
            Send send, Cancel cancelled, std::chrono::milliseconds timeout = std::chrono::seconds(30)) {
    using namespace std::chrono;
    std::unique_lock<std::mutex> lock(mu_);
    if (waiting_.ticket || serial_ == UINT64_MAX) {
      error = "vision: overlapping or exhausted image tickets";
      return false;
    }
    const fe::VisionNeed need{req, ++serial_, index, 0};
    waiting_ = need;
    expected_ = bytes;
    lock.unlock();
    try {
      send(need);
    } catch (...) {
      lock.lock();
      waiting_ = {};
      reply_.clear();
      throw;
    }
    lock.lock();
    const auto deadline = steady_clock::now() + timeout;
    while (reply_.empty() && !cancelled() && steady_clock::now() < deadline) cv_.wait_for(lock, milliseconds(25));
    waiting_ = {};
    out = std::exchange(reply_, {});
    if (out.empty()) {
      error = "vision: image source timed out or was cancelled";
      return false;
    }
    fe::VisionSupply h;
    std::memcpy(&h, out.data(), sizeof h);
    if (!h.status) return true;
    // Don't forward arbitrary strings (which could contain image data or local paths).
    const std::string why(out.data() + sizeof h, out.size() - sizeof h);
    error = why.starts_with("cannot read") ? "cannot read image: pixel decode failed at index " + std::to_string(index)
            : why == "native vision source store is busy" ? why : "vision: image source unavailable";
    return false;
  }
};

struct VisionPage {
  std::vector<int32_t> bounds;
  std::vector<uint16_t> data;
  RowStats stats;
  size_t patch_bytes = 0;
  double supply_s = 0, encode_s = 0;
};

// A sampled CED pass reruns the last 128 positions, including gate_bias_vl. Keep their spans
// even when the final chunk is text-only. Injection itself clips to the actual input chunk.
inline int page_lo(int pos, int end, int n, int replay) {
  return end == n ? std::min(pos, n - replay) : pos;
}

inline auto first_image(const std::vector<fe::ImageSpan>& spans, int pos) {
  return std::partition_point(spans.begin(), spans.end(), [pos](const auto& sp) {
    return int(sp.start + sp.rows) <= pos;
  });
}

// Common clipping, LRU lookup and offsets for local and distributed pages.
inline RowKey source_key(const fe::VisionSource& src) {
  return {std::to_array(src.digest), src.h, src.w, true};
}

struct Slice {
  uint32_t index, first, offset, rows;
  RowKey key;
};

template<class Cancel, class Miss>
bool visit_page(const std::vector<fe::ImageSpan>& spans, std::span<const fe::VisionSource> sources,
                int lo, int hi, RowCache& cache, VisionPage& result, Cancel cancelled, Miss miss) {
  if (lo < 0 || hi <= lo || sources.size() != spans.size() || cancelled()) return false;
  VisionPage page;
  const auto begin = first_image(spans, lo);
  auto end = begin;
  size_t rows = 0;
  for (; end != spans.end() && int(end->start) < hi; ++end)
    rows += std::min(int(end->start + end->rows), hi) - std::max(int(end->start), lo);
  const size_t count = end - begin;
  page.bounds.resize(2 * count);
  page.data.resize(rows * fe::kImageDim);
  size_t offset = 0;
  for (auto it = begin; it != end; ++it) {
    if (cancelled()) return false;
    const size_t j = it - begin;
    const int a = std::max(int(it->start), lo), b = std::min(int(it->start + it->rows), hi);
    page.bounds[j] = a;
    page.bounds[j + count] = b;
    const auto i = uint32_t(it - spans.begin());
    const auto& src = sources[i];
    const auto key = source_key(src);
    const size_t first = a - it->start;
    auto dst = std::span(page.data).subspan(offset, size_t(b - a) * fe::kImageDim);
    offset += dst.size();
    if (cache.copy_slice(key, it->rows, first, dst)) {
      ++page.stats.hits;
      page.stats.hit_rows += b - a;
      continue;
    }
    Slice slice{i, uint32_t(first), uint32_t((offset - dst.size()) / fe::kImageDim), uint32_t(b - a), key};
    if (!miss(slice, dst, page)) return false;
  }
  if (cancelled()) return false;
  result = std::move(page);
  return true;
}

// Only complete rows enter the LRU. A page is published as a unit after all its pulls succeed.
// Spans were validated as sorted, non-overlapping and within the prompt at admission.
template<class Cancel, class Load>
bool stage_page(const std::vector<fe::ImageSpan>& spans, std::span<const fe::VisionSource> sources,
                int lo, int hi, RowCache& cache, VisionPage& result, Cancel cancelled, Load load) {
  std::vector<uint16_t> scratch;
  return visit_page(spans, sources, lo, hi, cache, result, cancelled,
                    [&](const Slice& part, std::span<uint16_t> dst, VisionPage& page) {
    const size_t full = size_t(spans[part.index].rows) * fe::kImageDim;
    if (dst.size() != full) scratch.resize(full);
    auto block = dst.size() == full ? dst : std::span(scratch);
    if (!load(part.index, block, page) || cancelled()) return false;
    ++page.stats.encoded;
    cache.remember(part.key, block);
    if (dst.size() != full) std::copy_n(block.begin() + part.first * fe::kImageDim, dst.size(), dst.begin());
    return true;
  });
}
}  // namespace native_vision
