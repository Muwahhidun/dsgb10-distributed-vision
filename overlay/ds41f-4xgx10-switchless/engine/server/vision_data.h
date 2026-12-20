// Whole-image data parallelism. Host-only plan, independent of CUDA and the wire transport.
// Scheduling follows the greedy patch-count assignment in Owen's data mode (vLLM).
#pragma once
#include "server/vision_pager.h"
#include "server/vision_transport.h"
#include <array>
#include <chrono>
#include <future>
#include <system_error>
#include <numeric>
#include <type_traits>

namespace native_vision {
constexpr unsigned kLanes = 4;
constexpr size_t kPatchBytes = kPatchElements * sizeof(uint16_t);
constexpr size_t kInputBytes = (kLanes - 1) * kMaxPatches * kPatchBytes;
constexpr size_t kOutputBytes = kLanes * fe::kMaxImageRows * kRowBytes;
constexpr size_t kWorkspaceBytes = kInputBytes + kOutputBytes;
static_assert(kInputBytes % 16 == 0 && kRowBytes % 16 == 0);

struct Job {
  uint32_t h{}, w{}, rows{};
  size_t patches() const { return size_t(h) * w; }
  size_t bytes() const { return patches() * kPatchBytes; }
};
struct Placement {
  uint32_t lane, first, offset, rows;
};
// Equal-size output lanes. A zero Job still participates in every collective.
// No cache keys, pointers or user data in the control message.
struct Batch {
  std::array<Job, kLanes> jobs{};
  std::array<Placement, fe::kMaxImages> places{};
  uint32_t count{}, last{};
  size_t stride() const {
    size_t rows = 0;
    for (auto job : jobs) rows = std::max(rows, size_t(job.rows));
    return rows * fe::kImageDim;  // uint16_t words
  }
  size_t input_offset(unsigned lane) const {
    size_t bytes = 0;
    for (unsigned i = 1; i < lane; ++i) bytes += jobs[i].bytes();
    return bytes;
  }
  size_t input_bytes() const { return (input_offset(kLanes) + 15) & ~size_t(15); }
};
static_assert(std::is_trivially_copyable_v<Batch> && sizeof(Batch) < 65536);

struct Work {
  Batch batch;
  std::array<uint32_t, kLanes> indices{};
};

// Compact duplicates by full, domain-separated key even if the LRU is disabled.
// Cached gaps are transmitted only in the first command, before any new row is read.
struct DataPlan {
  std::vector<Slice> misses;
  std::vector<Work> work;
  size_t unique = 0;
  void assign(std::span<const fe::ImageSpan> spans) {
    std::vector<size_t> order(misses.size());
    std::iota(order.begin(), order.end(), 0);
    auto cost = [&](size_t i) { return size_t(misses[i].key.h) * misses[i].key.w; };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost(a) > cost(b); });
    std::map<RowKey, std::pair<size_t, unsigned>> assigned;
    std::array<size_t, kLanes> load{}, rounds{};
    for (size_t i : order) {
      const auto& s = misses[i];
      if (assigned.contains(s.key)) continue;
      const unsigned lane = unsigned(std::min_element(load.begin(), load.end()) - load.begin());
      const size_t wave = rounds[lane]++;
      if (wave == work.size()) work.emplace_back();
      work[wave].indices[lane] = s.index;
      work[wave].batch.jobs[lane] = {s.key.h, s.key.w, spans[s.index].rows};
      assigned.emplace(s.key, std::pair{wave, lane});
      load[lane] += cost(i);
    }
    for (const auto& s : misses) {
      auto [wave, lane] = assigned.at(s.key);
      auto& b = work[wave].batch;
      b.places[b.count++] = {lane, s.first, s.offset, s.rows};
    }
    unique = assigned.size();
    if (!work.empty()) work.back().batch.last = 1;
  }
};

// Called after cache lookup, deduplication and patch supply. Do not reserve
// the ring while waiting on dsfront. A late submission still wins this check.
struct VisionLoad {
  size_t reads;
  bool decoding, resuming, owner, replay, pending;
  bool idle() const { return reads == 1 && !decoding && !resuming && !owner && !replay && !pending; }
};

constexpr size_t kSp4MinPatches = 2048;  // Jason RC3 eligibility threshold

// Only the first single-image page can lend the encoder to a worker.
// The caller owns the buffers until the future is joined, including on cancellation.
inline bool can_overlap(bool enabled, const VisionLoad& s, size_t patches, size_t images,
                        bool first_page, int weave_ms) {
  return enabled && s.decoding && s.reads == 1 && !s.resuming && !s.owner && !s.replay &&
         !s.pending && images == 1 && first_page && weave_ms > 0 && patches >= kSp4MinPatches;
}

// Only a read that actually overlapped an encode may yield between pages.
// Never allow run() to admit a nonresident flight while image rows are installed.
inline bool can_lend_turn(size_t decoders, bool resident, bool cancelled, bool stopping, bool pending) {
  return decoders == 1 && resident && !cancelled && !stopping && !pending;
}

inline bool page_turn(srv::VisionOverlap mode, unsigned turns, bool speculative) {
  return mode == srv::VisionOverlap::Pages && turns > 0 && speculative;
}

template<class Encode, class Decode>
unsigned overlap_local(Encode encode, Decode decode_resident) {
  std::future<void> task;
  try {
    task = std::async(std::launch::async, encode);
  } catch (const std::system_error&) {
    // No thread was created. Work has not started, so one inline encode is safe.
    encode();
    return 0;
  }
  unsigned turns = 0;
  while (task.wait_for(std::chrono::milliseconds(2)) == std::future_status::timeout &&
         decode_resident()) ++turns;
  task.get();
  return turns;
}

enum class EncodeResult { Complete, Cancelled, Mismatch };

// One distinct miss. Never interrupt a collective or cache an unchecked result.
template<class Cancel, class Local, class Distributed>
EncodeResult encode_single(srv::Sp4 mode, const VisionLoad& load, size_t patches, std::span<uint16_t> out,
                           Cancel cancelled, Local local, Distributed distributed) {
  if (cancelled()) return EncodeResult::Cancelled;
  if (mode == srv::Sp4::Off || patches < kSp4MinPatches || !load.idle()) {
    local(out.data());
  } else {
    distributed(out.data());
    if (cancelled()) return EncodeResult::Cancelled;
    if (mode == srv::Sp4::Verify) {
      std::vector<uint16_t> reference(out.size());
      local(reference.data());
      if (!std::equal(reference.begin(), reference.end(), out.begin())) return EncodeResult::Mismatch;
    }
  }
  return cancelled() ? EncodeResult::Cancelled : EncodeResult::Complete;
}

// Decide on distinct missing images in this window. The same complete
// feature rows and cache keys serve local encoding, SP4 and DATA.
template<class Cancel, class Load, class BatchLoad>
bool stage_data_page(const std::vector<fe::ImageSpan>& spans, std::span<const fe::VisionSource> sources,
                     int lo, int hi, RowCache& cache, VisionPage& page, Cancel cancelled,
                     Load load, BatchLoad batch_load) {
  DataPlan plan;
  if (!visit_page(spans, sources, lo, hi, cache, page, cancelled,
                  [&](const Slice& part, auto, auto&) {
                    plan.misses.push_back(part);
                    return true;
                  }))
    return false;
  if (plan.misses.empty()) return true;
  plan.assign(spans);
  // One full encode feeds all slices of identical images, including a partial first span.
  if (plan.unique == 1) {
    const auto& part = plan.misses.front();
    std::vector<uint16_t> block(size_t(spans[part.index].rows) * fe::kImageDim);
    if (!load(part.index, block, page) || cancelled()) return false;
    cache.remember(part.key, block);
    ++page.stats.encoded;
    for (const auto& s : plan.misses)
      std::copy_n(block.data() + size_t(s.first) * fe::kImageDim, size_t(s.rows) * fe::kImageDim,
                  page.data.data() + size_t(s.offset) * fe::kImageDim);
    return true;
  }
  return batch_load(plan);
}

// One bit per image span. A set bit means the leader has complete cached rows for this span.
struct Layout {
  std::array<uint8_t, fe::kMaxImages> cached{};
};
inline Layout cache_layout(const VisionPage& page, const DataPlan& plan) {
  Layout layout{};
  size_t offset = 0, miss = 0;
  const auto count = page.bounds.size() / 2;
  for (size_t i = 0; i < count; ++i) {
    if (miss < plan.misses.size() && plan.misses[miss].offset == offset) ++miss;
    else layout.cached[i] = 1;
    offset += page.bounds[i + count] - page.bounds[i];
  }
  return layout;
}

struct Workspace {
  char* inputs;
  uint16_t* outputs;
};
struct Target {
  uint16_t* data{};
  size_t rows{};
};
}  // namespace native_vision
