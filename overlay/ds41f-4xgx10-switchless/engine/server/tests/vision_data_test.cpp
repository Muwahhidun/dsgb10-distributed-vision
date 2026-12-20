// CPU regression tests. Run without NDEBUG. See docs/native-vision-port.md.
#include "server/vision_data.h"
#include "server/vision_transport.h"
#include <cassert>
#include <thread>
#include <stdexcept>
#include <cstdio>
#include <random>
#include <set>

using namespace native_vision;

static void assignment(const std::vector<unsigned>& costs) {
  std::vector<fe::ImageSpan> spans;
  DataPlan plan;
  for (uint32_t i = 0; i < costs.size(); ++i) {
    // All grids are valid and all spans are unique. Exercise a nonzero slice offset.
    const unsigned rows = (costs[i] + 2) / 3 * 2 + 2;
    RowKey key{{}, costs[i], 1, true};
    key.digest[0] = uint8_t(i + 1);
    spans.push_back({i * 2048, rows, i + 1});
    plan.misses.push_back({i, 1, i, 1, key});
  }
  plan.assign(spans);
  assert(plan.unique == costs.size());
  std::set<unsigned> seen;
  for (size_t w = 0; w < plan.work.size(); ++w) {
    auto& work = plan.work[w];
    auto& b = work.batch;
    assert(b.last == (w + 1 == plan.work.size()));
    assert(b.input_bytes() % 16 == 0 && b.input_bytes() <= kInputBytes);
    assert(b.stride() && b.stride() * 2 * kLanes <= kOutputBytes);
    size_t input = 0;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      auto job = b.jobs[lane];
      assert(b.input_offset(lane) == input);
      if (!job.rows) continue;
      assert(valid_grid(job.h, job.w, job.rows));
      if (lane) input += job.bytes();
      const auto i = work.indices[lane];
      assert(job.patches() == costs[i]);
      assert(seen.insert(i).second);
    }
    assert(b.input_bytes() >= input && b.input_bytes() - input < 16);
    for (size_t j = 0; j < b.count; ++j) {
      auto part = b.places[j];
      assert(work.indices[part.lane] == part.offset && part.first == 1 && part.rows == 1);
    }
  }
  assert(seen.size() == costs.size());
  if (costs.size() == 43) {
    assert(plan.work.size() == 11);
    for (size_t i = 0; i < costs.size(); ++i) assert(plan.work[i / 4].indices[i % 4] == i);
    assert(!plan.work.back().batch.jobs[3].rows);
  }
  if (costs.size() == 6) {
    assert((plan.work[0].indices == std::array<uint32_t, 4>{1, 3, 5, 4}));
    assert(plan.work[1].indices[3] == 2 && plan.work[1].indices[2] == 0);
  }
}

static void cached_and_split() {
  std::vector<fe::ImageSpan> spans{{0,4,1},{5,4,2},{10,4,3},{15,4,1}};
  std::vector<fe::VisionSource> sources{{1,1,{1}},{1,1,{2}},{1,1,{3}},{1,1,{1}}};
  RowCache cache(4);
  std::vector<uint16_t> cached(4 * fe::kImageDim, 77);
  cache.remember(source_key(sources[1]), cached);
  VisionPage page;
  DataPlan plan;
  assert(visit_page(spans, sources, 2, 18, cache, page, [] { return false; },
                    [&](const Slice& part, auto, auto&) { plan.misses.push_back(part); return true; }));
  plan.assign(spans);
  assert(plan.unique == 2 && plan.misses.size() == 3 && plan.work.size() == 1);
  auto layout = cache_layout(page, plan);
  assert(!layout.cached[0] && layout.cached[1] && !layout.cached[2] && !layout.cached[3]);
  const auto& b = plan.work[0].batch;
  assert(b.count == 3 && b.places[0].lane == b.places[2].lane);
  assert(b.places[0].first == 2 && b.places[0].rows == 2 && b.places[0].offset == 0);
  assert(b.places[2].first == 0 && b.places[2].rows == 3 && b.places[2].offset == 10);
  assert(page.data.size() == 13 * fe::kImageDim && page.data[2 * fe::kImageDim] == 77);
  assert(page.stats.hits == 1 && page.stats.hit_rows == 4);
}

static void hybrid() {
  using srv::Sp4;
  assert(srv::vision_sp4_mode(nullptr, true) == Sp4::Off);
  assert(srv::vision_sp4_mode("0", false) == Sp4::Off);
  assert(srv::vision_sp4_mode("1", true) == Sp4::Auto);
  assert(srv::vision_sp4_mode("2", true) == Sp4::Verify);
  for (auto s : {"", "01", "-1", "3", "true"}) assert(!srv::vision_sp4_mode(s, true));
  for (auto s : {"1", "2"}) assert(!srv::vision_sp4_mode(s, false));

  const VisionLoad idle{1, false, false, false, false, false};
  auto check = [](VisionLoad load, srv::Sp4 mode, size_t patches, const char* expected,
                  bool before = false, bool during = false, bool mismatch = false) {
    std::string calls;
    bool stop = before;
    std::array<uint16_t, 4> words{};
    auto local = [&](uint16_t* out) { calls += 'L'; out[3] = mismatch ? 9 : 8; };
    auto group = [&](uint16_t* out) { calls += 'G'; stop = during; out[3] = 8; };
    const auto result = encode_single(mode, load, patches, words, [&] { return stop; }, local, group);
    assert(calls == expected);
    assert(result == (stop ? EncodeResult::Cancelled :
                      mismatch ? EncodeResult::Mismatch : EncodeResult::Complete));
    if (!stop) assert(words[3] == 8);
  };
  check(idle, Sp4::Off, 7840, "L");
  check(idle, Sp4::Auto, 2047, "L");
  check(idle, Sp4::Auto, 2048, "G");
  check(idle, Sp4::Auto, 7840, "G");
  check(idle, Sp4::Verify, 7841, "GL");
  check(idle, Sp4::Verify, 7840, "GL", false, false, true);
  check(idle, Sp4::Verify, 7840, "", true);
  check(idle, Sp4::Verify, 7840, "G", false, true);
  auto busy = idle;
  busy.reads = 2;
  check(busy, Sp4::Auto, 7840, "L");
  for (auto flag : {&VisionLoad::decoding, &VisionLoad::resuming, &VisionLoad::owner,
                    &VisionLoad::replay, &VisionLoad::pending}) {
    busy = idle;
    busy.*flag = true;
    check(busy, Sp4::Verify, 7840, "L");
  }
}

// Model a chat with a cached first screenshot and two occurrences of the same
// new image. Exercise the real page planner and cache with deterministic fake GPUs.
static void chat_history() {
  constexpr uint32_t rows = 274;
  assert(valid_grid(48, 48, rows));
  std::vector<fe::ImageSpan> spans{{0, rows, 1}, {300, rows, 2}, {600, rows, 2}};
  std::vector<fe::VisionSource> sources{{48, 48, {1}}, {48, 48, {2}}, {48, 48, {2}}};
  RowCache cache(3 * rows);
  const size_t words = size_t(rows) * fe::kImageDim;
  cache.remember(source_key(sources[0]), std::vector<uint16_t>(words, 5));
  VisionPage page;
  unsigned groups = 0, batches = 0;
  bool stop = false, interrupt = true, corrupt = false;
  auto cancelled = [&] { return stop; };
  auto single = [&](uint32_t i, std::span<uint16_t> out, VisionPage&) {
    assert(i == 1 && out.size() == words);
    auto local = [&](uint16_t* dst) { std::fill_n(dst, words, corrupt ? 9 : 7); };
    auto group = [&](uint16_t* dst) {
      ++groups;
      std::fill_n(dst, words, 7);
      if (interrupt) stop = true;
    };
    return encode_single(srv::Sp4::Verify, {1, false, false, false, false, false}, 48 * 48,
                         out, cancelled, local, group) == EncodeResult::Complete;
  };
  auto multi = [&](const DataPlan& plan) { ++batches; return plan.unique == 2; };
  auto run = [&] {
    return stage_data_page(spans, sources, 273, 601, cache, page, cancelled, single, multi);
  };
  assert(!run() && groups == 1 && cache.rows() == rows);
  stop = interrupt = false;
  corrupt = true;
  assert(!run() && groups == 2 && cache.rows() == rows);
  corrupt = false;
  assert(run() && groups == 3 && batches == 0 && cache.rows() == 2 * rows);
  assert(page.stats.encoded == 1 && page.stats.hits == 1);
  assert(page.data.front() == 5 && page.data[fe::kImageDim] == 7 && page.data.back() == 7);
  assert(run() && groups == 3 && page.stats.encoded == 0 && page.stats.hits == 3);
  sources[1].digest[0] = 3;
  sources[2].digest[0] = 4;
  assert(run() && batches == 1 && groups == 3);
}

static void overlap() {
  using O = srv::VisionOverlap;
  assert(srv::vision_overlap_mode(nullptr, true) == O::Off);
  assert(srv::vision_overlap_mode("0", false) == O::Off);
  assert(srv::vision_overlap_mode("1", true) == O::Encode);
  assert(srv::vision_overlap_mode("2", true) == O::Pages);
  for (auto v : {"", "01", "-1", "3", "true"}) assert(!srv::vision_overlap_mode(v, true));
  for (auto v : {"1", "2"}) assert(!srv::vision_overlap_mode(v, false));
  assert(page_turn(O::Pages, 1, true));
  assert(!page_turn(O::Pages, 0, true));
  assert(!page_turn(O::Pages, 1, false));
  assert(!page_turn(O::Encode, 3, true));
  assert(!page_turn(O::Off, 3, true));
  for (unsigned count : {0u, 1u, 2u})
    for (unsigned mask = 0; mask < 16; ++mask)
      assert(can_lend_turn(count, mask & 1, mask & 2, mask & 4, mask & 8) == (count == 1 && mask == 1));

  const VisionLoad busy{1, true, false, false, false, false};
  auto eligible = [](VisionLoad v) { return can_overlap(true, v, 2048, 1, true, 76); };
  assert(eligible(busy));
  for (auto flag : {&VisionLoad::decoding, &VisionLoad::resuming, &VisionLoad::owner,
                    &VisionLoad::replay, &VisionLoad::pending}) {
    auto v = busy;
    v.*flag = !(v.*flag);
    assert(!eligible(v));
  }
  auto other = busy;
  other.reads = 2;
  assert(!eligible(other));
  assert(!can_overlap(false, busy, 2048, 1, true, 76));
  assert(!can_overlap(true, busy, 2047, 1, true, 76));
  assert(!can_overlap(true, busy, 2048, 2, true, 76));
  assert(!can_overlap(true, busy, 2048, 1, false, 76));
  assert(!can_overlap(true, busy, 2048, 1, true, 0));

  // Rendezvous proves the caller can decode while the encoder is outstanding.
  // Stop lending turns on cancellation, but never release patch storage early.
  for (bool cancel : {false, true}) {
    const auto caller = std::this_thread::get_id();
    std::promise<void> release;
    auto gate = release.get_future();
    bool finished = false;
    bool stopped = false;
    unsigned decodes = 0;
    const auto turns = overlap_local([&] {
      assert(caller != std::this_thread::get_id());
      assert(gate.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
      finished = true;
    }, [&] {
      assert(caller == std::this_thread::get_id() && !stopped);
      if (decodes == 0) release.set_value();
      ++decodes;
      stopped = cancel;
      return !cancel;
    });
    assert(finished && decodes > 0 && turns == decodes - unsigned(cancel));
  }
  bool propagated = false;
  try {
    overlap_local([] { throw std::runtime_error("encoder failed"); }, [] { return false; });
  } catch (const std::runtime_error&) { propagated = true; }
  assert(propagated);
}

int main() {
  overlap();
  chat_history();
  hybrid();
  assert(srv::vision_toggle(nullptr) == false && srv::vision_toggle("0") == false);
  assert(srv::vision_toggle("1") == true);
  for (auto s : {"", "01", "-1", "2", "true"}) assert(!srv::vision_toggle(s));
  assignment({});
  assignment({10});
  assignment({1, 100, 4, 17, 7, 9});
  assignment(std::vector<unsigned>(43, 48));
  std::mt19937 gen(1214);
  for (int i = 0; i < 100; ++i) {
    std::vector<unsigned> costs(fe::kMaxImages);
    for (auto& n : costs) n = 1 + gen() % 1600;
    assignment(costs);
  }
  cached_and_split();
  std::puts("vision data: SP4 routing, cancel, parity, settings, scheduling, padding, empty lanes, cache, duplicate slices OK");
}
