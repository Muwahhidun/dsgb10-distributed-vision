// CPU regression tests. Exercise real packet validation, reuse filtering, cache and cancellation.
// Each tiny synthetic grid has a distinct tag where the CUDA tower would read its input.
#include "server/native_rows.h"
#include "server/weave.h"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <stdexcept>

using namespace native_vision;

struct Batch {
  std::vector<uint16_t> img, buf;
  std::vector<fe::ImageSpan> spans;
  std::vector<Grid> grids;
  RowStats stats;
  bool stop = false;
  size_t cancel_after = 0, calls = 0;

  void add(uint16_t tag, uint32_t h = 1, uint32_t w = 1) {
    img.insert(img.end(), {uint16_t(h), 0, uint16_t(w), 0});
    img.insert(img.end(), size_t(h) * w * kPatchElements, tag);
    spans.push_back({uint32_t(spans.size() * 4), 4, 17});  // same 64-bit identity on purpose
  }

  bool run(RowCache& cache, int q = 0) {
    const auto* p = reinterpret_cast<const char*>(img.data());
    assert(parse({p, img.size() * sizeof(uint16_t)}, spans, grids));
    std::vector<size_t> keep;
    for (size_t i = 0; i < spans.size(); ++i)
      if (srv::weave::needs_image_rows(spans[i].start, spans[i].rows, q)) keep.push_back(i);
    buf.clear();
    stats = {};
    calls = 0;
    return prepare_rows(cache, keep, spans, grids, img, buf, stats, [&] { return stop; },
        [&](const Grid& g, const uint16_t* in, uint32_t rows, uint16_t* out) {
          std::fill_n(out, size_t(rows) * fe::kImageDim, uint16_t(*in * 10 + g.h));
          if (++calls == cancel_after) stop = true;
        });
  }
};

int main() {
  assert(cache_rows(nullptr) == 55000 && cache_rows("1024") == 55000);
  assert(cache_rows("0") == 0 && cache_rows("1") == 102 && cache_rows("256") == 26214);
  for (auto bad : {"", "-1", "1.5", " 2", "2x", "1000000000"}) assert(!cache_rows(bad));

  Batch b;
  for (int i = 1; i <= 43; ++i) b.add(i);
  RowCache cache(43 * 4);
  assert(b.run(cache) && b.calls == 43 && !b.stats.hits);
  const auto cold = b.buf;
  for (auto& sp : b.spans) sp.start += 23;  // changed text before identical images
  assert(b.run(cache) && b.calls == 0 && b.stats.hits == 43 && b.buf == cold);
  assert(cache.rows() == 172 && b.stats.hit_rows == 172);
  assert(b.run(cache, 195) && b.buf.empty() && !b.stats.hits);
  assert(b.run(cache, 194) && b.stats.hits == 1 && b.buf.size() == 4 * fe::kImageDim);
  assert(b.buf.front() == 431 && b.buf.back() == 431);
  b.img[b.grids.back().offset / 2] = 77; // same grid, new pixels, same frontend identity
  assert(b.run(cache) && b.calls == 1 && b.stats.hits == 42 && b.buf.back() == 771);

  RowCache disabled(0), tiny(3);
  assert(b.run(disabled) && b.calls == 43 && !disabled.rows());
  assert(b.run(tiny) && b.calls == 43 && !tiny.rows());

  Batch mixed;
  mixed.add(2, 1, 2);
  mixed.add(2, 2, 1);  // identical patch bytes and row count, different grid
  mixed.add(2, 1, 2);  // duplicate, refresh #1
  mixed.add(5);         // evict #2
  mixed.add(2, 1, 2);
  mixed.add(2, 2, 1);
  RowCache lru(8);
  assert(mixed.run(lru) && mixed.stats.hits == 2 && mixed.calls == 4 && lru.rows() == 8);
  assert(mixed.buf.front() == 21 && mixed.buf.back() == 22);

  b.stop = true;
  assert(!b.run(cache) && !b.calls && !b.stats.hits && b.buf.empty());
  for (size_t n : {1, 22, 43}) {
    RowCache recovery(172);
    b.stop = false;
    b.cancel_after = n;
    assert(!b.run(recovery) && b.calls == n && recovery.rows() == (n - 1) * 4);
    b.stop = false;
    b.cancel_after = 0;
    assert(b.run(recovery) && b.calls == 44 - n && b.stats.hits == n - 1);
    assert(b.buf.size() == cold.size() && b.buf.back() == 771);
    assert(b.run(recovery) && b.calls == 0 && b.stats.hits == 43);
  }

  // Cancellation detected at the final fence on an all-hit request. No new GPU work.
  std::vector<size_t> keep(43);
  std::iota(keep.begin(), keep.end(), 0);
  b.buf.clear();
  b.stats = {};
  auto unexpected = [](auto...) { throw std::logic_error("unexpected encode"); };
  assert(!prepare_rows(cache, keep, b.spans, b.grids, b.img, b.buf, b.stats,
                       [&] { return b.stats.hits == 43; }, unexpected));
  assert(b.stats.hits == 43);
  RowCache empty(172);
  b.buf.clear();
  try {
    prepare_rows(empty, keep, b.spans, b.grids, b.img, b.buf, b.stats, [] { return false; }, unexpected);
    assert(false);
  } catch (const std::logic_error&) {
    assert(!empty.rows());
  }
  std::puts("native rows OK: 43 cold / 0 warm / 1 replacement, KV, LRU, cancellation, recovery");
}
