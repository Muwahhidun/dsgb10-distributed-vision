// CPU-only contract tests for the paged path. No inference or network.
#include "server/vision_pager.h"
#include <cassert>
#include <cstdio>

using namespace native_vision;
using namespace std::chrono_literals;

constexpr size_t kTicketBytes = kPatchElements * 2;

static void tickets() {
  VisionSupplySlot slot;
  std::vector<char> out;
  std::string err;
  auto reply = [&](fe::VisionNeed n, uint32_t status = 0, size_t len = kTicketBytes) {
    fe::VisionSupply header{n.req_id, n.ticket, n.index, status};
    std::vector<char> buf(sizeof header + len, 'x');
    std::memcpy(buf.data(), &header, sizeof header);
    return slot.deliver(std::move(buf));
  };
  fe::VisionNeed stale{};
  auto running = [] { return false; };
  assert(!slot.pull(7, 0, kTicketBytes, out, err, [&](auto n) { stale = n; }, running, 0ms));
  bool stop = false;
  assert(!slot.pull(7, 0, kTicketBytes, out, err, [&](auto) { stop = true; }, [&] { return stop; }));
  assert(slot.pull(8, 0, kTicketBytes, out, err, [&](auto n) {
    assert(reply(stale));  // discarded, does not complete this ticket
    assert(!reply({9,n.ticket,0,0}));
    assert(!reply({8,n.ticket,1,0}));
    assert(!reply(n, 2) && !reply(n, 0, 0) && !reply(n, 0, kTicketBytes * 2));
    assert(reply(n) && !reply(n));
  }, running));
  assert(out.size() == sizeof(fe::VisionSupply) + kTicketBytes);
  assert(!slot.pull(9, 0, kTicketBytes, out, err, [&](auto n) { assert(reply(n, 1, 12)); }, running));
  assert(err == "vision: image source unavailable");
}

int main() {
  tickets();
  std::vector<fe::ImageSpan> spans;
  std::vector<fe::VisionSource> sources, checked;
  for (uint32_t i = 0; i < 43; ++i) {
    spans.push_back({5*i,4,i+1});
    sources.push_back({1,1,{uint8_t(i+1)}});
  }
  std::span<const char> raw(reinterpret_cast<const char*>(sources.data()), sources.size()*sizeof(fe::VisionSource));
  assert(parse_sources(raw, spans, checked));
  assert(!parse_sources(raw.first(raw.size()-1), spans, checked));
  sources.back().w = 0;
  assert(!parse_sources(raw, spans, checked));
  sources.back().w = 1;
  ++spans.back().hash;
  assert(!parse_sources(raw, spans, checked));
  --spans.back().hash;
  RowCache cache(172);
  VisionPage page;
  int pulls = 0, stop_at = -1;
  bool stop = false;
  auto stage = [&](int lo, int hi, RowCache& active) {
    return stage_page(spans, sources, lo, hi, active, page, [&] { return stop; },
      [&](uint32_t i, std::span<uint16_t> dst, VisionPage&) {
        for (size_t j = 0; j < dst.size(); ++j) dst[j] = sources[i].digest[0]*10 + j/fe::kImageDim;
        if (++pulls == stop_at) stop = true;
        return true;
      });
  };
  // Prefix excludes images 0..41. Read part of the last image across two chunks.
  assert(stage(211,213, cache) && pulls == 1 && page.data.front() == 431 && page.data.back() == 432);
  assert(stage(213,215, cache) && pulls == 1 && page.data.front() == 433 && page.stats.hit_rows == 1);
  assert(stage(214,216, cache) && page.bounds.empty() && page.data.empty());
  assert(stage(0,215, cache) && pulls == 43 && page.stats.hits == 1);
  const auto full = page.data;
  assert(stage(0,215, cache) && page.stats.hits == 43 && page.data == full && pulls == 43);
  // Same truncated KV identity, different full source digest, one miss.
  sources[3].digest[31] = 1;
  assert(stage(0,215, cache) && page.stats.encoded == 1 && pulls == 44);
  assert(page_lo(215,220,220,128) == 92 && stage(92,220, cache));
  assert(page.bounds[0] == 92 && page.data.front() == 192 && page.data.back() == 433);
  assert(page_lo(215,220,220,0) == 215 && page_lo(7,8,220,128) == 7);
  RowCache fresh(172);
  stop_at = pulls + 2;
  const auto before = page.data;
  assert(!stage(0,15, fresh) && page.data == before && fresh.rows() == 4);
  stop = false;
  assert(stage(0,15, fresh) && page.stats.hits == 1 && page.stats.encoded == 2);
  sources[1] = sources[0];
  assert(stage(0,10, fresh) && page.stats.hits == 2 && page.data[4*fe::kImageDim] == 10);
  std::puts("pager: tickets, malformed packets, 43 sources, clipped rows, replay, cancel and retry OK");
}
