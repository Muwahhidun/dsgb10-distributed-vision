// CPU-only. Pass a SUBMIT image part on stdin with --stdin to verify Rust/C++ agreement.
#include "server/vision_pager.h"
#include <cassert>
#include <iostream>
#include <iterator>
#include <string_view>

static void append(std::vector<char>& data, uint32_t v) {
  const char* p = reinterpret_cast<const char*>(&v);
  data.insert(data.end(), p, p + 4);
}

int main(int argc, char** argv) {
  using namespace native_vision;
  std::vector<Grid> grids;
  if (argc == 2 && std::string_view(argv[1]) == "--stdin") {
    std::vector<char> in(std::istreambuf_iterator<char>(std::cin), {});
    if (in.size() < 4) return 1;
    uint32_t n;
    std::memcpy(&n, in.data(), 4);
    const bool paged = n & kPaged;
    if (paged == bool(n & kPatches)) return 2;
    n &= ~(kPatches | kPaged);
    if (!n || n > fe::kMaxImages || in.size() < 4 + n * sizeof(fe::ImageSpan)) return 3;
    std::vector<fe::ImageSpan> spans(n);
    std::memcpy(spans.data(), in.data() + 4, n * sizeof(fe::ImageSpan));
    const auto part = std::span<const char>(in).subspan(4 + n * sizeof(fe::ImageSpan));
    std::vector<fe::VisionSource> sources;
    if (!(paged ? parse_sources(part, spans, sources) : parse(part, spans, grids))) return 4;
    std::cout << "validated " << n << " images from dsfront\n";
    return 0;
  }
  std::vector<fe::ImageSpan> spans{{0,4,42},{4,8,43}};
  std::vector<char> buf;
  append(buf, 1);
  append(buf, 1);
  buf.resize(buf.size() + kPatchElements * 2);
  append(buf, 6);
  append(buf, 4);
  buf.resize(buf.size() + 24 * kPatchElements * 2);
  assert(parse(buf, spans, grids));
  assert(grids.size() == 2 && grids[0].offset == 8 && grids[1].offset == 16 + kPatchElements * 2);
  for (size_t size : {size_t(0),size_t(7),size_t(8),buf.size()-1})
    assert(!parse(std::span<const char>(buf).first(size), spans, grids));
  buf.push_back(0);
  assert(!parse(buf, spans, grids));
  buf.pop_back();
  spans[1].rows++;
  assert(!parse(buf, spans, grids));
  spans[1].rows--;
  std::memset(buf.data(), 0xff, 8);
  assert(!parse(buf, spans, grids));
  std::memset(buf.data(), 0, 8);
  assert(!parse(buf, spans, grids));
  std::cout << "native packet tests passed\n";
}
