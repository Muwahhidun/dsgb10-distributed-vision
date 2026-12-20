// Adapted from jasonchen18616/dsgb10 v1.6.0-rc.2, engine/server/serve.cpp.
// The socket thread only validates input. Local ViT has its own nonblocking CUDA stream.
#include "server/native_vision.h"
#include "server/vision_data.h"
#include <fstream>
#include <iterator>
#include "common/check.h"
#include "comm/ring.h"
#include "vision/vision.h"
#include "vision/vision_weights.h"
#include <exception>
#include <memory>

namespace native_vision {
namespace {
static_assert(kPatchElements == dsv::kPatchDim && fe::kImageDim == dsv::kOutDim);
struct Tower {
  dsv::VisionEncoder encoder;
  cudaStream_t stream{};
  __nv_bfloat16 *input{}, *output{};
  char* scratch{};
  Identity identity{};
  Tower(const char* manifest, int rank, bool distributed) {
    auto weights = dsw::VisionWeights::load(manifest);
    if (distributed) {
      std::ifstream file(manifest, std::ios::binary);
      const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      if (text.empty() || file.bad()) die("native vision: cannot read manifest");
      identity.manifest = fe::sha256(text.data(), text.size());
      identity.data = fe::sha256(weights.data(), weights.data_bytes());
      constexpr char hex[] = "0123456789abcdef";
      std::string hash;
      for (uint8_t b : identity.data) {
        hash += hex[b >> 4];
        hash += hex[b & 15];
      }
      if (hash != weights.data_sha256()) die("native vision: weight checksum mismatch");
      CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&scratch), kWorkspaceBytes, cudaHostAllocMapped));
    }
    dsv::Config cfg;
    cfg.max_patches = kMaxPatches;
    cfg.max_aligner_rows = fe::kMaxImageRows;
    std::string err;
    if (!encoder.init(cfg, weights, &err)) die("native vision init: %s", err.c_str());
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&input, kMaxPatches * kPatchElements * sizeof(*input)));
    CUDA_CHECK(cudaMalloc(&output, size_t(fe::kMaxImageRows) * fe::kImageDim * sizeof(*output)));
    std::printf("native vision: loaded %zu tensors on rank %d\n", weights.size(), rank);
  }
  ~Tower() {
    if (scratch) cudaFreeHost(scratch);
    cudaFree(output);
    cudaFree(input);
    cudaStreamDestroy(stream);
  }
};
std::unique_ptr<Tower> tower;
}  // namespace

Identity init(const char* manifest, int rank, bool distributed) {
  try {
    tower = std::make_unique<Tower>(manifest, rank, distributed);
    return tower->identity;
  } catch (const std::exception& e) {
    die("native vision weights: %s", e.what());
  }
}

Workspace workspace() {
  if (!tower || !tower->scratch) die("native vision: distributed workspace unavailable");
  return {tower->scratch, reinterpret_cast<uint16_t*>(tower->scratch + kInputBytes)};
}

bool enabled() { return tower != nullptr; }

void encode(const Grid& grid, const void* patches, uint32_t rows, uint16_t* out) {
  if (!tower || dsv::VisionEncoder::layout(grid.h, grid.w).rows != int(rows))
    die("native vision: inconsistent validated geometry");
  auto& v = *tower;
  const size_t bytes = size_t(grid.h) * grid.w * kPatchElements * sizeof(*v.input);
  CUDA_CHECK(cudaMemcpyAsync(v.input, patches, bytes, cudaMemcpyHostToDevice, v.stream));
  std::string err;
  if (!v.encoder.encode_patches(v.input, grid.h, grid.w, v.output, v.stream, &err)) {
    cudaStreamSynchronize(v.stream);
    die("native vision encode: %s", err.c_str());
  }
  CUDA_CHECK(cudaMemcpyAsync(out, v.output, size_t(rows) * fe::kImageDim * sizeof(*v.output),
                            cudaMemcpyDeviceToHost, v.stream));
  CUDA_CHECK(cudaStreamSynchronize(v.stream));
}
void encode_sp4(const comm::DevChannel& channel, const Grid& grid, const void* patches,
                uint32_t rows, uint16_t* out) noexcept {
  static_assert(kMaxPatches % 4 == 0 && kMaxPatches * kPatchBytes % 16 == 0);
  if (!tower || !tower->scratch || !valid_grid(grid.h, grid.w, rows) ||
      (!channel.rank && (!patches || !out)))
    die("native vision: invalid SP4 command");
  auto& v = *tower;
  if (!channel.rank)
    CUDA_CHECK(cudaMemcpyAsync(v.input, patches, size_t(grid.h) * grid.w * kPatchBytes,
                               cudaMemcpyHostToDevice, v.stream));
  std::string err;
  if (!v.encoder.encode_sp4(v.input, grid.h, grid.w, v.output, channel, v.stream, &err))
    die("native vision: SP4 rank %d: %s", channel.rank, err.c_str());
  if (!channel.rank)
    CUDA_CHECK(cudaMemcpyAsync(out, v.output, size_t(rows) * kRowBytes, cudaMemcpyDeviceToHost, v.stream));
  CUDA_CHECK(cudaStreamSynchronize(v.stream));
}
}  // namespace native_vision
