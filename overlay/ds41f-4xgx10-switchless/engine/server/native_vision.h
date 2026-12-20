#pragma once
#include "server/vision_packet.h"
#include <array>

namespace comm { struct DevChannel; }

namespace native_vision {
// One tower per rank. An exclusive local encode may run on a joined worker.
// Publication, SP4 and DATA collectives always stay on the serving thread.
struct Workspace;
struct Identity {
  std::array<uint8_t, 32> manifest{}, data{};
  bool operator==(const Identity&) const = default;
};
Identity init(const char* manifest, int rank, bool distributed);
Workspace workspace();
bool enabled();
void encode(const Grid& grid, const void* patches, uint32_t rows, uint16_t* out);
// Every rank enters. Only the leader supplies host patches and receives host rows.
void encode_sp4(const comm::DevChannel& channel, const Grid& grid, const void* patches,
                uint32_t rows, uint16_t* out) noexcept;
}  // namespace native_vision
