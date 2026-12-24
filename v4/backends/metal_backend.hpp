#pragma once
// SynapticContinuum V4 — Apple Metal (MSL 3.2) backend factory.
// Unified-memory GPU-native batch executor matching IBatchBackend ABI.

#include "backend_iface.hpp"

#include <memory>

namespace v4 {

std::unique_ptr<IBatchBackend> create_metal_backend();

}  // namespace v4
