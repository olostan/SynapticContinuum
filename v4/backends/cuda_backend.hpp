#pragma once
// SynapticContinuum V4 — CUDA batch backend factory (sm_86).
// Exported symbol matches Makefile and apps/v4_s0_probe.cpp.

#include "backend_iface.hpp"

#include <memory>

namespace v4 {

std::unique_ptr<IBatchBackend> create_cuda_backend();

}  // namespace v4
