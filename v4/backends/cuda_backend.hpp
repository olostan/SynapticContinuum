#pragma once
// SynapticContinuum V4 — CUDA batch backend factory (sm_86).
// Exported symbol matches Makefile and apps/v4_s0_probe.cpp.

#include "backend_iface.hpp"

#include <memory>
#include <vector>

namespace v4 {

std::unique_ptr<IBatchBackend> create_cuda_backend();

// Takes this process's resource-leased GPU leases for the given CUDA device
// ordinals (docs/GPU_LEASE.md). No-op without the daemon. Returns 0, or the exit
// code to stop with (75 = busy). Backend init() calls this itself and exits on
// failure; call it earlier only to reserve several GPUs at once or to report the
// failure in your own way. A lease lost later ends the process with 76.
int cuda_reserve_gpus(const std::vector<int>& ordinals);

}  // namespace v4
