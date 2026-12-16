#pragma once
// H-20: the GPUs the OS reports, with their real memory sizes. WebGPU does not expose VRAM, so the
// renderer matches its adapter (by vendor) against this list to size its VRAM budget.
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

struct GpuAdapterInfo {
  uint32_t vendor_id = 0;  // PCI vendor (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel)
  uint32_t device_id = 0;
  std::string description;
  uint64_t dedicated_video_memory = 0;   // VRAM; ~0 (or a small carve-out) on integrated GPUs
  uint64_t shared_system_memory = 0;     // system RAM the GPU may use
};

/// Hardware adapters (software rasterizers excluded). Empty where the OS query is unavailable.
std::vector<GpuAdapterInfo> enumerate_gpu_adapters();

}  // namespace cnori
