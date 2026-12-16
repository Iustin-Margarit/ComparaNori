#include "cnori/gpu_adapters.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <dxgi.h>
#endif

namespace cnori {

#if defined(_WIN32)
namespace {

std::string wide_to_utf8(const wchar_t* w) {
  const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1) return {};
  std::string out(static_cast<size_t>(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
  return out;
}

}  // namespace

std::vector<GpuAdapterInfo> enumerate_gpu_adapters() {
  std::vector<GpuAdapterInfo> out;
  IDXGIFactory1* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) return out;
  for (UINT i = 0; i < 64; ++i) {
    IDXGIAdapter1* adapter = nullptr;
    if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND || !adapter) break;
    DXGI_ADAPTER_DESC1 d{};
    if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      GpuAdapterInfo a;
      a.vendor_id = d.VendorId;
      a.device_id = d.DeviceId;
      a.description = wide_to_utf8(d.Description);
      a.dedicated_video_memory = d.DedicatedVideoMemory;
      a.shared_system_memory = d.SharedSystemMemory;
      out.push_back(std::move(a));
    }
    adapter->Release();
  }
  factory->Release();
  return out;
}
#else
std::vector<GpuAdapterInfo> enumerate_gpu_adapters() { return {}; }
#endif

}  // namespace cnori
