// Tiny C shim wrapping NVIDIA CUDA Toolkit's header-only NVTX3 API.
//
// When Nsight Systems (`nsys profile --trace=cuda,nvtx`) or Nsight Compute
// launches FERRUM, the profiler sets `NVTX_INJECTION64_PATH` and NVTX3 lazily
// binds to the profiler's collector on the first call. When no profiler is
// attached, every call is a single cached null-pointer branch (sub-nanosecond).

#include <nvtx3/nvToolsExt.h>

void ferrum_nvtx_range_push(const char* name) {
    nvtxRangePushA(name);
}

void ferrum_nvtx_range_pop(void) {
    nvtxRangePop();
}

void ferrum_nvtx_mark(const char* name) {
    nvtxMarkA(name);
}
