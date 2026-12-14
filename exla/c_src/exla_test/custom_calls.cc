// Test-only shared library: registers an alias FFI name that reuses the
// existing qr_cpu_custom_call_f32 handler symbol from libxla_extension.so,
// and on CUDA a handler whose computation fails on the device.
#ifndef EXLA_PROD

#include "xla/ffi/api/ffi.h"
#include "xla/ffi/ffi_api.h"

namespace ffi = xla::ffi;

extern "C" XLA_FFI_Error *qr_cpu_custom_call_f32(XLA_FFI_CallFrame *call_frame);

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "qr_cpu_custom_call_f32_exla_alias",
                         "Host", qr_cpu_custom_call_f32);

#ifdef CUDA_ENABLED

#include <cuda.h>
#include <dlfcn.h>

// A kernel that writes to address 0. The fault occurs on the device after
// the launch returns, so the computation fails after the run returns.
static const char *kIllegalAddressPtx = R"(
.version 4.2
.target sm_50
.address_size 64
.visible .entry exla_test_illegal_address() {
  .reg .u64 %addr;
  mov.u64 %addr, 0x0;
  st.u64 [%addr], %addr;
  ret;
}
)";

// The driver functions are found at run time, so the plugin also loads on a
// machine that has the CUDA toolkit but no driver.
static ffi::Error IllegalAddress(CUstream stream, ffi::AnyBuffer,
                                 ffi::Result<ffi::AnyBuffer>) {
  void *driver = dlopen("libcuda.so.1", RTLD_NOW);
  auto load_data = reinterpret_cast<decltype(&cuModuleLoadData)>(
      driver ? dlsym(driver, "cuModuleLoadData") : nullptr);
  auto get_function = reinterpret_cast<decltype(&cuModuleGetFunction)>(
      driver ? dlsym(driver, "cuModuleGetFunction") : nullptr);
  auto launch_kernel = reinterpret_cast<decltype(&cuLaunchKernel)>(
      driver ? dlsym(driver, "cuLaunchKernel") : nullptr);

  CUmodule module;
  CUfunction function;
  if (!load_data || !get_function || !launch_kernel ||
      load_data(&module, kIllegalAddressPtx) != CUDA_SUCCESS ||
      get_function(&function, module, "exla_test_illegal_address") !=
          CUDA_SUCCESS ||
      launch_kernel(function, 1, 1, 1, 1, 1, 1, 0, stream, nullptr,
                    nullptr) != CUDA_SUCCESS) {
    return ffi::Error::Internal("cannot launch the illegal address kernel");
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(exla_test_illegal_address, IllegalAddress,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "exla_test_illegal_address",
                         "CUDA", exla_test_illegal_address);

#endif

#endif
