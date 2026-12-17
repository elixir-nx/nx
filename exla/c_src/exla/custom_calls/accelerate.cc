#if defined(__APPLE__) && defined(__aarch64__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "xla/ffi/api/ffi.h"
#include "xla/ffi/ffi_api.h"

namespace ffi = xla::ffi;
using Matrix = ffi::BufferR2<ffi::F32>;
using Tensor = ffi::Buffer<ffi::F32>;

static ffi::Error matmul(Tensor a, Matrix b, int64_t axis,
                         ffi::Result<Tensor> out) {
  auto lhs = a.dimensions();
  auto rhs = b.dimensions();
  auto dst = out->dimensions();
  if (axis < 0 || axis > 1 || lhs.size() < 2 || dst.size() != lhs.size())
    return ffi::Error::InvalidArgument("Invalid Accelerate matrix rank or axis");

  int64_t k = rhs[axis], n = rhs[1 - axis];
  if (k <= 0 || n <= 0 || lhs[lhs.size() - 1] != k ||
      dst[dst.size() - 1] != n || k > INT_MAX || n > INT_MAX)
    return ffi::Error::InvalidArgument("Invalid Accelerate matrix dimensions");

  int64_t m = 1;
  for (size_t i = 0; i + 1 < lhs.size(); ++i) {
    if (lhs[i] != dst[i] || lhs[i] <= 0 || lhs[i] > INT_MAX / m)
      return ffi::Error::InvalidArgument("Invalid Accelerate row count");
    m *= lhs[i];
  }

  cblas_sgemm(CblasRowMajor, CblasNoTrans, axis ? CblasTrans : CblasNoTrans,
              m, n, k, 1.0f, a.typed_data(), k, b.typed_data(), rhs[1],
              0.0f, out->typed_data(), n);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(exla_sgemm, matmul,
                              ffi::Ffi::Bind().Arg<Tensor>().Arg<Matrix>()
                                  .Attr<int64_t>("axis").Ret<Tensor>());
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "exla_sgemm", "Host", exla_sgemm);
#endif
