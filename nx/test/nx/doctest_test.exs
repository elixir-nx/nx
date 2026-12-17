defmodule Nx.DoctestTest do
  use ExUnit.Case, async: true

  import Nx, only: [sigil_VEC: 2]
  import Nx.Testing

  doctest Nx

  # Parser and tolerant-comparison self-check on BinaryBackend.
  # Same function list that EXLA excludes from exact doctest due to
  # floating-point rounding in transcendental ops.
  @rounding [
    asin: 1,
    atan: 1,
    tan: 1,
    acos: 1,
    cosh: 1,
    erfc: 1,
    sinh: 1,
    atanh: 1,
    asinh: 1,
    logsumexp: 2,
    exp: 1,
    expm1: 1,
    rsqrt: 1,
    acosh: 1,
    cbrt: 1,
    covariance: 3,
    log10: 1,
    atan2: 2,
    phase: 1,
    standard_deviation: 2,
    variance: 2,
    weighted_mean: 3
    # erf_inv: 1 excluded: NX-0056 not yet merged; Complex.erf_inv/1 reference
    # has ~4.6e-8 max error so numeric comparison would still fail.
  ]

  numeric_doctest(Nx, only: @rounding)
end
