defmodule Nx.NumericDoctestTest do
  use ExUnit.Case, async: true

  import Nx, only: [sigil_VEC: 2]
  import Nx.Testing

  # Self-check on BinaryBackend: every example in the rounding list that EXLA
  # excludes should pass exactly on BinaryBackend, and also exercises the parser
  # for each printed tensor format those functions produce.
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
    # erf_inv: 1 excluded: NX-0056 not yet merged; doctest reference values
    # come from Complex.erf_inv/1 which has ~4.6e-8 max error; will be added
    # once the fix lands.
  ]

  numeric_doctest Nx, only: @rounding
end
