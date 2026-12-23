defmodule Torchx.NxDoctestTest do
  @moduledoc """
  Import Nx' doctest and run them on the Torchx backend.

  Many tests are excluded for the reasons below, coverage
  for the excluded tests can be found on Torchx.NxTest.

  `Nx.fft2/2`, `Nx.ifft2/2`, `Nx.rfft/2`, and `Nx.irfft/2` are implemented via `Nx.block/4`.
  Doctest expectations are written for `Nx.BinaryBackend` string `inspect/1` output;
  LibTorch can produce signed zeros so complex `inspect` differs.
  Those doctests are excluded here; see `Torchx.NxBlockTest` for numerical checks.
  """

  use ExUnit.Case, async: true

  setup do
    Nx.default_backend(Torchx.Backend)
    :ok
  end

  @rounding_error_doctests [
    acos: 1,
    sqrt: 1,
    erfc: 1,
    erf_inv: 1,
    round: 1,
    fft: 2,
    ifft: 2,
    fft2: 2,
    ifft2: 2,
    rfft: 2,
    irfft: 2,
    expm1: 1,
    standard_deviation: 2,
    atan2: 2
  ]

  if Application.compile_env(:torchx, :is_apple_arm64) do
    @os_rounding_error_doctests [sin: 1, erf: 1, tan: 1, asin: 1, atan: 1]
  else
    case :os.type() do
      {:win32, _} -> @os_rounding_error_doctests [expm1: 1, erf: 1, atanh: 1]
      _ -> @os_rounding_error_doctests [sinh: 1]
    end
  end

  @unrelated_doctests [
    default_backend: 1
  ]

  @inherently_unsupported_doctests [
    # as_type - the rules change per type
    as_type: 2,
    # no API available - bit based
    count_leading_zeros: 1,
    population_count: 1,
    # no API available - function based
    map: 3,
    window_reduce: 5,
    reduce: 4
  ]

  doctest Nx,
    except:
      @rounding_error_doctests
      |> Kernel.++(@os_rounding_error_doctests)
      |> Kernel.++(@inherently_unsupported_doctests)
      |> Kernel.++(@unrelated_doctests)
      |> Kernel.++([:moduledoc])
end
