defmodule EXLA.NxLinAlgDoctestTest do
  use EXLA.Case, async: true

  setup do
    Nx.default_backend(EXLA.Backend)
    # Use full f32 precision for linalg property tests that verify
    # decompositions via matmul reconstruction (e.g. dot(L, L^T) ≈ A).
    # Default precision uses TF32 tensor cores (~1e-3 accuracy) which
    # is insufficient for these tests' tolerances.
    Nx.Defn.default_options(compiler: EXLA, precision: :highest)
    :ok
  end

  @function_clause_error_doctests [
    solve: 2,
    triangular_solve: 3
  ]

  @rounding_error_doctests [
    svd: 2,
    pinv: 2,
    eigh: 2,
    cholesky: 1,
    least_squares: 3,
    determinant: 1,
    matrix_power: 2,
    lu: 1,
    qr: 2
  ]

  @excluded_doctests @function_clause_error_doctests ++
                       @rounding_error_doctests ++
                       [:moduledoc]
  doctest Nx.LinAlg, except: @excluded_doctests
end
