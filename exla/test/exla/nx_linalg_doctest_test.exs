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

  describe "pinv" do
    test "does not raise for 0 singular values" do
      key = Nx.Random.key(System.unique_integer())

      for {m, n} <- [{3, 4}, {3, 3}, {4, 3}], reduce: key do
        key ->
          # generate u and vt as random orthonormal matrices
          {base_u, key} = Nx.Random.uniform(key, 0, 1, shape: {m, m}, type: :f64)
          {u, _} = Nx.LinAlg.qr(base_u)
          {base_vt, key} = Nx.Random.uniform(key, 0, 1, shape: {n, n}, type: :f64)
          {vt, _} = Nx.LinAlg.qr(base_vt)

          # because min(m, n) is always 3, we can use fixed values here
          # the important thing is that there's at least one zero in the
          # diagonal, to ensure that we're guarding against 0 division
          zeros = Nx.broadcast(0, {m, n})
          s = Nx.put_diagonal(zeros, Nx.f64([1, 4, 0]))
          s_inv = Nx.put_diagonal(Nx.transpose(zeros), Nx.f64([1, 0.25, 0]))

          # construct t with the given singular values
          t = u |> Nx.dot(s) |> Nx.dot(vt)
          pinv = Nx.LinAlg.pinv(t)

          # ensure that the returned pinv is close to what we expect
          assert_all_close(pinv, Nx.transpose(vt) |> Nx.dot(s_inv) |> Nx.dot(Nx.transpose(u)),
            atol: 1.0e-2
          )

          key
      end
    end
  end
end
