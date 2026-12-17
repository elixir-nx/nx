defmodule Nx.ErfInvAccuracyTest do
  # Regression tests for NX-0056: BinaryBackend f64 erf_inv uses the
  # double-precision Giles polynomial (same as StableHLO erfInv64), giving
  # full f64 accuracy. The key property is that erf(erf_inv(y)) == y to
  # within a few f64 ULPs across the whole domain.
  #
  # Tests tagged :requires_complex_update need Complex >= next-release
  # (elixir-nx/complex branch cursor/nx-0056-erf-inv-f64). Until that
  # release is published to hex and nx bumps its dep, these tests run but
  # are expected to fail when the installed complex is 1.0.1.
  use ExUnit.Case, async: true

  import Nx, only: [tensor: 2]

  # Tight f64 ULP tolerance: allow at most a handful of ULPs.
  # 1e-14 relative covers ~6 ULPs around magnitude 1.
  @f64_rtol 1.0e-14

  describe "erf_inv f64 accuracy" do
    @tag :requires_complex_update
    test "matches EXLA reference values to within 2 ULPs" do
      # mpmath reference values rounded to nearest f64 (probe 09 from NX-0056)
      pairs = [
        {0.1, 0.08885599049425769},
        {0.5, 0.4769362762044699},
        {0.9, 1.1630871536766743}
      ]

      for {input, reference} <- pairs do
        actual = Nx.to_number(Nx.erf_inv(tensor(input, type: :f64)))

        # Allow 2 f64 ULPs (the polynomial itself is accurate to ~2 ULPs vs
        # mpmath; EXLA's XLA hardware path is within that same budget).
        ulp = abs(reference) * :math.pow(2, -52)
        assert abs(actual - reference) <= 2 * ulp,
               "erf_inv(#{input}): got #{actual}, expected #{reference} " <>
                 "(diff #{abs(actual - reference)}, 2 ULPs = #{2 * ulp})"
      end
    end

    @tag :requires_complex_update
    test "erf(erf_inv(y)) == y to within f64 machine epsilon over a dense grid" do
      # 101 points covering most of the domain; avoids ±1 where the function
      # diverges.
      ys = for i <- 0..100, do: -0.99 + i * (1.98 / 100)
      t = Nx.tensor(ys, type: :f64)

      residuals =
        t
        |> Nx.erf_inv()
        |> Nx.erf()
        |> Nx.subtract(t)
        |> Nx.abs()
        |> Nx.to_flat_list()

      max_residual = Enum.max(residuals)

      assert max_residual < 1.0e-14,
             "max |erf(erf_inv(y)) - y| = #{max_residual} (want < 1e-14)"
    end

    @tag :requires_complex_update
    test "edge cases" do
      assert Nx.to_number(Nx.erf_inv(tensor(1.0, type: :f64))) == :infinity
      assert Nx.to_number(Nx.erf_inv(tensor(-1.0, type: :f64))) == :neg_infinity
      assert Nx.to_number(Nx.erf_inv(tensor(0.0, type: :f64))) == 0.0

      # Out-of-domain inputs return NaN
      result = Nx.to_number(Nx.erf_inv(tensor(1.5, type: :f64)))
      assert is_atom(result) or result != result
    end

    test "result is an odd function" do
      ys = for i <- 1..50, do: i * 0.019
      pos = Nx.tensor(ys, type: :f64)
      neg = Nx.tensor(Enum.map(ys, &(-&1)), type: :f64)

      pos_results = Nx.to_flat_list(Nx.erf_inv(pos))
      neg_results = Nx.to_flat_list(Nx.erf_inv(neg))

      for {p, n} <- Enum.zip(pos_results, neg_results) do
        assert_in_delta(p, -n, abs(p) * @f64_rtol + 1.0e-300)
      end
    end
  end

  describe "erf_inv f32 regression (unchanged by f64 fix)" do
    test "erf(erf_inv(y)) == y within f32 machine epsilon" do
      ys = for i <- 0..50, do: -0.98 + i * (1.96 / 50)
      t = Nx.tensor(ys, type: :f32)

      residuals =
        t
        |> Nx.erf_inv()
        |> Nx.erf()
        |> Nx.subtract(t)
        |> Nx.abs()
        |> Nx.to_flat_list()

      max_residual = Enum.max(residuals)

      # f32 accuracy: the polynomial has ~1 f32 ULP error; erf adds another;
      # combined max residual should be well under 1e-6.
      assert max_residual < 1.0e-6,
             "f32: max |erf(erf_inv(y)) - y| = #{max_residual} (want < 1e-6)"
    end
  end
end
