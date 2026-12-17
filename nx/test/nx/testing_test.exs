defmodule Nx.TestingTest do
  use ExUnit.Case, async: true

  import Nx.Testing

  doctest Nx.Testing

  describe "assert_all_close/3" do
    test "passes on bit-identical tensors" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      assert_all_close(a, a)
    end

    test "passes on tensors within tolerance" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      b = Nx.tensor([1.00001, 2.00001, 3.00001])
      assert_all_close(a, b, atol: 1.0e-4)
    end

    test "passes on bit-identical vectorized tensors" do
      a = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      assert_all_close(a, b)
    end

    test "passes on vectorized tensors within tolerance" do
      a = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.00001, 2.00001]) |> Nx.vectorize(:foo)
      assert_all_close(a, b, atol: 1.0e-4)
    end

    test "error message includes max absolute difference" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      b = Nx.tensor([1.0, 2.5, 3.0])

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_all_close(a, b, atol: 1.0e-4)
        end

      assert error.message =~ "max absolute difference"
      assert error.message =~ "0.5"
    end

    test "error message includes max-diff diagnostic for vectorized tensors" do
      # Exercises the case where both tensors have matching structure but
      # differ in values by more than the tolerance — the diagnostic should
      # include the max absolute difference so failures are still readable
      # even when the inspect output truncates to look identical.
      a = Nx.tensor([1.0, 2.0], type: :f32) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.0, 2.0001], type: :f32) |> Nx.vectorize(:foo)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_all_close(a, b, atol: 0.0, rtol: 0.0)
        end

      assert error.message == """
             Tensors differ by more than the tolerance

             atol: 0.0, rtol: 0.0
             max absolute difference: 9.989738464355469e-5
             max relative difference: 4.994619666831568e-5

             left:

             #{inspect(a)}

             right:

             #{inspect(b)}
             """
    end

    test "error message shows a clear diagnostic for mismatched vec axes" do
      a = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:bar)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_all_close(a, b)
        end

      assert error.message == """
             Vectorized axes mismatch

             left axes:  [foo: 2]
             right axes: [bar: 2]
             """
    end
  end

  describe "assert_equal/2" do
    test "passes on bit-identical tensors" do
      a = Nx.tensor([1, 2, 3])
      assert_equal(a, a)
    end

    test "passes on bit-identical vectorized tensors" do
      a = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      assert_equal(a, b)
    end

    test "error message includes max absolute difference" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      b = Nx.tensor([1.0, 2.5, 3.0])

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_equal(a, b)
        end

      assert error.message == """
             Tensor assertion failed.

             left:

             #{inspect(a)}

             right:

             #{inspect(b)}
             """
    end

    test "error message shows a clear diagnostic for mismatched vec axes" do
      a = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:foo)
      b = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:bar)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_equal(a, b)
        end

      assert error.message == """
             Vectorized axes mismatch

             left axes:  [foo: 2]
             right axes: [bar: 2]
             """
    end

    test "handles NaN equality correctly" do
      a = Nx.tensor([:nan, 2.0, :nan])
      assert_equal(a, a)
    end

    test "accepts a raw scalar against a scalar tensor" do
      assert_equal(Nx.tensor(11), 11)
      assert_equal(Nx.tensor(1.5), 1.5)
    end

    test "accepts a raw scalar broadcast against a non-scalar tensor" do
      # Matches the old Nx.equal broadcasting semantics that existing
      # test suites (e.g. EXLA expr_test) rely on. `assert_equal(t, 1)`
      # means "every element of t equals 1", not "t has shape {}".
      assert_equal(Nx.tensor([1, 1, 1]), 1)
      assert_equal(Nx.tensor([[1, 1], [1, 1]]), 1)
    end

    test "rejects a scalar broadcast when values don't match" do
      a = Nx.tensor([1, 1, 2])

      assert_raise ExUnit.AssertionError, fn ->
        assert_equal(a, 1)
      end
    end

    test "rejects a genuine shape mismatch between two non-scalar tensors" do
      # The sharding test bug: result had shape {4,1} but expectation was
      # {4,2}. Old code silently broadcast; we now reject.
      a = Nx.tensor([[100], [102], [104], [106]])
      b = Nx.tensor([[100, 100], [102, 102], [104, 104], [106, 106]])

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_equal(a, b)
        end

      assert error.message == """
             Shape mismatch

             left shape:  {4, 1}
             right shape: {4, 2}
             """
    end
  end

  describe "check_grads/3" do
    # The gradient of `sum(x * x)` with its entries in reverse order.
    defp reversed_entry(x) do
      out = Nx.sum(Nx.multiply(x, x))

      Nx.Defn.Kernel.custom_grad(out, [x], fn g ->
        [Nx.multiply(Nx.multiply(g, 2), Nx.reverse(x))]
      end)
    end

    # The value is `x * x`. The gradient is the one of `x`.
    defp lost_gradient(x), do: Nx.add(Nx.Defn.Kernel.stop_grad(Nx.multiply(x, x)), x)

    test "passes for an elementwise function" do
      x = Nx.tensor([0.1, 0.5, 1.2], type: :f64)
      assert Nx.Testing.check_grads(&Nx.sin/1, [x]) == :ok

      assert Nx.Testing.check_grads(&Nx.exp/1, [Nx.tensor([[0.2, -0.4], [0.9, 1.5]], type: :f64)]) ==
               :ok
    end

    test "passes for a reduction" do
      x = Nx.tensor([[0.1, 0.5, 1.2], [-0.7, 0.3, 2.0]], type: :f64)
      assert Nx.Testing.check_grads(fn x -> Nx.sum(Nx.sin(x), axes: [1]) end, [x]) == :ok
      assert Nx.Testing.check_grads(&Nx.reduce_max/1, [x]) == :ok
    end

    test "passes for dot with two arguments" do
      a = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f64)
      b = Nx.tensor([0.5, -1.5], type: :f64)
      assert Nx.Testing.check_grads(&Nx.dot/2, [a, b]) == :ok
    end

    test "passes for a vectorized input" do
      x = Nx.tensor([[0.1, 0.5], [1.2, -0.3], [0.7, 0.9]], type: :f64)
      x = Nx.vectorize(x, :example)

      assert Nx.Testing.check_grads(fn x -> Nx.multiply(Nx.sin(x), x) end, [x]) == :ok
      assert Nx.Testing.check_grads(fn x -> Nx.sum(Nx.pow(x, 3)) end, [x]) == :ok
    end

    test "passes for an unvectorized parameter with vectorized captured data" do
      param = Nx.tensor([0.5, -0.2, 1.1], type: :f64)

      data =
        Nx.tensor([[1.0, 2.0, 3.0], [0.4, -1.0, 0.6], [2.0, 0.1, -0.5], [0.3, 0.8, 1.5]],
          type: :f64
        )
        |> Nx.vectorize(:example)

      assert Nx.Testing.check_grads(fn p -> Nx.dot(data, p) end, [param]) == :ok
      assert Nx.Testing.check_grads(fn p -> Nx.sin(Nx.multiply(p, data)) end, [param]) == :ok
    end

    test "passes for a tuple argument" do
      x = Nx.tensor([0.3, 0.7], type: :f64)
      y = Nx.tensor([1.1, -0.4], type: :f64)
      fun = fn {a, b} -> Nx.multiply(a, Nx.exp(b)) end
      assert Nx.Testing.check_grads(fun, [{x, y}]) == :ok
    end

    test "passes for a map argument" do
      params = %{
        weight: Nx.tensor([[0.3, 0.7], [1.0, -0.5]], type: :f64),
        bias: Nx.tensor([0.1, -0.2], type: :f64)
      }

      fun = fn %{weight: weight, bias: bias} ->
        Nx.tanh(Nx.add(Nx.dot(weight, Nx.tensor([1.0, 2.0], type: :f64)), bias))
      end

      assert Nx.Testing.check_grads(fun, [params]) == :ok
    end

    test "passes with explicit jit options" do
      x = Nx.tensor([0.1, 0.5, 1.2], type: :f64)
      jit_opts = [compiler: Nx.Defn.Evaluator]

      assert Nx.Testing.check_grads(&Nx.sin/1, [x], jit_opts: jit_opts) == :ok
      assert Nx.Testing.check_grads(&Nx.tanh/1, [x], jit_opts: jit_opts) == :ok
    end

    test "passes for an f32 input with explicit tolerances" do
      x = Nx.tensor([0.1, 0.5, 1.2], type: :f32)

      assert Nx.Testing.check_grads(&Nx.sin/1, [x], eps: 1.0e-2, atol: 1.0e-2, rtol: 1.0e-2) ==
               :ok
    end

    test "fails with the wrong entries listed for a reversed-entry custom gradient" do
      x = Nx.tensor([1.0, 2.0, 3.0], type: :f64)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&reversed_entry/1, [x])
        end

      assert error.message =~ "check_grads failed for arg0 ({:f, 64}): the reverse-mode gradient"

      assert error.message =~
               "differ at 2 of 3 entries of the Jacobian (largest difference 4.0000e+00)"

      assert error.message =~ "compared for each entry of: none (not vectorized)"
      assert error.message =~ "output  input  autodiff    finite differences  difference"
      refute error.message =~ "more"

      rows =
        error.message
        |> String.split("\n")
        |> Enum.filter(&String.starts_with?(&1, "    []"))
        |> Enum.sort()

      assert [first, last] = rows
      assert first =~ ~r/^    \[\]      \[0\]    6\.0000e\+00  2\.0000e\+00 /
      assert last =~ ~r/^    \[\]      \[2\]    2\.0000e\+00  6\.0000e\+00 /
    end

    test "finds a gradient that is wrong by 1% in one entry of a 4x4 input" do
      x = Nx.iota({4, 4}, type: :f64) |> Nx.divide(10) |> Nx.add(0.5)

      fun = fn x ->
        out = Nx.sum(Nx.multiply(x, x))
        scale = Nx.select(Nx.equal(Nx.iota({4, 4}), 6), 1.01, 1.0)

        Nx.Defn.Kernel.custom_grad(out, [x], fn g ->
          [Nx.multiply(Nx.multiply(Nx.multiply(g, 2), x), scale)]
        end)
      end

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(fun, [x])
        end

      assert error.message =~ "differ at 1 of 16 entries of the Jacobian"
      assert error.message =~ ~r/\n    \[\]      \[1, 2\]  /
    end

    test "names the second argument when only its gradient is wrong" do
      a = Nx.tensor([0.3, 0.8], type: :f64)
      b = Nx.tensor([1.5, -0.4], type: :f64)

      fun = fn a, b -> Nx.add(Nx.multiply(a, b), lost_gradient(b)) end

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(fun, [a, b])
        end

      assert error.message =~ "check_grads failed for arg1"
      refute error.message =~ "arg0"
    end

    test "names the leaf of a container argument" do
      params = %{x: Nx.tensor([0.3, 0.8], type: :f64), y: Nx.tensor([1.5, -0.4], type: :f64)}
      fun = fn %{x: x, y: y} -> Nx.add(Nx.sin(x), lost_gradient(y)) end

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(fun, [params])
        end

      assert error.message =~ "check_grads failed for arg0.key(:y)"
      refute error.message =~ "arg0.key(:x)"
    end

    test "fails for a vectorized input and shows the vectorized axis" do
      x = Nx.tensor([[0.5, 1.5], [-0.3, 0.8], [1.1, 0.2]], type: :f64)
      x = Nx.vectorize(x, :example)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&lost_gradient/1, [x])
        end

      assert error.message =~ "check_grads failed for arg0"
      assert error.message =~ "compared for each entry of: :example"
      assert error.message =~ "differ at 6 of 12 entries of the Jacobian"
      assert error.message =~ ~r/\n    example=0  \[0\]     \[0\]  /
      assert error.message =~ ~r/\n    example=1  \[1\]     \[1\]  /
      assert error.message =~ ~r/\n    example=2  \[0\]     \[0\]  /
    end

    test "fails for an unvectorized parameter with vectorized data and shows the summed axes" do
      param = Nx.tensor([0.5, -0.2, 1.1], type: :f64)

      data =
        Nx.tensor([[1.0, 2.0, 3.0], [0.4, -1.0, 0.6], [2.0, 0.1, -0.5], [0.3, 0.8, 1.5]],
          type: :f64
        )
        |> Nx.vectorize(:example)

      fun = fn p -> Nx.add(Nx.Defn.Kernel.stop_grad(Nx.multiply(p, data)), p) end

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(fun, [param])
        end

      assert error.message =~ "check_grads failed for arg0"
      assert error.message =~ "compared for each entry of: none (not vectorized)"
      assert error.message =~ "finite differences summed over: :example"
      assert error.message =~ "differ at 3 of 9 entries of the Jacobian"
      assert error.message =~ "Nx.broadcast_vectors/2"
    end

    test "lists at most 10 entries and counts the rest" do
      x = Nx.iota({12}, type: :f64) |> Nx.add(1) |> Nx.divide(10)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&lost_gradient/1, [x])
        end

      assert error.message =~ "differ at 12 of 144 entries of the Jacobian"
      assert error.message =~ "\n    ... and 2 more"

      rows =
        error.message
        |> String.split("\n")
        |> Enum.filter(&String.starts_with?(&1, "    ["))

      assert length(rows) == 10
    end

    test "raises for an unknown option" do
      x = Nx.tensor([0.1, 0.5], type: :f64)

      assert_raise ArgumentError, ~r/unknown keys \[:order\]/, fn ->
        Nx.Testing.check_grads(&Nx.sin/1, [x], order: 2)
      end
    end

    test "raises for an f32 input without tolerances" do
      x = Nx.tensor([0.1, 0.5], type: :f32)

      error =
        assert_raise ArgumentError, fn -> Nx.Testing.check_grads(&Nx.sin/1, [x]) end

      assert error.message =~ "arg0 has type {:f, 32}"
      assert error.message =~ ":eps, :atol and :rtol"

      error =
        assert_raise ArgumentError, fn ->
          Nx.Testing.check_grads(&Nx.sin/1, [x], eps: 1.0e-2)
        end

      assert error.message =~ "missing: :atol, :rtol"
    end

    test "raises for an integer input" do
      x = Nx.tensor([1, 2, 3])

      error =
        assert_raise ArgumentError, fn ->
          Nx.Testing.check_grads(&Nx.multiply(&1, 2), [x],
            eps: 1.0e-2,
            atol: 1.0e-2,
            rtol: 1.0e-2
          )
        end

      assert error.message =~ "only floating point inputs"
      assert error.message =~ "arg0"
    end

    test "raises for a container output" do
      x = Nx.tensor([0.1, 0.5], type: :f64)

      error =
        assert_raise ArgumentError, fn ->
          Nx.Testing.check_grads(fn x -> {Nx.sin(x), Nx.cos(x)} end, [x])
        end

      assert error.message =~ "needs a function that returns a tensor"
    end
  end

  describe "assert_all_close/3 with scalar arguments" do
    test "accepts a raw scalar against a scalar tensor" do
      assert_all_close(Nx.tensor(1.5), 1.5)
    end

    test "accepts a raw scalar broadcast against a non-scalar tensor" do
      assert_all_close(Nx.tensor([1.0, 1.0001, 0.9999]), 1.0, atol: 1.0e-3)
    end

    test "rejects a genuine shape mismatch" do
      a = Nx.tensor([[1.0], [2.0]])
      b = Nx.tensor([[1.0, 1.0], [2.0, 2.0]])

      error =
        assert_raise ExUnit.AssertionError, fn ->
          assert_all_close(a, b)
        end

      assert error.message == """
             Shape mismatch

             left shape:  {2, 1}
             right shape: {2, 2}
             """
    end
  end

  describe "parse_inspected!/1" do
    test "scalar f32 tensor" do
      result = parse_inspected!("#Nx.Tensor<\n  f32\n  3.14\n>")
      assert result.type == {:f, 32}
      assert result.shape == {}
      assert result.names == []
      assert result.vectorized_axes == []
      assert_all_close(result, Nx.tensor(3.14, type: :f32))
    end

    test "scalar s32 integer tensor" do
      result = parse_inspected!("#Nx.Tensor<\n  s32\n  42\n>")
      assert result.type == {:s, 32}
      assert result.shape == {}
      assert_equal(result, Nx.tensor(42, type: :s32))
    end

    test "1D f32 vector with named axis" do
      result = parse_inspected!("#Nx.Tensor<\n  f32[x: 3]\n  [1.0, 2.0, 3.0]\n>")
      assert result.type == {:f, 32}
      assert result.shape == {3}
      assert result.names == [:x]
      assert Nx.to_flat_list(result) == [1.0, 2.0, 3.0]
    end

    test "1D u8 vector without names" do
      result = parse_inspected!("#Nx.Tensor<\n  u8[3]\n  [1, 0, 1]\n>")
      assert result.type == {:u, 8}
      assert result.shape == {3}
      assert result.names == [nil]
      assert Nx.to_flat_list(result) == [1, 0, 1]
    end

    test "2D f64 matrix" do
      text = "#Nx.Tensor<\n  f64[2][2]\n  [\n    [1.0, 2.0],\n    [3.0, 4.0]\n  ]\n>"
      result = parse_inspected!(text)
      assert result.type == {:f, 64}
      assert result.shape == {2, 2}
      assert Nx.to_flat_list(result) == [1.0, 2.0, 3.0, 4.0]
    end

    test "vectorized f32 tensor" do
      text =
        "#Nx.Tensor<\n  vectorized[x: 3]\n  f32[1]\n  [\n    [2.3132617],\n    [4.3132615],\n    [6.3132615]\n  ]\n>"

      result = parse_inspected!(text)
      assert result.type == {:f, 32}
      assert result.shape == {1}
      assert result.vectorized_axes == [x: 3]
    end

    test "tensor with NaN, Inf, -Inf" do
      text = "#Nx.Tensor<\n  f32[3]\n  [NaN, Inf, -Inf]\n>"
      result = parse_inspected!(text)
      assert result.type == {:f, 32}
      assert result.shape == {3}
      expected = Nx.tensor([:nan, :infinity, :neg_infinity], type: :f32)
      # NaN != NaN by IEEE, so use all_close with equal_nan: true
      assert Nx.all_close(result, expected, equal_nan: true) |> Nx.to_number() == 1
    end

    test "c64 complex tensor" do
      text = "#Nx.Tensor<\n  c64[2]\n  [1.0+2.0i, -0.5-1.5i]\n>"
      result = parse_inspected!(text)
      assert result.type == {:c, 64}
      assert result.shape == {2}
      [a, b] = Nx.to_flat_list(result)
      assert Complex.real(a) == 1.0
      assert Complex.imag(a) == 2.0
      assert Complex.real(b) == -0.5
      assert Complex.imag(b) == -1.5
    end

    test "skips backend signature lines" do
      text = "#Nx.Tensor<\n  f32[2]\n  SomeBackend<device:0, 1.2.3>\n  [1.0, 2.0]\n>"
      result = parse_inspected!(text)
      assert result.type == {:f, 32}
      assert result.shape == {2}
      assert Nx.to_flat_list(result) == [1.0, 2.0]
    end

    test "ignores [donatable] on the type line" do
      text = "#Nx.Tensor<\n  f32[2] [donatable]\n  [1.0, 2.0]\n>"
      result = parse_inspected!(text)
      assert result.type == {:f, 32}
      assert result.shape == {2}
      assert Nx.to_flat_list(result) == [1.0, 2.0]
    end

    test "raises for non-tensor string" do
      assert_raise ArgumentError, ~r/expected a string starting with "#Nx.Tensor<"/, fn ->
        parse_inspected!("not a tensor")
      end
    end

    test "returns a BinaryBackend tensor" do
      result = parse_inspected!("#Nx.Tensor<\n  f32\n  1.0\n>")
      assert result.data.__struct__ == Nx.BinaryBackend
    end
  end

  describe "__numeric_check__/3 for tensor comparison" do
    test "passes when actual matches expected within ULP tolerance" do
      actual = Nx.tensor(1.0000001, type: :f32)
      expected_text = "#Nx.Tensor<\n  f32\n  1.0\n>"
      # 1.0000001 rounds to 1.0 in f32, so it's within tolerance
      Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
    end

    test "fails when actual exceeds ULP tolerance" do
      actual = Nx.tensor(2.0, type: :f32)
      expected_text = "#Nx.Tensor<\n  f32\n  1.0\n>"

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
        end

      assert error.message =~ "Tensor values differ"
    end

    test "fails on type mismatch" do
      actual = Nx.tensor(1.0, type: :f64)
      expected_text = "#Nx.Tensor<\n  f32\n  1.0\n>"

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
        end

      assert error.message =~ "structure mismatch"
    end

    test "fails on shape mismatch" do
      actual = Nx.tensor([1.0, 2.0], type: :f32)
      expected_text = "#Nx.Tensor<\n  f32\n  1.0\n>"

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
        end

      assert error.message =~ "structure mismatch"
    end

    test "passes for exact integer match" do
      actual = Nx.tensor([1, 2, 3], type: :s32)
      expected_text = "#Nx.Tensor<\n  s32[3]\n  [1, 2, 3]\n>"
      Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
    end

    test "fails for wrong integer value" do
      actual = Nx.tensor([1, 2, 4], type: :s32)
      expected_text = "#Nx.Tensor<\n  s32[3]\n  [1, 2, 3]\n>"

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
        end

      assert error.message =~ "Integer tensor values differ"
    end

    test "passes for NaN == NaN" do
      actual = Nx.tensor([:nan], type: :f32)
      expected_text = "#Nx.Tensor<\n  f32[1]\n  [NaN]\n>"
      Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
    end

    test "uses backend_copy so the original tensor is preserved" do
      actual = Nx.tensor([1.0, 2.0], type: :f32)
      expected_text = "#Nx.Tensor<\n  f32[2]\n  [1.0, 2.0]\n>"
      Nx.Testing.__numeric_check__(actual, expected_text, ulps: 4)
      # original tensor still usable after check
      assert Nx.to_flat_list(actual) == [1.0, 2.0]
    end
  end

  describe "__numeric_check__/3 for non-tensor outputs" do
    test "passes for matching plain value" do
      Nx.Testing.__numeric_check__({1, 2}, "{1, 2}", ulps: 4)
    end

    test "fails for mismatching plain value" do
      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(:ok, ":error", ulps: 4)
        end

      assert error.message =~ "Value mismatch"
    end

    test "passes for matching inspect string starting with #" do
      # PIDs inspect as "#PID<...>" which triggers the inspect-string path
      pid = self()
      Nx.Testing.__numeric_check__(pid, inspect(pid), ulps: 4)
    end

    test "fails for mismatching inspect string starting with #" do
      pid1 = self()
      pid2 = spawn(fn -> :ok end)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.__numeric_check__(pid1, inspect(pid2), ulps: 4)
        end

      assert error.message =~ "Inspect output mismatch"
    end
  end

  describe "numeric_doctest/2 macro" do
    test "doctest for Nx.Testing itself compiles and runs" do
      # The doctest call at the top of this file covers parse_inspected!/1 examples.
      assert true
    end

    test "raises at compile time when :except is given" do
      assert_raise ArgumentError, ~r/does not support :except/, fn ->
        Code.eval_string("""
        import Nx.Testing
        numeric_doctest Nx, except: [asin: 1], only: [atan: 1]
        """)
      end
    end

    test "raises at compile time when :only is missing" do
      assert_raise ArgumentError, ~r/requires :only/, fn ->
        Code.eval_string("""
        import Nx.Testing
        numeric_doctest Nx
        """)
      end
    end

    test "raises at compile time when :only is missing even with other opts" do
      assert_raise ArgumentError, ~r/requires :only/, fn ->
        Code.eval_string("""
        import Nx.Testing
        numeric_doctest Nx, ulps: 8
        """)
      end
    end

    test "__extract_numeric_doctests__ respects per-entry ulps override" do
      # A 3-tuple entry like {:asin, 1, ulps: 8} overrides the macro-level ulps.
      # We verify by calling __extract_numeric_doctests__ directly and checking
      # that the generated body includes the per-function ulps value.
      result = Nx.Testing.__extract_numeric_doctests__(Nx, only: [{:asin, 1, ulps: 8}], ulps: 4)

      # asin/1 has 2 example groups, so we get 2 test name/body pairs
      assert length(result) == 2

      # The generated body should contain the value 8 (overridden ulps),
      # not 4 (the macro-level default).
      {_name, body_ast} = hd(result)
      body_str = Macro.to_string(body_ast)
      assert body_str =~ "ulps: 8"
      refute body_str =~ "ulps: 4"
    end

    test "__extract_numeric_doctests__ uses macro-level ulps when no per-entry override" do
      result = Nx.Testing.__extract_numeric_doctests__(Nx, only: [asin: 1], ulps: 7)
      {_name, body_ast} = hd(result)
      body_str = Macro.to_string(body_ast)
      assert body_str =~ "ulps: 7"
    end

    test "__extract_numeric_doctests__ handles mixed 2-tuple and 3-tuple only: entries" do
      result =
        Nx.Testing.__extract_numeric_doctests__(
          Nx,
          only: [{:asin, 1}, {:atan, 1, ulps: 16}],
          ulps: 4
        )

      # asin has 2 groups, atan has 2 groups → 4 total
      assert length(result) == 4

      asin_bodies = result |> Enum.filter(fn {n, _} -> n =~ "asin" end)
      atan_bodies = result |> Enum.filter(fn {n, _} -> n =~ "atan" end)

      {_n, asin_body} = hd(asin_bodies)
      assert Macro.to_string(asin_body) =~ "ulps: 4"

      {_n, atan_body} = hd(atan_bodies)
      assert Macro.to_string(atan_body) =~ "ulps: 16"
    end
  end
end
