defmodule Nx.TestingTest do
  use ExUnit.Case, async: true

  import Nx.Testing

  doctest Nx.Testing

  # A compiler that runs the Evaluator and returns its results on a backend
  # other than the default one, as a compiler set as the default does.
  defmodule OtherBackendCompiler do
    @behaviour Nx.Defn.Compiler

    @impl true
    defdelegate __to_backend__(opts), to: Nx.Defn.Evaluator

    @impl true
    defdelegate __partitions_options__(opts), to: Nx.Defn.Evaluator

    @impl true
    def __compile__(key, vars, fun, opts) do
      compiled = Nx.Defn.Evaluator.__compile__(key, vars, fun, opts)
      fn args -> compiled.(args) |> Enum.map(&wrap/1) end
    end

    @impl true
    def __jit__(key, vars, fun, args_list, opts) do
      key |> Nx.Defn.Evaluator.__jit__(vars, fun, args_list, opts) |> Enum.map(&wrap/1)
    end

    defp wrap(result), do: Nx.Defn.Composite.traverse(result, &RecordingBackend.wrap/1)
  end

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
    # A function whose gradient is the right one for `sum(x * x)` with the
    # entries reversed, written with `custom_grad`.
    defp reversed_entry(x) do
      out = Nx.sum(Nx.multiply(x, x))

      Nx.Defn.Kernel.custom_grad(out, [x], fn g ->
        [Nx.multiply(Nx.multiply(g, 2), Nx.reverse(x))]
      end)
    end

    # The forward value is `x * x`, but the gradient is that of `x`.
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

    test "passes with order 2" do
      x = Nx.tensor([0.5, -1.5, 0.2], type: :f64)
      assert Nx.Testing.check_grads(&Nx.tanh/1, [x], order: 2) == :ok

      a = Nx.tensor([[1.0, 0.5], [0.3, 2.0]], type: :f64)
      b = Nx.tensor([0.5, -1.5], type: :f64)
      fun = fn a, b -> Nx.sin(Nx.dot(a, b)) end
      assert Nx.Testing.check_grads(fun, [a, b], order: 2) == :ok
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
      assert Nx.Testing.check_grads(&Nx.tanh/1, [x], jit_opts: jit_opts, order: 2) == :ok
    end

    test "passes for an f32 input with explicit tolerances" do
      x = Nx.tensor([0.1, 0.5, 1.2], type: :f32)

      assert Nx.Testing.check_grads(&Nx.sin/1, [x], eps: 1.0e-2, atol: 1.0e-2, rtol: 1.0e-2) ==
               :ok
    end

    test "fails with the wrong entries flagged for a reversed-entry custom gradient" do
      x = Nx.tensor([1.0, 2.0, 3.0], type: :f64)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&reversed_entry/1, [x])
        end

      assert error.message =~ "check_grads failed for arg0"
      assert error.message =~ "compared for each entry of: none (not vectorized)"
      assert error.message =~ "2 of 3 elements differ"
      assert error.message =~ "element       autodiff        finite differences    difference"

      # The middle entry is its own mirror image, so only the outer two differ.
      [first, middle, last] =
        error.message
        |> String.split("\n")
        |> Enum.filter(&String.starts_with?(&1, "    ["))

      assert first =~ "[0]"
      assert first =~ "<-- differs"
      refute middle =~ "<-- differs"
      assert last =~ "<-- differs"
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

    test "fails for a gradient that is wrong only at second order" do
      x = Nx.tensor([0.4, 1.3, -0.8], type: :f64)

      # The gradient is right, but it does not depend on `x` for further
      # differentiation, so the second derivative is zero instead of `2`.
      fun = fn x ->
        out = Nx.sum(Nx.multiply(x, x))

        Nx.Defn.Kernel.custom_grad(out, [x], fn g ->
          [Nx.multiply(Nx.multiply(g, 2), Nx.Defn.Kernel.stop_grad(x))]
        end)
      end

      assert Nx.Testing.check_grads(fun, [x]) == :ok

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(fun, [x], order: 2)
        end

      assert error.message =~ "check_grads failed for arg0 ({:f, 64}, order 2)"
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
      assert error.message =~ "6 of 6 elements differ"
      assert error.message =~ "example=0 [0]"
      assert error.message =~ "example=2 [1]"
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
      assert error.message =~ "3 of 3 elements differ"
    end

    test "skips the per-element comparison above 32 elements" do
      x = Nx.iota({33}, type: :f64) |> Nx.divide(10)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&lost_gradient/1, [x])
        end

      assert error.message =~ "check_grads failed for arg0"
      assert error.message =~ "per-element comparison skipped: arg0 has 33 elements"
      refute error.message =~ "<-- differs"

      # At the limit, the table is shown.
      x = Nx.iota({32}, type: :f64) |> Nx.add(1) |> Nx.divide(10)

      error =
        assert_raise ExUnit.AssertionError, fn ->
          Nx.Testing.check_grads(&lost_gradient/1, [x])
        end

      assert error.message =~ "32 of 32 elements differ"
      refute error.message =~ "per-element comparison skipped"
    end

    test "passes at order 2 when the default compiler returns tensors on another backend" do
      Nx.Defn.default_options(compiler: OtherBackendCompiler)
      x = Nx.tensor([0.5, -1.5, 0.2], type: :f64)

      assert Nx.Testing.check_grads(&Nx.tanh/1, [x], order: 2) == :ok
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

    test "raises for an order below one" do
      x = Nx.tensor([0.1, 0.5], type: :f64)

      assert_raise ArgumentError, ~r/expected :order to be a positive integer/, fn ->
        Nx.Testing.check_grads(&Nx.sin/1, [x], order: 0)
      end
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
end
