defmodule Nx.TestingTest do
  # Not async: the conformance tests write global configuration.
  use ExUnit.Case, async: false

  import Nx.Testing,
    only: [
      assert_all_close: 2,
      assert_all_close: 3,
      assert_equal: 2,
      conformance: 1,
      conformance: 2,
      conformance_exclude: 1,
      __conformance__: 1
    ]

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

    test "uses the component type's epsilon for both tolerances" do
      for {type, real} <- [f32: :f32, f64: :f64, c64: :f32, c128: :f64] do
        eps = Nx.to_number(Nx.Constants.epsilon(real))
        left = Nx.tensor([2 * eps, 1.0 + 4 * eps], type: type)
        right = Nx.tensor([0.0, 1.0], type: type)

        assert_all_close(left, right, ulps: 2)

        error =
          assert_raise ExUnit.AssertionError, fn -> assert_all_close(left, right, ulps: 1) end

        assert error.message =~ "atol: #{eps}, rtol: #{eps}"
      end
    end

    test "rejects invalid ulps and integer operands" do
      for ulps <- [-1, 1.5, nil, :invalid] do
        assert_raise ArgumentError, ~r/:ulps to be a non-negative integer/, fn ->
          assert_all_close(1.0, 1.0, ulps: ulps)
        end
      end

      for {left, right} <- [{1, 1.0}, {1.0, Nx.tensor(1, type: :u8)}] do
        assert_raise ArgumentError, ~r/:ulps requires floating point or complex tensors/, fn ->
          assert_all_close(left, right, ulps: 1)
        end
      end
    end

    test "rejects ulps together with absolute or relative tolerance" do
      for opts <- [[ulps: 0, atol: 0.0], [ulps: 0, rtol: 0.0]] do
        assert_raise ArgumentError, ~r/:ulps cannot be combined with :atol or :rtol/, fn ->
          assert_all_close(1.0, 1.0, opts)
        end
      end
    end

    test "uses process defaults only when no tolerance is given" do
      assert_all_close(1.0001, 1.0)
      Process.put({Nx.Testing, :default_tolerance}, ulps: 0)

      assert_raise ExUnit.AssertionError, fn ->
        assert_all_close(1.0001, 1.0, input: :example, equal_nan: true)
      end

      assert_all_close(1.0001, 1.0, atol: 0.001)
      assert_all_close(1.0001, 1.0, rtol: 0.001)

      Process.put({Nx.Testing, :default_tolerance}, atol: 1.0, rtol: 1.0)
      assert_all_close(1.5, 1.0)
      assert_raise ExUnit.AssertionError, fn -> assert_all_close(1.5, 1.0, ulps: 0) end
      assert_raise ExUnit.AssertionError, fn -> assert_all_close(1.5, 1.0, atol: 0.0) end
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

  describe "conformance/2" do
    setup do
      for key <- [{Nx.Testing, :conformance}, {Nx.Testing, :conformance_backend}] do
        previous = :persistent_term.get(key, :none)

        on_exit(fn ->
          case previous do
            :none -> :persistent_term.erase(key)
            value -> :persistent_term.put(key, value)
          end
        end)
      end

      :ok
    end

    defp conformance_options(describe, name) do
      __conformance__(%{describe: describe, test: :"test #{describe} #{name}"})
    end

    test "looks up the options by describe and test name" do
      conformance([
        {"Nx.acosh/1", "near one", ulps: 1},
        {"Nx.acosh/1", "complex values", atol: 1.0e-3},
        {"Nx.asinh/1", "near one", ulps: 4}
      ])

      assert conformance_options("Nx.acosh/1", "near one") == [conformance: [ulps: 1]]
      assert conformance_options("Nx.acosh/1", "complex values") == [conformance: [atol: 1.0e-3]]
      assert conformance_options("Nx.asinh/1", "near one") == [conformance: [ulps: 4]]
    end

    test "gives [] to tests without options" do
      conformance([{"Nx.acosh/1", "near one", ulps: 1}])

      assert conformance_options("Nx.acosh/1", "real values") == [conformance: []]
      assert conformance_options("Nx.cosh/1", "near one") == [conformance: []]
      assert __conformance__(%{describe: nil, test: :"test near one"}) == [conformance: []]
    end

    test "gives [] before any configuration" do
      :persistent_term.erase({Nx.Testing, :conformance})
      assert conformance_options("Nx.acosh/1", "near one") == [conformance: []]
    end

    test "replaces the earlier configuration" do
      conformance([{"Nx.acosh/1", "near one", ulps: 1}])
      conformance([{"Nx.asinh/1", "near one", ulps: 2}])

      assert conformance_options("Nx.acosh/1", "near one") == [conformance: []]
      assert conformance_options("Nx.asinh/1", "near one") == [conformance: [ulps: 2]]

      conformance([])
      assert conformance_options("Nx.asinh/1", "near one") == [conformance: []]
    end

    test "rejects entries that are not {describe, test_name, opts}" do
      for entry <- [{"Nx.acosh/1", "near one"}, {:acosh, "near one", []}, {"a", "b", :ulps}] do
        assert_raise ArgumentError, ~r/expected \{describe, test_name, opts\}/, fn ->
          conformance([entry])
        end
      end
    end

    defmodule Backend do
      def init(options), do: options
    end

    test "sets the default backend of the conformance test process" do
      conformance([])
      assert Nx.default_backend() == {Nx.BinaryBackend, []}
      __conformance__(%{describe: "Nx.acosh/1", test: :"test Nx.acosh/1 near one"})
      assert Nx.default_backend() == {Nx.BinaryBackend, []}

      conformance([], backend: {Backend, key: :value})
      __conformance__(%{describe: "Nx.acosh/1", test: :"test Nx.acosh/1 near one"})
      assert Nx.default_backend() == {Backend, key: :value}
    end

    test "replaces the earlier backend" do
      conformance([], backend: {Backend, key: :value})
      conformance([])
      __conformance__(%{describe: "Nx.acosh/1", test: :"test Nx.acosh/1 near one"})
      assert Nx.default_backend() == {Nx.BinaryBackend, []}
    end

    test "rejects unknown options" do
      assert_raise ArgumentError, ~r/unknown keys \[:device\]/, fn ->
        conformance([], device: :cpu)
      end
    end
  end

  describe "conformance setup" do
    setup do
      key = {Nx.Testing, :conformance}
      previous = :persistent_term.get(key, :none)

      on_exit(fn ->
        case previous do
          :none -> :persistent_term.erase(key)
          config -> :persistent_term.put(key, config)
        end
      end)

      conformance([{"conformance setup", "loose tolerance", atol: 0.5}])
    end

    setup :__conformance__

    test "loose tolerance", %{conformance: opts} do
      assert opts == [atol: 0.5]
      assert_all_close(1.0, 1.4, opts)
      assert_raise ExUnit.AssertionError, fn -> assert_all_close(1.0, 1.6, opts) end
    end

    test "default tolerance", %{conformance: opts} do
      assert opts == []
      assert_all_close(1.0, 1.0, opts)
      assert_raise ExUnit.AssertionError, fn -> assert_all_close(1.0, 1.0001, opts) end
    end
  end

  describe "conformance_exclude/1" do
    test "builds a test filter for a pair and a describe filter for a string" do
      assert conformance_exclude(["Nx.acosh/1", {"Nx.erf_inv/1", "f16 values"}]) == [
               describe: "Nx.acosh/1",
               test: "test Nx.erf_inv/1 f16 values"
             ]

      assert conformance_exclude([]) == []
    end

    test "excludes the named test and no other" do
      exclude = conformance_exclude([{"Nx.acosh/1", "near one"}])

      assert {:excluded, _} = eval_filters(exclude, "Nx.acosh/1", "near one")
      assert :ok = eval_filters(exclude, "Nx.acosh/1", "near one or two")
      assert :ok = eval_filters(exclude, "Nx.asinh/1", "near one")
    end

    test "excludes every test of the named describe" do
      exclude = conformance_exclude(["Nx.acosh/1"])

      assert {:excluded, _} = eval_filters(exclude, "Nx.acosh/1", "near one")
      assert {:excluded, _} = eval_filters(exclude, "Nx.acosh/1", "real values")
      assert :ok = eval_filters(exclude, "Nx.asinh/1", "near one")
    end

    test "combines with tag filters" do
      exclude = [:f64 | conformance_exclude([{"Nx.acosh/1", "near one"}])]

      assert {:excluded, _} = eval_filters(exclude, "Nx.asinh/1", "any", f64: true)
      assert {:excluded, _} = eval_filters(exclude, "Nx.acosh/1", "near one")
      assert :ok = eval_filters(exclude, "Nx.asinh/1", "any")
    end

    test "rejects other entries" do
      assert_raise FunctionClauseError, fn -> conformance_exclude([:f64]) end
      assert_raise FunctionClauseError, fn -> conformance_exclude([{"Nx.acosh/1", :near_one}]) end
    end

    # Builds the tags ExUnit gives a test: :test is the atom "test <describe> <name>".
    defp eval_filters(exclude, describe, name, tags \\ []) do
      tags =
        Map.merge(
          %{test: :"test #{describe} #{name}", describe: describe},
          Map.new(tags)
        )

      ExUnit.Filters.eval([], exclude, tags, [])
    end
  end
end
