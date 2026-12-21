defmodule Nx.Conformance.AggregationTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.standard_deviation/2" do
    @tag :f64
    test "sample deviation", %{conformance: opts} do
      input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

      result = Nx.standard_deviation(input, ddof: 1)

      assert_all_close(result, Nx.tensor(3.5612205304735998, type: :f64), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "population deviation", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      result = Nx.standard_deviation(input, [])

      assert_all_close(result, Nx.tensor(2.5495098, type: :f32), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])

      result = Nx.standard_deviation(input, axes: [:column], keep_axes: true, ddof: 1)

      assert_all_close(
        result,
        Nx.tensor([[1.5275253], [0.0]], type: :f32, names: [:row, :column]),
        opts
      )

      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

      assert_all_close(
        Nx.standard_deviation(input, axes: [0]),
        Nx.tensor([1.0, 2.0], type: :f32) |> Nx.vectorize(:batch),
        opts
      )
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      assert_all_close(
        Nx.Defn.jit(&Nx.standard_deviation(&1, axes: [1])).(input),
        Nx.tensor([1.0, 2.0], type: :f32),
        opts
      )
    end

    @tag :f32
    @tag :jit
    test "small spread around a large mean", %{conformance: opts} do
      input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])

      result = Nx.Defn.jit(&Nx.standard_deviation(&1, [])).(input)

      assert_all_close(result, Nx.tensor(0.40000075, type: :f32), opts)
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.reduce/4" do
    @describetag :callback_fun

    @tag :f32
    test "full reduction", %{conformance: opts} do
      input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])

      result = Nx.reduce(input, 0.0, [], &Nx.add/2)

      assert_all_close(result, Nx.tensor(3.0, type: :f32), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "keeps f64 precision" do
      # f32 rounds each element to 1.0, and the f64 sum is exact in any order
      input = Nx.broadcast(Nx.tensor(1.0 + 2 ** -40, type: :f64), {128})

      result = Nx.reduce(input, 0.0, [], &Nx.add/2)

      assert_equal(result, Nx.tensor(128.0 + 2 ** -33, type: :f64))
      assert Nx.shape(result) == {}
    end

    @tag :s32
    test "keeps the reduced axis" do
      input = Nx.tensor([[1, -2, 3], [4, 5, 6]])

      result = Nx.reduce(input, 1, [axes: [1], keep_axes: true], &Nx.multiply/2)

      assert_equal(result, Nx.tensor([[-6], [120]], type: :s32))
      assert Nx.type(result) == {:s, 32}
    end
  end

  describe "Nx.all/1" do
    @tag :jit
    test "compiled for integer and float inputs" do
      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(1, type: :u8)},
        {Nx.tensor([0, 1, 2]), Nx.tensor(0, type: :u8)},
        {Nx.tensor([0.0, 1.0, 2.0]), Nx.tensor(0, type: :u8)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.all(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.all/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[-1, 0, 1], [2, 3, 4]])

      cases = [
        {[axes: [0]], Nx.tensor([1, 0, 1], type: :u8)},
        {[axes: [1]], Nx.tensor([0, 1], type: :u8)}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.all(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :jit
    test "compiled with kept axes" do
      input = Nx.tensor([[-1, 0, 1], [2, 3, 4]])

      result = Nx.Defn.jit(fn t -> Nx.all(t, keep_axes: true) end).(input)

      assert_equal(result, Nx.tensor([[0]], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :vectorized
    test "keeps a reduced axis of vectorized input" do
      input = Nx.vectorize(Nx.tensor([[0, 1], [1, 1]]), :x)

      result = Nx.all(input, axes: [0], keep_axes: true)

      expected = Nx.tensor([[0], [1]], type: :u8, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {1}
    end

    test "all elements" do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :u8)

      result = Nx.all(input, [])

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    test "zero entries" do
      input = Nx.tensor([[1, 0, 3], [4, 5, 6]])

      result = Nx.all(input, axes: [1])

      assert_equal(result, Nx.tensor([0, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "float inputs" do
      input = Nx.tensor([[0.5, 0.0], [-1.0, 2.0]])

      result = Nx.all(input, axes: [0])

      assert_equal(result, Nx.tensor([1, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :named_axes
    test "keeps the reduced axis" do
      input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8, names: [:row, :column])

      result = Nx.all(input, axes: [:column], keep_axes: true)

      assert_equal(result, Nx.tensor([[0], [1]], type: :u8, names: [:row, :column]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8) |> Nx.vectorize(:batch)

      result = Nx.all(input, [])

      assert_equal(result, Nx.tensor([0, 1], type: :u8) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled" do
      input = Nx.tensor([[1, 0], [1, 1]], type: :u8)

      result = Nx.Defn.jit(fn t -> Nx.all(t, axes: [0]) end).(input)

      assert_equal(result, Nx.tensor([1, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.all_close/2" do
    test "shifted integers" do
      a = Nx.tensor([[5, 6], [7, 8]], type: :s8)
      b = Nx.tensor([[1, 2], [3, 4]], type: :s8)
      x = Nx.left_shift(a, b)

      result = Nx.all_close(x, x)

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    test "vectorized input" do
      x = Nx.tensor([0, 1]) |> Nx.vectorize(:x)

      result = Nx.all_close(x, x)

      assert_equal(result, Nx.tensor([1, 1], type: :u8, names: [:x]) |> Nx.vectorize([:x]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    test "different vectorized axes" do
      x = Nx.tensor([0, 1, 2]) |> Nx.vectorize(:x)
      y = Nx.tensor([0, 1]) |> Nx.vectorize(:y)

      result = Nx.all_close(x, y)

      expected =
        Nx.tensor([[1, 0], [0, 1], [0, 0]], type: :u8, names: [:x, :y])
        |> Nx.vectorize([:x, :y])

      assert_equal(result, expected)
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.all_close/3" do
    @tag :f32
    test "values within the default tolerance" do
      left = Nx.tensor([1.0, 100.0, -1.0e-9])
      right = Nx.tensor([1.000001, 100.0005, 0.0])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "values outside the default tolerance" do
      left = Nx.tensor([1.0, 100.0])
      right = Nx.tensor([1.0, 100.1])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "custom tolerances" do
      left = Nx.tensor([1.0, 2.0])
      right = Nx.tensor([1.05, 2.1])

      result = Nx.all_close(left, right, atol: 0.0, rtol: 0.1)

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite values" do
      left = Nx.tensor([:infinity, :neg_infinity, 1.0])
      right = Nx.tensor([:infinity, :neg_infinity, 1.0])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "nan values" do
      left = Nx.tensor([:nan, 1.0])
      right = Nx.tensor([:nan, 1.0])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "nan values with equal_nan" do
      left = Nx.tensor([:nan, 1.0])
      right = Nx.tensor([:nan, 1.0])

      result = Nx.all_close(left, right, equal_nan: true)

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    test "integer inputs" do
      left = Nx.tensor([1, 2, 3])
      right = Nx.tensor([1, 2, 4])

      result = Nx.all_close(left, right, atol: 1.0)

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts named axes" do
      left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], names: [:row, :column])
      right = Nx.tensor([1.0, 2.0], names: [:column])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
      assert Nx.names(result) == []
    end

    @tag :f32
    @tag :vectorized
    test "mixed vectorized inputs" do
      left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
      right = Nx.tensor([1.0, 2.0])

      result = Nx.all_close(left, right, [])

      assert_equal(result, Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled" do
      left = Nx.tensor([1.0, 2.0])
      right = Nx.tensor([1.000001, 2.5])

      result = Nx.Defn.jit(fn a, b -> Nx.all_close(a, b, []) end).(left, right)

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.any/1" do
    @tag :jit
    test "compiled for integer and float inputs" do
      cases = [
        {Nx.tensor([-1, 0, 1]), Nx.tensor(1, type: :u8)},
        {Nx.tensor([0, 0, 0]), Nx.tensor(0, type: :u8)},
        {Nx.tensor([-1.0, 0.0, 1.0]), Nx.tensor(1, type: :u8)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.any(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.any/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[0, 1, 0], [0, 1, 2]])

      cases = [
        {[axes: [0]], Nx.tensor([0, 1, 1], type: :u8)},
        {[axes: [1]], Nx.tensor([1, 1], type: :u8)}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.any(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :vectorized
    test "keeps a reduced axis of vectorized input" do
      input = Nx.vectorize(Nx.tensor([[0, 1], [0, 0]]), :x)

      result = Nx.any(input, axes: [0], keep_axes: true)

      expected = Nx.tensor([[1], [0]], type: :u8, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {1}
    end

    test "all elements" do
      input = Nx.tensor([[0, 0, 0], [0, 5, 0]], type: :u8)

      result = Nx.any(input, [])

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    test "zero entries" do
      input = Nx.tensor([[0, 0, 0], [4, 0, 0]])

      result = Nx.any(input, axes: [1])

      assert_equal(result, Nx.tensor([0, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "float inputs" do
      input = Nx.tensor([[0.0, 0.0], [-1.0, 0.0]])

      result = Nx.any(input, axes: [0])

      assert_equal(result, Nx.tensor([1, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :named_axes
    test "keeps the reduced axis" do
      input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8, names: [:row, :column])

      result = Nx.any(input, axes: [:column], keep_axes: true)

      assert_equal(result, Nx.tensor([[1], [0]], type: :u8, names: [:row, :column]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8) |> Nx.vectorize(:batch)

      result = Nx.any(input, [])

      assert_equal(result, Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled" do
      input = Nx.tensor([[0, 0], [0, 1]], type: :u8)

      result = Nx.Defn.jit(fn t -> Nx.any(t, axes: [0]) end).(input)

      assert_equal(result, Nx.tensor([0, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.mean/1" do
    @tag :f32
    @tag :jit
    test "compiled without axes", %{conformance: opts} do
      cases = [
        {Nx.tensor(42), Nx.tensor(42.0)},
        {Nx.tensor([1, 2, 3]), Nx.tensor(2.0)},
        {Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(2.0, type: :f32)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.mean(t) end).(input)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {}
      end
    end

    @tag :f32
    @tag :jit
    test "compiled without overflow", %{conformance: opts} do
      cases = [
        {Nx.tensor(1), Nx.tensor(1.0)},
        {Nx.tensor([1, 1, 1]), Nx.tensor(1.0)},
        {Nx.tensor([1, 2, 3]), Nx.tensor(0.3333333333333333)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.mean(Nx.equal(t, 1.0)) end).(input)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {}
      end
    end

    @tag :f32
    @tag :vectorized
    test "vectorized iota", %{conformance: opts} do
      input = Nx.iota({2, 5}, vectorized_axes: [x: 2])

      result = Nx.mean(input)

      expected = Nx.tensor([4.5, 4.5], type: :f32, names: [:x]) |> Nx.vectorize([:x])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.mean/2" do
    @tag :f32
    @tag :jit
    test "compiled over a single axis", %{conformance: opts} do
      cube = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(2.0)},
        {cube, Nx.tensor([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.mean(t, axes: [0]) end).(input)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    @tag :jit
    test "compiled over multiple axes", %{conformance: opts} do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      result = Nx.Defn.jit(fn t -> Nx.mean(t, axes: [0, 2]) end).(input)

      assert_all_close(result, Nx.tensor([5.0, 8.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled over negative axes", %{conformance: opts} do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      result = Nx.Defn.jit(fn t -> Nx.mean(t, axes: [-1]) end).(input)

      assert_all_close(result, Nx.tensor([[2.0, 5.0], [8.0, 11.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    @tag :jit
    test "compiled with kept axes", %{conformance: opts} do
      cases = [
        {[keep_axes: true], Nx.tensor([1, 2, 3]), Nx.tensor([2.0])},
        {[keep_axes: true], Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor([2.0])},
        {[axes: [0, 2], keep_axes: true],
         Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), Nx.tensor([[[2.0], [5.0]]])}
      ]

      for {reduce_opts, input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.mean(t, reduce_opts) end).(input)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.mean(input, [])

      assert_all_close(result, Nx.tensor(1.5416666, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "promotes integers to floats", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 4], [7, 8, 10]])

      result = Nx.mean(input, axes: [1])

      assert_all_close(result, Nx.tensor([2.3333333, 8.333333], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f64
    test "averages repeated eighths", %{conformance: opts} do
      input = Nx.broadcast(Nx.tensor(0.125, type: :f64), {128})

      result = Nx.mean(input, [])

      assert_all_close(result, Nx.tensor(0.125, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])

      result = Nx.mean(input, axes: [:column], keep_axes: true)

      expected = Nx.tensor([[2.3333333], [2.0]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

      result = Nx.mean(input, axes: [0])

      assert_all_close(result, Nx.tensor([2.0, 6.0], type: :f32) |> Nx.vectorize(:batch), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      result = Nx.Defn.jit(fn t -> Nx.mean(t, axes: [1]) end).(input)

      assert_all_close(result, Nx.tensor([2.0, 6.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.product/1" do
    @tag :f32
    @tag :jit
    test "compiled across types", %{conformance: opts} do
      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(6)},
        {Nx.tensor([1, 2, 3], type: :s8), Nx.tensor(6)},
        {Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(6, type: :u32)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.product(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == Nx.type(expected)
        assert Nx.shape(result) == {}
      end

      input = Nx.tensor([1.0, 2.0, 3.0])
      result = Nx.Defn.jit(fn t -> Nx.product(t) end).(input)

      assert_all_close(result, Nx.tensor(6.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled without overflow" do
      cases = [
        {Nx.tensor(1), Nx.tensor(1, type: :u32)},
        {Nx.tensor([1, 1, 1]), Nx.tensor(1, type: :u32)},
        {Nx.tensor([1, 2, 3]), Nx.tensor(0, type: :u32)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.product(Nx.equal(t, 1.0)) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 32}
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.product/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      cases = [
        {[axes: [1]], Nx.tensor([[4, 10, 18], [70, 88, 108]])},
        {[axes: [-3]], Nx.tensor([[7, 16, 27], [40, 55, 72]])},
        {[axes: [1, -3]], Nx.tensor([280, 880, 1944])}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.product(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    @tag :jit
    test "compiled with kept axes", %{conformance: opts} do
      cases = [
        {[keep_axes: true], Nx.tensor([1, 2, 3]), Nx.tensor([6])},
        {[axes: [0, 2], keep_axes: true],
         Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]),
         Nx.tensor([[[36], [14400]]])}
      ]

      for {reduce_opts, input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.product(t, reduce_opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end

      result =
        Nx.Defn.jit(fn t -> Nx.product(t, keep_axes: true) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor([6.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :vectorized
    test "keeps a reduced axis of vectorized input" do
      input = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

      result = Nx.product(input, axes: [0], keep_axes: true)

      expected = Nx.tensor([[2], [12]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 0.5], [4.0, 0.25, -3.0]])

      result = Nx.product(input, [])

      assert_all_close(result, Nx.tensor(4.5, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "widens small integers" do
      input = Nx.tensor([[10, 10, 10], [-4, 5, 6]], type: :s8)

      result = Nx.product(input, axes: [1])

      assert_equal(result, Nx.tensor([1000, -120], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f64
    test "products of repeated factors", %{conformance: opts} do
      input = Nx.broadcast(Nx.tensor(3.0, type: :f64), {33})

      result = Nx.product(input, [])

      assert_all_close(result, Nx.tensor(5_559_060_566_555_523.0, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:row, :column])

      result = Nx.product(input, axes: [:column], keep_axes: true)

      expected = Nx.tensor([[6.0], [120.0]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:batch)

      result = Nx.product(input, [])

      assert_equal(result, Nx.tensor([6, 120], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

      result = Nx.Defn.jit(fn t -> Nx.product(t, axes: [1]) end).(input)

      assert_all_close(result, Nx.tensor([2.0, 12.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.reduce_max/1" do
    @tag :f32
    @tag :jit
    test "compiled across types", %{conformance: opts} do
      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(3)},
        {Nx.tensor([1, 2, 3], type: :s8), Nx.tensor(3, type: :s8)},
        {Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(3, type: :u8)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_max(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == Nx.type(expected)
        assert Nx.shape(result) == {}
      end

      result = Nx.Defn.jit(fn t -> Nx.reduce_max(t) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor(3.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.reduce_max/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      cases = [
        {[axes: [1]], Nx.tensor([[4, 5, 6], [10, 11, 12]])},
        {[axes: [-3]], Nx.tensor([[7, 8, 9], [10, 11, 12]])},
        {[axes: [1, -3]], Nx.tensor([10, 11, 12])}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_max(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    @tag :jit
    test "compiled with kept axes", %{conformance: opts} do
      cases = [
        {[keep_axes: true], Nx.tensor([1, 2, 3]), Nx.tensor([3])},
        {[axes: [0, 2], keep_axes: true],
         Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), Nx.tensor([[[3], [6]]])}
      ]

      for {reduce_opts, input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_max(t, reduce_opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end

      result =
        Nx.Defn.jit(fn t -> Nx.reduce_max(t, keep_axes: true) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor([3.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    @tag :nan_inf
    test "works with non finites", %{conformance: opts} do
      input =
        Nx.tensor([
          [:neg_infinity, :infinity, 1],
          [:neg_infinity, :nan, 1],
          [:neg_infinity, :neg_infinity, 1],
          [:neg_infinity, 0, 1],
          [:infinity, :infinity, 1],
          [:infinity, :nan, 1],
          [:infinity, :neg_infinity, 1],
          [:infinity, 0, 1],
          [:nan, :infinity, 1],
          [:nan, :nan, 1],
          [:nan, :neg_infinity, 1],
          [:nan, 0, 1]
        ])

      result = Nx.reduce_max(input, axes: [1])

      expected =
        Nx.tensor([
          :infinity,
          :nan,
          1,
          1,
          :infinity,
          :nan,
          :infinity,
          :infinity,
          :nan,
          :nan,
          :nan,
          :nan
        ])

      assert_all_close(result, expected, Keyword.merge([equal_nan: true], opts))
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {12}
    end

    test "reduces across trailing contiguous axes" do
      input = Nx.iota({2, 3, 4})

      result = Nx.reduce_max(input, axes: [2])

      assert_equal(result, Nx.tensor([[3, 7, 11], [15, 19, 23]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}

      result = Nx.reduce_max(input, axes: [1, 2])

      assert_equal(result, Nx.tensor([11, 23]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :named_axes
    test "reduces named axes" do
      input = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

      result = Nx.reduce_max(input, axes: [:x, :z])

      assert_equal(result, Nx.tensor([4, 8], type: :s32, names: [:y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [:y]
    end

    @tag :named_axes
    test "keeps named axes" do
      input = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

      result = Nx.reduce_max(input, axes: [:x, :z], keep_axes: true)

      assert_equal(result, Nx.tensor([[[4], [8]]], type: :s32, names: [:x, :y, :z]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 1}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :vectorized
    test "keeps a reduced axis of vectorized input" do
      input = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

      result = Nx.reduce_max(input, axes: [0], keep_axes: true)

      expected = Nx.tensor([[2], [4]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.reduce_max(input, [])

      assert_all_close(result, Nx.tensor(8.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "negative integers" do
      input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])

      result = Nx.reduce_max(input, axes: [0])

      assert_equal(result, Nx.tensor([3, 2, 7], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "keeps unsigned type" do
      input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

      result = Nx.reduce_max(input, axes: [1])

      assert_equal(result, Nx.tensor([255, 128], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite values", %{conformance: opts} do
      input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])

      result = Nx.reduce_max(input, axes: [1])

      assert_all_close(result, Nx.tensor([:infinity, 5.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.reduce_max(input, axes: [:column], keep_axes: true)

      expected = Nx.tensor([[4.0], [2.0]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.reduce_max(input, [])

      assert_equal(result, Nx.tensor([4, 8], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

      result = Nx.Defn.jit(fn t -> Nx.reduce_max(t, axes: [1]) end).(input)

      assert_all_close(result, Nx.tensor([3.0, 4.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.reduce_min/1" do
    @tag :f32
    @tag :jit
    test "compiled across types", %{conformance: opts} do
      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(1)},
        {Nx.tensor([1, 2, 3], type: :s8), Nx.tensor(1, type: :s8)},
        {Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(1, type: :u8)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_min(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == Nx.type(expected)
        assert Nx.shape(result) == {}
      end

      result = Nx.Defn.jit(fn t -> Nx.reduce_min(t) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor(1.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    @tag :jit
    test "compiled across nan", %{conformance: opts} do
      result = Nx.Defn.jit(fn t -> Nx.reduce_min(t) end).(Nx.tensor([:nan, :nan, :nan]))

      assert_all_close(result, Nx.tensor(:nan), Keyword.merge([equal_nan: true], opts))
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "removes all axes when none are given" do
      input = Nx.tensor([[1, 2, 3], [3, 1, 2]])

      result = Nx.reduce_min(input)

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.reduce_min/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      cases = [
        {[axes: [1]], Nx.tensor([[1, 2, 3], [7, 8, 9]])},
        {[axes: [-3]], Nx.tensor([[1, 2, 3], [4, 5, 6]])},
        {[axes: [1, -3]], Nx.tensor([1, 2, 3])}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_min(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    @tag :jit
    test "compiled with kept axes", %{conformance: opts} do
      cases = [
        {[keep_axes: true], Nx.tensor([1, 2, 3]), Nx.tensor([1])},
        {[axes: [0, 2], keep_axes: true],
         Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), Nx.tensor([[[1], [4]]])}
      ]

      for {reduce_opts, input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.reduce_min(t, reduce_opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end

      result =
        Nx.Defn.jit(fn t -> Nx.reduce_min(t, keep_axes: true) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor([1.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    @tag :nan_inf
    test "works with non finites", %{conformance: opts} do
      input =
        Nx.tensor([
          [:neg_infinity, :infinity, 1],
          [:neg_infinity, :nan, 1],
          [:neg_infinity, :neg_infinity, 1],
          [:neg_infinity, 0, 1],
          [:infinity, :infinity, 1],
          [:infinity, :nan, 1],
          [:infinity, :neg_infinity, 1],
          [:infinity, 0, 1],
          [:nan, :infinity, 1],
          [:nan, :nan, 1],
          [:nan, :neg_infinity, 1],
          [:nan, 0, 1]
        ])

      result = Nx.reduce_min(input, axes: [1])

      expected =
        Nx.tensor([
          :neg_infinity,
          :nan,
          :neg_infinity,
          :neg_infinity,
          1,
          :nan,
          :neg_infinity,
          0,
          :nan,
          :nan,
          :nan,
          :nan
        ])

      assert_all_close(result, expected, Keyword.merge([equal_nan: true], opts))
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {12}
    end

    test "removes the reduced axes by default" do
      input = Nx.tensor([[1, 2, 3], [3, 1, 2]])

      result = Nx.reduce_min(input, axes: [0])

      assert_equal(result, Nx.tensor([1, 1, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "keeps the given axes with keep_axes" do
      input = Nx.tensor([[1, 2, 3], [3, 1, 2]])

      result = Nx.reduce_min(input, axes: [0], keep_axes: true)

      assert_equal(result, Nx.tensor([[1, 1, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3}
    end

    test "keeps all axes with keep_axes and no axes" do
      input = Nx.tensor([[1, 2, 3], [3, 1, 2]])

      result = Nx.reduce_min(input, keep_axes: true)

      assert_equal(result, Nx.tensor([[1]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :named_axes
    test "reduces named axes" do
      input = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

      result = Nx.reduce_min(input, axes: [:x, :z])

      assert_equal(result, Nx.tensor([1, 3], type: :s32, names: [:y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [:y]
    end

    @tag :named_axes
    test "keeps named axes" do
      input = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

      result = Nx.reduce_min(input, axes: [:x, :z], keep_axes: true)

      assert_equal(result, Nx.tensor([[[1], [3]]], type: :s32, names: [:x, :y, :z]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 1}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :vectorized
    test "keeps a reduced axis of vectorized input" do
      input = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

      result = Nx.reduce_min(input, axes: [0], keep_axes: true)

      expected = Nx.tensor([[1], [3]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.reduce_min(input, [])

      assert_all_close(result, Nx.tensor(-3.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "negative integers" do
      input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])

      result = Nx.reduce_min(input, axes: [0])

      assert_equal(result, Nx.tensor([-5, -9, 0], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "keeps unsigned type" do
      input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

      result = Nx.reduce_min(input, axes: [1])

      assert_equal(result, Nx.tensor([3, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite values", %{conformance: opts} do
      input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])

      result = Nx.reduce_min(input, axes: [1])

      assert_all_close(result, Nx.tensor([2.0, :neg_infinity], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.reduce_min(input, axes: [:column], keep_axes: true)

      expected = Nx.tensor([[1.0], [0.5]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.reduce_min(input, [])

      assert_equal(result, Nx.tensor([-1, -6], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

      result = Nx.Defn.jit(fn t -> Nx.reduce_min(t, axes: [1]) end).(input)

      assert_all_close(result, Nx.tensor([1.0, -8.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.sum/1" do
    @tag :f32
    @tag :jit
    test "compiled across types", %{conformance: opts} do
      cases = [
        {Nx.tensor([1, 2, 3]), Nx.tensor(6)},
        {Nx.tensor([1, 2, 3], type: :s8), Nx.tensor(6)},
        {Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(6, type: :u32)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.sum(t) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == Nx.type(expected)
        assert Nx.shape(result) == {}
      end

      result = Nx.Defn.jit(fn t -> Nx.sum(t) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor(6.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled without overflow" do
      cases = [
        {Nx.tensor(1), Nx.tensor(1, type: :u32)},
        {Nx.tensor([1, 1, 1]), Nx.tensor(3, type: :u32)},
        {Nx.tensor([1, 2, 3]), Nx.tensor(1, type: :u32)}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.sum(Nx.equal(t, 1.0)) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 32}
        assert Nx.shape(result) == {}
      end
    end

    @tag :vectorized
    test "vectorized input over two axes" do
      input =
        Nx.tensor([[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]])
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      result = Nx.sum(input)

      expected =
        Nx.tensor([[3, 7], [11, 15]], type: :s32, names: [:x, :y]) |> Nx.vectorize([:x, :y])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.sum/2" do
    @tag :jit
    test "compiled over given axes" do
      input = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

      cases = [
        {[axes: [1]], Nx.tensor([[5, 7, 9], [17, 19, 21]])},
        {[axes: [-3]], Nx.tensor([[8, 10, 12], [14, 16, 18]])},
        {[axes: [1, -3]], Nx.tensor([22, 26, 30])}
      ]

      for {opts, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.sum(t, opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    @tag :jit
    test "compiled with kept axes", %{conformance: opts} do
      cases = [
        {[keep_axes: true], Nx.tensor([1, 2, 3]), Nx.tensor([6])},
        {[axes: [0, 2], keep_axes: true],
         Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), Nx.tensor([[[12], [30]]])}
      ]

      for {reduce_opts, input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.sum(t, reduce_opts) end).(input)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end

      result = Nx.Defn.jit(fn t -> Nx.sum(t, keep_axes: true) end).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(result, Nx.tensor([6.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :vectorized
    test "reduces an axis of vectorized input over two axes" do
      input =
        Nx.tensor([[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]])
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      result = Nx.sum(input, axes: [0])

      expected =
        Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], type: :s32, names: [:x, :y, nil])
        |> Nx.vectorize([:x, :y])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.sum(input, [])

      assert_all_close(result, Nx.tensor(9.25, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "widens small integers" do
      input = Nx.tensor([[100, 100, 100], [-128, 127, 5]], type: :s8)

      result = Nx.sum(input, axes: [1])

      assert_equal(result, Nx.tensor([300, 4], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    test "widens unsigned integers" do
      input = Nx.tensor([[200, 200], [255, 1]], type: :u8)

      result = Nx.sum(input, axes: [0])

      assert_equal(result, Nx.tensor([455, 201], type: :u32))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f64
    test "sums repeated eighths", %{conformance: opts} do
      input = Nx.broadcast(Nx.tensor(0.125, type: :f64), {128})

      result = Nx.sum(input, [])

      assert_all_close(result, Nx.tensor(16.0, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axes", %{conformance: opts} do
      input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])

      result = Nx.sum(input, axes: [:row, :column], keep_axes: true)

      expected = Nx.tensor([[[15.0]], [[51.0]]], type: :f32, names: [:batch, :row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 1}
      assert Nx.names(result) == [:batch, :row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.iota({2, 2, 3}, type: :s32) |> Nx.vectorize(:batch)

      result = Nx.sum(input, axes: [1])

      assert_equal(result, Nx.tensor([[3, 12], [21, 30]], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.iota({3, 4}, type: :f32)

      result = Nx.Defn.jit(fn t -> Nx.sum(t, axes: [0]) end).(input)

      assert_all_close(result, Nx.tensor([12.0, 15.0, 18.0, 21.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end
  end
end
