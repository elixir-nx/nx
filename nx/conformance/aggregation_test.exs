defmodule Nx.Conformance.AggregationTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.standard_deviation/1" do
    @tag :f32
    test "calculates the standard deviation of a tensor", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.standard_deviation(input)

      assert_all_close(result, Nx.tensor(1.707825127659933), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.standard_deviation/2" do
    @tag :f32
    test "uses optional ddof", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.standard_deviation(input, ddof: 1)

      assert_all_close(result, Nx.tensor(1.8708287477493286), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "uses optional axes", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.standard_deviation(input, axes: [0])

      assert_all_close(result, Nx.tensor([1.247219204902649, 2.054804801940918]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "uses optional keep axes", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.standard_deviation(input, keep_axes: true)

      assert_all_close(result, Nx.tensor([[1.7078251838684082]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :f32
    test "integers along one axis", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [10, 20]])

      cases = [
        {[axes: [0]], Nx.tensor([4.5, 9.0])},
        {[axes: [1]], Nx.tensor([0.5, 5.0])},
        {[axes: [1], ddof: 1], Nx.tensor([0.70710677, 7.071068])},
        {[axes: [0], ddof: 1], Nx.tensor([6.363961, 12.727922])}
      ]

      for {deviation_opts, expected} <- cases do
        result = Nx.standard_deviation(input, deviation_opts)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {2}
      end
    end

    @tag :f32
    test "integers with kept axes", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [10, 20]])

      result = Nx.standard_deviation(input, keep_axes: true)

      assert_all_close(result, Nx.tensor([[7.628073]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :f32
    test "integers over all elements", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4]])

      cases = [
        {[], Nx.tensor(1.118034)},
        {[ddof: 1], Nx.tensor(1.2909944)}
      ]

      for {deviation_opts, expected} <- cases do
        result = Nx.standard_deviation(input, deviation_opts)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {}
      end
    end

    @tag :f32
    @tag :vectorized
    test "vectorized integers", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x)

      result = Nx.standard_deviation(input)

      assert_all_close(result, Nx.tensor([0.5, 2.0]) |> Nx.vectorize(:x), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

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

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.tensor([[-1, 0, 1], [2, 3, 4]], names: [:x, :y])

      cases = [
        {[:x], Nx.tensor([1, 0, 1], type: :u8, names: [:y])},
        {[:y], Nx.tensor([0, 1], type: :u8, names: [:x])}
      ]

      for {axes, expected} <- cases do
        result = Nx.all(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end

    @tag :vectorized
    test "vectorized scalar elements" do
      input = Nx.vectorize(Nx.tensor([1, 0]), :x)

      result = Nx.all(input, [])

      assert_equal(result, Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:x))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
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

    @tag :vectorized
    test "integers with several vectorized axes and inner axes" do
      x = Nx.tensor([[0, 1], [2, 3]], type: :u8) |> Nx.vectorize(:x)
      y = Nx.tensor([[0, 1], [2, 4], [1, 2]], type: :u8) |> Nx.vectorize(:y)

      result = Nx.all_close(x, y, atol: 1, rtol: 0)

      expected =
        Nx.tensor([[1, 0, 1], [0, 1, 1]], type: :u8, names: [:x, :y])
        |> Nx.vectorize([:x, :y])

      assert_equal(result, expected)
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

    test "unsigned integers where the difference is negative" do
      left = Nx.tensor(0, type: :u8)
      right = Nx.tensor(1, type: :u8)

      result = Nx.all_close(left, right, atol: 1, rtol: 0)

      assert_equal(result, Nx.tensor(1, type: :u8))
    end

    test "signed integers further apart than their type holds" do
      left = Nx.tensor(127, type: :s8)
      right = Nx.tensor(-128, type: :s8)

      result = Nx.all_close(left, right, atol: 2, rtol: 0)

      assert_equal(result, Nx.tensor(0, type: :u8))
    end

    test "s32 integers above 2^24" do
      left = Nx.tensor(16_777_217, type: :s32)
      right = Nx.tensor(16_777_216, type: :s32)

      result = Nx.all_close(left, right, atol: 0.5, rtol: 0)

      assert_equal(result, Nx.tensor(0, type: :u8))
    end

    test "s64 integers above 2^53" do
      left = Nx.tensor(9_007_199_254_740_993, type: :s64)
      right = Nx.tensor(9_007_199_254_740_992, type: :s64)

      result = Nx.all_close(left, right, atol: 0.5, rtol: 0)

      assert_equal(result, Nx.tensor(0, type: :u8))
    end

    test "s64 integers further apart than the s64 maximum" do
      left = Nx.tensor(9_223_372_036_854_775_807, type: :s64)
      right = Nx.tensor(-9_223_372_036_854_775_808, type: :s64)

      result = Nx.all_close(left, right, atol: 2, rtol: 0)

      assert_equal(result, Nx.tensor(0, type: :u8))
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

    @tag :f32
    @tag :nan_inf
    test "NaN against NaN" do
      result = Nx.all_close(Nx.tensor(:nan), Nx.tensor(:nan), [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN against zero" do
      result = Nx.all_close(Nx.tensor(:nan), Nx.tensor(0), [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "opposite infinities" do
      result = Nx.all_close(Nx.tensor(:infinity), Nx.tensor(:neg_infinity), [])

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "a large number against infinity" do
      result = Nx.all_close(Nx.tensor(1.0e30), Nx.tensor(:infinity), [])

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

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.tensor([[0, 1, 0], [0, 1, 2]], names: [:x, :y])

      cases = [
        {[:x], Nx.tensor([0, 1, 1], type: :u8, names: [:y])},
        {[:y], Nx.tensor([1, 1], type: :u8, names: [:x])}
      ]

      for {axes, expected} <- cases do
        result = Nx.any(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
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

    @tag :f32
    test "scalar", %{conformance: opts} do
      input = Nx.tensor(42)

      result = Nx.mean(input, [])

      assert_all_close(result, Nx.tensor(42.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "single axis", %{conformance: opts} do
      input = Nx.tensor([1, 2, 3])

      result = Nx.mean(input, axes: [0])

      assert_all_close(result, Nx.tensor(2.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "unsigned named input", %{conformance: opts} do
      input = Nx.tensor([1, 2, 3], type: :u8, names: [:x])

      result = Nx.mean(input, axes: [:x])

      assert_all_close(result, Nx.tensor(2.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "each axis of a named tensor", %{conformance: opts} do
      input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

      cases = [
        {[:x], Nx.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], names: [:y, :z])},
        {[:x, :z], Nx.tensor([4.0, 7.0], names: [:y])},
        {[-1], Nx.tensor([[1.0, 4.0], [7.0, 10.0]], names: [:x, :y])}
      ]

      for {axes, expected} <- cases do
        result = Nx.mean(input, axes: axes)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end

    @tag :f32
    @tag :vectorized
    test "vectorized axes", %{conformance: opts} do
      input = Nx.iota({2, 5}, vectorized_axes: [x: 2])

      rows = [[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]]

      cases = [
        {[], Nx.tensor([rows, rows])},
        {[0], Nx.tensor([[2.5, 3.5, 4.5, 5.5, 6.5], [2.5, 3.5, 4.5, 5.5, 6.5]])},
        {[1], Nx.tensor([[2.0, 7.0], [2.0, 7.0]])}
      ]

      for {axes, expected} <- cases do
        expected = Nx.vectorize(expected, :x)

        result = Nx.mean(input, axes: axes)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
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

    test "scalar" do
      result = Nx.product(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float matrix", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

      result = Nx.product(input, [])

      assert_all_close(result, Nx.tensor(24.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "unsigned input" do
      input = Nx.tensor([[10, 20], [30, 40]], type: :u8, names: [:x, :y])

      result = Nx.product(input, [])

      assert_equal(result, Nx.tensor(240_000, type: :u32))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {}
    end

    test "single axis" do
      result = Nx.product(Nx.tensor([1, 2, 3]), axes: [0])

      assert_equal(result, Nx.tensor(6))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

      cases = [
        {[:x], Nx.tensor([[0, 7, 16], [27, 40, 55]], names: [:y, :z])},
        {[:y], Nx.tensor([[0, 4, 10], [54, 70, 88]], names: [:x, :z])},
        {[:z], Nx.tensor([[0, 60], [336, 990]], names: [:x, :y])},
        {[:x, :z], Nx.tensor([0, 59400], names: [:y])},
        {[-3], Nx.tensor([[0, 7, 16], [27, 40, 55]], names: [:y, :z])}
      ]

      for {axes, expected} <- cases do
        result = Nx.product(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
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

    test "scalar" do
      result = Nx.reduce_max(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float scalar", %{conformance: opts} do
      result = Nx.reduce_max(Nx.tensor(42.0), [])

      assert_all_close(result, Nx.tensor(42.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.tensor([[3, 1, 4], [2, 1, 1]], names: [:x, :y])

      cases = [
        {[:x], Nx.tensor([3, 1, 4], names: [:y])},
        {[:y], Nx.tensor([4, 2], names: [:x])}
      ]

      for {axes, expected} <- cases do
        result = Nx.reduce_max(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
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

    test "scalar" do
      result = Nx.reduce_min(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float scalar", %{conformance: opts} do
      result = Nx.reduce_min(Nx.tensor(42.0), [])

      assert_all_close(result, Nx.tensor(42.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.tensor([[3, 1, 4], [2, 1, 1]], names: [:x, :y])

      cases = [
        {[:x], Nx.tensor([2, 1, 1], names: [:y])},
        {[:y], Nx.tensor([1, 1], names: [:x])}
      ]

      for {axes, expected} <- cases do
        result = Nx.reduce_min(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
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

    test "scalar" do
      result = Nx.sum(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float matrix", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

      result = Nx.sum(input, [])

      assert_all_close(result, Nx.tensor(10.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "s16 input" do
      input = Nx.tensor([[101, 102], [103, 104]], type: :s16)

      result = Nx.sum(input, [])

      assert_equal(result, Nx.tensor(410))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "single axis" do
      result = Nx.sum(Nx.tensor([1, 2, 3]), axes: [0])

      assert_equal(result, Nx.tensor(6))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "each axis of a named tensor" do
      input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

      cases = [
        {[:x], Nx.tensor([[6, 8, 10], [12, 14, 16]], names: [:y, :z])},
        {[:y], Nx.tensor([[3, 5, 7], [15, 17, 19]], names: [:x, :z])},
        {[:z], Nx.tensor([[3, 12], [21, 30]], names: [:x, :y])},
        {[:x, :z], Nx.tensor([24, 42], names: [:y])},
        {[-3], Nx.tensor([[6, 8, 10], [12, 14, 16]], names: [:y, :z])}
      ]

      for {axes, expected} <- cases do
        result = Nx.sum(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end
  end

  describe "Nx.variance/1" do
    @tag :f32
    test "calculates variance of a tensor", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.variance(input)

      assert_all_close(result, Nx.tensor(2.9166667461395264), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "integer matrix", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4]])

      result = Nx.variance(input)

      assert_all_close(result, Nx.tensor(1.25), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.variance/2" do
    @tag :f32
    test "uses optional ddof", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.variance(input, ddof: 1)

      assert_all_close(result, Nx.tensor(3.5), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "uses optional axes", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]], names: [:x, :y])

      result = Nx.variance(input, axes: [:x])

      assert_all_close(
        result,
        Nx.tensor([1.5555557012557983, 4.222222328186035], names: [:y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [:y]

      result = Nx.variance(input, axes: [:y])

      assert_all_close(result, Nx.tensor([0.25, 0.25, 0.25], names: [:x]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end

    @tag :f32
    test "uses optional keep axes", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.variance(input, keep_axes: true)

      assert_all_close(result, Nx.tensor([[2.9166667461395264]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :f32
    test "integers along one axis", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4]])

      cases = [
        {[axes: [0]], Nx.tensor([1.0, 1.0])},
        {[axes: [1]], Nx.tensor([0.25, 0.25])},
        {[axes: [0], ddof: 1], Nx.tensor([2.0, 2.0])},
        {[axes: [1], ddof: 1], Nx.tensor([0.5, 0.5])}
      ]

      for {variance_opts, expected} <- cases do
        result = Nx.variance(input, variance_opts)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {2}
      end
    end

    @tag :f32
    test "integers with kept axes", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4]])

      result = Nx.variance(input, axes: [1], keep_axes: true)

      assert_all_close(result, Nx.tensor([[0.25], [0.25]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
    end

    @tag :f32
    test "inexact result with ddof", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4]])

      result = Nx.variance(input, ddof: 1)

      assert_all_close(result, Nx.tensor(1.6666666), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :vectorized
    test "vectorized integers", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x)

      result = Nx.variance(input)

      assert_all_close(result, Nx.tensor([0.25, 4.0]) |> Nx.vectorize(:x), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "sample variance", %{conformance: opts} do
      input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

      result = Nx.variance(input, ddof: 1)

      assert_all_close(result, Nx.tensor(12.682291666666666, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "population variance", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      result = Nx.variance(input, [])

      assert_all_close(result, Nx.tensor(6.5, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "promotes integers to floats", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 4], [7, 8, 10]])

      result = Nx.variance(input, axes: [1], ddof: 2)

      assert_all_close(result, Nx.tensor([4.666667, 4.6666665], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axes", %{conformance: opts} do
      input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])

      result = Nx.variance(input, axes: [:batch, :column], keep_axes: true)

      expected = Nx.tensor([[[9.25], [9.25], [9.25]]], type: :f32, names: [:batch, :row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 3, 1}
      assert Nx.names(result) == [:batch, :row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

      result = Nx.variance(input, ddof: 1)

      assert_all_close(result, Nx.tensor([2.0, 8.0], type: :f32) |> Nx.vectorize(:batch), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "small spread around a large mean", %{conformance: opts} do
      input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_004.0])

      result = Nx.Defn.jit(&Nx.variance(&1, [])).(input)

      assert_all_close(result, Nx.tensor(3.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.covariance/1" do
    @tag :f32
    test "calculates the covariance of a tensor", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.covariance(input)

      expected =
        Nx.tensor([
          [1.5555554628372192, 2.444444417953491],
          [2.444444417953491, 4.222222328186035]
        ])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "with tensor batch", %{conformance: opts} do
      input = Nx.tensor([[[4, 5], [2, 3], [1, 0]], [[10, 11], [8, 9], [7, 6]]])

      result = Nx.covariance(input)

      matrix = [
        [1.5555554628372192, 2.444444417953491],
        [2.444444417953491, 4.222222328186035]
      ]

      assert_all_close(result, Nx.tensor([matrix, matrix]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end
  end

  describe "Nx.covariance/2" do
    @tag :f32
    test "with mean", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])
      mean = Nx.tensor([3, 2])

      result = Nx.covariance(input, mean)

      expected = Nx.tensor([[2.0, 2.0], [2.0, 4.666666507720947]])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "with mean batch", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])
      mean = Nx.tensor([[3, 2], [2, 3]])

      result = Nx.covariance(input, mean)

      expected =
        Nx.tensor([
          [
            [2.0, 2.0],
            [2.0, 4.666666507720947]
          ],
          [
            [1.6666666269302368, 2.3333332538604736],
            [2.3333332538604736, 4.333333492279053]
          ]
        ])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :f32
    test "uses optional ddof", %{conformance: opts} do
      input = Nx.tensor([[4, 5], [2, 3], [1, 0]])

      result = Nx.covariance(input, ddof: 1)

      expected =
        Nx.tensor([
          [2.3333332538604736, 3.6666667461395264],
          [3.6666667461395264, 6.333333492279053]
        ])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "population covariance", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])

      result = Nx.covariance(input, [])

      expected = Nx.tensor([[3.388889, 2.6388888], [2.6388888, 2.0555556]], type: :f32)
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f64
    test "sample covariance", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]], type: :f64)

      result = Nx.covariance(input, ddof: 1)

      expected =
        Nx.tensor(
          [[5.083333333333334, 3.9583333333333335], [3.9583333333333335, 3.083333333333333]],
          type: :f64
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "promotes integers to floats", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4], [5, 7]])

      result = Nx.covariance(input, [])

      expected = Nx.tensor([[2.6666667, 3.3333333], [3.3333333, 4.2222223]], type: :f32)
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "batched input", %{conformance: opts} do
      input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)

      result = Nx.covariance(input, [])

      expected =
        Nx.tensor(
          [
            [[46.222225, 67.55556], [67.55556, 99.55555]],
            [[686.2222, 771.5556], [771.5556, 867.5556]]
          ],
          type: :f32
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([[Complex.new(1, 1), 2], [3, Complex.new(0, -2)], [4, 1]])

      result = Nx.covariance(input, [])

      expected =
        Nx.tensor(
          [
            [Complex.new(1.7777778, 0.0), Complex.new(-0.44444445, -0.5555555)],
            [Complex.new(-0.44444445, 0.5555555), Complex.new(1.5555555, 0.0)]
          ],
          type: :c64
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 2}
    end
  end

  describe "Nx.covariance/3" do
    @tag :f32
    test "supplied mean", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
      mean = Nx.tensor([4.0, 3.0])

      result = Nx.covariance(input, mean, [])

      expected = Nx.tensor([[4.0833335, 1.6666666], [1.6666666, 3.4166667]], type: :f32)
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "supplied mean with ddof", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
      mean = Nx.tensor([4.0, 3.0])

      result = Nx.covariance(input, mean, ddof: 1)

      assert_all_close(result, Nx.tensor([[6.125, 2.5], [2.5, 5.125]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "mean broadcast over the batch", %{conformance: opts} do
      input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)
      mean = Nx.tensor([4.0, 3.0])

      result = Nx.covariance(input, mean, [])

      expected =
        Nx.tensor(
          [
            [[53.333332, 90.666664], [90.666664, 174.66667]],
            [[4613.3335, 5826.6665], [5826.6665, 7374.6665]]
          ],
          type: :f32
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
      mean = Nx.tensor([4.0, 3.0])

      result = Nx.Defn.jit(fn t, m -> Nx.covariance(t, m, ddof: 1) end).(input, mean)

      assert_all_close(result, Nx.tensor([[6.125, 2.5], [2.5, 5.125]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end
  end

  describe "Nx.weighted_mean/2" do
    @tag :f32
    test "scalars", %{conformance: opts} do
      result = Nx.weighted_mean(Nx.tensor(42), Nx.tensor(2))

      assert_all_close(result, Nx.tensor(42.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "inexact result", %{conformance: opts} do
      result = Nx.weighted_mean(Nx.tensor([1, 2, 3]), Nx.tensor([3, 2, 1]))

      assert_all_close(result, Nx.tensor(1.6666666), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :vectorized
    test "vectorized integer input and weights", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 3], [1, 1, 1]]) |> Nx.vectorize(:x)
      weights = Nx.tensor([[1, 1, 1], [0, 0, 1]]) |> Nx.vectorize(:y)

      result = Nx.weighted_mean(input, weights)

      expected = Nx.tensor([[2.0, 3.0], [1.0, 1.0]]) |> Nx.vectorize([:x, :y])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.weighted_mean/3" do
    @tag :f32
    test "shape of input differs from shape of weights", %{conformance: opts} do
      input = Nx.iota({4, 6})
      weights = Nx.tensor([1, 2, 3, 4])

      result = Nx.weighted_mean(input, weights, axes: [0])

      assert_all_close(result, Nx.tensor([12.0, 13.0, 14.0, 15.0, 16.0, 17.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {6}
    end

    @tag :f32
    @tag :named_axes
    test "integers along a named axis", %{conformance: opts} do
      input = Nx.tensor([1, 2, 3], names: [:x])

      result = Nx.weighted_mean(input, Nx.tensor([4, 5, 6]), axes: [0])

      assert_all_close(result, Nx.tensor(2.1333334), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :u8
    @tag :named_axes
    test "unsigned integers", %{conformance: opts} do
      input = Nx.tensor([1, 2, 3], type: :u8, names: [:x])

      result = Nx.weighted_mean(input, Nx.tensor([1, 3, 5]), axes: [:x])

      assert_all_close(result, Nx.tensor(2.4444444), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "integer weights over an axis", %{conformance: opts} do
      result = Nx.weighted_mean(Nx.iota({3, 4}), Nx.tensor([1, 2, 3, 4]), axes: [1])

      assert_all_close(result, Nx.tensor([2.0, 6.0, 10.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "weights over two axes", %{conformance: opts} do
      result = Nx.weighted_mean(Nx.iota({2, 4, 4, 1}), Nx.broadcast(2, {4, 4}), axes: [1, 2])

      assert_all_close(result, Nx.tensor([[7.5], [23.5]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
    end

    @tag :f32
    @tag :named_axes
    test "negative axis with kept axes", %{conformance: opts} do
      input = Nx.tensor(Nx.iota({2, 2, 3}), names: [:x, :y, :z])
      weights = Nx.tensor([[[0, 1, 2], [1, 1, 0]], [[-1, 1, -1], [1, 1, -1]]])

      result = Nx.weighted_mean(input, weights, axes: [-1], keep_axes: true)

      expected = Nx.tensor([[[1.6666666], [3.5]], [[7.0], [8.0]]], names: [:x, :y, :z])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 1}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :f32
    test "weights with the input shape", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
      weights = Nx.tensor([[0.5, 1.0, 0.0], [2.0, 1.0, 3.0]])

      result = Nx.weighted_mean(input, weights, [])

      assert_all_close(result, Nx.tensor(4.4666667, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "promotes integers to floats", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      weights = Nx.tensor([[1, 1, 0], [2, 1, 3]])

      result = Nx.weighted_mean(input, weights, axes: [1])

      assert_all_close(result, Nx.tensor([1.5, 5.1666665], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "broadcasts weights over the other axes", %{conformance: opts} do
      input = Nx.iota({2, 3, 2}, type: :f32)
      weights = Nx.tensor([1.0, 0.5, 3.0])

      result = Nx.weighted_mean(input, weights, axes: [1])

      expected = Nx.tensor([[2.8888888, 3.8888888], [8.888889, 9.888889]], type: :f32)
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.iota({2, 2, 3}, type: :f32, names: [:x, :y, :z])
      weights = Nx.tensor([[[0, 1, 2], [1, 1, 0]], [[-1, 1, -1], [1, 1, -1]]], type: :f32)

      result = Nx.weighted_mean(input, weights, axes: [:z], keep_axes: true)

      expected =
        Nx.tensor([[[1.6666666], [3.5]], [[7.0], [8.0]]], type: :f32, names: [:x, :y, :z])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 1}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input and weights", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]) |> Nx.vectorize(:x)
      weights = Nx.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]) |> Nx.vectorize(:y)

      result = Nx.weighted_mean(input, weights, [])

      expected =
        Nx.tensor([[2.0, 3.0], [1.0, 1.0]], type: :f32)
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
      weights = Nx.tensor([[1.0, 0.5], [0.25, 2.0]])

      result = Nx.Defn.jit(fn t, w -> Nx.weighted_mean(t, w, axes: [0]) end).(input, weights)

      assert_all_close(result, Nx.tensor([1.4, 3.6], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.logsumexp/2" do
    @tag :f32
    test "removes the right axes", %{conformance: opts} do
      input = Nx.tensor([[[11.0], [12.0], [13.0]]])

      result = Nx.logsumexp(input, axes: [0])

      assert_all_close(result, Nx.tensor([[11.0], [12.0], [13.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 1}

      result = Nx.logsumexp(input, axes: [2])

      assert_all_close(result, Nx.tensor([[11.0, 12.0, 13.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 3}
    end

    @tag :f32
    @tag :nan_inf
    test "works with infinities", %{conformance: opts} do
      input =
        Nx.tensor([
          [:infinity, :infinity, :infinity],
          [:infinity, :infinity, :neg_infinity],
          [:infinity, :infinity, 0.0],
          [:infinity, :neg_infinity, :infinity],
          [:infinity, :neg_infinity, :neg_infinity],
          [:infinity, :neg_infinity, 0.0],
          [:infinity, 0.0, :infinity],
          [:infinity, 0.0, :neg_infinity],
          [:infinity, 0.0, 0.0],
          [:neg_infinity, :infinity, :infinity],
          [:neg_infinity, :infinity, :neg_infinity],
          [:neg_infinity, :infinity, 0.0],
          [:neg_infinity, :neg_infinity, :infinity],
          [:neg_infinity, :neg_infinity, :neg_infinity],
          [:neg_infinity, :neg_infinity, 0.0],
          [:neg_infinity, 0.0, :infinity],
          [:neg_infinity, 0.0, :neg_infinity],
          [:neg_infinity, 0.0, 0.0],
          [0.0, :infinity, :infinity],
          [0.0, :infinity, :neg_infinity],
          [0.0, :infinity, 0.0],
          [0.0, :neg_infinity, :infinity],
          [0.0, :neg_infinity, :neg_infinity],
          [0.0, :neg_infinity, 0.0],
          [0.0, 0.0, :infinity],
          [0.0, 0.0, :neg_infinity]
        ])

      result = Nx.logsumexp(input, axes: [1])

      expected =
        Nx.tensor([
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          :neg_infinity,
          0.0,
          :infinity,
          0.0,
          0.6931471824645996,
          :infinity,
          :infinity,
          :infinity,
          :infinity,
          0.0,
          0.6931471824645996,
          :infinity,
          0.6931471824645996
        ])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {26}
    end

    @tag :f32
    test "exp scaling factor as a tensor", %{conformance: opts} do
      input = Nx.tensor([1, 2, 3, 4, 5, 6])
      scaling_factor = Nx.tensor([-1, -1, -1, 1, 1, 1])

      result = Nx.logsumexp(input, exp_scaling_factor: scaling_factor)

      assert_all_close(result, Nx.tensor(6.356537, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

      result = Nx.logsumexp(input, [])

      assert_all_close(result, Nx.tensor(6.4561934, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "promotes integers to floats", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4], [5, 6]])

      result = Nx.logsumexp(input, axes: [0])

      assert_all_close(result, Nx.tensor([5.1429315, 6.1429315], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "large inputs", %{conformance: opts} do
      input = Nx.tensor([[1000.0, 1001.0], [-1000.0, -1001.0]])

      result = Nx.logsumexp(input, axes: [1])

      assert_all_close(result, Nx.tensor([1001.31323, -999.68677], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "exp scaling factor", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

      result = Nx.logsumexp(input, axes: [1], exp_scaling_factor: 0.5)

      assert_all_close(result, Nx.tensor([1.6201144, 3.6201146], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :nan_inf
    test "negative infinity", %{conformance: opts} do
      input = Nx.tensor([[:neg_infinity, :neg_infinity], [0.0, :neg_infinity]])

      result = Nx.logsumexp(input, axes: [1])

      assert_all_close(result, Nx.tensor([:neg_infinity, 0.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axes", %{conformance: opts} do
      input = Nx.iota({2, 2, 2}, type: :f32, names: [:x, :y, :z])

      result = Nx.logsumexp(input, axes: [:x, :z], keep_axes: true)

      expected = Nx.tensor([[[5.3314114], [7.3314114]]], type: :f32, names: [:x, :y, :z])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 1}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) |> Nx.vectorize(:x)

      result = Nx.logsumexp(input, axes: [0], keep_axes: true)

      expected =
        Nx.tensor([[2.3132617], [4.3132615], [6.3132615]], type: :f32) |> Nx.vectorize(:x)

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

      result = Nx.Defn.jit(fn t -> Nx.logsumexp(t, axes: [0]) end).(input)

      assert_all_close(result, Nx.tensor([3.126928, 4.126928], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "integer matrix without axes", %{conformance: opts} do
      result = Nx.logsumexp(Nx.tensor([[1, 2], [3, 4], [5, 6]]), [])

      assert_all_close(result, Nx.tensor(6.4561934, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "each axis of a named tensor", %{conformance: opts} do
      input = Nx.tensor([[1, 2], [3, 4], [5, 6]], names: [:x, :y])

      cases = [
        {[:x], Nx.tensor([5.1429315, 6.1429315], names: [:y])},
        {[:y], Nx.tensor([2.3132617, 4.3132615, 6.3132615], names: [:x])}
      ]

      for {axes, expected} <- cases do
        result = Nx.logsumexp(input, axes: axes)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end
  end

  describe "Nx.argmax/1" do
    @tag :f32
    @tag :jit
    test "compiled across types" do
      cases = [
        {Nx.tensor([1, 2, 3]), 2},
        {Nx.tensor([1, 2, 3], type: :s8), 2},
        {Nx.tensor([1, 2, 3], type: :u8), 2},
        {Nx.tensor([1.0, 2.0, 3.0]), 2},
        {Nx.tensor([1.0, 2.0, 3.0], type: :f32), 2},
        {Nx.tensor([1.0, 2.0, 3.0], type: :bf16), 2},
        {Nx.tensor([[1, 2, 3], [4, 5, 6]]), 5}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.argmax(t) end).(input)

        assert_equal(result, Nx.tensor(expected))
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.argmax/2" do
    @tag :jit
    test "compiled over an axis" do
      input = Nx.tensor([[[1, 1, 1], [1, 1, 3]], [[6, 2, 3], [2, 8, 3]]])

      result = Nx.Defn.jit(fn t -> Nx.argmax(t, axis: 1) end).(input)

      assert_equal(result, Nx.tensor([[0, 0, 1], [0, 1, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :jit
    test "compiled with tie_break: :high" do
      input = Nx.tensor([[1, 2, 2], [1, 2, 2]])

      result = Nx.Defn.jit(fn t -> Nx.argmax(t, axis: 1) end).(input)

      assert_equal(result, Nx.tensor([1, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}

      result = Nx.Defn.jit(fn t -> Nx.argmax(t, axis: 1, tie_break: :high) end).(input)

      assert_equal(result, Nx.tensor([2, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :jit
    test "compiled with a kept axis" do
      input = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

      result = Nx.Defn.jit(fn t -> Nx.argmax(t, axis: 1, keep_axis: true) end).(input)

      assert_equal(result, Nx.tensor([[[0, 0, 0]], [[0, 1, 0]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end

    @tag :f32
    @tag :nan_inf
    test "works with non finites" do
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

      result = Nx.argmax(input, axis: 1)

      assert_equal(result, Nx.tensor([1, 1, 2, 2, 0, 1, 0, 0, 0, 1, 0, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {12}
    end

    test "reduces over the first axis" do
      input = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

      result = Nx.argmax(input, axis: 0)

      assert_equal(result, Nx.tensor([[1, 0, 0], [1, 1, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :vectorized
    test "keeps the reduced axis of vectorized input" do
      input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

      result = Nx.argmax(input, keep_axis: true)

      expected = Nx.tensor([[2], [0]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "index in the flattened tensor" do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.argmax(input, [])

      assert_equal(result, Nx.tensor(4))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "along an axis" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])

      result = Nx.argmax(input, axis: 1)

      assert_equal(result, Nx.tensor([0, 1, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "ties prefer the lower index" do
      input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

      result = Nx.argmax(input, axis: 1)

      assert_equal(result, Nx.tensor([1, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "ties prefer the higher index" do
      input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

      result = Nx.argmax(input, axis: 1, tie_break: :high)

      assert_equal(result, Nx.tensor([2, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :u8
    test "unsigned integers with an s64 result" do
      input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

      result = Nx.argmax(input, axis: 0, type: :s64)

      assert_equal(result, Nx.tensor([0, 1, 0], type: :s64))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite values" do
      input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])

      result = Nx.argmax(input, axis: 1)

      assert_equal(result, Nx.tensor([0, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis" do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.argmax(input, axis: :column, keep_axis: true)

      assert_equal(result, Nx.tensor([[2], [0]], type: :s32, names: [:row, :column]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.argmax(input, axis: 0)

      assert_equal(result, Nx.tensor([0, 1], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled" do
      input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

      result = Nx.Defn.jit(fn t -> Nx.argmax(t, axis: 1) end).(input)

      assert_equal(result, Nx.tensor([1, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    test "keeps the axis of the whole tensor" do
      input = Nx.tensor([3, 1, 2])

      for tie_break <- [:low, :high] do
        opts = [keep_axis: true, tie_break: tie_break]

        assert_equal(Nx.argmax(input, opts), Nx.tensor([0]))
        assert_equal(Nx.argmin(input, opts), Nx.tensor([1]))
        assert Nx.shape(Nx.argmax(input, opts)) == {1}
        assert Nx.shape(Nx.argmin(input, opts)) == {1}
      end
    end

    @tag :vectorized
    test "keeps every axis of vectorized matrices and scalars" do
      matrices =
        Nx.vectorize(
          Nx.tensor([[[1, 9], [3, 4]], [[5, 6], [8, 2]]], names: [:batch, :x, :y]),
          :batch
        )

      scalars = Nx.vectorize(Nx.tensor([4, 5]), :batch)

      for {fun, indices} <- [{&Nx.argmax/2, [1, 2]}, {&Nx.argmin/2, [0, 3]}] do
        result = fun.(matrices, keep_axis: true)

        assert Nx.shape(result) == {1, 1}
        assert Nx.names(result) == [:x, :y]
        assert_equal(Nx.devectorize(result), Nx.tensor(Enum.map(indices, &[[&1]])))

        assert_equal(Nx.devectorize(fun.(scalars, keep_axis: true)), Nx.tensor([0, 0]))
        assert_equal(fun.(Nx.tensor(4), keep_axis: true), Nx.tensor(0))
      end
    end

    test "scalar" do
      result = Nx.argmax(Nx.tensor(4), [])

      assert_equal(result, Nx.tensor(0))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "axes and the low tie break" do
      input =
        Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

      cases = [
        {[axis: :z], Nx.tensor([[0, 2], [0, 1]], names: [:x, :y])},
        {[axis: :y, tie_break: :low], Nx.tensor([[0, 0, 0], [0, 1, 0]], names: [:x, :z])}
      ]

      for {opts, expected} <- cases do
        result = Nx.argmax(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end

    @tag :named_axes
    test "high tie break with u32 indices" do
      input =
        Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

      result = Nx.argmax(input, axis: :y, tie_break: :high, type: :u32)

      assert_equal(result, Nx.tensor([[0, 0, 1], [0, 1, 1]], type: :u32, names: [:x, :z]))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :z]
    end

    @tag :vectorized
    test "vectorized axis" do
      input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

      result = Nx.argmax(input, axis: 0)

      assert_equal(result, Nx.tensor([2, 0]) |> Nx.vectorize(:x))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.argmin/1" do
    @tag :f32
    @tag :jit
    test "compiled across types" do
      cases = [
        {Nx.tensor([1, 2, 3]), 0},
        {Nx.tensor([1, 2, 3], type: :s8), 0},
        {Nx.tensor([1, 2, 3], type: :u8), 0},
        {Nx.tensor([1.0, 2.0, 3.0]), 0},
        {Nx.tensor([1.0, 2.0, 3.0], type: :f32), 0},
        {Nx.tensor([1.0, 2.0, 3.0], type: :bf16), 0},
        {Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0}
      ]

      for {input, expected} <- cases do
        result = Nx.Defn.jit(fn t -> Nx.argmin(t) end).(input)

        assert_equal(result, Nx.tensor(expected))
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.argmin/2" do
    @tag :jit
    test "compiled over an axis" do
      input = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

      result = Nx.Defn.jit(fn t -> Nx.argmin(t, axis: 1) end).(input)

      assert_equal(result, Nx.tensor([[1, 1, 0], [1, 0, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :jit
    test "compiled with a kept axis" do
      input = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

      result = Nx.Defn.jit(fn t -> Nx.argmin(t, axis: 1, keep_axis: true) end).(input)

      assert_equal(result, Nx.tensor([[[1, 1, 0]], [[1, 0, 0]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end

    @tag :f32
    @tag :nan_inf
    test "works with non finites" do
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

      result = Nx.argmin(input, axis: 1)

      assert_equal(result, Nx.tensor([0, 1, 0, 0, 2, 1, 1, 1, 0, 1, 0, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {12}
    end

    test "reduces over the first axis" do
      input = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

      result = Nx.argmin(input, axis: 0)

      assert_equal(result, Nx.tensor([[0, 0, 0], [0, 0, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :vectorized
    test "keeps the reduced axis of vectorized input" do
      input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

      result = Nx.argmin(input, keep_axis: true)

      expected = Nx.tensor([[0], [2]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "index in the flattened tensor" do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])

      result = Nx.argmin(input, [])

      assert_equal(result, Nx.tensor(5))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    @tag :named_axes
    test "compiled, keeps every axis of a named matrix" do
      input = Nx.tensor([[1, 9], [3, 4]], names: [:x, :y])

      for {fun, index} <- [{&Nx.argmax/2, 1}, {&Nx.argmin/2, 0}] do
        result = Nx.Defn.jit(&fun.(&1, keep_axis: true)).(input)

        assert_equal(result, Nx.tensor([[index]]))
        assert Nx.shape(result) == {1, 1}
        assert Nx.names(result) == [:x, :y]
      end
    end

    test "along an axis" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])

      result = Nx.argmin(input, axis: 1)

      assert_equal(result, Nx.tensor([1, 2, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "ties prefer the lower index" do
      input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

      result = Nx.argmin(input, axis: 1)

      assert_equal(result, Nx.tensor([0, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "ties prefer the higher index" do
      input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

      result = Nx.argmin(input, axis: 1, tie_break: :high)

      assert_equal(result, Nx.tensor([3, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :u8
    test "unsigned integers with an s64 result" do
      input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

      result = Nx.argmin(input, axis: 0, type: :s64)

      assert_equal(result, Nx.tensor([1, 0, 1], type: :s64))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite values" do
      input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])

      result = Nx.argmin(input, axis: 1)

      assert_equal(result, Nx.tensor([2, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis" do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.argmin(input, axis: :column, keep_axis: true)

      assert_equal(result, Nx.tensor([[0], [1]], type: :s32, names: [:row, :column]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.argmin(input, axis: 0)

      assert_equal(result, Nx.tensor([1, 2], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled" do
      input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

      result = Nx.Defn.jit(fn t -> Nx.argmin(t, axis: 1) end).(input)

      assert_equal(result, Nx.tensor([0, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    test "scalar" do
      result = Nx.argmin(Nx.tensor(4), [])

      assert_equal(result, Nx.tensor(0))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "axes and the low tie break" do
      input =
        Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

      cases = [
        {[axis: :z], Nx.tensor([[1, 1], [1, 2]], names: [:x, :y])},
        {[axis: :y, tie_break: :low], Nx.tensor([[1, 1, 0], [1, 0, 0]], names: [:x, :z])}
      ]

      for {opts, expected} <- cases do
        result = Nx.argmin(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
        assert Nx.names(result) == Nx.names(expected)
      end
    end

    @tag :named_axes
    test "high tie break with u32 indices" do
      input =
        Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

      result = Nx.argmin(input, axis: :y, tie_break: :high, type: :u32)

      assert_equal(result, Nx.tensor([[1, 1, 1], [1, 0, 1]], type: :u32, names: [:x, :z]))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :z]
    end

    @tag :vectorized
    test "vectorized axis" do
      input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

      result = Nx.argmin(input, axis: 0)

      assert_equal(result, Nx.tensor([0, 2]) |> Nx.vectorize(:x))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.median/2" do
    test "uses optional keep axis with unsorted tensor" do
      input = Nx.tensor([[[4, 5, 8], [1, 6, 7]], [[3, 9, 2], [7, 5, 6]]])

      result = Nx.median(input, axis: -1, keep_axis: true)

      assert_equal(result, Nx.tensor([[[5], [6]], [[3], [6]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 1}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])

      result = Nx.median(input, [])

      assert_all_close(result, Nx.tensor(2.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "odd length" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])

      result = Nx.median(input, axis: 0)

      assert_equal(result, Nx.tensor([4, 5, 1], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "even length", %{conformance: opts} do
      input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])

      result = Nx.median(input, axis: 1)

      assert_all_close(result, Nx.tensor([3.5, 1.5], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f64
    test "even length floats", %{conformance: opts} do
      input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)

      result = Nx.median(input, axis: 1)

      assert_all_close(result, Nx.tensor([3.75, 1.5], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.median(input, axis: :column, keep_axis: true)

      expected = Nx.tensor([[2.0], [2.0]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.median(input, axis: 0)

      assert_equal(result, Nx.tensor([3, 2], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])

      result = Nx.Defn.jit(fn t -> Nx.median(t, axis: 1) end).(input)

      assert_all_close(result, Nx.tensor([2.0, 0.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    test "scalar" do
      result = Nx.median(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "flattened tensor", %{conformance: opts} do
      result = Nx.median(Nx.iota({2, 3, 3}), [])

      assert_all_close(result, Nx.tensor(8.5, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "each axis of a named tensor", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

      result = Nx.median(input, axis: 0)

      assert_all_close(result, Nx.tensor([2.5, 3.5, 4.5], names: [:y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:y]

      result = Nx.median(input, axis: :y)

      assert_equal(result, Nx.tensor([2, 5], names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [:x]

      result = Nx.median(Nx.iota({2, 2, 3}, names: [:x, :y, :z]), axis: :x)

      expected = Nx.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], names: [:y, :z])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:y, :z]
    end
  end

  describe "Nx.mode/2" do
    @tag :vectorized
    test "vectorized input over the first inner axis" do
      input =
        Nx.tensor([[[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]], [[1, 2, 2, 2, 5], [5, 2, 2, 2, 1]]])
        |> Nx.vectorize(:x)

      result = Nx.mode(input, axis: 0)

      expected =
        Nx.tensor([[1, 1, 2, 3, 1], [1, 2, 2, 2, 1]], type: :s32, names: [:x, nil])
        |> Nx.vectorize([:x])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :vectorized
    test "vectorized input over the second inner axis" do
      input =
        Nx.tensor([[[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]], [[1, 2, 2, 2, 5], [5, 2, 2, 2, 1]]])
        |> Nx.vectorize(:x)

      result = Nx.mode(input, axis: 1)

      expected = Nx.tensor([[2, 1], [2, 2]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    test "axis" do
      result = Nx.tensor([[1, 2, 3]]) |> Nx.mode(axis: 0)

      assert_equal(result, Nx.tensor([1, 2, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}

      result = Nx.tensor([[1, 2, 3]]) |> Nx.mode(axis: 0, keep_axis: true)

      assert_equal(result, Nx.tensor([[1, 2, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3}

      result = Nx.mode(Nx.tensor([[1], [2], [1], [3]]), axis: 1)

      assert_equal(result, Nx.tensor([1, 2, 1, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end

    test "keep_axis" do
      result = Nx.mode(Nx.tensor(1), keep_axis: true)

      assert_equal(result, Nx.tensor([1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}

      result = Nx.mode(Nx.tensor([[[1]]]), keep_axis: true)

      assert_equal(result, Nx.tensor([[[1]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1, 1}
    end

    @tag :f32
    test "all elements", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])

      result = Nx.mode(input, [])

      assert_all_close(result, Nx.tensor(2.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "odd length" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])

      result = Nx.mode(input, axis: 0)

      assert_equal(result, Nx.tensor([2, -1, -6], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "even length" do
      input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])

      result = Nx.mode(input, axis: 1)

      assert_equal(result, Nx.tensor([-1, -6], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f64
    test "even length floats", %{conformance: opts} do
      input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)

      result = Nx.mode(input, axis: 1)

      assert_all_close(result, Nx.tensor([-1.25, -6.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

      result = Nx.mode(input, axis: :column, keep_axis: true)

      expected = Nx.tensor([[1.0], [2.0]], type: :f32, names: [:row, :column])
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

      result = Nx.mode(input, axis: 0)

      assert_equal(result, Nx.tensor([-1, -6], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])

      result = Nx.Defn.jit(fn t -> Nx.mode(t, axis: 1) end).(input)

      assert_all_close(result, Nx.tensor([1.0, -8.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    test "scalar" do
      result = Nx.mode(Nx.tensor(42), [])

      assert_equal(result, Nx.tensor(42))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "single element matrix" do
      result = Nx.mode(Nx.tensor([[1]]), [])

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "matrix without an axis" do
      input = Nx.tensor([[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]])

      result = Nx.mode(input, [])

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "each axis of a matrix" do
      input = Nx.tensor([[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]])

      cases = [
        {0, Nx.tensor([1, 1, 2, 3, 1])},
        {1, Nx.tensor([2, 1])}
      ]

      for {axis, expected} <- cases do
        result = Nx.mode(input, axis: axis)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end
  end
end
