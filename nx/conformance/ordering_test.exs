defmodule Nx.Conformance.OrderingTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.top_k/2" do
    @tag :jit
    test "compiled top 1 values and indices" do
      top_1 = Nx.Defn.jit(fn t -> Nx.top_k(t, k: 1) end)

      cases = [
        {Nx.iota({5}), Nx.tensor([4])},
        {Nx.iota({5, 5}, axis: 1), Nx.broadcast(4, {5, 1})},
        {Nx.iota({5, 5, 5}, axis: 2), Nx.broadcast(4, {5, 5, 1})}
      ]

      for {input, expected} <- cases do
        {values, indices} = top_1.(input)

        for result <- [values, indices] do
          assert_equal(result, expected)
          assert Nx.type(result) == {:s, 32}
          assert Nx.shape(result) == Nx.shape(expected)
        end
      end
    end

    test "top 2 of a vector" do
      {values, indices} = Nx.top_k(Nx.tensor([1, 2, 3, 4, 5]), k: 2)

      assert_equal(values, Nx.tensor([5, 4]))
      assert Nx.type(values) == {:s, 32}
      assert Nx.shape(values) == {2}

      assert_equal(indices, Nx.tensor([4, 3]))
      assert Nx.type(indices) == {:s, 32}
      assert Nx.shape(indices) == {2}
    end

    @tag :f32
    @tag :nan_inf
    test "non-finite values", %{conformance: opts} do
      {values, indices} = Nx.top_k(Nx.tensor([:nan, :neg_infinity, :infinity, 0.0]), k: 3)

      assert_all_close(
        values,
        Nx.tensor([:nan, :infinity, 0.0]),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(values) == {:f, 32}
      assert Nx.shape(values) == {3}

      assert_equal(indices, Nx.tensor([0, 2, 3]))
      assert Nx.type(indices) == {:s, 32}
      assert Nx.shape(indices) == {3}
    end
  end

  describe "Nx.argsort/2" do
    @tag :f32
    @tag :jit
    test "compiled 1d tensor" do
      result = Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 0) end).(Nx.tensor([0, 5, 2, 1, 3, 4]))

      assert_equal(result, Nx.tensor([0, 3, 2, 4, 5, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {6}
    end

    @tag :f32
    @tag :jit
    test "compiled along the first axis" do
      result = Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 0) end).(Nx.tensor([[3, 1, 7], [2, 5, 4]]))

      assert_equal(result, Nx.tensor([[1, 0, 1], [0, 1, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled along the second axis" do
      result = Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 1) end).(Nx.tensor([[3, 1, 7], [2, 5, 4]]))

      assert_equal(result, Nx.tensor([[1, 0, 2], [0, 2, 1]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled ascending along the second axis" do
      result =
        Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 1, direction: :asc) end).(
          Nx.tensor([[3, 1, 7], [2, 5, 4]])
        )

      assert_equal(result, Nx.tensor([[1, 0, 2], [0, 2, 1]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled along the last axis of a rank-three tensor" do
      result =
        Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 2) end).(
          Nx.tensor([[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]])
        )

      assert_equal(
        result,
        Nx.tensor([[[2, 0, 1], [0, 2, 1], [1, 2, 0]], [[0, 2, 1], [1, 0, 2], [1, 0, 2]]])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled float tensor" do
      result =
        Nx.Defn.jit(fn t -> Nx.argsort(t, axis: 0) end).(
          Nx.tensor([42.0, 23.0, 16.0, 15.0, 8.0, 4.0])
        )

      assert_equal(result, Nx.tensor([5, 4, 3, 2, 1, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {6}
    end

    @tag :f32
    @tag :nan_inf
    test "non-finite values in descending order" do
      result = Nx.argsort(Nx.tensor([:nan, :neg_infinity, :infinity, 0.0]), direction: :desc)

      assert_equal(result, Nx.tensor([0, 2, 3, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :named_axes
    test "first axis of a non-symmetric tensor" do
      input =
        Nx.tensor(
          [
            [[4, 5], [2, 5], [5, 0]],
            [[1, 9], [2, 1], [2, 1]],
            [[0, -1], [-1, 0], [0, -1]],
            [[-1, 0], [0, -1], [-1, 0]]
          ],
          names: [:x, :y, :z]
        )

      result = Nx.argsort(input, axis: :x)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[3, 2], [2, 3], [3, 2]],
            [[2, 3], [3, 2], [2, 0]],
            [[1, 0], [0, 1], [1, 3]],
            [[0, 1], [1, 0], [0, 1]]
          ],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "u32 indices" do
      input = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

      result = Nx.argsort(input, axis: :y, direction: :asc, type: :u32)

      assert_equal(result, Nx.tensor([[1, 0, 2], [0, 2, 1]], type: :u32, names: [:x, :y]))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "stable along axis x" do
      input =
        Nx.tensor(
          [[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]],
          names: [:x, :y, :z]
        )

      result = Nx.argsort(input, axis: :x, stable: true)

      assert_equal(
        result,
        Nx.tensor([[[1, 0, 0], [0, 1, 0], [1, 0, 0]], [[0, 1, 1], [1, 0, 1], [0, 1, 1]]],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "stable along axis y" do
      input =
        Nx.tensor(
          [[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]],
          names: [:x, :y, :z]
        )

      result = Nx.argsort(input, axis: :y, stable: true)

      assert_equal(
        result,
        Nx.tensor([[[1, 2, 0], [0, 0, 2], [2, 1, 1]], [[0, 1, 1], [1, 2, 2], [2, 0, 0]]],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "indices along each matrix axis" do
      input = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

      cases = [
        {:x, Nx.tensor([[1, 0, 1], [0, 1, 0]], names: [:x, :y])},
        {:y, Nx.tensor([[1, 0, 2], [0, 2, 1]], names: [:x, :y])}
      ]

      for {axis, expected} <- cases do
        result = Nx.argsort(input, axis: axis)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
        assert Nx.names(result) == [:x, :y]
      end
    end

    test "descending along the second axis" do
      tensor = Nx.tensor([[[1, 2], [3, 4], [5, 6]]])
      result = Nx.argsort(tensor, axis: 1, direction: :desc)

      assert_equal(result, Nx.tensor([[[2, 2], [1, 1], [0, 0]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end

    test "descending along the third axis" do
      tensor = Nx.tensor([[[1, 2], [3, 4], [5, 6]]])
      result = Nx.argsort(tensor, axis: 2, direction: :desc)

      assert_equal(result, Nx.tensor([[[1, 0], [1, 0], [1, 0]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end
  end

  describe "Nx.sort/2" do
    @tag :f32
    @tag :jit
    test "compiled 1d tensor" do
      result = Nx.Defn.jit(fn t -> Nx.sort(t, axis: 0) end).(Nx.tensor([0, 5, 2, 1, 3, 4]))

      assert_equal(result, Nx.tensor([0, 1, 2, 3, 4, 5]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {6}
    end

    @tag :f32
    @tag :jit
    test "compiled along the first axis" do
      result = Nx.Defn.jit(fn t -> Nx.sort(t, axis: 0) end).(Nx.tensor([[3, 1, 7], [2, 5, 4]]))

      assert_equal(result, Nx.tensor([[2, 1, 4], [3, 5, 7]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled along the second axis" do
      result = Nx.Defn.jit(fn t -> Nx.sort(t, axis: 1) end).(Nx.tensor([[3, 1, 7], [2, 5, 4]]))

      assert_equal(result, Nx.tensor([[1, 3, 7], [2, 4, 5]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled ascending along the second axis" do
      result =
        Nx.Defn.jit(fn t -> Nx.sort(t, axis: 1, direction: :asc) end).(
          Nx.tensor([[3, 1, 7], [2, 5, 4]])
        )

      assert_equal(result, Nx.tensor([[1, 3, 7], [2, 4, 5]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled along the last axis of a rank-three tensor" do
      result =
        Nx.Defn.jit(fn t -> Nx.sort(t, axis: 2) end).(
          Nx.tensor([[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]])
        )

      assert_equal(
        result,
        Nx.tensor([[[2, 4, 5], [2, 3, 5], [0, 2, 5]], [[1, 8, 9], [1, 2, 3], [1, 2, 4]]])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    @tag :f32
    @tag :nan_inf
    test "non-finite values in descending order", %{conformance: opts} do
      result = Nx.sort(Nx.tensor([:nan, :neg_infinity, 0.0, :infinity]), direction: :desc)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, 0.0, :neg_infinity]),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :named_axes
    test "first axis of a non-symmetric tensor" do
      input =
        Nx.tensor(
          [
            [[4, 5], [2, 5], [5, 0]],
            [[1, 9], [2, 1], [2, 1]],
            [[0, -1], [-1, 0], [0, -1]],
            [[-1, 0], [0, -1], [-1, 0]]
          ],
          names: [:x, :y, :z]
        )

      result = Nx.sort(input, axis: :x)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[-1, -1], [-1, -1], [-1, -1]],
            [[0, 0], [0, 0], [0, 0]],
            [[1, 5], [2, 1], [2, 0]],
            [[4, 9], [2, 5], [5, 1]]
          ],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "axis x of a rank-three tensor" do
      input =
        Nx.tensor(
          [[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]],
          names: [:x, :y, :z]
        )

      result = Nx.sort(input, axis: :x)

      assert_equal(
        result,
        Nx.tensor([[[1, 5, 2], [2, 1, 3], [2, 0, 2]], [[4, 9, 8], [2, 5, 3], [5, 1, 4]]],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "axis y of a rank-three tensor" do
      input =
        Nx.tensor(
          [[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]],
          names: [:x, :y, :z]
        )

      result = Nx.sort(input, axis: :y)

      assert_equal(
        result,
        Nx.tensor([[[2, 0, 2], [4, 5, 2], [5, 5, 3]], [[1, 1, 3], [2, 1, 4], [2, 9, 8]]],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "ascending order along each matrix axis" do
      input = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

      cases = [
        {[axis: :x], Nx.tensor([[2, 1, 4], [3, 5, 7]], names: [:x, :y])},
        {[axis: :y], Nx.tensor([[1, 3, 7], [2, 4, 5]], names: [:x, :y])},
        {[axis: :y, direction: :asc], Nx.tensor([[1, 3, 7], [2, 4, 5]], names: [:x, :y])}
      ]

      for {opts, expected} <- cases do
        result = Nx.sort(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
        assert Nx.names(result) == [:x, :y]
      end
    end

    @tag :named_axes
    test "last axis of a rank-three tensor" do
      input =
        Nx.tensor(
          [[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]],
          names: [:x, :y, :z]
        )

      result = Nx.sort(input, axis: :z)

      assert_equal(
        result,
        Nx.tensor(
          [[[2, 4, 5], [2, 3, 5], [0, 2, 5]], [[1, 8, 9], [1, 2, 3], [1, 2, 4]]],
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
      assert Nx.names(result) == [:x, :y, :z]
    end
  end

  describe "Nx.sort/1" do
    test "integer vector" do
      result = Nx.sort(Nx.tensor([3, 2, 1, 0]))

      assert_equal(result, Nx.tensor([0, 1, 2, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "non-finite values", %{conformance: opts} do
      result = Nx.sort(Nx.tensor([:nan, :neg_infinity, 0.0, :infinity]))

      assert_all_close(
        result,
        Nx.tensor([:neg_infinity, 0.0, :infinity, :nan]),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.argsort/1" do
    @tag :f32
    @tag :nan_inf
    test "non-finite values" do
      result = Nx.argsort(Nx.tensor([:nan, :neg_infinity, :infinity, 0.0]))

      assert_equal(result, Nx.tensor([1, 3, 2, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.cumulative_max/2" do
    test "along the first axis" do
      result = Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)

      assert_equal(result, Nx.tensor([[2, 3, 1], [2, 3, 2], [2, 3, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "reversed along the first axis" do
      result =
        Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0, reverse: true)

      assert_equal(result, Nx.tensor([[2, 3, 3], [2, 3, 3], [2, 1, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    test "vectorized rows" do
      input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x)

      result = Nx.cumulative_max(input, axis: 0)

      expected =
        Nx.tensor([[2, 3, 3], [1, 3, 3], [2, 2, 3]], names: [:x, nil]) |> Nx.vectorize([:x])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "running maximum in both directions" do
      input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]])

      cases = [
        {[axis: 1], Nx.tensor([[2, 3, 3], [1, 3, 3], [2, 2, 3]])},
        {[axis: 1, reverse: true], Nx.tensor([[3, 3, 1], [3, 3, 2], [3, 3, 3]])}
      ]

      for {opts, expected} <- cases do
        result = Nx.cumulative_max(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {3, 3}
      end
    end
  end

  describe "Nx.cumulative_min/2" do
    test "along the first axis" do
      result = Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)

      assert_equal(result, Nx.tensor([[2, 3, 1], [1, 3, 1], [1, 1, 1]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "reversed along the first axis" do
      result =
        Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0, reverse: true)

      assert_equal(result, Nx.tensor([[1, 1, 1], [1, 1, 2], [2, 1, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    test "vectorized rows" do
      input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x)

      result = Nx.cumulative_min(input, axis: 0)

      expected =
        Nx.tensor([[2, 2, 1], [1, 1, 1], [2, 1, 1]], names: [:x, nil]) |> Nx.vectorize([:x])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "running minimum in both directions" do
      input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]])

      cases = [
        {[axis: 1], Nx.tensor([[2, 2, 1], [1, 1, 1], [2, 1, 1]])},
        {[axis: 1, reverse: true], Nx.tensor([[1, 1, 1], [1, 2, 2], [1, 1, 3]])}
      ]

      for {opts, expected} <- cases do
        result = Nx.cumulative_min(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {3, 3}
      end
    end
  end

  describe "Nx.cumulative_product/2" do
    test "along the first axis" do
      result = Nx.cumulative_product(Nx.iota({3, 3}), axis: 0)

      assert_equal(result, Nx.tensor([[0, 1, 2], [0, 4, 10], [0, 28, 80]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "reversed along the first axis" do
      result = Nx.cumulative_product(Nx.iota({3, 3}), axis: 0, reverse: true)

      assert_equal(result, Nx.tensor([[0, 28, 80], [18, 28, 40], [6, 7, 8]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    test "vectorized rows" do
      input = Nx.tensor([[2, 3, 0], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x)

      result = Nx.cumulative_product(input, axis: 0)

      expected =
        Nx.tensor([[2, 6, 0], [1, 3, 6], [2, 2, 6]], names: [:x, nil]) |> Nx.vectorize([:x])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "multiplies each row in both directions" do
      input = Nx.iota({3, 3})

      cases = [
        {[axis: 1], Nx.tensor([[0, 0, 0], [3, 12, 60], [6, 42, 336]])},
        {[axis: 1, reverse: true], Nx.tensor([[0, 2, 2], [60, 20, 5], [336, 56, 8]])}
      ]

      for {opts, expected} <- cases do
        result = Nx.cumulative_product(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {3, 3}
      end
    end
  end

  describe "Nx.cumulative_sum/2" do
    test "along the first axis" do
      result = Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0)

      assert_equal(result, Nx.tensor([[0, 1, 2], [3, 5, 7], [9, 12, 15]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "reversed along the first axis" do
      result = Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0, reverse: true)

      assert_equal(result, Nx.tensor([[9, 12, 15], [9, 11, 13], [6, 7, 8]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    test "vectorized rows" do
      input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x)

      result = Nx.cumulative_sum(input, axis: 0)

      expected =
        Nx.tensor([[2, 5, 6], [1, 4, 6], [2, 3, 6]], names: [:x, nil]) |> Nx.vectorize([:x])

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "sums each row in both directions" do
      input = Nx.iota({3, 3})

      cases = [
        {[axis: 1], Nx.tensor([[0, 1, 3], [3, 7, 12], [6, 13, 21]])},
        {[axis: 1, reverse: true], Nx.tensor([[3, 3, 2], [12, 9, 5], [21, 15, 8]])}
      ]

      for {opts, expected} <- cases do
        result = Nx.cumulative_sum(input, opts)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {3, 3}
      end
    end

    @tag :f32
    @tag :vectorized
    test "vectorized float input", %{conformance: opts} do
      input = Nx.tensor([[1.5, -2.0, 0.5], [4.0, 1.0, -3.0]]) |> Nx.vectorize(:batch)

      result = Nx.cumulative_sum(input, axis: 0)

      expected = Nx.tensor([[1.5, -0.5, 0.0], [4.0, 5.0, 2.0]]) |> Nx.vectorize(:batch)
      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.diff/1" do
    test "vector" do
      result = Nx.diff(Nx.tensor([1, 2, 4, 7, 0]))

      assert_equal(result, Nx.tensor([1, 2, 3, -7]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end

    test "matrix" do
      result = Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]))

      assert_equal(result, Nx.tensor([[2, 3, 4], [5, 1, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.diff/2" do
    test "second order" do
      result = Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 2)

      assert_equal(result, Nx.tensor([1, 1, -10]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "matrix along the first axis" do
      result = Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]), axis: 0)

      assert_equal(result, Nx.tensor([[-1, 2, 0, -2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 4}
    end

    test "order zero" do
      result = Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 0)

      assert_equal(result, Nx.tensor([1, 2, 4, 7, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end
  end

  describe "Nx.top_k/1" do
    @tag :f32
    test "top value of each row", %{conformance: opts} do
      {values, indices} = Nx.top_k(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

      assert_all_close(values, Nx.tensor([[3.0], [6.0]]), opts)
      assert Nx.type(values) == {:f, 32}
      assert Nx.shape(values) == {2, 1}

      assert_equal(indices, Nx.tensor([[2], [2]]))
      assert Nx.type(indices) == {:s, 32}
      assert Nx.shape(indices) == {2, 1}
    end
  end
end
