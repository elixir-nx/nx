defmodule Nx.Conformance.ShapeTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  import Nx.Defn, only: [defn: 2]

  setup :__conformance__

  defn double_n_times(x, n) do
    {_, result} =
      while {i = n, result = x}, i > 0 do
        {i - 1, result * 2}
      end

    result
  end

  describe "Nx.concatenate/2" do
    @tag :jit
    test "compiled first axis" do
      t1 = Nx.iota({2, 2, 2})
      t2 = Nx.iota({1, 2, 2})
      t3 = Nx.iota({1, 2, 2})

      result =
        Nx.Defn.jit(fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 0) end).(t1, t2, t3)

      assert_equal(
        result,
        Nx.tensor([[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]], [[0, 1], [2, 3]]])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 2, 2}
    end

    @tag :jit
    test "compiled second axis" do
      t1 = Nx.iota({1, 3, 2})
      t2 = Nx.iota({1, 1, 2})
      t3 = Nx.iota({1, 2, 2})

      result =
        Nx.Defn.jit(fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 1) end).(t1, t2, t3)

      assert_equal(result, Nx.tensor([[[0, 1], [2, 3], [4, 5], [0, 1], [0, 1], [2, 3]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 6, 2}

      t1 = Nx.iota({2, 2, 2})
      t2 = Nx.add(t1, 10)
      t3 = Nx.add(t1, 20)

      result =
        Nx.Defn.jit(fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 1) end).(t1, t2, t3)

      assert_equal(
        result,
        Nx.tensor([
          [[0, 1], [2, 3], [10, 11], [12, 13], [20, 21], [22, 23]],
          [[4, 5], [6, 7], [14, 15], [16, 17], [24, 25], [26, 27]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 6, 2}
    end

    @tag :jit
    test "compiled third axis" do
      t1 = Nx.iota({2, 1, 4})
      t2 = Nx.iota({2, 1, 1})
      t3 = Nx.iota({2, 1, 3})

      result =
        Nx.Defn.jit(fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 2) end).(t1, t2, t3)

      assert_equal(result, Nx.tensor([[[0, 1, 2, 3, 0, 0, 1, 2]], [[4, 5, 6, 7, 1, 3, 4, 5]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 8}
    end

    @tag :jit
    test "compiled one input" do
      result = Nx.Defn.jit(fn t1 -> Nx.concatenate([t1], axis: 2) end).(Nx.iota({2, 1, 4}))

      assert_equal(result, Nx.tensor([[[0, 1, 2, 3]], [[4, 5, 6, 7]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :f32
    @tag :jit
    test "compiled mixed types", %{conformance: opts} do
      t1 = Nx.iota({2, 2, 2}, type: {:f, 32})
      t2 = Nx.iota({1, 2, 2}, type: {:u, 8})
      t3 = Nx.iota({1, 2, 2}, type: {:bf, 16})

      result =
        Nx.Defn.jit(fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 0) end).(t1, t2, t3)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 1.0], [2.0, 3.0]],
            [[4.0, 5.0], [6.0, 7.0]],
            [[0.0, 1.0], [2.0, 3.0]],
            [[0.0, 1.0], [2.0, 3.0]]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4, 2, 2}
    end

    @tag :jit
    test "compiled constants" do
      result = Nx.Defn.jit(fn -> Nx.concatenate([Nx.tensor([1]), Nx.tensor([2])], axis: 0) end).()

      assert_equal(result, Nx.tensor([1, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "named axis with mixed types", %{conformance: opts} do
      t1 = Nx.iota({2, 2, 2}, names: [:x, :y, :z], type: :f32)
      t2 = Nx.iota({1, 2, 2}, names: [:x, :y, :z], type: :u8)
      t3 = Nx.iota({1, 2, 2}, names: [:x, :y, :z], type: :s64)
      result = Nx.concatenate([t1, t2, t3], axis: :x)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 1.0], [2.0, 3.0]],
            [[4.0, 5.0], [6.0, 7.0]],
            [[0.0, 1.0], [2.0, 3.0]],
            [[0.0, 1.0], [2.0, 3.0]]
          ],
          type: :f32,
          names: [:x, :y, :z]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4, 2, 2}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :named_axes
    test "second named axis" do
      t1 = Nx.iota({1, 3, 2}, names: [:x, :y, :z])
      t2 = Nx.iota({1, 1, 2}, names: [:x, :y, :z])
      t3 = Nx.iota({1, 2, 2}, names: [:x, :y, :z])
      result = Nx.concatenate([t1, t2, t3], axis: :y)

      assert_equal(
        result,
        Nx.tensor([[[0, 1], [2, 3], [4, 5], [0, 1], [0, 1], [2, 3]]],
          type: :s32,
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 6, 2}
      assert Nx.names(result) == [:x, :y, :z]
    end

    test "middle axis" do
      t1 = Nx.iota({2, 2, 2})
      t2 = Nx.add(t1, 10)
      t3 = Nx.add(t1, 20)
      result = Nx.concatenate([t1, t2, t3], axis: 1)

      assert_equal(
        result,
        Nx.tensor([
          [
            [0, 1],
            [2, 3],
            [10, 11],
            [12, 13],
            [20, 21],
            [22, 23]
          ],
          [
            [4, 5],
            [6, 7],
            [14, 15],
            [16, 17],
            [24, 25],
            [26, 27]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 6, 2}
    end
  end

  describe "Nx.eye/2" do
    @tag :f32
    @tag :jit
    test "compiled with type", %{conformance: opts} do
      result = Nx.Defn.jit(fn -> Nx.eye(1, type: {:f, 32}) end).()

      assert_all_close(result, Nx.tensor([[1]], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized axes with a vector shape" do
      result = Nx.eye({3}, vectorized_axes: [x: 1, y: 2])

      assert_equal(
        result,
        Nx.tensor([[[1, 0, 0], [1, 0, 0]]], type: :s32, names: [:x, :y, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized axes with a matrix shape" do
      result = Nx.eye({2, 3}, vectorized_axes: [x: 2])

      assert_equal(
        result,
        Nx.tensor([[[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]]],
          type: :s32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.eye/1" do
    @tag :jit
    test "compiled with shape" do
      result = Nx.Defn.jit(fn -> Nx.eye(2) end).()

      assert_equal(result, Nx.tensor([[1, 0], [0, 1]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "matrix shape" do
      result = Nx.eye({1, 2})

      assert_equal(result, Nx.tensor([[1, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end

    test "rank-three shape" do
      result = Nx.eye({2, 4, 3})

      assert_equal(
        result,
        Nx.tensor(
          [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4, 3}
    end
  end

  describe "Nx.iota/1" do
    @tag :jit
    test "compiled without axis" do
      result = Nx.Defn.jit(fn -> Nx.iota({2, 2, 2}) end).()

      assert_equal(result, Nx.iota({2, 2, 2}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end
  end

  describe "Nx.iota/2" do
    @tag :jit
    test "compiled with shape" do
      result = Nx.Defn.jit(fn -> Nx.iota({3, 4, 2, 3}, axis: 2) end).()

      assert_equal(result, Nx.iota({3, 4, 2, 3}, axis: 2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 4, 2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled with type", %{conformance: opts} do
      result = Nx.Defn.jit(fn -> Nx.iota({1, 2, 3}, axis: 1, type: {:f, 32}) end).()

      assert_all_close(result, Nx.iota({1, 2, 3}, axis: 1, type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end

    @tag :jit
    test "compiled negative axis" do
      result = Nx.Defn.jit(fn -> Nx.iota({2, 2, 2}, axis: -2) end).()

      assert_equal(result, Nx.iota({2, 2, 2}, axis: -2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :named_axes
    test "axis with names" do
      result = Nx.iota({3, 3}, axis: 1, names: [:batch, nil])

      assert_equal(
        result,
        Nx.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]], type: :s32, names: [:batch, nil])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [:batch, nil]
    end

    test "negative axis" do
      result = Nx.iota({3, 3}, axis: -1)

      assert_equal(result, Nx.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :f64
    test "first axis in f64", %{conformance: opts} do
      result = Nx.iota({3, 4, 3}, axis: 0, type: :f64)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3, 4, 3}
    end

    test "last axis" do
      result = Nx.iota({1, 3, 2}, axis: 2)

      assert_equal(result, Nx.tensor([[[0, 1], [0, 1], [0, 1]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized axes" do
      result = Nx.iota({2, 3}, axis: 0, vectorized_axes: [x: 1, y: 2])

      assert_equal(
        result,
        Nx.tensor([[[[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 1]]]],
          type: :s32,
          names: [:x, :y, nil, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.broadcast/3" do
    @tag :jit
    test "compiled with axes" do
      result = Nx.Defn.jit(fn t -> Nx.broadcast(t, {3, 2}, axes: [0]) end).(Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([[1, 1], [2, 2], [3, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}

      result =
        Nx.Defn.jit(fn t -> Nx.broadcast(t, {2, 3, 2}, axes: [1]) end).(Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([[[1, 1], [2, 2], [3, 3]], [[1, 1], [2, 2], [3, 3]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 2}
    end

    @tag :named_axes
    test "axes and names" do
      t = Nx.tensor([1, 2, 3])
      result = Nx.broadcast(t, {3, 2}, axes: [0], names: [:x, :y])

      assert_equal(result, Nx.tensor([[1, 1], [2, 2], [3, 3]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "inner axis and names" do
      t = Nx.tensor([1, 2, 3])
      result = Nx.broadcast(t, {2, 3, 2}, axes: [1], names: [:x, :y, :z])

      assert_equal(
        result,
        Nx.tensor([[[1, 1], [2, 2], [3, 3]], [[1, 1], [2, 2], [3, 3]]],
          type: :s32,
          names: [:x, :y, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 2}
      assert Nx.names(result) == [:x, :y, :z]
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized inputs with axes and names" do
      a = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:x)
      b = Nx.tensor([[[1, 2, 3], [4, 5, 6]]], names: [nil, nil, :y]) |> Nx.vectorize(:a)
      result = Nx.broadcast(a, b, axes: [1], names: [:i, :j])

      assert_equal(
        result,
        Nx.tensor([[[1, 2, 3], [1, 2, 3]], [[4, 5, 6], [4, 5, 6]]],
          type: :s32,
          names: [:x, :i, :j]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:i, :j]
    end

    @tag :named_axes
    test "adds names to the same shape" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.broadcast(t, {2, 2}, names: [:x, :y])

      assert_equal(result, Nx.tensor([[1, 2], [3, 4]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.broadcast/2" do
    @tag :jit
    test "compiled with shape" do
      result = Nx.Defn.jit(fn t -> Nx.broadcast(t, {2, 2}) end).(Nx.tensor([1, 2]))

      assert_equal(result, Nx.tensor([[1, 2], [1, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}

      result = Nx.Defn.jit(fn t -> Nx.broadcast(t, {2, 2}) end).(Nx.tensor([[1, 2]]))

      assert_equal(result, Nx.tensor([[1, 2], [1, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}

      result = Nx.Defn.jit(fn t -> Nx.broadcast(t, {2, 2}) end).(Nx.tensor([[1], [2]]))

      assert_equal(result, Nx.tensor([[1, 1], [2, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :named_axes
    test "named column against a named matrix" do
      result =
        Nx.broadcast(
          Nx.tensor([[1], [2]], names: [:x, :y]),
          Nx.tensor([[10, 20], [30, 40]], names: [:i, :j])
        )

      assert_equal(result, Nx.tensor([[1, 1], [2, 2]], type: :s32, names: [:i, :j]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:i, :j]
    end

    @tag :named_axes
    test "named row against a named matrix" do
      result =
        Nx.broadcast(
          Nx.tensor([[1, 2]], names: [:x, :y]),
          Nx.tensor([[10, 20], [30, 40]], names: [:i, :j])
        )

      assert_equal(result, Nx.tensor([[1, 2], [1, 2]], type: :s32, names: [:i, :j]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:i, :j]
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      a = Nx.tensor([[[1, 2, 3]], [[4, 5, 6]]]) |> Nx.vectorize(:x)
      result = Nx.broadcast(a, {2, 3})

      assert_equal(
        result,
        Nx.tensor([[[1, 2, 3], [1, 2, 3]], [[4, 5, 6], [4, 5, 6]]],
          type: :s32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.reshape/2" do
    @tag :jit
    test "compiled with shape" do
      result = Nx.Defn.jit(fn t -> Nx.reshape(t, {2, 2}) end).(Nx.tensor([1, 2, 3, 4]))

      assert_equal(result, Nx.tensor([[1, 2], [3, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :jit
    test "compiled with shape as a tensor" do
      result =
        Nx.Defn.jit(fn t, shape -> Nx.reshape(t, shape) end).(
          Nx.tensor([1, 2, 3, 4]),
          Nx.tensor([[0, 0], [0, 0]])
        )

      assert_equal(result, Nx.tensor([[1, 2], [3, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}

      result =
        Nx.Defn.jit(fn t, shape -> Nx.reshape(t, shape) end).(
          Nx.tensor([1, 2, 3, 4]),
          Nx.tensor([[0], [0], [0], [0]])
        )

      assert_equal(result, Nx.tensor([[1], [2], [3], [4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 1}
    end
  end

  describe "Nx.transpose/2" do
    @tag :jit
    test "compiled with axes" do
      result = Nx.Defn.jit(fn t -> Nx.transpose(t, axes: []) end).(Nx.tensor(1))

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(fn t -> Nx.transpose(t, axes: [2, 1, 0]) end).(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [[0, 12], [4, 16], [8, 20]],
          [[1, 13], [5, 17], [9, 21]],
          [[2, 14], [6, 18], [10, 22]],
          [[3, 15], [7, 19], [11, 23]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}

      result = Nx.Defn.jit(fn t -> Nx.transpose(t, axes: [2, 0, 1]) end).(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [[0, 4, 8], [12, 16, 20]],
          [[1, 5, 9], [13, 17, 21]],
          [[2, 6, 10], [14, 18, 22]],
          [[3, 7, 11], [15, 19, 23]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 2, 3}

      result = Nx.Defn.jit(fn t -> Nx.transpose(t, axes: [0, 2, 1]) end).(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]],
          [[12, 16, 20], [13, 17, 21], [14, 18, 22], [15, 19, 23]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4, 3}
    end

    @tag :named_axes
    test "named axes with :axes" do
      result = Nx.transpose(Nx.iota({2, 3, 4}, names: [:batch, :x, :y]), axes: [2, 1, :batch])

      assert_equal(
        result,
        Nx.tensor(
          [
            [[0, 12], [4, 16], [8, 20]],
            [[1, 13], [5, 17], [9, 21]],
            [[2, 14], [6, 18], [10, 22]],
            [[3, 15], [7, 19], [11, 23]]
          ],
          type: :s32,
          names: [:y, :x, :batch]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}
      assert Nx.names(result) == [:y, :x, :batch]
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with axes" do
      v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)
      result = Nx.transpose(v, axes: [1, 0])

      assert_equal(
        result,
        Nx.tensor([[[0, 3], [1, 4], [2, 5]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
    end
  end

  describe "Nx.transpose/1" do
    @tag :jit
    test "compiled without axes" do
      result = Nx.Defn.jit(fn t -> Nx.transpose(t) end).(Nx.tensor(1))

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(fn t -> Nx.transpose(t) end).(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [[0, 12], [4, 16], [8, 20]],
          [[1, 13], [5, 17], [9, 21]],
          [[2, 14], [6, 18], [10, 22]],
          [[3, 15], [7, 19], [11, 23]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}
    end

    @tag :named_axes
    test "named axes" do
      result = Nx.transpose(Nx.iota({2, 3, 4}, names: [:x, :y, :z]))

      assert_equal(
        result,
        Nx.tensor(
          [
            [[0, 12], [4, 16], [8, 20]],
            [[1, 13], [5, 17], [9, 21]],
            [[2, 14], [6, 18], [10, 22]],
            [[3, 15], [7, 19], [11, 23]]
          ],
          type: :s32,
          names: [:z, :y, :x]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3, 2}
      assert Nx.names(result) == [:z, :y, :x]
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)
      result = Nx.transpose(v)

      assert_equal(
        result,
        Nx.tensor([[[0, 3], [1, 4], [2, 5]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
    end
  end

  describe "Nx.select/3" do
    @tag :jit
    test "compiled scalar predicate" do
      result =
        Nx.Defn.jit(fn pred, x, y -> Nx.select(pred, x, y) end).(
          Nx.tensor(1),
          Nx.tensor([1, 2, 3]),
          Nx.tensor([4, 5, 6])
        )

      assert_equal(result, Nx.tensor([1, 2, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with type", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn pred, x, y -> Nx.select(pred, x, y) end).(
          Nx.tensor(1),
          Nx.tensor([1, 2, 3], type: {:u, 8}),
          Nx.tensor([4, 5, 6], type: {:u, 8})
        )

      assert_equal(result, Nx.tensor([1, 2, 3], type: {:u, 8}))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}

      result =
        Nx.Defn.jit(fn pred, x, y -> Nx.select(pred, x, y) end).(
          Nx.tensor(1),
          Nx.tensor([1, 2, 3], type: {:u, 8}),
          Nx.tensor([4, 5, 6], type: {:f, 32})
        )

      assert_all_close(result, Nx.tensor([1, 2, 3], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result =
        Nx.Defn.jit(fn pred, x, y -> Nx.select(pred, x, y) end).(
          Nx.tensor([1, 0, 1, 0, 1]),
          Nx.tensor([10]),
          Nx.tensor([1, 2, 3, 4, 5])
        )

      assert_equal(result, Nx.tensor([10, 2, 10, 4, 10]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}

      result =
        Nx.Defn.jit(fn pred, x, y -> Nx.select(pred, x, y) end).(
          Nx.tensor([-2, -1, 0, 1, 2]),
          Nx.tensor([10]),
          Nx.tensor([1, 2, 3, 4, 5])
        )

      assert_equal(result, Nx.tensor([10, 10, 3, 10, 10]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :named_axes
    test "scalar predicate with named inputs" do
      result =
        Nx.select(
          0,
          Nx.tensor([[1, 2]], names: [:x, :y]),
          Nx.tensor([[3], [4]], names: [:x, :y])
        )

      assert_equal(result, Nx.tensor([[3, 3], [4, 4]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "names come from the predicate" do
      result =
        Nx.select(
          Nx.tensor([0, 1, 0], names: [:x]),
          Nx.tensor([1, 2, 3], names: [:y]),
          Nx.tensor([4, 5, 6], names: [:z])
        )

      assert_equal(result, Nx.tensor([4, 2, 6], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end

    @tag :named_axes
    test "names of the predicate replace input names" do
      x = Nx.tensor([2, 4, 6], names: [:x])
      y = Nx.tensor([3, 2, 1])

      result =
        Nx.select(
          Nx.greater(x, y),
          Nx.tensor([2, 4, 6], names: [:i]),
          Nx.tensor([1, 3, 5], names: [:j])
        )

      assert_equal(result, Nx.tensor([1, 4, 6], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end

    @tag :named_axes
    test "scalar on_true with named inputs" do
      x = Nx.tensor([2, 4, 6, 8, 10], names: [:x])
      y = Nx.tensor([1, 6, 2, 11, 2], names: [:x])
      result = Nx.select(Nx.greater(x, y), Nx.tensor(2), Nx.tensor([1, 3, 5, 7, 9], names: [:x]))

      assert_equal(result, Nx.tensor([2, 3, 2, 7, 2], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
      assert Nx.names(result) == [:x]
    end

    test "u8 predicate" do
      result =
        Nx.select(
          Nx.tensor([0, 1, 2], type: :u8),
          Nx.tensor([0, 0, 0]),
          Nx.tensor([1, 1, 1])
        )

      assert_equal(result, Nx.tensor([1, 0, 0], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "integer and float inputs", %{conformance: opts} do
      result = Nx.select(Nx.tensor([0, 1, 0]), Nx.tensor([1, 1, 1]), Nx.tensor([2.0, 2.0, 2.0]))

      assert_all_close(result, Nx.tensor([2.0, 1.0, 2.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized predicate and on_false" do
      pred = Nx.tensor([[0, 1, 0], [1, 1, 0]]) |> Nx.vectorize(:x)
      on_true = 1
      on_false = Nx.tensor([2, 3]) |> Nx.vectorize(:y)
      result = Nx.select(pred, on_true, on_false)

      assert_equal(
        result,
        Nx.tensor([[[2, 1, 2], [3, 1, 3]], [[1, 1, 2], [1, 1, 3]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized inputs" do
      pred = 1
      on_true = Nx.tensor([1, 2, 3]) |> Nx.vectorize(:x)
      on_false = Nx.tensor([4, 5]) |> Nx.vectorize(:y)
      result = Nx.select(pred, on_true, on_false)

      assert_equal(
        result,
        Nx.tensor([[1, 1], [2, 2], [3, 3]], type: :s32, names: [:x, :y])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "shared and distinct vectorized axes" do
      pred = Nx.tensor([1, 0, 0]) |> Nx.vectorize(:x)
      on_true = Nx.tensor([[2]]) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      on_false = Nx.tensor([3, 4]) |> Nx.vectorize(:y)
      result = Nx.select(pred, on_true, on_false)

      assert_equal(
        result,
        Nx.tensor([[2, 2], [3, 4], [3, 4]], type: :s32, names: [:x, :y])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    test "smaller predicate, vectorized or not" do
      # The predicate is smaller than the output, and on_false is smaller than, larger
      # than or equal to on_true.
      pred = Nx.tensor([[1], [0]], type: :u8)
      vectorized_pred = Nx.tensor([[[1], [0]], [[0], [1]]], type: :u8) |> Nx.vectorize(:x)

      for {on_true, on_false, expected, expected_vectorized} <- [
            {[[10, 20, 30], [40, 50, 60]], [1, 2, 3], [[10, 20, 30], [1, 2, 3]],
             [[[10, 20, 30], [1, 2, 3]], [[1, 2, 3], [40, 50, 60]]]},
            {[10, 20, 30], [[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [4, 5, 6]],
             [[[10, 20, 30], [4, 5, 6]], [[1, 2, 3], [10, 20, 30]]]},
            {[[10, 20, 30], [40, 50, 60]], [[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [4, 5, 6]],
             [[[10, 20, 30], [4, 5, 6]], [[1, 2, 3], [40, 50, 60]]]}
          ] do
        on_true = Nx.tensor(on_true)
        on_false = Nx.tensor(on_false)

        result = Nx.select(pred, on_true, on_false)

        assert_equal(result, Nx.tensor(expected))
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}

        result = Nx.select(vectorized_pred, on_true, on_false)

        assert_equal(result, expected_vectorized |> Nx.tensor() |> Nx.vectorize(:x))
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
      end
    end

    @tag :vectorized
    test "vectorized scalar predicate" do
      pred = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
      on_true = Nx.tensor([[0, 1, 2]])
      on_false = Nx.tensor([[3, 4, 5]])

      result = Nx.select(pred, on_true, on_false)

      assert_equal(result, Nx.tensor([[[3, 4, 5]], [[0, 1, 2]]]) |> Nx.vectorize(x: 2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3}

      on_true = Nx.tensor([[0, 1, 2]]) |> Nx.vectorize(x: 1)
      on_false = Nx.tensor([[3, 4, 5]]) |> Nx.vectorize(x: 1)

      result = Nx.select(pred, on_true, on_false)

      assert_equal(result, Nx.tensor([[3, 4, 5], [0, 1, 2]]) |> Nx.vectorize(x: 2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    test "scalar predicate with vectorized inputs" do
      result =
        Nx.select(
          1,
          Nx.iota({2}, vectorized_axes: [x: 2]),
          Nx.tensor([[3, 4]]) |> Nx.vectorize(x: 1)
        )

      assert_equal(result, Nx.tensor([[0, 1], [0, 1]]) |> Nx.vectorize(x: 2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.reshape/3" do
    @tag :named_axes
    test "adds names to the same shape" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.reshape(t, {2, 2}, names: [:x, :y])

      assert_equal(result, Nx.tensor([[1, 2], [3, 4]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.flatten/2" do
    test "flattens the given axes" do
      t = Nx.iota({1, 2, 3, 4, 5, 6})

      result = Nx.flatten(t, axes: [2, 3, 4])

      assert_equal(result, Nx.iota({1, 2, 60, 6}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 60, 6}
    end
  end

  describe "Nx.flatten/1" do
    test "vector is unchanged" do
      t = Nx.iota({10})
      result = Nx.flatten(t)

      assert_equal(result, t)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {10}
    end
  end

  describe "Nx.broadcast_vectors/2" do
    @tag :vectorized
    test "with align_ranks: true" do
      x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
      xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

      [broadcast_x, broadcast_xy] = Nx.broadcast_vectors([x, xy], align_ranks: true)

      assert_equal(
        broadcast_x,
        Nx.tensor([[[1], [2]], [[1], [2]]], names: [:y, :x, nil]) |> Nx.vectorize([:y, :x])
      )

      assert Nx.type(broadcast_x) == {:s, 32}
      assert Nx.shape(broadcast_x) == {1}

      assert_equal(
        broadcast_xy,
        Nx.tensor([[[5], [5]], [[6], [6]]], names: [:y, :x, nil]) |> Nx.vectorize([:y, :x])
      )

      assert Nx.type(broadcast_xy) == {:s, 32}
      assert Nx.shape(broadcast_xy) == {1}
    end
  end

  describe "Nx.broadcast_vectors/1" do
    @tag :vectorized
    test "keeps the order of the first input" do
      x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
      xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

      [broadcast_xy, broadcast_x] = Nx.broadcast_vectors([xy, x])

      assert_equal(
        broadcast_x,
        Nx.tensor([[1, 2], [1, 2]], names: [:y, :x]) |> Nx.vectorize([:y, :x])
      )

      assert Nx.type(broadcast_x) == {:s, 32}
      assert Nx.shape(broadcast_x) == {}

      assert_equal(
        broadcast_xy,
        Nx.tensor([[[5], [5]], [[6], [6]]], names: [:y, :x, nil]) |> Nx.vectorize([:y, :x])
      )

      assert Nx.type(broadcast_xy) == {:s, 32}
      assert Nx.shape(broadcast_xy) == {1}
    end

    @tag :vectorized
    test "keeps the relative order of axes that the inputs agree on" do
      order = fn axes_lists ->
        sizes = [w: 2, x: 3, y: 4, z: 5]

        tensors =
          for names <- axes_lists do
            Nx.iota({}, vectorized_axes: Enum.map(names, &{&1, sizes[&1]}))
          end

        [first | rest] = Nx.broadcast_vectors(tensors)
        assert Enum.all?(rest, &(&1.vectorized_axes == first.vectorized_axes))
        Keyword.keys(first.vectorized_axes)
      end

      assert order.([[:x], [:y, :x]]) == [:y, :x]
      assert order.([[:y, :x], [:x]]) == [:y, :x]
      assert order.([[:x, :z], [:y, :z]]) == [:x, :y, :z]
      assert order.([[:x], [:y], [:y, :x]]) == [:y, :x]

      # no input has both axes
      assert order.([[:y], [:x]]) == [:y, :x]

      # inputs disagree on x and y only
      assert order.([[:x, :y], [:y, :x]]) == [:x, :y]
      assert order.([[:x, :y], [:y, :x], [:w, :x]]) == [:y, :w, :x]

      # every pair is agreed on, but together they form a cycle
      assert order.([[:x, :y], [:y, :z], [:z, :x]]) == [:x, :y, :z]

      # w appears first, but it has to come after z, which is in the cycle
      assert order.([[:w], [:x, :y], [:y, :z], [:z, :x], [:z, :w]]) == [:x, :y, :z, :w]
    end

    @tag :vectorized
    test "transposes inputs whose axes are in a different order" do
      left = Nx.iota({2, 3}) |> Nx.vectorize([:x, :y])
      right = Nx.iota({3, 2, 2}) |> Nx.vectorize([:y, :x])

      [left_result, right_result] = Nx.broadcast_vectors([left, right])

      assert_equal(left_result, left)

      assert_equal(
        right_result,
        Nx.iota({3, 2, 2}) |> Nx.transpose(axes: [1, 0, 2]) |> Nx.vectorize([:x, :y])
      )
    end
  end

  describe "Nx.Defn.Kernel.while/3" do
    @tag :vectorized
    @tag :jit
    test "condition with vectorized axes in a different order" do
      x = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize([:x, :y])
      n = Nx.tensor([[0, 1], [2, 3], [4, 5]]) |> Nx.vectorize([:y, :x])

      result = Nx.Defn.jit(&double_n_times/2).(x, n)

      assert_equal(result, Nx.tensor([[1, 8], [8, 40], [48, 192]]) |> Nx.vectorize([:y, :x]))
    end
  end

  describe "Nx.concatenate/1" do
    @tag :vectorized
    @tag :named_axes
    test "tuple of vectorized inputs" do
      x = Nx.tensor([[1, 2]]) |> Nx.vectorize(:x)
      y = Nx.tensor([[3, 4], [5, 6]]) |> Nx.vectorize(:y)
      z = Nx.tensor([[10], [11]]) |> Nx.vectorize(:x)
      result = Nx.concatenate({x, y, z})

      assert_equal(
        result,
        Nx.tensor(
          [[[1, 2, 3, 4, 10], [1, 2, 5, 6, 10]], [[1, 2, 3, 4, 11], [1, 2, 5, 6, 11]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end
  end

  describe "Nx.fill/2" do
    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      tensor = Nx.iota({2, 2}) |> Nx.vectorize(:x)
      result = Nx.fill(tensor, 5)

      assert_equal(
        result,
        Nx.tensor([[5, 5], [5, 5]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "float value", %{conformance: opts} do
      tensor = Nx.iota({2, 2})
      result = Nx.fill(tensor, 5.0)

      assert_all_close(result, Nx.tensor([[5.0, 5.0], [5.0, 5.0]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "integer value in the type of the result" do
      t = Nx.tensor([1, 2], type: :s64)
      result = Nx.fill(t, 2 ** 40)

      assert_equal(result, Nx.tensor([2 ** 40, 2 ** 40], type: :s64))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.fill/3" do
    test "with type" do
      tensor = Nx.iota({2, 2})
      result = Nx.fill(tensor, 5, type: :u8)

      assert_equal(result, Nx.tensor([[5, 5], [5, 5]], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 2}
    end
  end

  describe "Nx.linspace/3" do
    @tag :f32
    @tag :named_axes
    test "named result without endpoint", %{conformance: opts} do
      result = Nx.linspace(0, 10, n: 5, endpoint: false, name: :x)

      assert_all_close(
        result,
        Nx.tensor([0.0, 2.0, 4.0, 6.0, 8.0], type: :f32, names: [:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
      assert Nx.names(result) == [:x]
    end

    test "u8 with endpoint" do
      result = Nx.linspace(0, 24, n: 8, type: {:u, 8}, endpoint: true)

      assert_equal(result, Nx.tensor([0, 3, 6, 10, 13, 17, 20, 24], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {8}
    end

    test "s32 without endpoint" do
      result = Nx.linspace(0, 24, n: 8, type: {:s, 32}, endpoint: false)

      assert_equal(result, Nx.tensor([0, 3, 6, 9, 12, 15, 18, 21], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {8}
    end

    @tag :named_axes
    test "tensor bounds with name and type" do
      result =
        Nx.linspace(Nx.tensor([[[0, 10]]]), Nx.tensor([[[10, 100]]]),
          n: 10,
          name: :samples,
          type: {:u, 8}
        )

      assert_equal(
        result,
        Nx.tensor(
          [[[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10], [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]]],
          type: :u8,
          names: [nil, nil, nil, :samples]
        )
      )

      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {1, 1, 2, 10}
      assert Nx.names(result) == [nil, nil, nil, :samples]
    end

    @tag :f32
    @tag :vectorized
    @tag :named_axes
    test "vectorized stop", %{conformance: opts} do
      result = Nx.linspace(0, Nx.vectorize(Nx.tensor([10, 20]), :x), n: 5)

      assert_all_close(
        result,
        Nx.tensor([[0.0, 2.5, 5.0, 7.5, 10.0], [0.0, 5.0, 10.0, 15.0, 20.0]],
          type: :f32,
          names: [:x, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f32
    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes", %{conformance: opts} do
      start = Nx.vectorize(Nx.tensor([0, 1]), :x)
      stop = Nx.vectorize(Nx.tensor([10, 20]), :y)
      result = Nx.linspace(start, stop, n: 5)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 2.5, 5.0, 7.5, 10.0], [0.0, 5.0, 10.0, 15.0, 20.0]],
            [[1.0, 3.25, 5.5, 7.75, 10.0], [1.0, 5.75, 10.5, 15.25, 20.0]]
          ],
          type: :f32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f32
    @tag :vectorized
    @tag :named_axes
    test "shared vectorized axis", %{conformance: opts} do
      start = Nx.vectorize(Nx.tensor([0, 1]), :x)
      stop = Nx.vectorize(Nx.tensor([10, 10]), :x)
      result = Nx.linspace(start, stop, n: 5)

      assert_all_close(
        result,
        Nx.tensor([[0.0, 2.5, 5.0, 7.5, 10.0], [1.0, 3.25, 5.5, 7.75, 10.0]],
          type: :f32,
          names: [:x, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "f64 bounds" do
      linear = Nx.linspace(0.0, 0.5, n: 6, type: :f64)
      expected_linear = Nx.tensor([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], type: :f64)

      assert_all_close(linear, expected_linear, atol: 1.0e-15, rtol: 1.0e-15)
      assert Nx.type(linear) == {:f, 64}
      assert Nx.shape(linear) == {6}
    end

    @tag :f32
    test "n=1 returns the start value", %{conformance: opts} do
      result = Nx.linspace(0, 10, n: 1)

      assert_all_close(result, Nx.tensor([0.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :f32
    test "n=1 with the same start and stop", %{conformance: opts} do
      result = Nx.linspace(5, 5, n: 1)

      assert_all_close(result, Nx.tensor([5.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end
  end

  describe "Nx.pad/3" do
    test "negative padding on a vector" do
      result = Nx.pad(Nx.tensor([0, 1, 2, 3, 0]), 0, [{-1, -1, 0}])

      assert_equal(result, Nx.tensor([1, 2, 3], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "negative padding on three axes" do
      tensor =
        Nx.tensor([
          [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
          [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
          [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
        ])

      result = Nx.pad(tensor, 0, [{-1, 0, 0}, {-1, -1, 0}, {0, -1, 0}])

      assert_equal(result, Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    test "mixed padding on a matrix" do
      tensor = Nx.tensor([[0, 1, 2, 3], [0, 4, 5, 6]])
      result = Nx.pad(tensor, 0, [{0, 0, 0}, {-1, 1, 0}])

      assert_equal(result, Nx.tensor([[1, 2, 3, 0], [4, 5, 6, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :f32
    test "negative and positive padding on a float matrix", %{conformance: opts} do
      tensor = Nx.tensor([[0, 1, 2], [3, 4, 5]], type: :f32)
      result = Nx.pad(tensor, 0, [{-1, 2, 0}, {1, -1, 0}])

      assert_all_close(
        result,
        Nx.tensor([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with names" do
      t = Nx.tensor([[1], [2], [3]], names: [nil, :data]) |> Nx.vectorize(:x)
      result = Nx.pad(t, 0, [{1, 1, 0}])

      assert_equal(
        result,
        Nx.tensor([[0, 1, 0], [0, 2, 0], [0, 3, 0]], type: :s32, names: [:x, :data])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.pad_outer/3" do
    test "constant padding" do
      result = Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0, [{1, 1}, {1, 1}])

      assert_equal(
        result,
        Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 5}
    end

    test "negative padding" do
      result = Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{-1, -1}, {-1, -1}])

      assert_equal(result, Nx.tensor([[5]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1}
    end

    test "positive and negative padding" do
      result = Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{1, -1}, {1, -1}])

      assert_equal(result, Nx.tensor([[0, 0, 0], [0, 1, 2], [0, 4, 5]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "cyclic vector" do
      result = Nx.pad_outer(Nx.tensor([0, 1, 2]), :cyclic, [{3, 1}])

      assert_equal(result, Nx.tensor([0, 1, 2, 0, 1, 2, 0], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {7}
    end

    @tag :named_axes
    test "cyclic named matrix" do
      result =
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :cyclic, [
          {2, 0},
          {2, 1}
        ])

      assert_equal(
        result,
        Nx.tensor(
          [[1, 2, 0, 1, 2, 0], [4, 5, 3, 4, 5, 3], [1, 2, 0, 1, 2, 0], [4, 5, 3, 4, 5, 3]],
          type: :s32,
          names: [:x, :y]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 6}
      assert Nx.names(result) == [:x, :y]
    end

    test "mirror vector" do
      result = Nx.pad_outer(Nx.tensor([0, 1, 2]), :mirror, [{3, 3}])

      assert_equal(result, Nx.tensor([2, 1, 0, 0, 1, 2, 2, 1, 0], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {9}
    end

    @tag :named_axes
    test "mirror named matrix" do
      result =
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :mirror, [
          {1, 1},
          {2, 2}
        ])

      assert_equal(
        result,
        Nx.tensor(
          [
            [1, 0, 0, 1, 2, 2, 1],
            [1, 0, 0, 1, 2, 2, 1],
            [4, 3, 3, 4, 5, 5, 4],
            [4, 3, 3, 4, 5, 5, 4]
          ],
          type: :s32,
          names: [:x, :y]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 7}
      assert Nx.names(result) == [:x, :y]
    end

    test "reflect vector" do
      result = Nx.pad_outer(Nx.tensor([0, 1, 2]), :reflect, [{3, 1}])

      assert_equal(result, Nx.tensor([1, 2, 1, 0, 1, 2, 1], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {7}
    end

    @tag :named_axes
    test "reflect named matrix" do
      result =
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :reflect, [
          {2, 0},
          {2, 1}
        ])

      assert_equal(
        result,
        Nx.tensor(
          [[2, 1, 0, 1, 2, 1], [5, 4, 3, 4, 5, 4], [2, 1, 0, 1, 2, 1], [5, 4, 3, 4, 5, 4]],
          type: :s32,
          names: [:x, :y]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 6}
      assert Nx.names(result) == [:x, :y]
    end

    test "replicate vector" do
      result = Nx.pad_outer(Nx.tensor([0, 1, 2]), :replicate, [{3, 1}])

      assert_equal(result, Nx.tensor([0, 0, 0, 0, 1, 2, 2], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {7}
    end

    @tag :named_axes
    test "replicate named matrix" do
      result =
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :replicate, [
          {2, 2},
          {2, 2}
        ])

      assert_equal(
        result,
        Nx.tensor(
          [
            [0, 0, 0, 1, 2, 2, 2],
            [0, 0, 0, 1, 2, 2, 2],
            [0, 0, 0, 1, 2, 2, 2],
            [3, 3, 3, 4, 5, 5, 5],
            [3, 3, 3, 4, 5, 5, 5],
            [3, 3, 3, 4, 5, 5, 5]
          ],
          type: :s32,
          names: [:x, :y]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {6, 7}
      assert Nx.names(result) == [:x, :y]
    end

    test "reflects over axes of size 1" do
      result = Nx.pad_outer(Nx.tensor([1]), :reflect, [{2, 1}])

      assert_equal(result, Nx.tensor([1, 1, 1, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}

      result = Nx.pad_outer(Nx.tensor([[[1]]]), :reflect, [{0, 0}, {0, 0}, {2, 1}])

      assert_equal(result, Nx.tensor([[[1, 1, 1, 1]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1, 4}
    end
  end

  describe "Nx.revectorize/2" do
    @tag :vectorized
    @tag :named_axes
    test ":auto without a target shape" do
      t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)
      # Note that if we don't pass `:target_shape`, `:auto` will only act upon the vectorized axes
      result =
        Nx.revectorize(t, temp: :auto, x: 2)

      assert_equal(
        result,
        Nx.tensor([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], type: :s32, names: [:temp, :x, nil])
        |> Nx.vectorize([:temp, :x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.revectorize/3" do
    @tag :vectorized
    @tag :named_axes
    test ":auto with a target shape" do
      t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)
      result = Nx.revectorize(t, [temp: :auto, x: 2], target_shape: {})

      assert_equal(
        result,
        Nx.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], type: :s32, names: [:temp, :x])
        |> Nx.vectorize([:temp, :x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "target shape and target names" do
      t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)
      revec = Nx.revectorize(t, [temp: :auto, x: 2], target_shape: {})

      result =
        Nx.revectorize(revec, [new_vec: 2], target_shape: {1, 4}, target_names: [:x, :last])

      assert_equal(
        result,
        Nx.tensor([[[0, 1, 2, 3]], [[4, 5, 6, 7]]], type: :s32, names: [:new_vec, :x, :last])
        |> Nx.vectorize([:new_vec])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 4}
      assert Nx.names(result) == [:x, :last]
    end
  end

  describe "Nx.reverse/1" do
    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)
      result = Nx.reverse(v)

      assert_equal(
        result,
        Nx.tensor([[[5, 4, 3], [2, 1, 0]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.reverse/2" do
    @tag :vectorized
    @tag :named_axes
    test "vectorized input with axes" do
      v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)
      result = Nx.reverse(v, axes: [1])

      assert_equal(
        result,
        Nx.tensor([[[2, 1, 0], [5, 4, 3]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.split/3" do
    test "by count along the first axis" do
      t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

      {left, right} = Nx.split(t, 2, axis: 0)

      assert_equal(left, Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]))
      assert Nx.type(left) == {:s, 32}
      assert Nx.shape(left) == {2, 4}

      assert_equal(right, Nx.tensor([[8, 9, 10, 11]]))
      assert Nx.type(right) == {:s, 32}
      assert Nx.shape(right) == {1, 4}
    end

    test "by count along the second axis" do
      t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

      {left, right} = Nx.split(t, 2, axis: 1)

      assert_equal(left, Nx.tensor([[0, 1], [4, 5], [8, 9]]))
      assert Nx.type(left) == {:s, 32}
      assert Nx.shape(left) == {3, 2}

      assert_equal(right, Nx.tensor([[2, 3], [6, 7], [10, 11]]))
      assert Nx.type(right) == {:s, 32}
      assert Nx.shape(right) == {3, 2}
    end

    test "by ratio along the first axis" do
      t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

      {left, right} = Nx.split(t, 0.5, axis: 0)

      assert_equal(left, Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]))
      assert Nx.type(left) == {:s, 32}
      assert Nx.shape(left) == {2, 4}

      assert_equal(right, Nx.tensor([[8, 9, 10, 11]]))
      assert Nx.type(right) == {:s, 32}
      assert Nx.shape(right) == {1, 4}
    end

    test "by ratio along the second axis" do
      t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

      {left, right} = Nx.split(t, 0.75, axis: 1)

      assert_equal(left, Nx.tensor([[0, 1, 2], [4, 5, 6], [8, 9, 10]]))
      assert Nx.type(left) == {:s, 32}
      assert Nx.shape(left) == {3, 3}

      assert_equal(right, Nx.tensor([[3], [7], [11]]))
      assert Nx.type(right) == {:s, 32}
      assert Nx.shape(right) == {3, 1}
    end
  end

  describe "Nx.split/2" do
    test "negative count" do
      {left, right} = Nx.split(Nx.tensor([1, 2, 3, 4]), -1)

      assert_equal(left, Nx.tensor([1, 2, 3]))
      assert Nx.type(left) == {:s, 32}
      assert Nx.shape(left) == {3}

      assert_equal(right, Nx.tensor([4]))
      assert Nx.type(right) == {:s, 32}
      assert Nx.shape(right) == {1}
    end
  end

  describe "Nx.stack/1" do
    test "vectors" do
      result = Nx.stack([Nx.tensor([1, 2, 3]), Nx.tensor([4, 5, 6])])

      assert_equal(result, Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "nested tuple" do
      result = Nx.stack({Nx.tensor([1, 2]), {Nx.tensor([3, 4]), Nx.tensor([5, 6])}})

      assert_equal(result, Nx.tensor([[1, 2], [3, 4], [5, 6]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
    end
  end

  describe "Nx.stack/2" do
    test "last axis" do
      t1 = Nx.iota({2, 1, 4})
      t2 = Nx.iota({2, 1, 4})
      t3 = Nx.iota({2, 1, 4})
      result = Nx.stack([t1, t2, t3], axis: -1)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]],
            [[[4, 4, 4], [5, 5, 5], [6, 6, 6], [7, 7, 7]]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 4, 3}
    end
  end

  describe "Nx.tile/2" do
    test "repeats a vector" do
      a = Nx.tensor([0, 1, 2])
      result = Nx.tile(a, [2])

      assert_equal(result, Nx.tensor([0, 1, 2, 0, 1, 2], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {6}
    end

    test "adds a leading axis" do
      a = Nx.tensor([0, 1, 2])
      result = Nx.tile(a, [1, 2])

      assert_equal(result, Nx.tensor([[0, 1, 2, 0, 1, 2]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 6}
    end

    test "repeats on both axes" do
      a = Nx.tensor([0, 1, 2])
      result = Nx.tile(a, [2, 2])

      assert_equal(result, Nx.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 6}
    end

    test "stacks a vector" do
      a = Nx.tensor([0, 1, 2])
      result = Nx.tile(a, [2, 1])

      assert_equal(result, Nx.tensor([[0, 1, 2], [0, 1, 2]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "rank three from a vector" do
      a = Nx.tensor([0, 1, 2])
      result = Nx.tile(a, [2, 1, 2])

      assert_equal(result, Nx.tensor([[[0, 1, 2, 0, 1, 2]], [[0, 1, 2, 0, 1, 2]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 6}
    end

    test "matrix along the last axis" do
      b = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.tile(b, [2])

      assert_equal(result, Nx.tensor([[1, 2, 1, 2], [3, 4, 3, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}
    end

    test "matrix along the first axis" do
      b = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.tile(b, [2, 1])

      assert_equal(result, Nx.tensor([[1, 2], [3, 4], [1, 2], [3, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 2}
    end

    test "matrix with leading one" do
      b = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.tile(b, [1, 2])

      assert_equal(result, Nx.tensor([[1, 2, 1, 2], [3, 4, 3, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}
    end

    test "new axis from a vector" do
      c = Nx.tensor([1, 2, 3, 4])
      result = Nx.tile(c, [4, 1])

      assert_equal(
        result,
        Nx.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], type: :s32)
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 4}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      t = Nx.vectorize(Nx.tensor([[1, 2, 3], [4, 5, 6]]), :x)
      result = Nx.tile(t, [1, 3, 1])

      assert_equal(
        result,
        Nx.tensor([[[[1, 2, 3], [1, 2, 3], [1, 2, 3]]], [[[4, 5, 6], [4, 5, 6], [4, 5, 6]]]],
          type: :s32,
          names: [:x, nil, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 3}
    end
  end

  describe "Nx.tri/2" do
    test "rows and columns" do
      tensor = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      {num_rows, num_cols} = Nx.shape(tensor)
      result = Nx.tri(num_rows, num_cols)

      assert_equal(result, Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.tri/3" do
    test "positive diagonal offset" do
      tensor = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      {num_rows, num_cols} = Nx.shape(tensor)
      result = Nx.tri(num_rows, num_cols, k: 1)

      assert_equal(result, Nx.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1]], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.tril/1" do
    test "matrix" do
      result = Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))

      assert_equal(result, Nx.tensor([[1, 0, 0], [4, 5, 0], [7, 8, 9]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "batched input" do
      result = Nx.tril(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor(
          [
            [[0, 0, 0, 0], [4, 5, 0, 0], [8, 9, 10, 0]],
            [[12, 0, 0, 0], [16, 17, 0, 0], [20, 21, 22, 0]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 4}
    end
  end

  describe "Nx.tril/2" do
    test "positive diagonal offset" do
      result = Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)

      assert_equal(result, Nx.tensor([[1, 2, 0], [4, 5, 6], [7, 8, 9]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.triu/1" do
    test "matrix" do
      result = Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))

      assert_equal(result, Nx.tensor([[1, 2, 3], [0, 5, 6], [0, 0, 9]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "batched input" do
      result = Nx.triu(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor(
          [
            [[0, 1, 2, 3], [0, 5, 6, 7], [0, 0, 10, 11]],
            [[12, 13, 14, 15], [0, 17, 18, 19], [0, 0, 22, 23]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 4}
    end
  end

  describe "Nx.triu/2" do
    test "positive diagonal offset" do
      result = Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)

      assert_equal(result, Nx.tensor([[0, 2, 3], [0, 0, 6], [0, 0, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.tensor/1" do
    @tag :f32
    @tag :nan_inf
    test "negative infinity matches the constant", %{conformance: opts} do
      result = Nx.Constants.neg_infinity()

      assert_all_close(result, Nx.tensor(:neg_infinity), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "infinity matches the constant", %{conformance: opts} do
      result = Nx.Constants.infinity()

      assert_all_close(result, Nx.tensor(:infinity), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN matches the constant", %{conformance: opts} do
      result = Nx.Constants.nan()

      assert_all_close(result, Nx.tensor(:nan), Keyword.merge([equal_nan: true], opts))
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.from_binary/2" do
    test "round-trips sub-byte tensors whose binary is not byte-aligned" do
      for {type, values} <- [
            {{:u, 2}, [1, 2, 3]},
            {{:u, 4}, [5, 10, 15]},
            {{:s, 2}, [-1, 0, 1]}
          ] do
        tensor = Nx.tensor(values, type: type)
        data = Nx.to_binary(tensor)

        refute is_binary(data)

        result = Nx.from_binary(data, type)

        assert_equal(result, tensor)
        assert Nx.type(result) == type
        assert Nx.shape(result) == {3}
      end
    end
  end

  describe "Nx.sigil_MAT/2" do
    test "one row" do
      import Nx, only: :sigils

      result = ~MAT[-1 2 3 4]

      assert_equal(result, Nx.tensor([[-1, 2, 3, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 4}
    end

    test "one column" do
      import Nx, only: :sigils

      result = ~MAT[1
  2
  3
  4]

      assert_equal(result, Nx.tensor([[1], [2], [3], [4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 1}
    end

    @tag :f32
    test "integers and floats", %{conformance: opts} do
      import Nx, only: :sigils

      result = ~MAT[1.0 2  3
  11  12 13]

      assert_all_close(result, Nx.tensor([[1.0, 2, 3], [11, 12, 13]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.sigil_VEC/2" do
    test "vector" do
      import Nx, only: :sigils

      result = ~VEC[4 3 2 1]

      assert_equal(result, Nx.tensor([4, 3, 2, 1]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.vectorize/2" do
    @tag :vectorized
    test "vectorizes containers" do
      container = {Nx.tensor([1]), %{a: Nx.tensor([2]), b: {Nx.tensor([3]), Nx.tensor([[4, 5]])}}}

      result = Nx.vectorize(container, x: 1)

      assert_equal(
        result,
        {Nx.tensor([1]) |> Nx.vectorize(x: 1),
         %{
           a: Nx.tensor([2]) |> Nx.vectorize(x: 1),
           b: {Nx.tensor([3]) |> Nx.vectorize(x: 1), Nx.tensor([[4, 5]]) |> Nx.vectorize(x: 1)}
         }}
      )
    end
  end

  describe "Nx.devectorize/2" do
    @tag :vectorized
    test "devectorizes containers" do
      container = {Nx.tensor([1]), %{a: Nx.tensor([2]), b: {Nx.tensor([3]), Nx.tensor([[4, 5]])}}}
      vectorized = Nx.vectorize(container, x: 1)

      result = Nx.devectorize({1, vectorized}, keep_names: false)

      assert_equal(result, {Nx.tensor(1), container})
    end
  end
end
