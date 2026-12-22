defmodule Nx.Conformance.IndexingTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.reverse/2" do
    @tag :jit
    test "compiled reverses one axis" do
      result = Nx.Defn.jit(fn t -> Nx.reverse(t, axes: [1]) end).(Nx.iota({2, 3}))

      assert_equal(result, Nx.tensor([[2, 1, 0], [5, 4, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :jit
    test "compiled reverses two axes" do
      result = Nx.Defn.jit(fn t -> Nx.reverse(t, axes: [0, 2]) end).(Nx.iota({2, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [[15, 14, 13, 12], [19, 18, 17, 16], [23, 22, 21, 20]],
          [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 4}
    end

    @tag :jit
    test "compiled reverses three axes" do
      result = Nx.Defn.jit(fn t -> Nx.reverse(t, axes: [1, 2, 4]) end).(Nx.iota({2, 2, 1, 3, 4}))

      assert_equal(
        result,
        Nx.tensor([
          [
            [[[15, 14, 13, 12], [19, 18, 17, 16], [23, 22, 21, 20]]],
            [[[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]]]
          ],
          [
            [[[39, 38, 37, 36], [43, 42, 41, 40], [47, 46, 45, 44]]],
            [[[27, 26, 25, 24], [31, 30, 29, 28], [35, 34, 33, 32]]]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 1, 3, 4}
    end

    test "reverses one axis" do
      result = Nx.reverse(Nx.iota({2, 3}), axes: [1])

      assert_equal(result, Nx.tensor([[2, 1, 0], [5, 4, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "reverses two axes" do
      result = Nx.reverse(Nx.iota({2, 3, 4}), axes: [0, 2])

      assert_equal(
        result,
        Nx.tensor([
          [
            [15, 14, 13, 12],
            [19, 18, 17, 16],
            [23, 22, 21, 20]
          ],
          [
            [3, 2, 1, 0],
            [7, 6, 5, 4],
            [11, 10, 9, 8]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 4}
    end

    test "reverses three axes" do
      result = Nx.reverse(Nx.iota({2, 2, 1, 3, 4}), axes: [1, 2, 4])

      assert_equal(
        result,
        Nx.tensor([
          [
            [
              [
                [15, 14, 13, 12],
                [19, 18, 17, 16],
                [23, 22, 21, 20]
              ]
            ],
            [
              [
                [3, 2, 1, 0],
                [7, 6, 5, 4],
                [11, 10, 9, 8]
              ]
            ]
          ],
          [
            [
              [
                [39, 38, 37, 36],
                [43, 42, 41, 40],
                [47, 46, 45, 44]
              ]
            ],
            [
              [
                [27, 26, 25, 24],
                [31, 30, 29, 28],
                [35, 34, 33, 32]
              ]
            ]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 1, 3, 4}
    end

    @tag :f32
    test "float input", %{conformance: opts} do
      result = Nx.reverse(Nx.iota({2, 2, 3, 1, 2}, type: {:f, 32}), axes: [1, 2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [[11.0, 10.0]],
                [[9.0, 8.0]],
                [[7.0, 6.0]]
              ],
              [
                [[5.0, 4.0]],
                [[3.0, 2.0]],
                [[1.0, 0.0]]
              ]
            ],
            [
              [
                [[23.0, 22.0]],
                [[21.0, 20.0]],
                [[19.0, 18.0]]
              ],
              [
                [[17.0, 16.0]],
                [[15.0, 14.0]],
                [[13.0, 12.0]]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 3, 1, 2}
    end

    @tag :named_axes
    test "each axis of a named matrix" do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

      for {axes, expected} <- [
            {[:x], Nx.tensor([[4, 5, 6], [1, 2, 3]], names: [:x, :y])},
            {[:y], Nx.tensor([[3, 2, 1], [6, 5, 4]], names: [:x, :y])}
          ] do
        result = Nx.reverse(input, axes: axes)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
        assert Nx.names(result) == [:x, :y]
      end
    end
  end

  describe "Nx.reverse/1" do
    @tag :jit
    test "compiled reverses all axes" do
      result = Nx.Defn.jit(fn t -> Nx.reverse(t) end).(Nx.iota({10}))

      assert_equal(result, Nx.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {10}

      result = Nx.Defn.jit(fn t -> Nx.reverse(t) end).(Nx.iota({2, 4}))

      assert_equal(result, Nx.tensor([[7, 6, 5, 4], [3, 2, 1, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}

      result = Nx.Defn.jit(fn t -> Nx.reverse(t) end).(Nx.iota({3, 3, 3}))

      assert_equal(
        result,
        Nx.tensor([
          [[26, 25, 24], [23, 22, 21], [20, 19, 18]],
          [[17, 16, 15], [14, 13, 12], [11, 10, 9]],
          [[8, 7, 6], [5, 4, 3], [2, 1, 0]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3, 3}

      result = Nx.Defn.jit(fn t -> Nx.reverse(t) end).(Nx.iota({2, 1, 4, 2}))

      assert_equal(
        result,
        Nx.tensor([
          [[[15, 14], [13, 12], [11, 10], [9, 8]]],
          [[[7, 6], [5, 4], [3, 2], [1, 0]]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 4, 2}
    end

    test "reverses all axes" do
      result = Nx.reverse(Nx.iota({10}))

      assert_equal(result, Nx.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {10}

      result = Nx.reverse(Nx.iota({2, 4}))

      assert_equal(result, Nx.tensor([[7, 6, 5, 4], [3, 2, 1, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}

      result = Nx.reverse(Nx.iota({3, 3, 3}))

      assert_equal(
        result,
        Nx.tensor([
          [[26, 25, 24], [23, 22, 21], [20, 19, 18]],
          [[17, 16, 15], [14, 13, 12], [11, 10, 9]],
          [[8, 7, 6], [5, 4, 3], [2, 1, 0]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3, 3}

      result = Nx.reverse(Nx.iota({2, 1, 4, 2}))

      assert_equal(
        result,
        Nx.tensor([
          [[[15, 14], [13, 12], [11, 10], [9, 8]]],
          [[[7, 6], [5, 4], [3, 2], [1, 0]]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 4, 2}
    end

    test "scalar is unchanged" do
      t = Nx.tensor(1)
      result = Nx.reverse(t)

      assert_equal(result, t)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.gather/2" do
    @tag :jit
    test "compiled 2d result" do
      result =
        Nx.Defn.jit(fn t, idx -> Nx.gather(t, idx) end).(
          Nx.tensor([[1, 2], [3, 4]]),
          Nx.tensor([[[1, 1], [0, 0]], [[1, 0], [0, 1]]])
        )

      assert_equal(result, Nx.tensor([[4, 1], [3, 2]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "vector of indices into a matrix" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.gather(t, Nx.tensor([[1, 1], [0, 1], [1, 0]]))

      assert_equal(result, Nx.tensor([4, 2, 3], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "matrix of indices into a matrix" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.gather(t, Nx.tensor([[[1, 1], [0, 0]], [[1, 0], [0, 1]]]))

      assert_equal(result, Nx.tensor([[4, 1], [3, 2]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "full indices into a rank-three tensor" do
      t = Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]])
      result = Nx.gather(t, Nx.tensor([[0, 0, 0], [0, 1, 1], [1, 1, 1]]))

      assert_equal(result, Nx.tensor([1, 12, 112], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "partial indices select rows" do
      t = Nx.tensor([[1, 2, 3], [3, 4, 5]])
      result = Nx.gather(t, Nx.tensor([[1], [0]]))

      assert_equal(result, Nx.tensor([[3, 4, 5], [1, 2, 3]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "shared vectorized axis" do
      t = Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[[0, 0], [0, 1]], [[1, 0], [1, 1]]]) |> Nx.vectorize(:x)
      result = Nx.gather(t, idx)

      assert_equal(
        result,
        Nx.tensor([[1, 2], [111, 112]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes" do
      t = Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[[0, 0], [0, 1]], [[1, 0], [1, 1]]]) |> Nx.vectorize(:y)
      result = Nx.gather(t, idx)

      assert_equal(
        result,
        Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.take/3" do
    @tag :jit
    test "compiled 2d indices" do
      result =
        Nx.Defn.jit(fn t, idx -> Nx.take(t, idx, axis: 1) end).(
          Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]]),
          Nx.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
        )

      assert_equal(
        result,
        Nx.tensor([
          [
            [[1, 2], [1, 2], [1, 2]],
            [[11, 12], [11, 12], [11, 12]],
            [[1, 2], [1, 2], [1, 2]]
          ],
          [
            [[101, 102], [101, 102], [101, 102]],
            [[111, 112], [111, 112], [111, 112]],
            [[101, 102], [101, 102], [101, 102]]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3, 2}
    end

    @tag :jit
    test "compiled 1d indices" do
      result =
        Nx.Defn.jit(fn t, idx -> Nx.take(t, idx, axis: 1) end).(
          Nx.tensor([[1, 2], [3, 4]]),
          Nx.tensor([1, 0, 1])
        )

      assert_equal(result, Nx.tensor([[2, 1, 2], [4, 3, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "indices on the second axis" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.take(t, Nx.tensor([1, 0, 1]), axis: 1)

      assert_equal(result, Nx.tensor([[2, 1, 2], [4, 3, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :named_axes
    test "named axis" do
      t = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      result = Nx.take(t, Nx.tensor([1, 0, 1]), axis: :y)

      assert_equal(result, Nx.tensor([[2, 1, 2], [4, 3, 4]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    test "second axis of a rank-three tensor" do
      t = Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]])
      result = Nx.take(t, Nx.tensor([1, 0, 1]), axis: 1)

      assert_equal(
        result,
        Nx.tensor([[[11, 12], [1, 2], [11, 12]], [[111, 112], [101, 102], [111, 112]]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 2}
    end

    test "matrix of indices" do
      t = Nx.tensor([[1, 2], [11, 12]])
      result = Nx.take(t, Nx.tensor([[0, 0], [1, 1], [0, 0]]), axis: 1)

      assert_equal(
        result,
        Nx.tensor([[[1, 1], [2, 2], [1, 1]], [[11, 11], [12, 12], [11, 11]]], type: :s32)
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 2}
    end

    test "matrix of indices on a rank-three tensor" do
      t = Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]])
      result = Nx.take(t, Nx.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 0]]), axis: 1)

      assert_equal(
        result,
        Nx.tensor(
          [
            [
              [[1, 2], [1, 2], [1, 2]],
              [[11, 12], [11, 12], [11, 12]],
              [[1, 2], [1, 2], [1, 2]]
            ],
            [
              [[101, 102], [101, 102], [101, 102]],
              [[111, 112], [111, 112], [111, 112]],
              [[101, 102], [101, 102], [101, 102]]
            ]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized tensor" do
      t = Nx.tensor([[[1, 2]], [[11, 12]]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([0, 1])
      result = Nx.take(t, idx, axis: 1)

      assert_equal(
        result,
        Nx.tensor([[[1, 2]], [[11, 12]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end
  end

  describe "Nx.take/2" do
    @tag :jit
    test "compiled 1d indices" do
      result =
        Nx.Defn.jit(fn t, idx -> Nx.take(t, idx) end).(
          Nx.tensor([[1, 2], [3, 4]]),
          Nx.tensor([1, 0, 1])
        )

      assert_equal(result, Nx.tensor([[3, 4], [1, 2], [3, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
    end

    test "indices on the first axis" do
      t = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.take(t, Nx.tensor([1, 0, 1]))

      assert_equal(result, Nx.tensor([[3, 4], [1, 2], [3, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized indices" do
      t = Nx.tensor([[1, 2], [11, 12]])
      idx = Nx.tensor([0, 1, 0]) |> Nx.vectorize(:x)
      result = Nx.take(t, idx)

      assert_equal(
        result,
        Nx.tensor([[1, 2], [11, 12], [1, 2]], type: :s32, names: [:x, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes" do
      t = Nx.tensor([[1, 2], [11, 12]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([0, 1, 0]) |> Nx.vectorize(:y)
      result = Nx.take(t, idx)

      assert_equal(
        result,
        Nx.tensor([[1, 2, 1], [11, 12, 11]], type: :s32, names: [:x, :y])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "shared vectorized axis" do
      t = Nx.tensor([[1, 2], [11, 12]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[0, 1, 0], [0, 1, 1]]) |> Nx.vectorize(:x)
      result = Nx.take(t, idx)

      assert_equal(
        result,
        Nx.tensor([[1, 2, 1], [11, 12, 12]], type: :s32, names: [:x, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "scalar, number and vector indices" do
      result = Nx.take(Nx.iota({4}), 2)

      assert_equal(result, Nx.tensor(2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = Nx.take(Nx.iota({4}), Nx.tensor(2))

      assert_equal(result, Nx.tensor(2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = Nx.take(Nx.iota({4}), Nx.tensor([0, 2]))

      assert_equal(result, Nx.tensor([0, 2]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.put_slice/3" do
    @tag :jit
    test "compiled one dimension" do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.put_slice(t1, [2], t2) end).(
          Nx.tensor([0, 1, 2, 3, 4]),
          Nx.tensor([5, 6])
        )

      assert_equal(result, Nx.tensor([0, 1, 5, 6, 4]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :jit
    test "compiled two dimensions" do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.put_slice(t1, [1, 2], t2) end).(
          Nx.tensor([[1, 2, 3], [4, 5, 6]]),
          Nx.tensor([[7, 8], [9, 10]])
        )

      assert_equal(result, Nx.tensor([[1, 7, 8], [4, 9, 10]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled float types", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.put_slice(t1, [2, 2], t2) end).(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          Nx.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
        )

      assert_all_close(result, Nx.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled mixed types", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.put_slice(t1, [Nx.tensor(0), Nx.tensor(2)], t2) end).(
          Nx.tensor([[1, 2, 3], [4, 5, 6]]),
          Nx.tensor([[10.0, 11.0]])
        )

      assert_all_close(result, Nx.tensor([[1.0, 10.0, 11.0], [4.0, 5.0, 6.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "integer start indices" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.put_slice(t, [0, 1], Nx.tensor([[7, 8], [9, 10]]))

      assert_equal(result, Nx.tensor([[1, 7, 8], [4, 9, 10]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    test "tensor start indices and a float slice", %{conformance: opts} do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.put_slice(t, [Nx.tensor(0), Nx.tensor(1)], Nx.tensor([[10.0, 11.0]]))

      assert_all_close(result, Nx.tensor([[1.0, 10.0, 11.0], [4.0, 5.0, 6.0]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "second row and column" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.put_slice(t, [1, 1], Nx.tensor([[7, 8], [9, 10]]))

      assert_equal(result, Nx.tensor([[1, 7, 8], [4, 9, 10]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized tensor and slice" do
      t = Nx.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]) |> Nx.vectorize(:x)
      slice = Nx.tensor([[10, 20], [30, 40]]) |> Nx.vectorize(:y)
      result = Nx.put_slice(t, [2], slice)

      assert_equal(
        result,
        Nx.tensor([[[1, 2, 10, 20], [1, 2, 30, 40]], [[5, 6, 10, 20], [5, 6, 30, 40]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    test "mixed types and sizes", %{conformance: opts} do
      result = Nx.put_slice(Nx.tensor([0.0, 0.0]), [0], Nx.tensor([1]))

      assert_all_close(result, Nx.tensor([1.0, 0.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.slice/4" do
    @tag :jit
    test "compiled with stride" do
      t = Nx.iota({900})
      t = Nx.reshape(t, {2, 15, 30})

      result =
        Nx.Defn.jit(fn t -> Nx.slice(t, [1, 4, 10], [1, 1, 10], strides: [1, 2, 3]) end).(t)

      assert_equal(result, Nx.tensor([[[580, 583, 586, 589]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1, 4}

      result =
        Nx.Defn.jit(fn t ->
          Nx.slice(t, [Nx.tensor(1), Nx.tensor(4), Nx.tensor(10)], [1, 1, 10], strides: [1, 2, 3])
        end).(t)

      assert_equal(result, Nx.tensor([[[580, 583, 586, 589]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1, 4}

      result = Nx.Defn.jit(fn t -> Nx.slice(t, [0, 4, 11], [2, 3, 9], strides: [2, 1, 3]) end).(t)

      assert_equal(result, Nx.tensor([[[131, 134, 137], [161, 164, 167], [191, 194, 197]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 3}

      result =
        Nx.Defn.jit(fn t ->
          Nx.slice(t, [Nx.tensor(0), Nx.tensor(4), Nx.tensor(11)], [2, 3, 9], strides: [2, 1, 3])
        end).(t)

      assert_equal(result, Nx.tensor([[[131, 134, 137], [161, 164, 167], [191, 194, 197]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 3}
    end

    test "vector with stride" do
      result = Nx.slice(Nx.tensor([1, 2, 3, 4, 5, 6]), [0], [6], strides: [2])

      assert_equal(result, Nx.tensor([1, 3, 5], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "matrix with stride per axis" do
      result = Nx.slice(Nx.tensor([[1, 2], [3, 4], [5, 6]]), [0, 0], [3, 2], strides: [2, 1])

      assert_equal(result, Nx.tensor([[1, 2], [5, 6]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "one stride for all axes" do
      t = Nx.tensor([[1, 2], [3, 4], [5, 6]])
      result = Nx.slice(t, [0, 0], [3, 2], strides: 2)

      assert_equal(result, Nx.tensor([[1], [5]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1}
    end

    test "rank three with stride" do
      t = Nx.iota({2, 15, 30})
      result = Nx.slice(t, [0, 4, 11], [2, 3, 9], strides: [2, 1, 3])

      assert_equal(
        result,
        Nx.tensor([[[131, 134, 137], [161, 164, 167], [191, 194, 197]]], type: :s32)
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 3}
    end

    @tag :f32
    test "tensor start indices and strides", %{conformance: opts} do
      t =
        Nx.tensor([
          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        ])

      result = Nx.slice(t, [Nx.tensor(0), Nx.tensor(0)], [6, 7], strides: [5, 3])

      assert_all_close(result, Nx.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.slice/3" do
    @tag :jit
    test "compiled without stride" do
      t = Nx.iota({900})
      t = Nx.reshape(t, {2, 15, 30})
      result = Nx.Defn.jit(fn t -> Nx.slice(t, [0, 6, 2], [2, 1, 3]) end).(t)

      assert_equal(result, Nx.tensor([[[182, 183, 184]], [[632, 633, 634]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}

      result =
        Nx.Defn.jit(fn t ->
          Nx.slice(t, [Nx.tensor(0), Nx.tensor(6), Nx.tensor(2)], [2, 1, 3])
        end).(t)

      assert_equal(result, Nx.tensor([[[182, 183, 184]], [[632, 633, 634]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end

    test "tensor start indices" do
      result = Nx.slice(Nx.tensor([[1, 2, 3], [4, 5, 6]]), [Nx.tensor(1), Nx.tensor(2)], [1, 1])

      assert_equal(result, Nx.tensor([[6]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1}
    end

    test "clamps start indices" do
      result = Nx.slice(Nx.iota({3, 3}), [2, 2], [2, 2])

      assert_equal(result, Nx.tensor([[4, 5], [7, 8]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "clamps tensor start indices" do
      result = Nx.slice(Nx.iota({3, 3}), [Nx.tensor(2), Nx.tensor(2)], [2, 2])

      assert_equal(result, Nx.tensor([[4, 5], [7, 8]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      result = Nx.slice(Nx.iota({3, 3}, vectorized_axes: [x: 2]), [0, Nx.tensor(1)], [2, 2])

      assert_equal(
        result,
        Nx.tensor([[[1, 2], [4, 5]], [[1, 2], [4, 5]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized start index" do
      idx = Nx.tensor([0, 1, 10]) |> Nx.vectorize(:i)
      result = Nx.slice(Nx.iota({3, 3}), [0, idx], [2, 2])

      assert_equal(
        result,
        Nx.tensor([[[0, 1], [3, 4]], [[1, 2], [4, 5]], [[1, 2], [4, 5]]],
          type: :s32,
          names: [:i, nil, nil]
        )
        |> Nx.vectorize([:i])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "scalar" do
      result = Nx.slice(Nx.tensor(42), [], [])

      assert_equal(result, Nx.tensor(42, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "access with an empty list" do
      tensor = Nx.tensor([1, 2, 3])
      result = tensor[[]]

      assert_equal(result, tensor)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :named_axes
    test "access with tensor indices" do
      tensor = Nx.tensor([1, 2, 3], names: [:row])
      result = tensor[Nx.tensor(1)]

      assert_equal(result, Nx.tensor(2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = tensor[[Nx.tensor(1)]]

      assert_equal(result, Nx.tensor(2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = tensor[row: Nx.tensor(1)]

      assert_equal(result, Nx.tensor(2))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = tensor[Nx.tensor(-1)]

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.pad/3" do
    @tag :jit
    test "compiled scalar" do
      result = Nx.Defn.jit(fn t -> Nx.pad(t, 0, []) end).(Nx.tensor(1))

      assert_equal(result, Nx.tensor(1))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled vector" do
      result = Nx.Defn.jit(fn t -> Nx.pad(t, 0, [{1, 1, 0}]) end).(Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([0, 1, 2, 3, 0]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :jit
    test "compiled matrix" do
      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0, [{1, 1, 0}, {1, 1, 0}]) end).(
          Nx.tensor([[1, 2, 3], [4, 5, 6]])
        )

      assert_equal(
        result,
        Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 5}
    end

    @tag :f32
    @tag :jit
    test "compiled rank three", %{conformance: opts} do
      expected =
        Nx.tensor([
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
          [[0.0, 0.0, 0.0], [5.0, 6.0, 0.0], [7.0, 8.0, 0.0]],
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        ])

      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}]) end).(
          Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5, 3, 3}

      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}]) end).(
          Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        )

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5, 3, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled negative padding", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0.0, [{-1, -1, 0}]) end).(
          Nx.tensor([1.0, 1.0, 2.0, 3.0, 0.0])
        )

      assert_all_close(result, Nx.tensor([1.0, 2.0, 3.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0, [{0, 0, 0}, {-1, 1, 0}]) end).(
          Nx.tensor([[0, 1, 2, 3], [0, 4, 5, 6]])
        )

      assert_equal(result, Nx.tensor([[1, 2, 3, 0], [4, 5, 6, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}

      result =
        Nx.Defn.jit(fn t -> Nx.pad(t, 0, [{-1, 0, 0}, {-1, -1, 0}, {0, -1, 0}]) end).(
          Nx.tensor([
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
            [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
          ])
        )

      assert_equal(result, Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :f32
    test "interior padding", %{conformance: opts} do
      result = Nx.pad(Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0, [{0, 0, 1}, {0, 0, 1}])

      assert_equal(result, Nx.tensor([[1, 0, 2, 0, 3], [0, 0, 0, 0, 0], [4, 0, 5, 0, 6]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 5}

      result = Nx.pad(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), 2.0, [{-2, 1, 4}, {1, 3, 2}])

      assert_all_close(
        result,
        Nx.tensor([
          [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
          [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
          [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
          [2.0, 4.0, 2.0, 2.0, 5.0, 2.0, 2.0, 6.0, 2.0, 2.0, 2.0],
          [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5, 11}
    end

    @tag :f32
    @tag :f64
    test "pad value of a wider type", %{conformance: opts} do
      pad_value = Nx.tensor(0.5, type: :f64)

      for type <- [f: 8, f8_e4m3fn: 8, f: 16, bf: 16, f: 32, f: 64] do
        t = Nx.tensor([1.0, 2.0], type: type)

        result = Nx.pad(t, pad_value, [{1, 0, 0}])

        assert_all_close(result, Nx.tensor([0.5, 1.0, 2.0], type: :f64), opts)
        assert Nx.type(result) == {:f, 64}
        assert Nx.shape(result) == {3}
      end

      for kind <- [:s, :u], width <- [2, 4, 8, 16, 32, 64] do
        t = Nx.tensor([0, 1], type: {kind, width})

        result = Nx.pad(t, 0.5, [{1, 0, 0}])

        assert_all_close(result, Nx.tensor([0.5, 0.0, 1.0]), opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {3}
      end

      t1 = Nx.tensor(1)

      result = Nx.pad(t1, 0.5, [])

      assert_all_close(result, Nx.tensor(1.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      t2 = Nx.tensor([[1, 2], [3, 4]])

      result = Nx.pad(t2, 0.5, [{1, 0, 0}, {0, 1, 1}])

      assert_all_close(
        result,
        Nx.tensor([
          [0.5, 0.5, 0.5, 0.5],
          [1.0, 0.5, 2.0, 0.5],
          [3.0, 0.5, 4.0, 0.5]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 4}

      t3 = Nx.tensor([1, 2], type: :u8)

      result = Nx.pad(t3, -1, [{1, 1, 0}])

      assert_equal(result, Nx.tensor([-1, 1, 2, -1], type: :s16))
      assert Nx.type(result) == {:s, 16}
      assert Nx.shape(result) == {4}
    end

    test "symmetric matrix padding" do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.pad(input, 0, [{1, 1, 0}, {1, 1, 0}])

      assert_equal(
        result,
        Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 5}
    end

    test "leading and trailing padding on three axes" do
      input = Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

      for {config, expected} <- [
            {[{0, 2, 0}, {1, 1, 0}, {1, 0, 0}],
             Nx.tensor([
               [[0, 0, 0], [0, 1, 2], [0, 3, 4], [0, 0, 0]],
               [[0, 0, 0], [0, 5, 6], [0, 7, 8], [0, 0, 0]],
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
             ])},
            {[{1, 0, 0}, {1, 1, 0}, {0, 1, 0}],
             Nx.tensor([
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
               [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
               [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
             ])}
          ] do
        result = Nx.pad(input, 0, config)

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == Nx.shape(expected)
      end
    end

    @tag :f32
    test "asymmetric float padding", %{conformance: opts} do
      input = Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
      result = Nx.pad(input, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
            [[0.0, 0.0, 0.0], [5.0, 6.0, 0.0], [7.0, 8.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5, 3, 3}
    end
  end

  describe "Nx.indexed_put/3" do
    @tag :f32
    @tag :f64
    @tag :jit
    test "compiled different input types", %{conformance: opts} do
      target = Nx.tensor([0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_put(t, i, u) end).(target, indices, updates)

      assert_equal(result, Nx.tensor([1], type: {:s, 32}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1.0])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_put(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0.0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_put(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0.0], type: {:f, 64})
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1.0], type: {:f, 32})
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_put(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 64}), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {1}
    end

    test "scalar update" do
      result = Nx.indexed_put(Nx.tensor([[1], [2]]), Nx.tensor([1, 0]), 10)

      assert_equal(result, Nx.tensor([[1], [10]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1}
    end

    test "one update per element" do
      t = Nx.iota({1, 2, 3})
      indices = Nx.tensor([[0, 0, 0], [0, 1, 1], [0, 0, 2]])
      updates = Nx.tensor([1, 3, -2])
      result = Nx.indexed_put(t, indices, updates)

      assert_equal(result, Nx.tensor([[[1, 1, -2], [3, 3, 5]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end

    test "slice updates" do
      t = Nx.iota({1, 3, 2})
      indices = Nx.tensor([[0, 0], [0, 2]])
      updates = Nx.tensor([[0, 10], [40, 50]])
      result = Nx.indexed_put(t, indices, updates)

      assert_equal(result, Nx.tensor([[[0, 10], [2, 3], [40, 50]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end

    @tag :f32
    test "float updates to an integer target", %{conformance: opts} do
      result = Nx.indexed_put(Nx.tensor([1]), Nx.tensor([[0]]), Nx.tensor([3.0]))

      assert_all_close(result, Nx.tensor([3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized target and index" do
      x = Nx.tensor([[0, 10], [10, 20]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[[0], [0]], [[0], [1]], [[1], [1]]]) |> Nx.vectorize(:y)
      result = Nx.indexed_put(x, idx, Nx.tensor([1, 1]))

      assert_equal(
        result,
        Nx.tensor([[[1, 10], [1, 1], [0, 1]], [[1, 20], [1, 1], [10, 1]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :complex
    test "complex updates", %{conformance: opts} do
      # BinaryBackend used to break on Enum.sum over a complex-valued list
      result =
        Nx.indexed_put(
          Nx.broadcast(0, {2}),
          Nx.tensor([[1], [0]]),
          Nx.tensor([Complex.new(2), 1])
        )

      assert_all_close(result, Nx.tensor([1, 2], type: {:c, 64}), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.indexed_add/3" do
    @tag :f32
    @tag :f64
    @tag :jit
    test "compiled different input types", %{conformance: opts} do
      target = Nx.tensor([0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_add(t, i, u) end).(target, indices, updates)

      assert_equal(result, Nx.tensor([1], type: {:s, 32}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1.0])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_add(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0.0])
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1])
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_add(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}

      target = Nx.tensor([0.0], type: {:f, 64})
      indices = Nx.tensor([[0]])
      updates = Nx.tensor([1.0], type: {:f, 32})
      result = Nx.Defn.jit(fn t, i, u -> Nx.indexed_add(t, i, u) end).(target, indices, updates)

      assert_all_close(result, Nx.tensor([1.0], type: {:f, 64}), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {1}
    end

    test "scalar update" do
      result = Nx.indexed_add(Nx.tensor([[1], [2]]), Nx.tensor([1, 0]), 8)

      assert_equal(result, Nx.tensor([[1], [10]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1}
    end

    test "repeated indices accumulate" do
      t = Nx.iota({1, 2, 3})
      indices = Nx.tensor([[0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 2], [0, 1, 2]])
      updates = Nx.tensor([1, 3, 1, -2, 5])
      result = Nx.indexed_add(t, indices, updates)

      assert_equal(result, Nx.tensor([[[2, 1, 0], [3, 7, 10]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end

    @tag :f32
    test "float updates to an integer target", %{conformance: opts} do
      result = Nx.indexed_add(Nx.tensor([1]), Nx.tensor([[0], [0]]), Nx.tensor([1.0, 1.0]))

      assert_all_close(result, Nx.tensor([3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized target and index" do
      x = Nx.tensor([[0, 10], [10, 20]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[[0], [0]], [[0], [1]], [[1], [1]]]) |> Nx.vectorize(:y)
      result = Nx.indexed_add(x, idx, Nx.tensor([1, 1]))

      assert_equal(
        result,
        Nx.tensor([[[2, 10], [1, 11], [0, 12]], [[12, 20], [11, 21], [10, 22]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :complex
    test "complex updates", %{conformance: opts} do
      # BinaryBackend used to break on Enum.sum over a complex-valued list
      result =
        Nx.indexed_add(
          Nx.broadcast(0, {2}),
          Nx.tensor([[1], [0]]),
          Nx.tensor([Complex.new(2), 1])
        )

      assert_all_close(result, Nx.tensor([1, 2], type: {:c, 64}), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :vectorized
    test "vectorized target and non-vectorized index" do
      t = Nx.tensor([[0, 1, 2], [3, 4, 5]]) |> Nx.vectorize(x: 2)
      index = Nx.tensor([[0], [1], [1], [0]])
      updates = Nx.tensor([1, 2, 3, 4])
      result = Nx.indexed_add(t, index, updates)

      assert_equal(
        result,
        Nx.tensor([
          [5, 6, 2],
          [8, 9, 5]
        ])
        |> Nx.vectorize(x: 2)
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    test "non-vectorized target and vectorized index and updates" do
      t = Nx.tensor([0, 1, 2])

      assert %{shape: {2, 1}} =
               index =
               Nx.tensor([
                 [0, 0],
                 [0, 1],
                 [1, 0],
                 [1, 1]
               ])
               |> Nx.reshape({2, 2, 2, 1})
               |> Nx.vectorize(x: 2, y: 2)

      updates =
        Nx.tensor([
          [1, 2],
          [3, 4]
        ])
        |> Nx.vectorize(x: 2)

      result = Nx.indexed_add(t, index, updates)

      assert_equal(
        result,
        Nx.tensor([
          [
            [3, 1, 2],
            [1, 3, 2]
          ],
          [
            [4, 4, 2],
            [0, 8, 2]
          ]
        ])
        |> Nx.vectorize(x: 2, y: 2)
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "all integer types in indices" do
      for kind <- [:u, :s], width <- [2, 4, 8, 16, 32, 64] do
        indices = Nx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], type: {kind, width})

        result = Nx.indexed_add(Nx.broadcast(0, {2, 2}), indices, Nx.tensor([1, 2, 3, 4]))

        assert_equal(result, Nx.add(Nx.iota({2, 2}), 1))
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 2}
      end
    end
  end

  describe "Nx.gather/3" do
    test "indices along the second axis" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.gather(t, Nx.tensor([[1], [0], [2], [1]]), axes: [1])

      assert_equal(result, Nx.tensor([[2, 5], [1, 4], [3, 6], [2, 5]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 2}
    end

    test "indices along the third axis" do
      t = Nx.iota({2, 1, 3})
      result = Nx.gather(t, Nx.tensor([[[1], [0], [2]]]), axes: [2])

      assert_equal(result, Nx.tensor([[[[1], [4]], [[0], [3]], [[2], [5]]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2, 1}
    end
  end

  describe "Nx.indexed_put/4" do
    test "explicit axes" do
      t = Nx.iota({1, 2, 3})
      indices = Nx.tensor([[0, 0], [0, 2]])
      updates = Nx.tensor([[0, 30], [20, 50]])
      result = Nx.indexed_put(t, indices, updates, axes: [0, 2])

      assert_equal(result, Nx.tensor([[[0, 1, 20], [30, 4, 50]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end

    test "multiple scalar updates" do
      result = Nx.indexed_put(Nx.tensor([0, 0, 0]), Nx.tensor([[1], [2]]), Nx.tensor([3, 4]), [])

      assert_equal(result, Nx.tensor([0, 3, 4], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "integer updates to a float target", %{conformance: opts} do
      result = Nx.indexed_put(Nx.tensor([1.0]), Nx.tensor([[0]]), Nx.tensor([3]), [])

      assert_all_close(result, Nx.tensor([3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    test "s64 updates widen an s32 target" do
      target = Nx.tensor([1], type: :s32)
      updates = Nx.tensor([3], type: :s64)
      result = Nx.indexed_put(target, Nx.tensor([[0]]), updates, [])

      assert_equal(result, Nx.tensor([3], type: :s64))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {1}
    end
  end

  describe "Nx.make_diagonal/2" do
    test "negative offset beyond the length" do
      result = Nx.make_diagonal(Nx.tensor([1, 2, 3]), offset: -4)

      assert_equal(
        result,
        Nx.tensor(
          [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [0, 2, 0, 0, 0, 0, 0],
            [0, 0, 3, 0, 0, 0, 0]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {7, 7}
    end

    test "positive offset beyond the length" do
      result = Nx.make_diagonal(Nx.tensor([1, 2, 3]), offset: 4)

      assert_equal(
        result,
        Nx.tensor(
          [
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0, 0, 3],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {7, 7}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with positive offset" do
      t = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)
      result = Nx.make_diagonal(t, offset: 1)

      assert_equal(
        result,
        Nx.tensor([[[0, 1, 0], [0, 0, 2], [0, 0, 0]], [[0, 3, 0], [0, 0, 4], [0, 0, 0]]],
          type: :s32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with negative offset" do
      t = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)
      result = Nx.make_diagonal(t, offset: -1)

      assert_equal(
        result,
        Nx.tensor([[[0, 0, 0], [1, 0, 0], [0, 2, 0]], [[0, 0, 0], [3, 0, 0], [0, 4, 0]]],
          type: :s32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "positive offset" do
      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> Nx.make_diagonal(offset: 1)

      assert_equal(result, Nx.tensor([[0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3], [0, 0, 0, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 4}
    end

    test "negative offset" do
      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> Nx.make_diagonal(offset: -1)

      assert_equal(result, Nx.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 4}
    end
  end

  describe "Nx.put_diagonal/2" do
    test "diagonal longer than the columns" do
      t = Nx.broadcast(0, {4, 3})
      result = Nx.put_diagonal(t, Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3}
    end

    test "no offset" do
      target = Nx.iota({3, 3})

      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> then(&Nx.put_diagonal(target, &1))

      assert_equal(result, Nx.tensor([[1, 1, 2], [3, 2, 5], [6, 7, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.put_diagonal/3" do
    test "positive offset on a non-square target" do
      result = Nx.put_diagonal(Nx.broadcast(0, {4, 3}), Nx.tensor([1, 2]), offset: 1)

      assert_equal(result, Nx.tensor([[0, 1, 0], [0, 0, 2], [0, 0, 0], [0, 0, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3}
    end

    test "negative offset on a non-square target" do
      result = Nx.put_diagonal(Nx.broadcast(0, {4, 3}), Nx.tensor([1, 2, 3]), offset: -1)

      assert_equal(result, Nx.tensor([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3}
    end

    test "positive offset" do
      target = Nx.broadcast(0, {4, 4})

      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> then(&Nx.put_diagonal(target, &1, offset: 1))

      assert_equal(result, Nx.tensor([[0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3], [0, 0, 0, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 4}
    end

    test "negative offset" do
      target = Nx.broadcast(0, {4, 4})

      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> then(&Nx.put_diagonal(target, &1, offset: -1))

      assert_equal(result, Nx.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 4}
    end
  end

  describe "Nx.slice_along_axis/4" do
    test "second axis" do
      result = Nx.slice_along_axis(Nx.iota({2, 5}), 1, 2, axis: 1)

      assert_equal(result, Nx.tensor([[1, 2], [6, 7]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :named_axes
    test "named axis" do
      result = Nx.slice_along_axis(Nx.iota({2, 5}, names: [:x, :y]), 0, 1, axis: :x)

      assert_equal(result, Nx.tensor([[0, 1, 2, 3, 4]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 5}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "tensor start index" do
      result = Nx.slice_along_axis(Nx.iota({2, 5}, names: [:x, :y]), Nx.tensor(0), 1, axis: :x)

      assert_equal(result, Nx.tensor([[0, 1, 2, 3, 4]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 5}
      assert Nx.names(result) == [:x, :y]
    end

    test "negative axis with strides" do
      result = Nx.slice_along_axis(Nx.iota({2, 5}), 0, 3, axis: -1, strides: 2)

      assert_equal(result, Nx.tensor([[0, 2], [5, 7]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input" do
      t = Nx.iota({2, 5}, vectorized_axes: [x: 2])
      result = Nx.slice_along_axis(t, 0, 3, axis: 1, strides: 2)

      assert_equal(
        result,
        Nx.tensor([[[0, 2], [5, 7]], [[0, 2], [5, 7]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end
  end

  describe "Nx.take_along_axis/3" do
    test "more indices than elements along an axis" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.take_along_axis(t, Nx.tensor([[0, 0, 2, 2, 1, 1], [2, 2, 1, 1, 0, 0]]), axis: 1)

      assert_equal(result, Nx.tensor([[1, 1, 3, 3, 2, 2], [6, 6, 5, 5, 4, 4]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 6}
    end

    test "along the first axis" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      result = Nx.take_along_axis(t, Nx.tensor([[0, 1, 1], [1, 0, 0], [0, 1, 0]]), axis: 0)

      assert_equal(result, Nx.tensor([[1, 5, 6], [4, 2, 3], [1, 5, 3]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "argsort indices along the second axis" do
      tensor = Nx.tensor([[[1, 2], [3, 4], [5, 6]]])
      idx1 = Nx.argsort(tensor, axis: 1, direction: :desc)
      result = Nx.take_along_axis(tensor, idx1, axis: 1)

      assert_equal(result, Nx.tensor([[[5, 6], [3, 4], [1, 2]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end

    test "argsort indices along the third axis" do
      tensor = Nx.tensor([[[1, 2], [3, 4], [5, 6]]])
      idx2 = Nx.argsort(tensor, axis: 2, direction: :desc)
      result = Nx.take_along_axis(tensor, idx2, axis: 2)

      assert_equal(result, Nx.tensor([[[2, 1], [4, 3], [6, 5]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "shared vectorized axis" do
      t = Nx.tensor([[[1, 2, 3]], [[4, 5, 6]]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[[0, 0, 2, 1]], [[2, 1, 0, 0]]]) |> Nx.vectorize(:x)
      result = Nx.take_along_axis(t, idx, axis: 1)

      assert_equal(
        result,
        Nx.tensor([[[1, 1, 3, 2]], [[6, 5, 4, 4]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 4}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:x)
      idx = Nx.tensor([[0, 0, 2, 1], [2, 1, 0, 0]]) |> Nx.vectorize(:y)
      result = Nx.take_along_axis(t, idx, axis: 0)

      assert_equal(
        result,
        Nx.tensor([[[1, 1, 3, 2], [3, 2, 1, 1]], [[4, 4, 6, 5], [6, 5, 4, 4]]],
          type: :s32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.take_diagonal/2" do
    test "negative offset on a batch" do
      result = Nx.take_diagonal(Nx.iota({3, 2, 2}), offset: -1)

      assert_equal(result, Nx.tensor([[2], [6], [10]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 1}
    end

    test "positive offset" do
      result =
        {3, 3}
        |> Nx.iota()
        |> Nx.take_diagonal(offset: 1)

      assert_equal(result, Nx.tensor([1, 5]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    test "negative offset" do
      result =
        {3, 3}
        |> Nx.iota()
        |> Nx.take_diagonal(offset: -1)

      assert_equal(result, Nx.tensor([3, 7]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.take_diagonal/1" do
    test "square matrix" do
      result =
        {3, 3}
        |> Nx.iota()
        |> Nx.take_diagonal()

      assert_equal(result, Nx.tensor([0, 4, 8]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "more columns than rows" do
      result =
        {3, 4}
        |> Nx.iota()
        |> Nx.take_diagonal()

      assert_equal(result, Nx.tensor([0, 5, 10]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "more rows than columns" do
      result =
        {4, 3}
        |> Nx.iota()
        |> Nx.take_diagonal()

      assert_equal(result, Nx.tensor([0, 4, 8]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "batched matrices" do
      result =
        {2, 3, 3}
        |> Nx.iota()
        |> Nx.take_diagonal()

      assert_equal(result, Nx.tensor([[0, 4, 8], [9, 13, 17]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end

  describe "Nx.make_diagonal/1" do
    test "no offset" do
      result =
        [1, 2, 3]
        |> Nx.tensor()
        |> Nx.make_diagonal()

      assert_equal(result, Nx.tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end
  end

  describe "Nx.indexed_add/4" do
    @tag :f32
    test "integer updates to a float target", %{conformance: opts} do
      result = Nx.indexed_add(Nx.tensor([1.0]), Nx.tensor([[0], [0]]), Nx.tensor([1, 1]), [])

      assert_all_close(result, Nx.tensor([3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1}
    end

    test "s64 updates widen an s32 target" do
      target = Nx.tensor([1], type: :s32)
      updates = Nx.tensor([1, 1], type: :s64)
      result = Nx.indexed_add(target, Nx.tensor([[0], [0]]), updates, [])

      assert_equal(result, Nx.tensor([3], type: :s64))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {1}
    end
  end
end
