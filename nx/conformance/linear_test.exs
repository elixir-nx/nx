defmodule Nx.Conformance.LinearTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.dot/6" do
    @tag :f32
    @tag :jit
    test "compiled batched dot product", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.dot(t1, [1], [0], t2, [1], [0]) end).(
          Nx.iota({3, 2, 3}, type: {:f, 32}),
          Nx.iota({3, 2, 2}, type: {:f, 32})
        )

      assert_all_close(
        result,
        Nx.tensor([
          [[6.0, 9.0], [8.0, 13.0], [10.0, 17.0]],
          [[78.0, 93.0], [88.0, 105.0], [98.0, 117.0]],
          [[246.0, 273.0], [264.0, 293.0], [282.0, 313.0]]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3, 2}
    end

    @tag :f32
    @tag :jit
    test "compiled general dot product", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t1, t2 -> Nx.dot(t1, [0, 1], [], t2, [1, 2], []) end).(
          Nx.iota({4, 5, 2}, type: {:f, 32}),
          Nx.iota({2, 4, 5}, type: {:f, 32})
        )

      assert_all_close(result, Nx.tensor([[4940.0, 12540.0], [5130.0, 13130.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :named_axes
    test "first axes of named matrices" do
      t1 = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      t2 = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])
      result = Nx.dot(t1, [0], [], t2, [0], [])

      assert_equal(result, Nx.tensor([[100, 140], [140, 200]], type: :s32, names: [:y, :width]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:y, :width]
    end

    @tag :named_axes
    test "first and second axes of named matrices" do
      t1 = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      t2 = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])
      result = Nx.dot(t1, [0], [], t2, [1], [])

      assert_equal(result, Nx.tensor([[70, 150], [100, 220]], type: :s32, names: [:y, :height]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:y, :height]
    end

    @tag :named_axes
    test "all axes" do
      t1 = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      t2 = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])
      result = Nx.dot(t1, [0, 1], [], t2, [0, 1], [])

      assert_equal(result, Nx.tensor(300, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "no contraction axes" do
      t1 = Nx.tensor([[1, 2], [3, 4]])
      t2 = Nx.tensor([[10, 20], [30, 40]])
      result = Nx.dot(t1, [], [], t2, [], [])

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[10, 20], [30, 40]], [[20, 40], [60, 80]]],
            [[[30, 60], [90, 120]], [[40, 80], [120, 160]]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "batched inside a shared vectorized axis" do
      u = Nx.tensor([[[1, 1]], [[2, 2]]]) |> Nx.vectorize(:x)
      v = Nx.tensor([[[3], [3]], [[4], [4]]]) |> Nx.vectorize(:x)
      # note that axes refer to the inner shapes
      result =
        Nx.dot(u, [1], [], v, [0], [])

      assert_equal(
        result,
        Nx.tensor([[[6]], [[16]]], type: :s32, names: [:x, nil, nil]) |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1}
    end

    test "batch with different non-batch sizes" do
      t1 = Nx.iota({3, 2, 4, 1})
      t2 = Nx.iota({3, 4, 2, 2})
      result = Nx.dot(t1, [1, 2], [0], t2, [2, 1], [0])

      assert_equal(result, Nx.tensor([[[252, 280]], [[2172, 2264]], [[6140, 6296]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 1, 2}
    end

    test "multiple batch axes" do
      t1 = Nx.iota({3, 2, 1, 3, 2})
      t2 = Nx.iota({3, 2, 1, 1, 4})
      result = Nx.dot(t1, [2], [0, 1], t2, [3], [0, 1])

      assert_equal(
        result,
        Nx.tensor([
          [
            [
              [[[0, 0, 0, 0]], [[0, 1, 2, 3]]],
              [[[0, 2, 4, 6]], [[0, 3, 6, 9]]],
              [[[0, 4, 8, 12]], [[0, 5, 10, 15]]]
            ],
            [
              [[[24, 30, 36, 42]], [[28, 35, 42, 49]]],
              [[[32, 40, 48, 56]], [[36, 45, 54, 63]]],
              [[[40, 50, 60, 70]], [[44, 55, 66, 77]]]
            ]
          ],
          [
            [
              [[[96, 108, 120, 132]], [[104, 117, 130, 143]]],
              [[[112, 126, 140, 154]], [[120, 135, 150, 165]]],
              [[[128, 144, 160, 176]], [[136, 153, 170, 187]]]
            ],
            [
              [[[216, 234, 252, 270]], [[228, 247, 266, 285]]],
              [[[240, 260, 280, 300]], [[252, 273, 294, 315]]],
              [[[264, 286, 308, 330]], [[276, 299, 322, 345]]]
            ]
          ],
          [
            [
              [[[384, 408, 432, 456]], [[400, 425, 450, 475]]],
              [[[416, 442, 468, 494]], [[432, 459, 486, 513]]],
              [[[448, 476, 504, 532]], [[464, 493, 522, 551]]]
            ],
            [
              [[[600, 630, 660, 690]], [[620, 651, 682, 713]]],
              [[[640, 672, 704, 736]], [[660, 693, 726, 759]]],
              [[[680, 714, 748, 782]], [[700, 735, 770, 805]]]
            ]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2, 3, 2, 1, 4}
    end

    test "batch of size 1" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]]])
      result = Nx.dot(t, [2], [0], t, [2], [0])

      assert_equal(result, Nx.tensor([[[14, 32], [32, 77]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :named_axes
    test "contracts the last left axis with either right axis" do
      left = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      right = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])

      for {axis, expected} <- [
            {0, Nx.tensor([[70, 100], [150, 220]], names: [:x, :width])},
            {1, Nx.tensor([[50, 110], [110, 250]], names: [:x, :height])}
          ] do
        result = Nx.dot(left, [1], [], right, [axis], [])

        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 2}
        assert Nx.names(result) == Nx.names(expected)
      end
    end
  end

  describe "Nx.dot/2" do
    @tag :f32
    @tag :jit
    test "compiled scalars", %{conformance: opts} do
      result = Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(Nx.tensor(2), Nx.tensor(2))

      assert_equal(result, Nx.tensor(4))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(Nx.tensor(2.0), Nx.tensor(2.0))

      assert_all_close(result, Nx.tensor(4.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(Nx.tensor(-2.0), Nx.tensor(-2))

      assert_all_close(result, Nx.tensor(4.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled vectors", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([1, 2, 3], type: {:s, 32}),
          Nx.tensor([4, 5, 6], type: {:s, 32})
        )

      assert_equal(result, Nx.tensor(32, type: {:s, 32}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32}),
          Nx.tensor([4, 5, 6])
        )

      assert_all_close(result, Nx.tensor(32.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([1.0, 2.0, 3.0]),
          Nx.tensor([4.0, 5.0, 6.0])
        )

      assert_all_close(result, Nx.tensor(32.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :jit
    test "compiled matrices", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([[1, 2, 3], [4, 5, 6]], type: {:s, 32}),
          Nx.tensor([[7, 8], [9, 10], [11, 12]], type: {:s, 32})
        )

      assert_equal(result, Nx.tensor([[58, 64], [139, 154]], type: {:s, 32}))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}

      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          Nx.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
        )

      assert_all_close(result, Nx.tensor([[58.0, 64.0], [139.0, 154.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}

      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          Nx.tensor([[7, 8], [9, 10], [11, 12]])
        )

      assert_all_close(result, Nx.tensor([[58.0, 64.0], [139.0, 154.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :jit
    test "compiled rank-three tensors" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.dot(a, b) end).(
          Nx.tensor(
            [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
            type: {:s, 32}
          ),
          Nx.tensor(
            [[[1, 2, 3], [3, 4, 5], [5, 6, 7]]],
            type: {:s, 32}
          )
        )

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]],
            [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]]
          ],
          type: {:s, 32}
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 1, 3}
    end

    test "scalar second argument" do
      t = Nx.tensor([[1, 2, 3]])
      assert Nx.shape(t) == {1, 3}
      result = Nx.dot(t, 3)
      assert Nx.shape(result) == {1, 3}

      assert_equal(result, Nx.tensor([[3, 6, 9]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3}
    end

    test "integer vectors" do
      result = Nx.dot(Nx.tensor([1, 2, 3]), Nx.tensor([4, 5, 6]))

      assert_equal(result, Nx.tensor(32, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "named rank-three tensor and vector" do
      left = Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], names: [:i, :j, :k])
      right = Nx.tensor([5, 10], names: [:x])
      result = Nx.dot(left, right)

      assert_equal(result, Nx.tensor([[25, 55], [85, 115]], type: :s32, names: [:i, :j]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:i, :j]
    end

    @tag :named_axes
    test "named vector and matrix" do
      left = Nx.tensor([5, 10], names: [:x])
      right = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:i, :j])
      result = Nx.dot(left, right)

      assert_equal(result, Nx.tensor([45, 60, 75], type: :s32, names: [:j]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:j]
    end

    @tag :f32
    @tag :named_axes
    test "named rank-five tensor and vector", %{conformance: opts} do
      left =
        Nx.tensor([[[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]],
          names: [:shard, :batch, :x, :y, :z]
        )

      right = Nx.tensor([2.0, 2.0], names: [:data])
      result = Nx.dot(left, right)

      assert_all_close(
        result,
        Nx.tensor([[[[6.0, 14.0], [22.0, 30.0]]]],
          type: :f32,
          names: [:shard, :batch, :x, :y]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1, 2, 2}
      assert Nx.names(result) == [:shard, :batch, :x, :y]
    end

    @tag :named_axes
    test "named rank-three tensors" do
      left =
        Nx.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
          names: [:x, :y, :z]
        )

      right = Nx.tensor([[[1, 2, 3], [3, 4, 5], [5, 6, 7]]], names: [:i, :j, :k])
      result = Nx.dot(left, right)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]],
            [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]]
          ],
          type: :s32,
          names: [:x, :y, :i, :k]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 1, 3}
      assert Nx.names(result) == [:x, :y, :i, :k]
    end

    @tag :vectorized
    @tag :named_axes
    test "shared vectorized axis" do
      t1 = Nx.tensor([[1, 2], [3, 4]]) |> Nx.vectorize(:x)
      t2 = Nx.tensor([[10, 20], [30, 40]]) |> Nx.vectorize(:x)
      result = Nx.dot(t1, t2)

      assert_equal(result, Nx.tensor([50, 250], type: :s32, names: [:x]) |> Nx.vectorize([:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes" do
      t1 = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
      t2 = Nx.tensor([[10, 20]]) |> Nx.vectorize(:y)
      result = Nx.dot(t1, t2)

      assert_equal(
        result,
        Nx.tensor([[[10, 20]], [[20, 40]]], type: :s32, names: [:x, :y, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :vectorized
    test "vectorized input with reshaped inner shape" do
      l =
        Nx.tensor([[[[0, 1, 2], [0, -1, -2]]]]) |> Nx.tile([5, 1, 1, 1]) |> Nx.vectorize(x: 5)

      assert l.shape == {1, 2, 3}

      r =
        Nx.tensor([
          [1, 1, 1, 1],
          [2, 2, 2, 2],
          [3, 3, 3, 3]
        ])

      result = Nx.dot(l, r)

      assert_equal(
        result,
        Nx.tensor([
          [
            [8, 8, 8, 8],
            [-8, -8, -8, -8]
          ],
          [
            [8, 8, 8, 8],
            [-8, -8, -8, -8]
          ],
          [
            [8, 8, 8, 8],
            [-8, -8, -8, -8]
          ],
          [
            [8, 8, 8, 8],
            [-8, -8, -8, -8]
          ],
          [
            [8, 8, 8, 8],
            [-8, -8, -8, -8]
          ]
        ])
        |> Nx.vectorize(x: 5)
        |> Nx.reshape({1, 2, 4})
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 4}
    end

    @tag :f32
    test "float scalars", %{conformance: opts} do
      result = Nx.dot(Nx.tensor(-2.0), Nx.tensor(5.0))

      assert_all_close(result, Nx.tensor(-10.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "integer and float scalars", %{conformance: opts} do
      result = Nx.dot(Nx.tensor(2), Nx.tensor(2.0))

      assert_all_close(result, Nx.tensor(4.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float vectors", %{conformance: opts} do
      left = Nx.tensor([2.0, 4.0, 3.0, 5.0])
      right = Nx.tensor([1.0, 2.0, 3.0, 4.0])
      result = Nx.dot(left, right)

      assert_all_close(result, Nx.tensor(39.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "float and integer vectors", %{conformance: opts} do
      result = Nx.dot(Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor([1, 2, 3]))

      assert_all_close(result, Nx.tensor(14.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "named float matrices", %{conformance: opts} do
      left = Nx.tensor([[10.0, 13.0, 14.0, 15.0], [59.0, 20.0, 10.0, 30.0]], names: [:i, :j])
      right = Nx.tensor([[2.0, 4.0], [5.0, 1.0], [6.0, 8.0], [9.0, 10.0]], names: [:x, :y])
      result = Nx.dot(left, right)

      assert_all_close(
        result,
        Nx.tensor([[304.0, 315.0], [548.0, 636.0]], type: :f32, names: [:i, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:i, :y]
    end

    @tag :f32
    @tag :named_axes
    test "named integer and float matrices", %{conformance: opts} do
      left = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:i, :j])
      right = Nx.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], names: [:x, :y])
      result = Nx.dot(left, right)

      assert_all_close(
        result,
        Nx.tensor([[58.0, 64.0], [139.0, 154.0]], type: :f32, names: [:i, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:i, :y]
    end

    @tag :vectorized
    test "vectorized inputs that share only one axis" do
      left = Nx.tensor([[[1, 0], [0, 1]], [[10, 0], [0, 10]]]) |> Nx.vectorize(:x)
      right = Nx.iota({3, 2, 2}) |> Nx.vectorize([:y, :x])

      assert_equal(
        Nx.dot(left, right),
        Nx.tensor([[[0, 1], [20, 30]], [[4, 5], [60, 70]], [[8, 9], [100, 110]]])
        |> Nx.vectorize([:y, :x])
      )
    end
  end

  describe "Nx.conv/3" do
    @tag :f32
    test "valid padding without stride", %{conformance: opts} do
      t1 = Nx.iota({2, 2, 4, 4}, type: {:f, 32})
      k1 = Nx.iota({1, 2, 2, 2}, type: {:f, 32})
      k2 = Nx.iota({8, 2, 4, 4}, type: {:f, 32})
      k3 = Nx.iota({2, 2, 3, 3}, type: {:f, 32})
      result = Nx.conv(t1, k1, strides: [1, 1], padding: :valid)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [440.0, 468.0, 496.0],
                [552.0, 580.0, 608.0],
                [664.0, 692.0, 720.0]
              ]
            ],
            [
              [
                [1336.0, 1364.0, 1392.0],
                [1448.0, 1476.0, 1504.0],
                [1560.0, 1588.0, 1616.0]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 3, 3}

      result = Nx.conv(t1, k2, strides: [1, 1], padding: :valid)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [[10416.0]],
              [[26288.0]],
              [[42160.0]],
              [[58032.0]],
              [[73904.0]],
              [[89776.0]],
              [[105_648.0]],
              [[121_520.0]]
            ],
            [
              [[26288.0]],
              [[74928.0]],
              [[123_568.0]],
              [[172_208.0]],
              [[220_848.0]],
              [[269_488.0]],
              [[318_128.0]],
              [[366_768.0]]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 8, 1, 1}

      result = Nx.conv(t1, k3, strides: [1, 1], padding: :valid)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [2793.0, 2946.0],
                [3405.0, 3558.0]
              ],
              [
                [7005.0, 7482.0],
                [8913.0, 9390.0]
              ]
            ],
            [
              [
                [7689.0, 7842.0],
                [8301.0, 8454.0]
              ],
              [
                [22269.0, 22746.0],
                [24177.0, 24654.0]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2, 2}
    end

    @tag :f32
    test "valid padding with stride", %{conformance: opts} do
      t1 = Nx.iota({2, 2, 4, 4}, type: {:f, 32})
      k1 = Nx.iota({1, 2, 2, 2}, type: {:f, 32})
      result = Nx.conv(t1, k1, strides: [2, 1], padding: :valid)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [440.0, 468.0, 496.0],
                [664.0, 692.0, 720.0]
              ]
            ],
            [
              [
                [1336.0, 1364.0, 1392.0],
                [1560.0, 1588.0, 1616.0]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 2, 3}
    end

    @tag :f32
    test "same padding without stride", %{conformance: opts} do
      t1 = Nx.iota({2, 2, 4, 4}, type: {:f, 32})
      k1 = Nx.iota({1, 2, 3, 3}, type: {:f, 32})
      result = Nx.conv(t1, k1, strides: [1, 1], padding: :same)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [1196.0, 1796.0, 1916.0, 1264.0],
                [1881.0, 2793.0, 2946.0, 1923.0],
                [2313.0, 3405.0, 3558.0, 2307.0],
                [1424.0, 2072.0, 2156.0, 1380.0]
              ]
            ],
            [
              [
                [3884.0, 5636.0, 5756.0, 3696.0],
                [5337.0, 7689.0, 7842.0, 4995.0],
                [5769.0, 8301.0, 8454.0, 5379.0],
                [3344.0, 4760.0, 4844.0, 3044.0]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 4, 4}
    end

    @tag :f32
    test "3d convolution", %{conformance: opts} do
      t1 = Nx.iota({1, 3, 2, 2, 2}, type: {:f, 32})
      k1 = Nx.iota({3, 3, 2, 2, 2}, type: {:f, 32})
      result = Nx.conv(t1, k1, strides: [1, 1, 1], padding: :same)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [
                  [4324.0, 2156.0],
                  [2138.0, 1060.0]
                ],
                [
                  [2066.0, 1018.0],
                  [997.0, 488.0]
                ]
              ],
              [
                [
                  [10948.0, 5612.0],
                  [5738.0, 2932.0]
                ],
                [
                  [5954.0, 3034.0],
                  [3085.0, 1568.0]
                ]
              ],
              [
                [
                  [17572.0, 9068.0],
                  [9338.0, 4804.0]
                ],
                [
                  [9842.0, 5050.0],
                  [5173.0, 2648.0]
                ]
              ]
            ]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 3, 2, 2, 2}
    end

    @tag :f32
    test "grouped convolutions", %{conformance: opts} do
      lhs = Nx.iota({2, 4, 2, 2}, type: {:f, 32})
      rhs = Nx.iota({6, 2, 2, 2}, type: {:f, 32})
      result = Nx.conv(lhs, rhs, strides: 1, padding: :valid, feature_group_size: 2)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[[140.0]], [[364.0]], [[588.0]], [[2572.0]], [[3308.0]], [[4044.0]]],
            [[[588.0]], [[1836.0]], [[3084.0]], [[6092.0]], [[7852.0]], [[9612.0]]]
          ],
          type: {:f, 32}
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 6, 1, 1}
    end

    @tag :complex
    test "complex inputs with padding", %{conformance: opts} do
      left = Nx.tensor([[[Complex.new(1, 1), 2, Complex.new(3, -3)]]])
      right = Nx.tensor([[[1, Complex.new(0, 2), Complex.new(0, 3)]]])
      result = Nx.conv(left, right, padding: [{2, 2}])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(-3.0, 3.0),
                Complex.new(-2.0, 8.0),
                Complex.new(10.0, 14.0),
                Complex.new(8.0, 6.0),
                Complex.new(3.0, -3.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {1, 1, 5}
    end

    @tag :f32
    test ":input_dilation as a list", %{conformance: opts} do
      kernel = Nx.broadcast(Nx.tensor(1.0), {1, 2, 1})
      t = Nx.iota({2, 2, 2})
      result = Nx.conv(t, kernel, input_dilation: [1])
      assert Nx.shape(result) == {2, 1, 2}

      assert_all_close(result, Nx.tensor([[[2.0, 4.0]], [[10.0, 12.0]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 2}
    end

    @tag :f32
    test ":padding as a list", %{conformance: opts} do
      kernel = Nx.broadcast(Nx.tensor(1.0), {1, 2, 1})
      t = Nx.iota({2, 2, 2})
      result = Nx.conv(t, kernel, padding: [{0, 0}])
      assert Nx.shape(result) == {2, 1, 2}

      assert_all_close(result, Nx.tensor([[[2.0, 4.0]], [[10.0, 12.0]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 2}
    end

    @tag :f32
    @tag :complex
    test "complex tensor or kernel", %{conformance: opts} do
      # The doctest inputs, with the tensor, the kernel or both complex.
      types = [f: 32, c: 64]

      for tensor_type <- types,
          kernel_type <- types,
          tensor_type != {:f, 32} or kernel_type != {:f, 32} do
        tensor = Nx.iota({1, 1, 3, 3}, type: tensor_type)
        kernel = Nx.iota({4, 1, 1, 1}, type: kernel_type)

        result = Nx.conv(tensor, kernel, strides: [1, 1])

        expected =
          Nx.tensor(
            [
              [
                [
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0]
                ],
                [
                  [0.0, 1.0, 2.0],
                  [3.0, 4.0, 5.0],
                  [6.0, 7.0, 8.0]
                ],
                [
                  [0.0, 2.0, 4.0],
                  [6.0, 8.0, 10.0],
                  [12.0, 14.0, 16.0]
                ],
                [
                  [0.0, 3.0, 6.0],
                  [9.0, 12.0, 15.0],
                  [18.0, 21.0, 24.0]
                ]
              ]
            ],
            type: Nx.Type.merge(tensor_type, kernel_type)
          )

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:c, 64}
        assert Nx.shape(result) == {1, 4, 3, 3}

        tensor = Nx.iota({1, 1, 3, 3}, type: tensor_type)
        kernel = Nx.iota({4, 1, 2, 1}, type: kernel_type)

        result = Nx.conv(tensor, kernel, strides: 2, padding: :same, kernel_dilation: [2, 1])

        expected =
          Nx.tensor(
            [
              [
                [
                  [3.0, 5.0],
                  [0.0, 0.0]
                ],
                [
                  [9.0, 15.0],
                  [6.0, 10.0]
                ],
                [
                  [15.0, 25.0],
                  [12.0, 20.0]
                ],
                [
                  [21.0, 35.0],
                  [18.0, 30.0]
                ]
              ]
            ],
            type: Nx.Type.merge(tensor_type, kernel_type)
          )

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:c, 64}
        assert Nx.shape(result) == {1, 4, 2, 2}
      end
    end
  end

  describe "Nx.conv/2" do
    @tag :f32
    @tag :vectorized
    test "vectorized inputs", %{conformance: opts} do
      t =
        Nx.tensor([
          [
            [
              [0, 1, 2]
            ]
          ],
          [
            [
              [3, 4, 5]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2)

      k =
        Nx.tensor([
          [
            [
              [2]
            ]
          ],
          [
            [
              [10]
            ]
          ]
        ])

      # same vectorized axis case
      result = Nx.conv(t, Nx.vectorize(k, x: 2))

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [0.0, 2.0, 4.0]
            ]
          ],
          [
            [
              [30.0, 40.0, 50.0]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1, 3}

      # cross-product case
      result = Nx.conv(t, Nx.vectorize(Nx.reshape(k, {1, 2, 1, 1, 1}), z: 1, y: 2))

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [
                [
                  [0.0, 2.0, 4.0]
                ]
              ],
              [
                [
                  [0.0, 10.0, 20.0]
                ]
              ]
            ]
          ],
          [
            [
              [
                [
                  [6.0, 8.0, 10.0]
                ]
              ],
              [
                [
                  [30.0, 40.0, 50.0]
                ]
              ]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2, z: 1, y: 2),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1, 3}

      # vectorized tensor and devec kernel
      result = Nx.conv(t, k[0])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [0.0, 2.0, 4.0]
            ]
          ],
          [
            [
              [6.0, 8.0, 10.0]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1, 3}

      # devec tensor and vectorized kernel
      result = Nx.conv(Nx.devectorize(t)[0], Nx.vectorize(k, x: 2))

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [0.0, 2.0, 4.0]
            ]
          ],
          [
            [
              [0.0, 10.0, 20.0]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 1, 3}
    end
  end

  describe "Nx.dot/4" do
    @tag :named_axes
    test "first axes of named matrices" do
      t1 = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      t2 = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])
      result = Nx.dot(t1, [0], t2, [0])

      assert_equal(result, Nx.tensor([[100, 140], [140, 200]], type: :s32, names: [:y, :width]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:y, :width]
    end

    @tag :f32
    test "two axes in swapped order", %{conformance: opts} do
      t1 = Nx.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
      t2 = Nx.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
      result = Nx.dot(t1, [0, 1], t2, [1, 0])

      assert_all_close(result, Nx.tensor(50.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized left side on the first axis" do
      t1 = Nx.tensor([[[1, 1], [2, 2]], [[1, 1], [1, 1]]]) |> Nx.vectorize(:x)
      t2 = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.dot(t1, [0], t2, [0])

      assert_equal(
        result,
        Nx.tensor([[[7, 10], [7, 10]], [[4, 6], [4, 6]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized left side on the second axis" do
      t1 = Nx.tensor([[[1, 1], [2, 2]], [[1, 1], [1, 1]]]) |> Nx.vectorize(:x)
      t2 = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.dot(t1, [1], t2, [0])

      assert_equal(
        result,
        Nx.tensor([[[4, 6], [8, 12]], [[4, 6], [4, 6]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "does not re-sort the contracting axes" do
      left = Nx.iota({2, 7, 8, 3, 1})
      right = Nx.iota({1, 8, 3, 7, 3})

      result = Nx.dot(left, [3, 1, 2], right, [2, 3, 1])

      assert {2, 1, 1, 3} == result.shape

      # Expected result obtained from pytorch
      assert_equal(
        result,
        Nx.tensor([
          [
            [
              [3_731_448, 3_745_476, 3_759_504]
            ]
          ],
          [
            [
              [10_801_560, 10_843_812, 10_886_064]
            ]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 1, 3}
    end
  end

  describe "Nx.outer/2" do
    @tag :named_axes
    test "vector and number" do
      result = Nx.outer(Nx.tensor([1, 2, 3], names: [:x]), 100)

      assert_equal(result, Nx.tensor([[100], [200], [300]], type: :s32, names: [:x, nil]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 1}
      assert Nx.names(result) == [:x, nil]
    end

    @tag :named_axes
    test "named vectors" do
      result = Nx.outer(Nx.tensor([1, 2, 3], names: [:x]), Nx.tensor([10, 20], names: [:y]))

      assert_equal(result, Nx.tensor([[10, 20], [20, 40], [30, 60]], type: :s32, names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "named matrix and vector" do
      result =
        Nx.outer(
          Nx.tensor([[1, 2], [3, 4]], names: [:x, :y]),
          Nx.tensor([10, 20, 30], names: [:z])
        )

      assert_equal(
        result,
        Nx.tensor([[10, 20, 30], [20, 40, 60], [30, 60, 90], [40, 80, 120]],
          type: :s32,
          names: [:x, :z]
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 3}
      assert Nx.names(result) == [:x, :z]
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes" do
      x = Nx.tensor([[1, 2, 3], [0, -1, -2]], names: [nil, :a]) |> Nx.vectorize(:x)
      y = Nx.tensor([[10, 20], [-10, -20]], names: [nil, :b]) |> Nx.vectorize(:y)
      result = Nx.outer(x, y)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[10, 20], [20, 40], [30, 60]], [[-10, -20], [-20, -40], [-30, -60]]],
            [[[0, 0], [-10, -20], [-20, -40]], [[0, 0], [10, 20], [20, 40]]]
          ],
          type: :s32,
          names: [:x, :y, :a, :b]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 2}
      assert Nx.names(result) == [:a, :b]
    end
  end

  describe "Nx.LinAlg.norm/2" do
    @tag :f32
    test "negative infinity norm of a vector", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([3, -4]), ord: :neg_inf)

      assert_all_close(result, Nx.tensor(3.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "minimum column sum", %{conformance: opts} do
      input = Nx.tensor([[3, -1], [2, -4]])
      result = Nx.LinAlg.norm(input, ord: -1)

      assert_all_close(result, Nx.tensor(5.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "minimum row sum", %{conformance: opts} do
      input = Nx.tensor([[3, -2], [2, -4]])
      result = Nx.LinAlg.norm(input, ord: :neg_inf)

      assert_all_close(result, Nx.tensor(5.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "explicit Frobenius norm", %{conformance: opts} do
      input = Nx.tensor([[3, 0], [0, -4]])
      result = Nx.LinAlg.norm(input, ord: :frobenius)

      assert_all_close(result, Nx.tensor(5.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test ":axes and :keep_axes options", %{conformance: opts} do
      t =
        Nx.tensor([
          [-1.0, -1.0],
          [0.0, 0.0],
          [1.0, 1.0]
        ])

      expected = Nx.tensor([1.4142135381698608, 0.0, 1.4142135381698608])
      result = Nx.LinAlg.norm(t, axes: [1])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result = Nx.LinAlg.norm(t, axes: [1], keep_axes: true)

      assert_all_close(result, Nx.reshape(expected, {3, 1}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 1}
    end

    test "vector with ord 1", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([3, 4]), ord: 1)

      assert_all_close(result, Nx.tensor(7.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "vector with ord infinity", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([3, -4]), ord: :inf)

      assert_all_close(result, Nx.tensor(4.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "vector with ord 0", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([3, -4, 0, 0]), ord: 0)

      assert_all_close(result, Nx.tensor(2.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "maximum column sum", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[3, -2], [2, -4]]), ord: 1)

      assert_all_close(result, Nx.tensor(6.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "maximum row sum", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[3, -2], [2, -4]]), ord: :inf)

      assert_all_close(result, Nx.tensor(6.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "nuclear norm", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[1, 0, 0], [0, -4, 0], [0, 0, 9]]), ord: :nuclear)

      assert_all_close(result, Nx.tensor(14.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "smallest singular value", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[1, 0, 0], [0, -4, 0], [0, 0, 9]]), ord: -2)

      assert_all_close(result, Nx.tensor(1.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :complex
    test "complex matrix along an axis", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[Complex.new(0, 3), 4], [4, 0]]), axes: [0])

      assert_all_close(result, Nx.tensor([5.0, 4.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :complex
    test "minimum row sum of a complex matrix", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[Complex.new(0, 3), 0], [4, 0]]), ord: :neg_inf)

      assert_all_close(result, Nx.tensor(3.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "zero matrix", %{conformance: opts} do
      result = Nx.LinAlg.norm(Nx.tensor([[0, 0], [0, 0]]))

      assert_all_close(result, Nx.tensor(0.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end
  end
end
