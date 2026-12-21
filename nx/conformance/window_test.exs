defmodule Nx.Conformance.WindowTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.window_product/2" do
    @tag :jit
    test "compiled product of a window" do
      result =
        Nx.Defn.jit(fn t -> Nx.window_product(t, {1, 2, 1}) end).(
          Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
        )

      assert_equal(result, Nx.tensor([[[4, 10, 18]], [[4, 10, 18]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end
  end

  describe "Nx.window_product/3" do
    @tag :f32
    @tag :jit
    test "compiled product of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t ->
          Nx.window_product(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
        end).(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]))

      assert_equal(result, Nx.tensor([[[1, 1], [1, 324]], [[1, 1], [1, 18]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}

      result =
        Nx.Defn.jit(fn t ->
          Nx.window_product(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
        end).(Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]]))

      assert_all_close(
        result,
        Nx.tensor([
          [[1.0, 4.0, 2.0, 3.0, 1.0], [1.0, 2.0, 5.0, 6.5, 1.0]],
          [[1.0, 1.2, 2.2, 3.2, 1.0], [1.0, 4.0, 5.0, 6.2, 1.0]]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    @tag :f64
    test "same padding in f64", %{conformance: opts} do
      t = Nx.iota({3, 3}, type: {:f, 64})
      result = Nx.window_product(t, {2, 1}, padding: :same)

      assert_all_close(
        result,
        Nx.tensor([[0.0, 4.0, 10.0], [18.0, 28.0, 40.0], [6.0, 7.0, 8.0]], type: {:f, 64}),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :f32
    test "same padding and large kernel", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32}) |> Nx.add(1)
      result = Nx.window_product(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1])

      assert_all_close(
        result,
        Nx.tensor([[[[60.0], [8064.0]], [[4.914e5], [1.4902272e9]]]]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "2D with same padding", %{conformance: opts} do
      t = Nx.iota({4, 4}, type: {:f, 32}) |> Nx.add(1)
      result = Nx.window_product(t, {3, 3}, padding: :same, strides: [2, 2])

      assert_all_close(result, Nx.tensor([[60.0, 8064.0], [4.914e5, 1.4902272e9]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "1D with same padding", %{conformance: opts} do
      t = Nx.iota({8}, type: {:f, 32}) |> Nx.add(1)
      result = Nx.window_product(t, {3}, padding: :same, strides: [2])

      assert_all_close(result, Nx.tensor([2.0, 24.0, 120.0, 336.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    test "strides and padding on rank three" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

      result =
        Nx.window_product(t, {2, 2, 1},
          strides: [1, 2, 3],
          padding: [{0, 1}, {2, 0}, {1, 1}]
        )

      assert_equal(result, Nx.tensor([[[1, 1], [1, 324]], [[1, 1], [1, 18]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    test "dilations and valid padding" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_product(t, {1, 1, 2}, window_opts)

      assert_equal(result, Nx.tensor([[[4, 6], [4, 14]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with strides and dilations" do
      t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      result = Nx.window_product(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])

      assert_equal(
        result,
        Nx.tensor([[[[0, 504]]], [[[30600, 54264]]]], type: :s32, names: [:x, :y, nil, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end

    @tag :f32
    test "strided windows padded with ones", %{conformance: opts} do
      input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      window_opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
      result = Nx.window_product(input, {2, 1, 1}, window_opts)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[1.0, 4.0, 2.0, 3.0, 1.0], [1.0, 2.0, 5.0, 6.5, 1.0]],
            [[1.0, 1.2, 2.2, 3.2, 1.0], [1.0, 4.0, 5.0, 6.2, 1.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end
  end

  describe "Nx.window_min/2" do
    @tag :jit
    test "compiled min of a window" do
      result =
        Nx.Defn.jit(fn t -> Nx.window_min(t, {1, 2, 1}) end).(
          Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
        )

      assert_equal(result, Nx.tensor([[[1, 2, 3]], [[1, 2, 3]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end

    @tag :f32
    @tag :nan_inf
    @tag :jit
    test "compiled minimum across nan", %{conformance: opts} do
      result = Nx.Defn.jit(fn t -> Nx.window_min(t, {2}) end).(Nx.tensor([:nan, :nan, :nan]))

      assert_all_close(result, Nx.tensor([:nan, :nan]), Keyword.merge([equal_nan: true], opts))
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.window_min/3" do
    @tag :f32
    @tag :nan_inf
    @tag :jit
    test "compiled min of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t ->
          Nx.window_min(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
        end).(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]))

      assert_equal(
        result,
        Nx.tensor([
          [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]],
          [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}

      result =
        Nx.Defn.jit(fn t ->
          Nx.window_min(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
        end).(Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]]))

      assert_all_close(
        result,
        Nx.tensor([
          [[:infinity, 4.0, 2.0, 3.0, :infinity], [:infinity, 2.0, 5.0, 6.5, :infinity]],
          [[:infinity, 1.2, 2.2, 3.2, :infinity], [:infinity, 4.0, 5.0, 6.2, :infinity]]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    @tag :f32
    test "same padding and large kernel", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      result = Nx.window_min(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1])

      assert_all_close(result, Nx.tensor([[[[0.0], [1.0]], [[4.0], [5.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f64
    test "same padding in f64", %{conformance: opts} do
      t = Nx.iota({3, 3}, type: {:f, 64})
      result = Nx.window_min(t, {2, 1}, padding: :same)

      assert_all_close(
        result,
        Nx.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], type: {:f, 64}),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :f32
    test "dilations, strides and same padding", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

      result =
        Nx.window_min(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )

      assert_all_close(result, Nx.tensor([[[[5.0], [5.0]], [[5.0], [5.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    test "strides and padding on rank three" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_min(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])

      assert_equal(
        result,
        Nx.tensor(
          [
            [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]],
            [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    test "dilations and valid padding" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_min(t, {1, 1, 2}, window_opts)

      assert_equal(result, Nx.tensor([[[1, 2], [1, 2]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with strides and dilations" do
      t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      result = Nx.window_min(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])

      assert_equal(
        result,
        Nx.tensor([[[[0, 2]]], [[[10, 12]]]], type: :s32, names: [:x, :y, nil, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end

    @tag :f32
    @tag :nan_inf
    test "positive infinity padding", %{conformance: opts} do
      input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      window_opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
      result = Nx.window_min(input, {2, 1, 1}, window_opts)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[:infinity, 4.0, 2.0, 3.0, :infinity], [:infinity, 2.0, 5.0, 6.5, :infinity]],
            [[:infinity, 1.2, 2.2, 3.2, :infinity], [:infinity, 4.0, 5.0, 6.2, :infinity]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end
  end

  describe "Nx.window_max/2" do
    @tag :jit
    test "compiled max of a window" do
      result =
        Nx.Defn.jit(fn t -> Nx.window_max(t, {1, 2, 1}) end).(
          Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
        )

      assert_equal(result, Nx.tensor([[[4, 5, 6]], [[4, 5, 6]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end
  end

  describe "Nx.window_max/3" do
    @tag :f32
    @tag :nan_inf
    @tag :jit
    test "compiled max of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t ->
          Nx.window_max(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
        end).(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]))

      assert_equal(
        result,
        Nx.tensor([
          [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]],
          [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}

      result =
        Nx.Defn.jit(fn t ->
          Nx.window_max(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
        end).(Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]]))

      assert_all_close(
        result,
        Nx.tensor([
          [
            [:neg_infinity, 4.0, 2.0, 3.0, :neg_infinity],
            [:neg_infinity, 2.0, 5.0, 6.5, :neg_infinity]
          ],
          [
            [:neg_infinity, 1.2, 2.2, 3.2, :neg_infinity],
            [:neg_infinity, 4.0, 5.0, 6.2, :neg_infinity]
          ]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    @tag :f64
    test "same padding in f64", %{conformance: opts} do
      t = Nx.iota({3, 3}, type: {:f, 64})
      result = Nx.window_max(t, {2, 1}, padding: :same)

      assert_all_close(result, Nx.tensor([[3, 4, 5], [6, 7, 8], [6, 7, 8]], type: {:f, 64}), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :f32
    test "same padding with large kernel and strides", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      result = Nx.window_max(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [[5.0], [7.0]],
            [[13.0], [15.0]]
          ]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "same padding with asymmetric kernel", %{conformance: opts} do
      t = Nx.iota({1, 4, 6, 1}, type: {:f, 32})
      result = Nx.window_max(t, {1, 2, 3, 1}, padding: :same, strides: [1, 2, 2, 1])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [[7.0], [9.0], [11.0]],
            [[19.0], [21.0], [23.0]]
          ]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 3, 1}
    end

    @tag :f32
    test "same padding with kernel larger than input", %{conformance: opts} do
      t = Nx.iota({1, 2, 2, 1}, type: {:f, 32})
      result = Nx.window_max(t, {1, 3, 3, 1}, padding: :same, strides: [1, 1, 1, 1])

      assert_all_close(result, Nx.tensor([[[[3.0], [3.0]], [[3.0], [3.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "same padding with kernel equal to input", %{conformance: opts} do
      t = Nx.iota({4, 4}, type: {:f, 32})
      result = Nx.window_max(t, {4, 4}, padding: :same, strides: [2, 2])

      assert_all_close(result, Nx.tensor([[10.0, 11.0], [14.0, 15.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "same padding 1D", %{conformance: opts} do
      t = Nx.iota({8}, type: {:f, 32})
      result = Nx.window_max(t, {3}, padding: :same, strides: [2])

      assert_all_close(result, Nx.tensor([1.0, 3.0, 5.0, 7.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    test "same padding 2D", %{conformance: opts} do
      t = Nx.iota({4, 4}, type: {:f, 32})
      result = Nx.window_max(t, {3, 3}, padding: :same, strides: [2, 2])

      assert_all_close(result, Nx.tensor([[5.0, 7.0], [13.0, 15.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "same padding with stride larger than kernel", %{conformance: opts} do
      t = Nx.iota({1, 6, 6, 1}, type: {:f, 32})
      result = Nx.window_max(t, {1, 2, 2, 1}, padding: :same, strides: [1, 3, 3, 1])

      assert_all_close(result, Nx.tensor([[[[7.0], [10.0]], [[25.0], [28.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "dilations, strides and same padding", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

      result =
        Nx.window_max(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )

      assert_all_close(result, Nx.tensor([[[[5.0], [7.0]], [[13.0], [15.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "dilations and explicit asymmetric padding", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

      result =
        Nx.window_max(t, {1, 2, 2, 1},
          padding: [{0, 0}, {1, 0}, {0, 1}, {0, 0}],
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )

      assert_all_close(result, Nx.tensor([[[[6.0], [6.0]], [[14.0], [14.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "1D with dilations", %{conformance: opts} do
      t = Nx.iota({8}, type: {:f, 32})
      result = Nx.window_max(t, {3}, padding: :same, window_dilations: [2])

      assert_all_close(result, Nx.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 6.0, 7.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {8}
    end

    test "integer :window_dilations" do
      t = Nx.tensor([1, 2, 3, 4, 5, 6, 7])
      result = Nx.window_max(t, {2}, window_dilations: 4)

      assert_equal(result, Nx.tensor([5, 6, 7]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test ":same padding" do
      t = Nx.tensor([1, 2, 3])
      result = Nx.window_max(t, {2}, padding: :same)

      assert_equal(result, Nx.tensor([2, 3, 3]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    test "strides and padding on rank three" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_max(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])

      assert_equal(
        result,
        Nx.tensor(
          [
            [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]],
            [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]]
          ],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    test "dilations and valid padding" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_max(t, {1, 1, 2}, window_opts)

      assert_equal(result, Nx.tensor([[[4, 3], [4, 7]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with strides and dilations" do
      t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      result = Nx.window_max(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])

      assert_equal(
        result,
        Nx.tensor([[[[7, 9]]], [[[17, 19]]]], type: :s32, names: [:x, :y, nil, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end

    @tag :f32
    @tag :nan_inf
    test "negative infinity padding", %{conformance: opts} do
      input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      window_opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
      result = Nx.window_max(input, {2, 1, 1}, window_opts)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [:neg_infinity, 4.0, 2.0, 3.0, :neg_infinity],
              [:neg_infinity, 2.0, 5.0, 6.5, :neg_infinity]
            ],
            [
              [:neg_infinity, 1.2, 2.2, 3.2, :neg_infinity],
              [:neg_infinity, 4.0, 5.0, 6.2, :neg_infinity]
            ]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end
  end

  describe "Nx.window_mean/2" do
    @tag :f32
    @tag :jit
    test "compiled mean of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t -> Nx.window_mean(t, {1, 2, 1}) end).(
          Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
        )

      assert_all_close(result, Nx.tensor([[[2.5, 3.5, 4.5]], [[2.5, 3.5, 4.5]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end
  end

  describe "Nx.window_mean/3" do
    @tag :f32
    @tag :jit
    test "compiled mean of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t ->
          Nx.window_mean(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
        end).(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]))

      assert_all_close(result, Nx.tensor([[[0, 0], [0, 4.5]], [[0, 0], [0, 2.25]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}

      result =
        Nx.Defn.jit(fn t ->
          Nx.window_mean(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
        end).(Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]]))

      assert_all_close(
        result,
        Nx.tensor([
          [[0.0, 2.0, 1.0, 1.5, 0.0], [0.0, 1.0, 2.5, 3.25, 0.0]],
          [[0.0, 0.6, 1.1, 1.6, 0.0], [0.0, 2.0, 2.5, 3.1, 0.0]]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    @tag :f32
    test "strides and padding on rank three", %{conformance: opts} do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_mean(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])

      assert_all_close(
        result,
        Nx.tensor([[[0.0, 0.0], [0.0, 4.5]], [[0.0, 0.0], [0.0, 2.25]]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :f32
    test "dilations and valid padding", %{conformance: opts} do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_mean(t, {1, 1, 2}, window_opts)

      assert_all_close(result, Nx.tensor([[[2.5, 2.5], [2.5, 4.5]]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :f32
    @tag :vectorized
    @tag :named_axes
    test "vectorized input with strides and dilations", %{conformance: opts} do
      t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      result = Nx.window_mean(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])

      assert_all_close(
        result,
        Nx.tensor([[[[3.5, 5.5]]], [[[13.5, 15.5]]]], type: :f32, names: [:x, :y, nil, nil])
        |> Nx.vectorize([:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2}
    end

    @tag :f32
    test "strided windows with zero padding", %{conformance: opts} do
      input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      window_opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
      result = Nx.window_mean(input, {2, 1, 1}, window_opts)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 2.0, 1.0, 1.5, 0.0], [0.0, 1.0, 2.5, 3.25, 0.0]],
            [[0.0, 0.6, 1.1, 1.6, 0.0], [0.0, 2.0, 2.5, 3.1, 0.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    @tag :f32
    test "dilation with valid padding", %{conformance: opts} do
      input = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 1]]
      result = Nx.window_mean(input, {1, 1, 2}, window_opts)

      assert_all_close(result, Nx.tensor([[[3.0, 1.5, 2.0], [3.0, 1.5, 4.0]]], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end
  end

  describe "Nx.window_sum/2" do
    @tag :jit
    test "compiled sum of a window" do
      result =
        Nx.Defn.jit(fn t -> Nx.window_sum(t, {1, 2, 1}) end).(
          Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
        )

      assert_equal(result, Nx.tensor([[[5, 7, 9]], [[5, 7, 9]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 1, 3}
    end
  end

  describe "Nx.window_sum/3" do
    @tag :f32
    @tag :jit
    test "compiled sum of a window", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t ->
          Nx.window_sum(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
        end).(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]))

      assert_equal(result, Nx.tensor([[[0, 0], [0, 18]], [[0, 0], [0, 9]]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}

      result =
        Nx.Defn.jit(fn t ->
          Nx.window_sum(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
        end).(Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]]))

      assert_all_close(
        result,
        Nx.tensor([
          [[0.0, 4.0, 2.0, 3.0, 0.0], [0.0, 2.0, 5.0, 6.5, 0.0]],
          [[0.0, 1.2, 2.2, 3.2, 0.0], [0.0, 4.0, 5.0, 6.2, 0.0]]
        ]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    test "dilated window with asymmetric padding" do
      result =
        Nx.window_sum(
          Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]]),
          {2, 1, 2},
          strides: [2, 1, 1],
          padding: [{2, 1}, {3, 1}, {1, 0}],
          window_dilations: [1, 2, 2]
        )

      assert_equal(
        result,
        Nx.tensor([
          [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [4, 11, 14],
            [10, 15, 19],
            [0, 0, 0]
          ]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 6, 3}
    end

    @tag :f64
    test "same padding in f64", %{conformance: opts} do
      t = Nx.iota({3, 3}, type: {:f, 64})
      result = Nx.window_sum(t, {2, 1}, padding: :same)

      assert_all_close(
        result,
        Nx.tensor([[3.0, 5.0, 7.0], [9.0, 11.0, 13.0], [6.0, 7.0, 8.0]], type: {:f, 64}),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3, 3}
    end

    @tag :f32
    test "dilations, strides and same padding", %{conformance: opts} do
      t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

      result =
        Nx.window_sum(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )

      assert_all_close(result, Nx.tensor([[[[5.0], [12.0]], [[18.0], [40.0]]]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {1, 2, 2, 1}
    end

    @tag :f32
    test "1D with dilations", %{conformance: opts} do
      t = Nx.iota({8}, type: {:f, 32})
      result = Nx.window_sum(t, {3}, padding: :same, window_dilations: [2])

      assert_all_close(result, Nx.tensor([2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 10.0, 12.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {8}
    end

    test "strides and padding on rank three" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_sum(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])

      assert_equal(result, Nx.tensor([[[0, 0], [0, 18]], [[0, 0], [0, 9]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    test "dilations and valid padding" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_sum(t, {1, 1, 2}, window_opts)

      assert_equal(result, Nx.tensor([[[5, 5], [5, 9]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized input with strides and dilations" do
      t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
      result = Nx.window_sum(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])

      assert_equal(
        result,
        Nx.tensor([[[[14, 22]]], [[[54, 62]]]], type: :s32, names: [:x, :y, nil, nil])
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2}
    end

    @tag :f32
    test "strided windows with zero padding", %{conformance: opts} do
      input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      window_opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
      result = Nx.window_sum(input, {2, 1, 1}, window_opts)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[0.0, 4.0, 2.0, 3.0, 0.0], [0.0, 2.0, 5.0, 6.5, 0.0]],
            [[0.0, 1.2, 2.2, 3.2, 0.0], [0.0, 4.0, 5.0, 6.2, 0.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 5}
    end

    test "dilation with valid padding" do
      input = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 1]]
      result = Nx.window_sum(input, {1, 1, 2}, window_opts)

      assert_equal(result, Nx.tensor([[[6, 3, 4], [6, 3, 8]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 3}
    end
  end

  describe "Nx.window_scatter_max/5" do
    test "same padding" do
      t =
        Nx.tensor([
          [1, 2, 3, 4, 5],
          [6, 7, 8, 9, 10],
          [11, 12, 13, 14, 15]
        ])

      source = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.window_scatter_max(t, source, 0, {2, 3}, padding: :same, strides: [2, 3])

      assert_equal(
        result,
        Nx.tensor([
          [0, 0, 0, 0, 0],
          [0, 1, 0, 0, 2],
          [0, 3, 0, 0, 4]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 5}
    end

    test "explicit padding" do
      t =
        Nx.tensor([
          [1, 2, 3, 4, 5],
          [6, 7, 8, 9, 10],
          [11, 12, 13, 14, 15]
        ])

      source = Nx.tensor([[1, 2, 3], [4, 5, 6]])

      result =
        Nx.window_scatter_max(t, source, 0, {2, 3},
          padding: [{1, 1}, {1, 1}],
          strides: [2, 2]
        )

      assert_equal(
        result,
        Nx.tensor([
          [0, 1, 0, 2, 3],
          [0, 0, 0, 0, 0],
          [0, 4, 0, 5, 6]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 5}
    end

    test "strided windows" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      window_opts = [strides: [2, 3], padding: :valid]
      result = Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, window_opts)

      assert_equal(
        result,
        Nx.tensor(
          [[0, 0, 0, 0, 6, 0], [0, 0, 2, 0, 0, 0], [0, 0, 3, 0, 0, 0], [0, 0, 0, 0, 0, 1]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 6}
    end

    test "overlapping windows" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 8],
          [3, 8, 9, 3, 4],
          [1, 5, 7, 5, 6],
          [0, 6, 2, 10, 2]
        ])

      window_opts = [strides: [2, 2], padding: :valid]
      result = Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, window_opts)

      assert_equal(
        result,
        Nx.tensor([[0, 0, 0, 0, 0], [0, 0, 8, 0, 0], [0, 0, 3, 0, 0], [0, 0, 0, 1, 0]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 5}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized tensor and source" do
      t =
        Nx.tensor([
          [
            [7, 2, 5, 3],
            [3, 8, 9, 3]
          ],
          [
            [1, 5, 7, 5],
            [0, 6, 2, 8]
          ]
        ])
        |> Nx.vectorize(:x)

      window_opts = [strides: [1, 2], padding: :valid]
      source = Nx.tensor([[[2, 6]], [[3, 1]]]) |> Nx.vectorize(:y)
      result = Nx.window_scatter_max(t, source, 0, {2, 2}, window_opts)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[0, 0, 0, 0], [0, 2, 6, 0]], [[0, 0, 0, 0], [0, 3, 1, 0]]],
            [[[0, 0, 0, 0], [0, 2, 0, 6]], [[0, 0, 0, 0], [0, 3, 0, 1]]]
          ],
          type: :s32,
          names: [:x, :y, nil, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}
    end
  end

  describe "Nx.window_scatter_min/5" do
    test "same padding" do
      t =
        Nx.tensor([
          [1, 2, 3, 4, 5],
          [6, 7, 8, 9, 10],
          [11, 12, 13, 14, 15]
        ])

      source = Nx.tensor([[1, 2], [3, 4]])
      result = Nx.window_scatter_min(t, source, 0, {2, 3}, padding: :same, strides: [2, 3])

      assert_equal(
        result,
        Nx.tensor([
          [1, 0, 2, 0, 0],
          [0, 0, 0, 0, 0],
          [3, 0, 4, 0, 0]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 5}
    end

    test "strided windows" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      window_opts = [strides: [2, 3], padding: :valid]
      result = Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, window_opts)

      assert_equal(
        result,
        Nx.tensor(
          [[0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 6], [0, 0, 0, 0, 0, 1], [3, 0, 0, 0, 0, 0]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 6}
    end

    test "overlapping windows" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 8],
          [3, 8, 9, 3, 4],
          [1, 5, 7, 5, 6],
          [0, 6, 2, 10, 2]
        ])

      window_opts = [strides: [2, 2], padding: :valid]
      result = Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, window_opts)

      assert_equal(
        result,
        Nx.tensor([[0, 2, 0, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 0], [3, 0, 0, 0, 1]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4, 5}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized tensor and source" do
      t =
        Nx.tensor([
          [
            [7, 2, 5, 1],
            [3, 8, 9, 3]
          ],
          [
            [1, 5, 7, 5],
            [0, 6, 2, 8]
          ]
        ])
        |> Nx.vectorize(:x)

      window_opts = [strides: [1, 2], padding: :valid]
      source = Nx.tensor([[[2, 6]], [[3, 1]]]) |> Nx.vectorize(:y)
      result = Nx.window_scatter_min(t, source, 0, {2, 2}, window_opts)

      assert_equal(
        result,
        Nx.tensor(
          [
            [[[0, 2, 0, 6], [0, 0, 0, 0]], [[0, 3, 0, 1], [0, 0, 0, 0]]],
            [[[0, 0, 0, 0], [2, 0, 6, 0]], [[0, 0, 0, 0], [3, 0, 1, 0]]]
          ],
          type: :s32,
          names: [:x, :y, nil, nil]
        )
        |> Nx.vectorize([:x, :y])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 4}
    end
  end

  describe "Nx.window_reduce/5" do
    @describetag :callback_fun

    @tag :f32
    test "sum of squares with same padding", %{conformance: opts} do
      t = Nx.iota({4, 4}, type: {:f, 32})

      result =
        Nx.window_reduce(t, 0.0, {3, 3}, [padding: :same, strides: [2, 2]], fn elem, acc ->
          Nx.add(acc, Nx.multiply(elem, elem))
        end)

      assert_all_close(result, Nx.tensor([[42.0, 124.0], [499.0, 1002.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :f32
    test "custom sum matches window_sum with same padding", %{conformance: opts} do
      t = Nx.iota({4, 4}, type: {:f, 32})

      result =
        Nx.window_reduce(t, 0.0, {3, 3}, [padding: :same, strides: [2, 2]], fn elem, acc ->
          Nx.add(acc, elem)
        end)

      window_sum = Nx.window_sum(t, {3, 3}, padding: :same, strides: [2, 2])

      assert_all_close(result, window_sum, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "max with same padding" do
      init_value = Nx.Constants.min_finite(:s32)
      t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      window_opts = [padding: :same, strides: [1, 1]]

      result =
        Nx.window_reduce(t, init_value, {2, 2}, window_opts, fn x, acc -> Nx.max(x, acc) end)

      assert_equal(result, Nx.tensor([[5, 6, 6], [8, 9, 9], [8, 9, 9]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "sum with same padding" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      window_opts = [padding: :same, strides: [1, 1]]
      result = Nx.window_reduce(t, 0, {1, 2}, window_opts, fn x, acc -> Nx.add(x, acc) end)

      assert_equal(result, Nx.tensor([[3, 5, 3], [9, 11, 6]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    test "sum with dilations and valid padding" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      window_opts = [padding: :valid, strides: [2, 1, 1], window_dilations: [1, 1, 2]]
      result = Nx.window_reduce(t, 0, {1, 1, 2}, window_opts, fn x, acc -> Nx.add(x, acc) end)

      assert_equal(result, Nx.tensor([[[5, 5], [5, 9]]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized sum with explicit padding" do
      t =
        Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[0, -1, -2], [-3, -4, -5]]]) |> Nx.vectorize(x: 2)

      window_opts = [padding: [{0, 0}, {0, 1}], strides: [1, 1]]
      result = Nx.window_reduce(t, 0, {2, 2}, window_opts, fn x, acc -> Nx.add(x, acc) end)

      assert_equal(
        result,
        Nx.tensor([[[12, 16, 9]], [[-8, -12, -7]]], type: :s32, names: [:x, nil, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 3}
    end

    test "integer :window_dilations" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      window_opts = [window_dilations: 2]
      result = Nx.window_reduce(t, 0, {2, 2}, window_opts, fn x, acc -> Nx.max(x, acc) end)

      assert_equal(result, Nx.tensor([[9]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {1, 1}
    end

    test "integer :strides" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      window_opts = [strides: 1]
      result = Nx.window_reduce(t, 0, {2, 2}, window_opts, fn x, acc -> Nx.max(x, acc) end)

      assert_equal(result, Nx.tensor([[5, 6], [8, 9]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test ":padding as a list of tuples" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
      window_opts = [padding: [{0, 0}, {0, 1}]]
      result = Nx.window_reduce(t, 0, {2, 2}, window_opts, fn x, acc -> Nx.max(x, acc) end)
      assert Nx.shape(result) == {2, 3}

      assert_equal(
        result,
        Nx.tensor([
          [5, 6, 6],
          [8, 9, 9]
        ])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end
  end
end
