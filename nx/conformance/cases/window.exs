defp padded_float_input do
  input = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
  opts = [strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}]]
  {input, opts}
end

conformance_describe "window_product/2 compiled examples", {Nx, :window_product, 2} do
  conformance_test "computes the product of a window" do
    assert_conforms(
      fn t -> Nx.window_product(t, {1, 2, 1}) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[4, 10, 18]], [[4, 10, 18]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_product(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[1, 1], [1, 324]], [[1, 1], [1, 18]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_product(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
      end,
      [Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])],
      Nx.tensor([
        [[1.0, 4.0, 2.0, 3.0, 1.0], [1.0, 2.0, 5.0, 6.5, 1.0]],
        [[1.0, 1.2, 2.2, 3.2, 1.0], [1.0, 4.0, 5.0, 6.2, 1.0]]
      ]),
      jit: true
    )
  end
end

conformance_describe "window_min/2 compiled examples", {Nx, :window_min, 2} do
  conformance_test "computes the min of a window" do
    assert_conforms(
      fn t -> Nx.window_min(t, {1, 2, 1}) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[1, 2, 3]], [[1, 2, 3]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_min(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([
        [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]],
        [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]]
      ]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_min(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
      end,
      [Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])],
      Nx.tensor([
        [[:infinity, 4.0, 2.0, 3.0, :infinity], [:infinity, 2.0, 5.0, 6.5, :infinity]],
        [[:infinity, 1.2, 2.2, 3.2, :infinity], [:infinity, 4.0, 5.0, 6.2, :infinity]]
      ]),
      jit: true
    )
  end

  conformance_test "computes the minimum across nan" do
    assert_conforms(
      fn t -> Nx.window_min(t, {2}) end,
      [Nx.tensor([:nan, :nan, :nan])],
      Nx.tensor([:nan, :nan]),
      jit: true
    )
  end
end

conformance_describe "window_max/2 compiled examples", {Nx, :window_max, 2} do
  conformance_test "computes the max of a window" do
    assert_conforms(
      fn t -> Nx.window_max(t, {1, 2, 1}) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[4, 5, 6]], [[4, 5, 6]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_max(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([
        [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]],
        [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]]
      ]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_max(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
      end,
      [Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])],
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
      jit: true
    )
  end
end

conformance_describe "window_mean/2 compiled examples", {Nx, :window_mean, 2} do
  conformance_test "computes the mean of a window" do
    assert_conforms(
      fn t -> Nx.window_mean(t, {1, 2, 1}) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[2.5, 3.5, 4.5]], [[2.5, 3.5, 4.5]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_mean(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[0, 0], [0, 4.5]], [[0, 0], [0, 2.25]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_mean(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
      end,
      [Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])],
      Nx.tensor([
        [[0.0, 2.0, 1.0, 1.5, 0.0], [0.0, 1.0, 2.5, 3.25, 0.0]],
        [[0.0, 0.6, 1.1, 1.6, 0.0], [0.0, 2.0, 2.5, 3.1, 0.0]]
      ]),
      jit: true
    )
  end
end

conformance_describe "window_sum/2 compiled examples", {Nx, :window_sum, 2} do
  conformance_test "computes the sum of a window" do
    assert_conforms(
      fn t -> Nx.window_sum(t, {1, 2, 1}) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[5, 7, 9]], [[5, 7, 9]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_sum(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[0, 0], [0, 18]], [[0, 0], [0, 9]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.window_sum(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])
      end,
      [Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])],
      Nx.tensor([
        [[0.0, 4.0, 2.0, 3.0, 0.0], [0.0, 2.0, 5.0, 6.5, 0.0]],
        [[0.0, 1.2, 2.2, 3.2, 0.0], [0.0, 4.0, 5.0, 6.2, 0.0]]
      ]),
      jit: true
    )
  end
end

conformance_describe "window aggregates", {Nx, :window_sum, 3} do
  conformance_test "computes a window sum" do
    assert_conforms(
      fn ->
        Nx.window_sum(
          Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]]),
          {2, 1, 2},
          strides: [2, 1, 1],
          padding: [{2, 1}, {3, 1}, {1, 0}],
          window_dilations: [1, 2, 2]
        )
      end,
      [],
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
  end

  @tag :f64
  conformance_test "computes a same padding window sum f64" do
    t = Nx.iota({3, 3}, type: {:f, 64})

    assert_conforms(
      fn -> Nx.window_sum(t, {2, 1}, padding: :same) end,
      [],
      Nx.tensor([[3.0, 5.0, 7.0], [9.0, 11.0, 13.0], [6.0, 7.0, 8.0]], type: {:f, 64})
    )
  end

  @tag :f64
  conformance_test "computes a same padding window product f64" do
    t = Nx.iota({3, 3}, type: {:f, 64})

    assert_conforms(
      fn -> Nx.window_product(t, {2, 1}, padding: :same) end,
      [],
      Nx.tensor([[0.0, 4.0, 10.0], [18.0, 28.0, 40.0], [6.0, 7.0, 8.0]], type: {:f, 64})
    )
  end

  @tag :f64
  conformance_test "computes a same padding window max f64" do
    t = Nx.iota({3, 3}, type: {:f, 64})

    assert_conforms(
      fn -> Nx.window_max(t, {2, 1}, padding: :same) end,
      [],
      Nx.tensor([[3, 4, 5], [6, 7, 8], [6, 7, 8]], type: {:f, 64})
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max with large kernel and strides" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]) end,
      [],
      Nx.tensor([
        [
          [[5.0], [7.0]],
          [[13.0], [15.0]]
        ]
      ])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max with asymmetric kernel" do
    t = Nx.iota({1, 4, 6, 1}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {1, 2, 3, 1}, padding: :same, strides: [1, 2, 2, 1]) end,
      [],
      Nx.tensor([
        [
          [[7.0], [9.0], [11.0]],
          [[19.0], [21.0], [23.0]]
        ]
      ])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max with kernel larger than input" do
    t = Nx.iota({1, 2, 2, 1}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {1, 3, 3, 1}, padding: :same, strides: [1, 1, 1, 1]) end,
      [],
      Nx.tensor([[[[3.0], [3.0]], [[3.0], [3.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max with kernel equal to input" do
    t = Nx.iota({4, 4}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {4, 4}, padding: :same, strides: [2, 2]) end,
      [],
      Nx.tensor([[10.0, 11.0], [14.0, 15.0]])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max 1D" do
    t = Nx.iota({8}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {3}, padding: :same, strides: [2]) end,
      [],
      Nx.tensor([1.0, 3.0, 5.0, 7.0])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max 2D" do
    t = Nx.iota({4, 4}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {3, 3}, padding: :same, strides: [2, 2]) end,
      [],
      Nx.tensor([[5.0, 7.0], [13.0, 15.0]])
    )
  end

  @tag :f32
  conformance_test "computes a same padding window max with stride larger than kernel" do
    t = Nx.iota({1, 6, 6, 1}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {1, 2, 2, 1}, padding: :same, strides: [1, 3, 3, 1]) end,
      [],
      Nx.tensor([[[[7.0], [10.0]], [[25.0], [28.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes window min with same padding and large kernel" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_min(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]) end,
      [],
      Nx.tensor([[[[0.0], [1.0]], [[4.0], [5.0]]]])
    )
  end

  @tag :f64
  conformance_test "computes a same padding window min f64" do
    t = Nx.iota({3, 3}, type: {:f, 64})

    assert_conforms(
      fn -> Nx.window_min(t, {2, 1}, padding: :same) end,
      [],
      Nx.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], type: {:f, 64})
    )
  end

  @tag :f32
  conformance_test "computes window max with dilations + strides + same padding" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn ->
        Nx.window_max(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )
      end,
      [],
      Nx.tensor([[[[5.0], [7.0]], [[13.0], [15.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes window min with dilations + strides + same padding" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn ->
        Nx.window_min(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )
      end,
      [],
      Nx.tensor([[[[5.0], [5.0]], [[5.0], [5.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes window sum with dilations + strides + same padding" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn ->
        Nx.window_sum(t, {1, 2, 2, 1},
          padding: :same,
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )
      end,
      [],
      Nx.tensor([[[[5.0], [12.0]], [[18.0], [40.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes window max with dilations + explicit asymmetric padding" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32})

    assert_conforms(
      fn ->
        Nx.window_max(t, {1, 2, 2, 1},
          padding: [{0, 0}, {1, 0}, {0, 1}, {0, 0}],
          strides: [1, 2, 2, 1],
          window_dilations: [1, 2, 2, 1]
        )
      end,
      [],
      Nx.tensor([[[[6.0], [6.0]], [[14.0], [14.0]]]])
    )
  end

  @tag :f32
  conformance_test "computes window product with same padding and large kernel" do
    t = Nx.iota({1, 4, 4, 1}, type: {:f, 32}) |> Nx.add(1)

    assert_conforms(
      fn -> Nx.window_product(t, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]) end,
      [],
      Nx.tensor([[[[60.0], [8064.0]], [[4.914e5], [1.4902272e9]]]])
    )
  end

  @tag :f32
  conformance_test "computes window product 2D with same padding" do
    t = Nx.iota({4, 4}, type: {:f, 32}) |> Nx.add(1)

    assert_conforms(
      fn -> Nx.window_product(t, {3, 3}, padding: :same, strides: [2, 2]) end,
      [],
      Nx.tensor([[60.0, 8064.0], [4.914e5, 1.4902272e9]])
    )
  end

  @tag :f32
  conformance_test "computes window product 1D with same padding" do
    t = Nx.iota({8}, type: {:f, 32}) |> Nx.add(1)

    assert_conforms(
      fn -> Nx.window_product(t, {3}, padding: :same, strides: [2]) end,
      [],
      Nx.tensor([2.0, 24.0, 120.0, 336.0])
    )
  end

  @tag :f32
  conformance_test "computes 1D window max with dilations" do
    t = Nx.iota({8}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_max(t, {3}, padding: :same, window_dilations: [2]) end,
      [],
      Nx.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 6.0, 7.0])
    )
  end

  @tag :f32
  conformance_test "computes 1D window sum with dilations" do
    t = Nx.iota({8}, type: {:f, 32})

    assert_conforms(
      fn -> Nx.window_sum(t, {3}, padding: :same, window_dilations: [2]) end,
      [],
      Nx.tensor([2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 10.0, 12.0])
    )
  end

  conformance_test "computes window scatter max with same padding" do
    t =
      Nx.tensor([
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15]
      ])

    source = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn ->
        Nx.window_scatter_max(t, source, 0, {2, 3}, padding: :same, strides: [2, 3])
      end,
      [],
      Nx.tensor([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 2],
        [0, 3, 0, 0, 4]
      ])
    )
  end

  conformance_test "computes window scatter min with same padding" do
    t =
      Nx.tensor([
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15]
      ])

    source = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn ->
        Nx.window_scatter_min(t, source, 0, {2, 3}, padding: :same, strides: [2, 3])
      end,
      [],
      Nx.tensor([
        [0, 0, 2, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
      ])
    )
  end

  conformance_test "computes window scatter max with explicit padding" do
    t =
      Nx.tensor([
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15]
      ])

    source = Nx.tensor([[1, 2, 3], [4, 5, 6]])

    assert_conforms(
      fn ->
        Nx.window_scatter_max(t, source, 0, {2, 3},
          padding: [{1, 1}, {1, 1}],
          strides: [2, 2]
        )
      end,
      [],
      Nx.tensor([
        [0, 1, 0, 2, 3],
        [0, 0, 0, 0, 0],
        [0, 4, 0, 5, 6]
      ])
    )
  end

  @tag :f32
  conformance_test "computes window reduce (sum of squares) with same padding" do
    t = Nx.iota({4, 4}, type: {:f, 32})

    result =
      Nx.window_reduce(t, 0.0, {3, 3}, [padding: :same, strides: [2, 2]], fn elem, acc ->
        Nx.add(acc, Nx.multiply(elem, elem))
      end)

    assert_conforms(fn -> result end, [], Nx.tensor([[42.0, 124.0], [499.0, 1002.0]]))
  end

  @tag :f32
  conformance_test "computes window reduce (custom sum) matches window_sum with same padding" do
    t = Nx.iota({4, 4}, type: {:f, 32})

    reduce_sum =
      Nx.window_reduce(t, 0.0, {3, 3}, [padding: :same, strides: [2, 2]], fn elem, acc ->
        Nx.add(acc, elem)
      end)

    window_sum = Nx.window_sum(t, {3, 3}, padding: :same, strides: [2, 2])
    assert_conforms(fn -> reduce_sum end, [], window_sum)
  end
end

conformance_describe "aggregate_window_op", {Nx, :window_sum, 3} do
  conformance_test "option :window_dilations can be an integer" do
    t = Nx.tensor([1, 2, 3, 4, 5, 6, 7])
    out = Nx.window_max(t, {2}, window_dilations: 4)
    assert_conforms(fn -> out end, [], Nx.tensor([5, 6, 7]))
  end

  conformance_test "option :padding can be :same" do
    t = Nx.tensor([1, 2, 3])
    out = Nx.window_max(t, {2}, padding: :same)
    assert_conforms(fn -> out end, [], Nx.tensor([2, 3, 3]))
  end
end

conformance_describe "window_max/3 examples", {Nx, :window_max, 3} do
  conformance_test "Nx.window_max(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1,..." do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

    assert_conforms(
      fn ->
        Nx.window_max(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [],
      Nx.tensor(
        [
          [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]],
          [[-2_147_483_648, -2_147_483_648], [-2_147_483_648, 6]]
        ],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_max(t, {1, 1, 2}, opts)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]

    assert_conforms(
      fn ->
        Nx.window_max(t, {1, 1, 2}, opts)
      end,
      [],
      Nx.tensor([[[4, 3], [4, 7]]], type: :s32)
    )
  end

  conformance_test "Nx.window_max(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])" do
    t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_max(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])
      end,
      [],
      Nx.tensor([[[[7, 9]]], [[[17, 19]]]], type: :s32, names: [:x, :y, nil, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "window_mean/3 examples", {Nx, :window_mean, 3} do
  conformance_test "Nx.window_mean(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1..." do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

    assert_conforms(
      fn ->
        Nx.window_mean(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [],
      Nx.tensor([[[0.0, 0.0], [0.0, 4.5]], [[0.0, 0.0], [0.0, 2.25]]], type: :f32)
    )
  end

  conformance_test "Nx.window_mean(t, {1, 1, 2}, opts)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]

    assert_conforms(
      fn ->
        Nx.window_mean(t, {1, 1, 2}, opts)
      end,
      [],
      Nx.tensor([[[2.5, 2.5], [2.5, 4.5]]], type: :f32)
    )
  end

  conformance_test "Nx.window_mean(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])" do
    t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_mean(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])
      end,
      [],
      Nx.tensor([[[[3.5, 5.5]]], [[[13.5, 15.5]]]], type: :f32, names: [:x, :y, nil, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "window_min/3 examples", {Nx, :window_min, 3} do
  conformance_test "Nx.window_min(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1,..." do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

    assert_conforms(
      fn ->
        Nx.window_min(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [],
      Nx.tensor(
        [
          [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]],
          [[2_147_483_647, 2_147_483_647], [2_147_483_647, 3]]
        ],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_min(t, {1, 1, 2}, opts)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]

    assert_conforms(
      fn ->
        Nx.window_min(t, {1, 1, 2}, opts)
      end,
      [],
      Nx.tensor([[[1, 2], [1, 2]]], type: :s32)
    )
  end

  conformance_test "Nx.window_min(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])" do
    t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_min(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])
      end,
      [],
      Nx.tensor([[[[0, 2]]], [[[10, 12]]]], type: :s32, names: [:x, :y, nil, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "window_product/3 examples", {Nx, :window_product, 3} do
  conformance_test "Nx.window_product(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0},..." do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

    assert_conforms(
      fn ->
        Nx.window_product(t, {2, 2, 1},
          strides: [1, 2, 3],
          padding: [{0, 1}, {2, 0}, {1, 1}]
        )
      end,
      [],
      Nx.tensor([[[1, 1], [1, 324]], [[1, 1], [1, 18]]], type: :s32)
    )
  end

  conformance_test "Nx.window_product(t, {1, 1, 2}, opts)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]

    assert_conforms(
      fn ->
        Nx.window_product(t, {1, 1, 2}, opts)
      end,
      [],
      Nx.tensor([[[4, 6], [4, 14]]], type: :s32)
    )
  end

  conformance_test "Nx.window_product(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])" do
    t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_product(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])
      end,
      [],
      Nx.tensor([[[[0, 504]]], [[[30600, 54264]]]], type: :s32, names: [:x, :y, nil, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "window_reduce/5 examples", {Nx, :window_reduce, 5} do
  @tag :s32
  conformance_test "Nx.window_reduce(t, init_value, {2, 2}, opts, fn x, acc -> Nx.max(x, acc) end)" do
    init_value = Nx.Constants.min_finite(:s32)
    t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    opts = [padding: :same, strides: [1, 1]]

    assert_conforms(
      fn ->
        Nx.window_reduce(t, init_value, {2, 2}, opts, fn x, acc -> Nx.max(x, acc) end)
      end,
      [],
      Nx.tensor([[5, 6, 6], [8, 9, 9], [8, 9, 9]], type: :s32)
    )
  end

  conformance_test "Nx.window_reduce(t, 0, {1, 2}, opts, fn x, acc -> Nx.add(x, acc) end)" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6]])
    opts = [padding: :same, strides: [1, 1]]

    assert_conforms(
      fn ->
        Nx.window_reduce(t, 0, {1, 2}, opts, fn x, acc -> Nx.add(x, acc) end)
      end,
      [],
      Nx.tensor([[3, 5, 3], [9, 11, 6]], type: :s32)
    )
  end

  conformance_test "Nx.window_reduce(t, 0, {1, 1, 2}, opts, fn x, acc -> Nx.add(x, acc) end)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [padding: :valid, strides: [2, 1, 1], window_dilations: [1, 1, 2]]

    assert_conforms(
      fn ->
        Nx.window_reduce(t, 0, {1, 1, 2}, opts, fn x, acc -> Nx.add(x, acc) end)
      end,
      [],
      Nx.tensor([[[5, 5], [5, 9]]], type: :s32)
    )
  end

  conformance_test "Nx.window_reduce(t, 0, {2, 2}, opts, fn x, acc -> Nx.add(x, acc) end)" do
    t =
      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[0, -1, -2], [-3, -4, -5]]]) |> Nx.vectorize(x: 2)

    opts = [padding: [{0, 0}, {0, 1}], strides: [1, 1]]

    assert_conforms(
      fn ->
        Nx.window_reduce(t, 0, {2, 2}, opts, fn x, acc -> Nx.add(x, acc) end)
      end,
      [],
      Nx.tensor([[[12, 16, 9]], [[-8, -12, -7]]], type: :s32, names: [:x, nil, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "window_scatter_max/5 examples", {Nx, :window_scatter_max, 5} do
  conformance_test "Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)" do
    t =
      Nx.tensor([
        [7, 2, 5, 3, 10, 2],
        [3, 8, 9, 3, 4, 2],
        [1, 5, 7, 5, 6, 1],
        [0, 6, 2, 7, 2, 8]
      ])

    opts = [strides: [2, 3], padding: :valid]

    assert_conforms(
      fn ->
        Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)
      end,
      [],
      Nx.tensor(
        [[0, 0, 0, 0, 6, 0], [0, 0, 2, 0, 0, 0], [0, 0, 3, 0, 0, 0], [0, 0, 0, 0, 0, 1]],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts) (2)" do
    t =
      Nx.tensor([
        [7, 2, 5, 3, 8],
        [3, 8, 9, 3, 4],
        [1, 5, 7, 5, 6],
        [0, 6, 2, 10, 2]
      ])

    opts = [strides: [2, 2], padding: :valid]

    assert_conforms(
      fn ->
        Nx.window_scatter_max(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)
      end,
      [],
      Nx.tensor([[0, 0, 0, 0, 0], [0, 0, 8, 0, 0], [0, 0, 3, 0, 0], [0, 0, 0, 1, 0]],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_scatter_max(t, source, 0, {2, 2}, opts)" do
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

    opts = [strides: [1, 2], padding: :valid]
    source = Nx.tensor([[[2, 6]], [[3, 1]]]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_scatter_max(t, source, 0, {2, 2}, opts)
      end,
      [],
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
  end
end

conformance_describe "window_scatter_min/5 examples", {Nx, :window_scatter_min, 5} do
  conformance_test "Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)" do
    t =
      Nx.tensor([
        [7, 2, 5, 3, 10, 2],
        [3, 8, 9, 3, 4, 2],
        [1, 5, 7, 5, 6, 1],
        [0, 6, 2, 7, 2, 8]
      ])

    opts = [strides: [2, 3], padding: :valid]

    assert_conforms(
      fn ->
        Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)
      end,
      [],
      Nx.tensor(
        [[0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 6], [0, 0, 0, 0, 0, 1], [3, 0, 0, 0, 0, 0]],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts) (2)" do
    t =
      Nx.tensor([
        [7, 2, 5, 3, 8],
        [3, 8, 9, 3, 4],
        [1, 5, 7, 5, 6],
        [0, 6, 2, 10, 2]
      ])

    opts = [strides: [2, 2], padding: :valid]

    assert_conforms(
      fn ->
        Nx.window_scatter_min(t, Nx.tensor([[2, 6], [3, 1]]), 0, {2, 3}, opts)
      end,
      [],
      Nx.tensor([[0, 2, 0, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, 0], [3, 0, 0, 0, 1]],
        type: :s32
      )
    )
  end

  conformance_test "Nx.window_scatter_min(t, source, 0, {2, 2}, opts)" do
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

    opts = [strides: [1, 2], padding: :valid]
    source = Nx.tensor([[[2, 6]], [[3, 1]]]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_scatter_min(t, source, 0, {2, 2}, opts)
      end,
      [],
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
  end
end

conformance_describe "window_sum/3 examples", {Nx, :window_sum, 3} do
  conformance_test "Nx.window_sum(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1,..." do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

    assert_conforms(
      fn ->
        Nx.window_sum(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])
      end,
      [],
      Nx.tensor([[[0, 0], [0, 18]], [[0, 0], [0, 9]]], type: :s32)
    )
  end

  conformance_test "Nx.window_sum(t, {1, 1, 2}, opts)" do
    t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]

    assert_conforms(
      fn ->
        Nx.window_sum(t, {1, 1, 2}, opts)
      end,
      [],
      Nx.tensor([[[5, 5], [5, 9]]], type: :s32)
    )
  end

  conformance_test "Nx.window_sum(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])" do
    t = Nx.iota({2, 1, 2, 5}) |> Nx.vectorize(:x) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.window_sum(t, {2, 2}, strides: [1, 2], window_dilations: [1, 2])
      end,
      [],
      Nx.tensor([[[[14, 22]]], [[[54, 62]]]], type: :s32, names: [:x, :y, nil, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "window_reduce/5", {Nx, :window_reduce, 5} do
  conformance_test "works with :window_dilations option as an integer" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    opts = [window_dilations: 2]
    out = Nx.window_reduce(t, 0, {2, 2}, opts, fn x, acc -> Nx.max(x, acc) end)
    assert_conforms(fn -> out end, [], Nx.tensor([[9]]))
  end

  conformance_test "works with :strides option as an integer" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    opts = [strides: 1]
    out = Nx.window_reduce(t, 0, {2, 2}, opts, fn x, acc -> Nx.max(x, acc) end)
    assert_conforms(fn -> out end, [], Nx.tensor([[5, 6], [8, 9]]))
  end

  conformance_test "works with :padding option as a list of shape-matching integer tuples" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    opts = [padding: [{0, 0}, {0, 1}]]
    out = Nx.window_reduce(t, 0, {2, 2}, opts, fn x, acc -> Nx.max(x, acc) end)
    assert Nx.shape(out) == {2, 3}

    assert_conforms(
      fn -> out end,
      [],
      Nx.tensor([
        [5, 6, 6],
        [8, 9, 9]
      ])
    )
  end
end

conformance_describe {Nx, :window_sum, 3} do
  @tag :f32
  conformance_test "strided windows with zero padding" do
    {input, opts} = padded_float_input()

    assert_conforms(
      &Nx.window_sum(&1, {2, 1, 1}, opts),
      [input],
      Nx.tensor(
        [
          [[0.0, 4.0, 2.0, 3.0, 0.0], [0.0, 2.0, 5.0, 6.5, 0.0]],
          [[0.0, 1.2, 2.2, 3.2, 0.0], [0.0, 4.0, 5.0, 6.2, 0.0]]
        ],
        type: :f32
      )
    )
  end

  @tag :s32
  conformance_test "dilation with valid padding" do
    input = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 1]]

    assert_conforms(
      &Nx.window_sum(&1, {1, 1, 2}, opts),
      [input],
      Nx.tensor([[[6, 3, 4], [6, 3, 8]]], type: :s32)
    )
  end

  @tag :s32
  conformance_test "dilation with asymmetric padding" do
    input = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])

    opts = [
      strides: [2, 1, 1],
      padding: [{2, 1}, {3, 1}, {1, 0}],
      window_dilations: [1, 2, 2]
    ]

    assert_conforms(
      &Nx.window_sum(&1, {2, 1, 2}, opts),
      [input],
      Nx.tensor(
        [
          [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
          [[0, 0, 0], [0, 0, 0], [0, 0, 0], [4, 11, 14], [10, 15, 19], [0, 0, 0]]
        ],
        type: :s32
      )
    )
  end
end

conformance_describe {Nx, :window_mean, 3} do
  @tag :f32
  conformance_test "strided windows with zero padding" do
    {input, opts} = padded_float_input()

    assert_conforms(
      &Nx.window_mean(&1, {2, 1, 1}, opts),
      [input],
      Nx.tensor(
        [
          [[0.0, 2.0, 1.0, 1.5, 0.0], [0.0, 1.0, 2.5, 3.25, 0.0]],
          [[0.0, 0.6, 1.1, 1.6, 0.0], [0.0, 2.0, 2.5, 3.1, 0.0]]
        ],
        type: :f32
      )
    )
  end

  @tag :s32
  conformance_test "dilation with valid padding" do
    input = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
    opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 1]]

    assert_conforms(
      &Nx.window_mean(&1, {1, 1, 2}, opts),
      [input],
      Nx.tensor([[[3.0, 1.5, 2.0], [3.0, 1.5, 4.0]]], type: :f32)
    )
  end
end

conformance_describe {Nx, :window_max, 3} do
  @tag :f32
  @tag :nan_inf
  conformance_test "negative infinity padding" do
    {input, opts} = padded_float_input()

    assert_conforms(
      &Nx.window_max(&1, {2, 1, 1}, opts),
      [input],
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
      )
    )
  end
end

conformance_describe {Nx, :window_min, 3} do
  @tag :f32
  @tag :nan_inf
  conformance_test "positive infinity padding" do
    {input, opts} = padded_float_input()

    assert_conforms(
      &Nx.window_min(&1, {2, 1, 1}, opts),
      [input],
      Nx.tensor(
        [
          [[:infinity, 4.0, 2.0, 3.0, :infinity], [:infinity, 2.0, 5.0, 6.5, :infinity]],
          [[:infinity, 1.2, 2.2, 3.2, :infinity], [:infinity, 4.0, 5.0, 6.2, :infinity]]
        ],
        type: :f32
      )
    )
  end
end

conformance_describe {Nx, :window_product, 3} do
  @tag :f32
  conformance_test "strided windows padded with ones" do
    {input, opts} = padded_float_input()

    assert_conforms(
      &Nx.window_product(&1, {2, 1, 1}, opts),
      [input],
      Nx.tensor(
        [
          [[1.0, 4.0, 2.0, 3.0, 1.0], [1.0, 2.0, 5.0, 6.5, 1.0]],
          [[1.0, 1.2, 2.2, 3.2, 1.0], [1.0, 4.0, 5.0, 6.2, 1.0]]
        ],
        type: :f32
      )
    )
  end
end
