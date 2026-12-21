conformance_describe "argsort/2 compiled examples", {Nx, :argsort, 2} do
  conformance_test "sorts a 1d tensor and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 0) end,
      [Nx.tensor([0, 5, 2, 1, 3, 4])],
      Nx.tensor([0, 3, 2, 4, 5, 1]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 0th axis and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 0) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[1, 0, 1], [0, 1, 0]]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 1st axis and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 1) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[1, 0, 2], [0, 2, 1]]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 1st axis ascending and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 1, direction: :asc) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[1, 0, 2], [0, 2, 1]]),
      jit: true
    )
  end

  conformance_test "sorts a 3d tensor along the 2nd axis and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 2) end,
      [Nx.tensor([[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]])],
      Nx.tensor([[[2, 0, 1], [0, 2, 1], [1, 2, 0]], [[0, 2, 1], [1, 0, 2], [1, 0, 2]]]),
      jit: true
    )
  end

  conformance_test "sorts a floating-point tensor and returns its indices" do
    assert_conforms(
      fn t -> Nx.argsort(t, axis: 0) end,
      [Nx.tensor([42.0, 23.0, 16.0, 15.0, 8.0, 4.0])],
      Nx.tensor([5, 4, 3, 2, 1, 0]),
      jit: true
    )
  end
end

conformance_describe "top_k/2 compiled examples", {Nx, :top_k, 2} do
  conformance_test "returns top 1 values and indices" do
    a = Nx.iota({5})

    assert_conforms(fn t -> Nx.top_k(t, k: 1) end, [a], {Nx.tensor([4]), Nx.tensor([4])},
      jit: true
    )

    a = Nx.iota({5, 5}, axis: 1)

    assert_conforms(
      fn t -> Nx.top_k(t, k: 1) end,
      [a],
      {Nx.broadcast(4, {5, 1}), Nx.broadcast(4, {5, 1})},
      jit: true
    )

    a = Nx.iota({5, 5, 5}, axis: 2)

    assert_conforms(
      fn t -> Nx.top_k(t, k: 1) end,
      [a],
      {Nx.broadcast(4, {5, 5, 1}), Nx.broadcast(4, {5, 5, 1})},
      jit: true
    )
  end
end

conformance_describe "sort/2 compiled examples", {Nx, :sort, 2} do
  conformance_test "sorts a 1d tensor" do
    assert_conforms(
      fn t -> Nx.sort(t, axis: 0) end,
      [Nx.tensor([0, 5, 2, 1, 3, 4])],
      Nx.tensor([0, 1, 2, 3, 4, 5]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 0th axis" do
    assert_conforms(
      fn t -> Nx.sort(t, axis: 0) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[2, 1, 4], [3, 5, 7]]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 1st axis" do
    assert_conforms(
      fn t -> Nx.sort(t, axis: 1) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[1, 3, 7], [2, 4, 5]]),
      jit: true
    )
  end

  conformance_test "sorts a 2d tensor along the 1st axis ascending" do
    assert_conforms(
      fn t -> Nx.sort(t, axis: 1, direction: :asc) end,
      [Nx.tensor([[3, 1, 7], [2, 5, 4]])],
      Nx.tensor([[1, 3, 7], [2, 4, 5]]),
      jit: true
    )
  end

  conformance_test "sorts a 3d tensor along the 2nd axis" do
    assert_conforms(
      fn t -> Nx.sort(t, axis: 2) end,
      [Nx.tensor([[[4, 5, 2], [2, 5, 3], [5, 0, 2]], [[1, 9, 8], [2, 1, 3], [2, 1, 4]]])],
      Nx.tensor([[[2, 4, 5], [2, 3, 5], [0, 2, 5]], [[1, 8, 9], [1, 2, 3], [1, 2, 4]]]),
      jit: true
    )
  end
end

conformance_describe "sort/1", {Nx, :sort, 1} do
  conformance_test "works" do
    t = Nx.tensor([3, 2, 1, 0])
    assert_conforms(fn -> Nx.sort(t) end, [], Nx.tensor([0, 1, 2, 3]))
  end

  conformance_test "works with non-symmetric tensors" do
    tensor =
      Nx.tensor(
        [
          [
            [4, 5],
            [2, 5],
            [5, 0]
          ],
          [
            [1, 9],
            [2, 1],
            [2, 1]
          ],
          [
            [0, -1],
            [-1, 0],
            [0, -1]
          ],
          [
            [-1, 0],
            [0, -1],
            [-1, 0]
          ]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn -> Nx.sort(tensor, axis: :x) end,
      [],
      Nx.tensor(
        [
          [
            [-1, -1],
            [-1, -1],
            [-1, -1]
          ],
          [
            [0, 0],
            [0, 0],
            [0, 0]
          ],
          [
            [1, 5],
            [2, 1],
            [2, 0]
          ],
          [
            [4, 9],
            [2, 5],
            [5, 1]
          ]
        ],
        names: [:x, :y, :z]
      )
    )
  end
end

conformance_describe "argsort/2", {Nx, :argsort, 2} do
  conformance_test "works with non-symmetric tensors" do
    tensor =
      Nx.tensor(
        [
          [[4, 5], [2, 5], [5, 0]],
          [[1, 9], [2, 1], [2, 1]],
          [[0, -1], [-1, 0], [0, -1]],
          [[-1, 0], [0, -1], [-1, 0]]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn -> Nx.argsort(tensor, axis: :x) end,
      [],
      Nx.tensor(
        [
          [
            [3, 2],
            [2, 3],
            [3, 2]
          ],
          [
            [2, 3],
            [3, 2],
            [2, 0]
          ],
          [
            [1, 0],
            [0, 1],
            [1, 3]
          ],
          [
            [0, 1],
            [1, 0],
            [0, 1]
          ]
        ],
        names: [:x, :y, :z]
      )
    )
  end
end

conformance_describe "argsort/2 examples", {Nx, :argsort, 2} do
  @tag :u32
  conformance_test "Nx.argsort(t, axis: :y, direction: :asc, type: :u32)" do
    t = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

    assert_conforms(
      fn ->
        Nx.argsort(t, axis: :y, direction: :asc, type: :u32)
      end,
      [],
      Nx.tensor([[1, 0, 2], [0, 2, 1]], type: :u32, names: [:x, :y])
    )
  end

  conformance_test "Nx.argsort(t, axis: :x, stable: true)" do
    t =
      Nx.tensor(
        [
          [
            [4, 5, 2],
            [2, 5, 3],
            [5, 0, 2]
          ],
          [
            [1, 9, 8],
            [2, 1, 3],
            [2, 1, 4]
          ]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn ->
        Nx.argsort(t, axis: :x, stable: true)
      end,
      [],
      Nx.tensor([[[1, 0, 0], [0, 1, 0], [1, 0, 0]], [[0, 1, 1], [1, 0, 1], [0, 1, 1]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.argsort(t, axis: :y, stable: true)" do
    t =
      Nx.tensor(
        [
          [
            [4, 5, 2],
            [2, 5, 3],
            [5, 0, 2]
          ],
          [
            [1, 9, 8],
            [2, 1, 3],
            [2, 1, 4]
          ]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn ->
        Nx.argsort(t, axis: :y, stable: true)
      end,
      [],
      Nx.tensor([[[1, 2, 0], [0, 0, 2], [2, 1, 1]], [[0, 1, 1], [1, 2, 2], [2, 0, 0]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.argsort(t)" do
    t = Nx.tensor([:nan, :neg_infinity, :infinity, 0.0])

    assert_conforms(
      fn ->
        Nx.argsort(t)
      end,
      [],
      Nx.tensor([1, 3, 2, 0], type: :s32)
    )
  end

  conformance_test "Nx.argsort(t, direction: :desc)" do
    t = Nx.tensor([:nan, :neg_infinity, :infinity, 0.0])

    assert_conforms(
      fn ->
        Nx.argsort(t, direction: :desc)
      end,
      [],
      Nx.tensor([0, 2, 3, 1], type: :s32)
    )
  end
end

conformance_describe "cumulative_max/2 examples", {Nx, :cumulative_max, 2} do
  conformance_test "Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)" do
    assert_conforms(
      fn ->
        Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)
      end,
      [],
      Nx.tensor([[2, 3, 1], [2, 3, 2], [2, 3, 3]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0, reve..." do
    assert_conforms(
      fn ->
        Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]),
          axis: 0,
          reverse: true
        )
      end,
      [],
      Nx.tensor([[2, 3, 3], [2, 3, 3], [2, 1, 3]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectoriz..." do
    assert_conforms(
      fn ->
        Nx.cumulative_max(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x),
          axis: 0
        )
      end,
      [],
      Nx.tensor([[2, 3, 3], [1, 3, 3], [2, 2, 3]], type: :s32, names: [:x, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "cumulative_min/2 examples", {Nx, :cumulative_min, 2} do
  conformance_test "Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)" do
    assert_conforms(
      fn ->
        Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0)
      end,
      [],
      Nx.tensor([[2, 3, 1], [1, 3, 1], [1, 1, 1]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]), axis: 0, reve..." do
    assert_conforms(
      fn ->
        Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]),
          axis: 0,
          reverse: true
        )
      end,
      [],
      Nx.tensor([[1, 1, 1], [1, 1, 2], [2, 1, 3]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectoriz..." do
    assert_conforms(
      fn ->
        Nx.cumulative_min(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x),
          axis: 0
        )
      end,
      [],
      Nx.tensor([[2, 2, 1], [1, 1, 1], [2, 1, 1]], type: :s32, names: [:x, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "cumulative_product/2 examples", {Nx, :cumulative_product, 2} do
  conformance_test "Nx.cumulative_product(Nx.iota({3, 3}), axis: 0)" do
    assert_conforms(
      fn ->
        Nx.cumulative_product(Nx.iota({3, 3}), axis: 0)
      end,
      [],
      Nx.tensor([[0, 1, 2], [0, 4, 10], [0, 28, 80]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_product(Nx.iota({3, 3}), axis: 0, reverse: true)" do
    assert_conforms(
      fn ->
        Nx.cumulative_product(Nx.iota({3, 3}), axis: 0, reverse: true)
      end,
      [],
      Nx.tensor([[0, 28, 80], [18, 28, 40], [6, 7, 8]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_product(Nx.tensor([[2, 3, 0], [1, 3, 2], [2, 1, 3]]) |> Nx.vect..." do
    assert_conforms(
      fn ->
        Nx.cumulative_product(
          Nx.tensor([[2, 3, 0], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x),
          axis: 0
        )
      end,
      [],
      Nx.tensor([[2, 6, 0], [1, 3, 6], [2, 2, 6]], type: :s32, names: [:x, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "cumulative_sum/2 examples", {Nx, :cumulative_sum, 2} do
  conformance_test "Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0)" do
    assert_conforms(
      fn ->
        Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0)
      end,
      [],
      Nx.tensor([[0, 1, 2], [3, 5, 7], [9, 12, 15]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0, reverse: true)" do
    assert_conforms(
      fn ->
        Nx.cumulative_sum(Nx.iota({3, 3}), axis: 0, reverse: true)
      end,
      [],
      Nx.tensor([[9, 12, 15], [9, 11, 13], [6, 7, 8]], type: :s32)
    )
  end

  conformance_test "Nx.cumulative_sum(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectoriz..." do
    assert_conforms(
      fn ->
        Nx.cumulative_sum(Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]]) |> Nx.vectorize(:x),
          axis: 0
        )
      end,
      [],
      Nx.tensor([[2, 5, 6], [1, 4, 6], [2, 3, 6]], type: :s32, names: [:x, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "diff/2 examples", {Nx, :diff, 2} do
  conformance_test "Nx.diff(Nx.tensor([1, 2, 4, 7, 0]))" do
    assert_conforms(
      fn ->
        Nx.diff(Nx.tensor([1, 2, 4, 7, 0]))
      end,
      [],
      Nx.tensor([1, 2, 3, -7], type: :s32)
    )
  end

  conformance_test "Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 2)" do
    assert_conforms(
      fn ->
        Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 2)
      end,
      [],
      Nx.tensor([1, 1, -10], type: :s32)
    )
  end

  conformance_test "Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]))" do
    assert_conforms(
      fn ->
        Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]))
      end,
      [],
      Nx.tensor([[2, 3, 4], [5, 1, 2]], type: :s32)
    )
  end

  conformance_test "Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]), axis: 0)" do
    assert_conforms(
      fn ->
        Nx.diff(Nx.tensor([[1, 3, 6, 10], [0, 5, 6, 8]]), axis: 0)
      end,
      [],
      Nx.tensor([[-1, 2, 0, -2]], type: :s32)
    )
  end

  conformance_test "Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 0)" do
    assert_conforms(
      fn ->
        Nx.diff(Nx.tensor([1, 2, 4, 7, 0]), order: 0)
      end,
      [],
      Nx.tensor([1, 2, 4, 7, 0], type: :s32)
    )
  end
end

conformance_describe "sort/2 examples", {Nx, :sort, 2} do
  conformance_test "Nx.sort(t, axis: :x)" do
    t =
      Nx.tensor(
        [
          [
            [4, 5, 2],
            [2, 5, 3],
            [5, 0, 2]
          ],
          [
            [1, 9, 8],
            [2, 1, 3],
            [2, 1, 4]
          ]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn ->
        Nx.sort(t, axis: :x)
      end,
      [],
      Nx.tensor([[[1, 5, 2], [2, 1, 3], [2, 0, 2]], [[4, 9, 8], [2, 5, 3], [5, 1, 4]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.sort(t, axis: :y)" do
    t =
      Nx.tensor(
        [
          [
            [4, 5, 2],
            [2, 5, 3],
            [5, 0, 2]
          ],
          [
            [1, 9, 8],
            [2, 1, 3],
            [2, 1, 4]
          ]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      fn ->
        Nx.sort(t, axis: :y)
      end,
      [],
      Nx.tensor([[[2, 0, 2], [4, 5, 2], [5, 5, 3]], [[1, 1, 3], [2, 1, 4], [2, 9, 8]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.sort(t)" do
    t = Nx.tensor([:nan, :neg_infinity, 0.0, :infinity])

    assert_conforms(
      fn ->
        Nx.sort(t)
      end,
      [],
      Nx.tensor([:neg_infinity, 0.0, :infinity, :nan], type: :f32)
    )
  end

  conformance_test "Nx.sort(t, direction: :desc)" do
    t = Nx.tensor([:nan, :neg_infinity, 0.0, :infinity])

    assert_conforms(
      fn ->
        Nx.sort(t, direction: :desc)
      end,
      [],
      Nx.tensor([:nan, :infinity, 0.0, :neg_infinity], type: :f32)
    )
  end
end

conformance_describe "top_k/2 examples", {Nx, :top_k, 2} do
  conformance_test "values of Nx.top_k(a, k: 2)" do
    a = Nx.tensor([1, 2, 3, 4, 5])

    assert_conforms(
      fn ->
        {values, __indices} = Nx.top_k(a, k: 2)
        values
      end,
      [],
      Nx.tensor([5, 4], type: :s32)
    )
  end

  conformance_test "indices of Nx.top_k(a, k: 2)" do
    a = Nx.tensor([1, 2, 3, 4, 5])

    assert_conforms(
      fn ->
        {__values, indices} = Nx.top_k(a, k: 2)
        indices
      end,
      [],
      Nx.tensor([4, 3], type: :s32)
    )
  end

  conformance_test "values of Nx.top_k(a)" do
    a = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    assert_conforms(
      fn ->
        {values, __indices} = Nx.top_k(a)
        values
      end,
      [],
      Nx.tensor([[3.0], [6.0]], type: :f32)
    )
  end

  conformance_test "indices of Nx.top_k(a)" do
    a = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    assert_conforms(
      fn ->
        {__values, indices} = Nx.top_k(a)
        indices
      end,
      [],
      Nx.tensor([[2], [2]], type: :s32)
    )
  end

  conformance_test "values of Nx.top_k(t, k: 3)" do
    t = Nx.tensor([:nan, :neg_infinity, :infinity, 0.0])

    assert_conforms(
      fn ->
        {values, __indices} = Nx.top_k(t, k: 3)
        values
      end,
      [],
      Nx.tensor([:nan, :infinity, 0.0], type: :f32)
    )
  end

  conformance_test "indices of Nx.top_k(t, k: 3)" do
    t = Nx.tensor([:nan, :neg_infinity, :infinity, 0.0])

    assert_conforms(
      fn ->
        {__values, indices} = Nx.top_k(t, k: 3)
        indices
      end,
      [],
      Nx.tensor([0, 2, 3], type: :s32)
    )
  end
end

conformance_describe {Nx, :cumulative_sum, 2} do
  @tag :s32
  conformance_test "sums each row in both directions" do
    input = Nx.iota({3, 3})

    for {opts, expected} <- [
          {[axis: 1], Nx.tensor([[0, 1, 3], [3, 7, 12], [6, 13, 21]], type: :s32)},
          {[axis: 1, reverse: true], Nx.tensor([[3, 3, 2], [12, 9, 5], [21, 15, 8]], type: :s32)}
        ] do
      assert_conforms(&Nx.cumulative_sum(&1, opts), [input], expected)
    end
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.5, -2.0, 0.5], [4.0, 1.0, -3.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.cumulative_sum(&1, axis: 0),
      [input],
      Nx.tensor([[1.5, -0.5, 0.0], [4.0, 5.0, 2.0]], type: :f32) |> Nx.vectorize(:batch)
    )
  end
end

conformance_describe {Nx, :cumulative_product, 2} do
  @tag :s32
  conformance_test "multiplies each row in both directions" do
    input = Nx.iota({3, 3})

    for {opts, expected} <- [
          {[axis: 1], Nx.tensor([[0, 0, 0], [3, 12, 60], [6, 42, 336]], type: :s32)},
          {[axis: 1, reverse: true],
           Nx.tensor([[0, 2, 2], [60, 20, 5], [336, 56, 8]], type: :s32)}
        ] do
      assert_conforms(&Nx.cumulative_product(&1, opts), [input], expected)
    end
  end
end

conformance_describe {Nx, :cumulative_min, 2} do
  @tag :s32
  conformance_test "running minimum in both directions" do
    input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]])

    for {opts, expected} <- [
          {[axis: 1], Nx.tensor([[2, 2, 1], [1, 1, 1], [2, 1, 1]], type: :s32)},
          {[axis: 1, reverse: true], Nx.tensor([[1, 1, 1], [1, 2, 2], [1, 1, 3]], type: :s32)}
        ] do
      assert_conforms(&Nx.cumulative_min(&1, opts), [input], expected)
    end
  end
end

conformance_describe {Nx, :cumulative_max, 2} do
  @tag :s32
  conformance_test "running maximum in both directions" do
    input = Nx.tensor([[2, 3, 1], [1, 3, 2], [2, 1, 3]])

    for {opts, expected} <- [
          {[axis: 1], Nx.tensor([[2, 3, 3], [1, 3, 3], [2, 2, 3]], type: :s32)},
          {[axis: 1, reverse: true], Nx.tensor([[3, 3, 1], [3, 3, 2], [3, 3, 3]], type: :s32)}
        ] do
      assert_conforms(&Nx.cumulative_max(&1, opts), [input], expected)
    end
  end
end

conformance_describe {Nx, :sort, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "ascending order along each matrix axis" do
    input = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

    for {opts, expected} <- [
          {[axis: :x], Nx.tensor([[2, 1, 4], [3, 5, 7]], type: :s32, names: [:x, :y])},
          {[axis: :y], Nx.tensor([[1, 3, 7], [2, 4, 5]], type: :s32, names: [:x, :y])},
          {[axis: :y, direction: :asc],
           Nx.tensor([[1, 3, 7], [2, 4, 5]], type: :s32, names: [:x, :y])}
        ] do
      assert_conforms(&Nx.sort(&1, opts), [input], expected)
    end
  end

  @tag :s32
  @tag :named_axes
  conformance_test "first axis of a non-symmetric tensor" do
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

    assert_conforms(
      &Nx.sort(&1, axis: :x),
      [input],
      Nx.tensor(
        [
          [[-1, -1], [-1, -1], [-1, -1]],
          [[0, 0], [0, 0], [0, 0]],
          [[1, 5], [2, 1], [2, 0]],
          [[4, 9], [2, 5], [5, 1]]
        ],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "last axis of a rank-three tensor" do
    input =
      Nx.tensor(
        [
          [[4, 5, 2], [2, 5, 3], [5, 0, 2]],
          [[1, 9, 8], [2, 1, 3], [2, 1, 4]]
        ],
        names: [:x, :y, :z]
      )

    assert_conforms(
      &Nx.sort(&1, axis: :z),
      [input],
      Nx.tensor([[[2, 4, 5], [2, 3, 5], [0, 2, 5]], [[1, 8, 9], [1, 2, 3], [1, 2, 4]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end
end

conformance_describe {Nx, :argsort, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "indices along each matrix axis" do
    input = Nx.tensor([[3, 1, 7], [2, 5, 4]], names: [:x, :y])

    for {axis, expected} <- [
          {:x, Nx.tensor([[1, 0, 1], [0, 1, 0]], type: :s32, names: [:x, :y])},
          {:y, Nx.tensor([[1, 0, 2], [0, 2, 1]], type: :s32, names: [:x, :y])}
        ] do
      assert_conforms(&Nx.argsort(&1, axis: axis), [input], expected)
    end
  end
end
