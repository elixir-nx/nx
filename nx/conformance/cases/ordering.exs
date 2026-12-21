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
