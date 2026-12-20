conformance_describe "reverse/2 compiled examples", {Nx, :reverse, 2} do
  conformance_test "works with 1 dim" do
    assert_conforms(
      fn t -> Nx.reverse(t, axes: [1]) end,
      [Nx.iota({2, 3})],
      Nx.tensor([[2, 1, 0], [5, 4, 3]]),
      jit: true
    )
  end

  conformance_test "works with 2 dims" do
    assert_conforms(
      fn t -> Nx.reverse(t, axes: [0, 2]) end,
      [Nx.iota({2, 3, 4})],
      Nx.tensor([
        [[15, 14, 13, 12], [19, 18, 17, 16], [23, 22, 21, 20]],
        [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]]
      ]),
      jit: true
    )
  end

  conformance_test "works with 3 dims" do
    assert_conforms(
      fn t -> Nx.reverse(t, axes: [1, 2, 4]) end,
      [Nx.iota({2, 2, 1, 3, 4})],
      Nx.tensor([
        [
          [[[15, 14, 13, 12], [19, 18, 17, 16], [23, 22, 21, 20]]],
          [[[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]]]
        ],
        [
          [[[39, 38, 37, 36], [43, 42, 41, 40], [47, 46, 45, 44]]],
          [[[27, 26, 25, 24], [31, 30, 29, 28], [35, 34, 33, 32]]]
        ]
      ]),
      jit: true
    )
  end
end

conformance_describe "reverse/1 compiled examples", {Nx, :reverse, 1} do
  conformance_test "works on all dims" do
    assert_conforms(
      fn t -> Nx.reverse(t) end,
      [Nx.iota({10})],
      Nx.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reverse(t) end,
      [Nx.iota({2, 4})],
      Nx.tensor([[7, 6, 5, 4], [3, 2, 1, 0]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reverse(t) end,
      [Nx.iota({3, 3, 3})],
      Nx.tensor([
        [[26, 25, 24], [23, 22, 21], [20, 19, 18]],
        [[17, 16, 15], [14, 13, 12], [11, 10, 9]],
        [[8, 7, 6], [5, 4, 3], [2, 1, 0]]
      ]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reverse(t) end,
      [Nx.iota({2, 1, 4, 2})],
      Nx.tensor([
        [[[15, 14], [13, 12], [11, 10], [9, 8]]],
        [[[7, 6], [5, 4], [3, 2], [1, 0]]]
      ]),
      jit: true
    )
  end
end

conformance_describe "pad/3 compiled examples", {Nx, :pad, 3} do
  conformance_test "with scalar" do
    assert_conforms(fn t -> Nx.pad(t, 0, []) end, [Nx.tensor(1)], Nx.tensor(1), jit: true)
  end

  conformance_test "with vector" do
    assert_conforms(
      fn t -> Nx.pad(t, 0, [{1, 1, 0}]) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([0, 1, 2, 3, 0]),
      jit: true
    )
  end

  conformance_test "with matrix" do
    assert_conforms(
      fn t -> Nx.pad(t, 0, [{1, 1, 0}, {1, 1, 0}]) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]])],
      Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]]),
      jit: true
    )
  end

  conformance_test "with tensor" do
    result =
      Nx.tensor([
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
        [[0.0, 0.0, 0.0], [5.0, 6.0, 0.0], [7.0, 8.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
      ])

    assert_conforms(
      fn t -> Nx.pad(t, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}]) end,
      [Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])],
      result,
      jit: true
    )

    assert_conforms(
      fn t -> Nx.pad(t, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}]) end,
      [Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])],
      result,
      jit: true
    )
  end

  conformance_test "with negative value" do
    assert_conforms(
      fn t -> Nx.pad(t, 0.0, [{-1, -1, 0}]) end,
      [Nx.tensor([1.0, 1.0, 2.0, 3.0, 0.0])],
      Nx.tensor([1.0, 2.0, 3.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.pad(t, 0, [{0, 0, 0}, {-1, 1, 0}]) end,
      [Nx.tensor([[0, 1, 2, 3], [0, 4, 5, 6]])],
      Nx.tensor([[1, 2, 3, 0], [4, 5, 6, 0]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.pad(t, 0, [{-1, 0, 0}, {-1, -1, 0}, {0, -1, 0}]) end,
      [
        Nx.tensor([
          [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
          [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
          [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
        ])
      ],
      Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
      jit: true
    )
  end
end

conformance_describe "indexed_put/3 compiled examples", {Nx, :indexed_put, 3} do
  @tag :f64
  conformance_test "indexed_put handles different input types" do
    target = Nx.tensor([0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1])

    assert_conforms(
      fn t, i, u -> Nx.indexed_put(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1], type: {:s, 32}),
      jit: true
    )

    target = Nx.tensor([0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1.0])

    assert_conforms(
      fn t, i, u -> Nx.indexed_put(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 32}),
      jit: true
    )

    target = Nx.tensor([0.0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1])

    assert_conforms(
      fn t, i, u -> Nx.indexed_put(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 32}),
      jit: true
    )

    target = Nx.tensor([0.0], type: {:f, 64})
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1.0], type: {:f, 32})

    assert_conforms(
      fn t, i, u -> Nx.indexed_put(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 64}),
      jit: true
    )
  end
end

conformance_describe "indexed_add/3 compiled examples", {Nx, :indexed_add, 3} do
  @tag :f64
  conformance_test "indexed_add handles different input types" do
    target = Nx.tensor([0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1])

    assert_conforms(
      fn t, i, u -> Nx.indexed_add(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1], type: {:s, 32}),
      jit: true
    )

    target = Nx.tensor([0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1.0])

    assert_conforms(
      fn t, i, u -> Nx.indexed_add(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 32}),
      jit: true
    )

    target = Nx.tensor([0.0])
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1])

    assert_conforms(
      fn t, i, u -> Nx.indexed_add(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 32}),
      jit: true
    )

    target = Nx.tensor([0.0], type: {:f, 64})
    indices = Nx.tensor([[0]])
    updates = Nx.tensor([1.0], type: {:f, 32})

    assert_conforms(
      fn t, i, u -> Nx.indexed_add(t, i, u) end,
      [target, indices, updates],
      Nx.tensor([1.0], type: {:f, 64}),
      jit: true
    )
  end
end

conformance_describe {Nx, :indexed_add, 4} do
  @tag :f32
  conformance_test "integer updates to a float target" do
    args = [Nx.tensor([1.0]), Nx.tensor([[0], [0]]), Nx.tensor([1, 1])]
    assert_conforms(&Nx.indexed_add(&1, &2, &3, []), args, Nx.tensor([3.0], type: :f32))
  end

  @tag :s64
  conformance_test "s64 updates widen an s32 target" do
    target = Nx.tensor([1], type: :s32)
    updates = Nx.tensor([1, 1], type: :s64)

    assert_conforms(
      &Nx.indexed_add(&1, &2, &3, []),
      [
        target,
        Nx.tensor([[0], [0]]),
        updates
      ],
      Nx.tensor([3], type: :s64)
    )
  end
end

conformance_describe {Nx, :indexed_put, 4} do
  @tag :s32
  conformance_test "multiple scalar updates" do
    args = [Nx.tensor([0, 0, 0]), Nx.tensor([[1], [2]]), Nx.tensor([3, 4])]
    assert_conforms(&Nx.indexed_put(&1, &2, &3, []), args, Nx.tensor([0, 3, 4], type: :s32))
  end

  @tag :f32
  conformance_test "integer updates to a float target" do
    args = [Nx.tensor([1.0]), Nx.tensor([[0]]), Nx.tensor([3])]
    assert_conforms(&Nx.indexed_put(&1, &2, &3, []), args, Nx.tensor([3.0], type: :f32))
  end

  @tag :s64
  conformance_test "s64 updates widen an s32 target" do
    target = Nx.tensor([1], type: :s32)
    updates = Nx.tensor([3], type: :s64)

    assert_conforms(
      &Nx.indexed_put(&1, &2, &3, []),
      [target, Nx.tensor([[0]]), updates],
      Nx.tensor([3], type: :s64)
    )
  end
end

conformance_describe {Nx, :pad, 3} do
  @tag :s32
  conformance_test "symmetric matrix padding" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]])

    assert_conforms(
      &Nx.pad(&1, 0, [{1, 1, 0}, {1, 1, 0}]),
      [input],
      Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]],
        type: :s32
      )
    )
  end

  @tag :s32
  conformance_test "leading and trailing padding on three axes" do
    input = Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

    for {config, expected} <- [
          {[{0, 2, 0}, {1, 1, 0}, {1, 0, 0}],
           Nx.tensor(
             [
               [[0, 0, 0], [0, 1, 2], [0, 3, 4], [0, 0, 0]],
               [[0, 0, 0], [0, 5, 6], [0, 7, 8], [0, 0, 0]],
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
             ],
             type: :s32
           )},
          {[{1, 0, 0}, {1, 1, 0}, {0, 1, 0}],
           Nx.tensor(
             [
               [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
               [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
               [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
             ],
             type: :s32
           )}
        ] do
      assert_conforms(&Nx.pad(&1, 0, config), [input], expected)
    end
  end

  @tag :f32
  conformance_test "asymmetric float padding" do
    input = Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])

    assert_conforms(
      &Nx.pad(&1, 0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}]),
      [input],
      Nx.tensor(
        [
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
          [[0.0, 0.0, 0.0], [5.0, 6.0, 0.0], [7.0, 8.0, 0.0]],
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        ],
        type: :f32
      )
    )
  end
end

conformance_describe {Nx, :reverse, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named matrix" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([[4, 5, 6], [1, 2, 3]], type: :s32, names: [:x, :y])},
          {[:y], Nx.tensor([[3, 2, 1], [6, 5, 4]], type: :s32, names: [:x, :y])}
        ] do
      assert_conforms(&Nx.reverse(&1, axes: axes), [input], expected)
    end
  end
end
