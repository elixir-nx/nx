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

conformance_describe "take/3 compiled examples", {Nx, :take, 3} do
  conformance_test "2d indices" do
    assert_conforms(
      fn t, idx -> Nx.take(t, idx, axis: 1) end,
      [
        Nx.tensor([[[1, 2], [11, 12]], [[101, 102], [111, 112]]]),
        Nx.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
      ],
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
      ]),
      jit: true
    )
  end
end

conformance_describe "take/2 compiled examples", {Nx, :take, 2} do
  conformance_test "1d indices" do
    assert_conforms(
      fn t, idx -> Nx.take(t, idx) end,
      [Nx.tensor([[1, 2], [3, 4]]), Nx.tensor([1, 0, 1])],
      Nx.tensor([[3, 4], [1, 2], [3, 4]]),
      jit: true
    )

    assert_conforms(
      fn t, idx -> Nx.take(t, idx, axis: 1) end,
      [Nx.tensor([[1, 2], [3, 4]]), Nx.tensor([1, 0, 1])],
      Nx.tensor([[2, 1, 2], [4, 3, 4]]),
      jit: true
    )
  end
end

conformance_describe "put_slice/3 compiled examples", {Nx, :put_slice, 3} do
  conformance_test "works with one dimension" do
    assert_conforms(
      fn t1, t2 -> Nx.put_slice(t1, [2], t2) end,
      [Nx.tensor([0, 1, 2, 3, 4]), Nx.tensor([5, 6])],
      Nx.tensor([0, 1, 5, 6, 4]),
      jit: true
    )
  end

  conformance_test "works with two dimensions" do
    assert_conforms(
      fn t1, t2 -> Nx.put_slice(t1, [1, 2], t2) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]]), Nx.tensor([[7, 8], [9, 10]])],
      Nx.tensor([[1, 7, 8], [4, 9, 10]]),
      jit: true
    )
  end

  conformance_test "works with float types" do
    assert_conforms(
      fn t1, t2 -> Nx.put_slice(t1, [2, 2], t2) end,
      [
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        Nx.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
      ],
      Nx.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]),
      jit: true
    )
  end

  conformance_test "works with mixed types" do
    assert_conforms(
      fn t1, t2 -> Nx.put_slice(t1, [Nx.tensor(0), Nx.tensor(2)], t2) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]]), Nx.tensor([[10.0, 11.0]])],
      Nx.tensor([[1.0, 10.0, 11.0], [4.0, 5.0, 6.0]]),
      jit: true
    )
  end
end

conformance_describe "slice/4 compiled examples", {Nx, :slice, 4} do
  conformance_test "works with stride" do
    t = Nx.iota({900})
    t = Nx.reshape(t, {2, 15, 30})

    assert_conforms(
      fn t -> Nx.slice(t, [1, 4, 10], [1, 1, 10], strides: [1, 2, 3]) end,
      [t],
      Nx.tensor([[[580, 583, 586, 589]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.slice(t, [Nx.tensor(1), Nx.tensor(4), Nx.tensor(10)], [1, 1, 10], strides: [1, 2, 3])
      end,
      [t],
      Nx.tensor([[[580, 583, 586, 589]]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.slice(t, [0, 4, 11], [2, 3, 9], strides: [2, 1, 3]) end,
      [t],
      Nx.tensor([[[131, 134, 137], [161, 164, 167], [191, 194, 197]]]),
      jit: true
    )

    assert_conforms(
      fn t ->
        Nx.slice(t, [Nx.tensor(0), Nx.tensor(4), Nx.tensor(11)], [2, 3, 9], strides: [2, 1, 3])
      end,
      [t],
      Nx.tensor([[[131, 134, 137], [161, 164, 167], [191, 194, 197]]]),
      jit: true
    )
  end
end

conformance_describe "slice/3 compiled examples", {Nx, :slice, 3} do
  conformance_test "works without stride" do
    t = Nx.iota({900})
    t = Nx.reshape(t, {2, 15, 30})

    assert_conforms(
      fn t -> Nx.slice(t, [0, 6, 2], [2, 1, 3]) end,
      [t],
      Nx.tensor([[[182, 183, 184]], [[632, 633, 634]]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.slice(t, [Nx.tensor(0), Nx.tensor(6), Nx.tensor(2)], [2, 1, 3]) end,
      [t],
      Nx.tensor([[[182, 183, 184]], [[632, 633, 634]]]),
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

conformance_describe "pad", {Nx, :pad, 3} do
  conformance_test "with interior padding" do
    assert_conforms(
      fn -> Nx.pad(Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0, [{0, 0, 1}, {0, 0, 1}]) end,
      [],
      Nx.tensor([[1, 0, 2, 0, 3], [0, 0, 0, 0, 0], [4, 0, 5, 0, 6]])
    )

    assert_conforms(
      fn ->
        Nx.pad(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), 2.0, [{-2, 1, 4}, {1, 3, 2}])
      end,
      [],
      Nx.tensor([
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        [2.0, 4.0, 2.0, 2.0, 5.0, 2.0, 2.0, 6.0, 2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
      ])
    )
  end

  @tag :s16
  @tag :u8
  @tag :f8
  @tag :f16
  @tag :bf16
  @tag :f32
  @tag :f64
  conformance_test "with a pad value of a wider type" do
    pad_value = Nx.tensor(0.5, type: :f64)

    for type <- [f: 8, f8_e4m3fn: 8, f: 16, bf: 16, f: 32, f: 64] do
      t = Nx.tensor([1.0, 2.0], type: type)

      assert_conforms(
        fn -> Nx.pad(t, pad_value, [{1, 0, 0}]) end,
        [],
        Nx.tensor([0.5, 1.0, 2.0], type: :f64)
      )
    end

    for kind <- [:s, :u], width <- [2, 4, 8, 16, 32, 64] do
      t = Nx.tensor([0, 1], type: {kind, width})
      assert_conforms(fn -> Nx.pad(t, 0.5, [{1, 0, 0}]) end, [], Nx.tensor([0.5, 0.0, 1.0]))
    end

    t1 = Nx.tensor(1)
    assert_conforms(fn -> Nx.pad(t1, 0.5, []) end, [], Nx.tensor(1.0))

    t2 = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn -> Nx.pad(t2, 0.5, [{1, 0, 0}, {0, 1, 1}]) end,
      [],
      Nx.tensor([
        [0.5, 0.5, 0.5, 0.5],
        [1.0, 0.5, 2.0, 0.5],
        [3.0, 0.5, 4.0, 0.5]
      ])
    )

    t3 = Nx.tensor([1, 2], type: :u8)

    assert_conforms(
      fn -> Nx.pad(t3, -1, [{1, 1, 0}]) end,
      [],
      Nx.tensor([-1, 1, 2, -1], type: :s16)
    )
  end
end

conformance_describe "reverse", {Nx, :reverse, 2} do
  conformance_test "works on all dims" do
    assert_conforms(
      fn -> Nx.reverse(Nx.iota({10})) end,
      [],
      Nx.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    )

    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 4})) end,
      [],
      Nx.tensor([[7, 6, 5, 4], [3, 2, 1, 0]])
    )

    assert_conforms(
      fn -> Nx.reverse(Nx.iota({3, 3, 3})) end,
      [],
      Nx.tensor([
        [[26, 25, 24], [23, 22, 21], [20, 19, 18]],
        [[17, 16, 15], [14, 13, 12], [11, 10, 9]],
        [[8, 7, 6], [5, 4, 3], [2, 1, 0]]
      ])
    )

    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 1, 4, 2})) end,
      [],
      Nx.tensor([
        [[[15, 14], [13, 12], [11, 10], [9, 8]]],
        [[[7, 6], [5, 4], [3, 2], [1, 0]]]
      ])
    )
  end

  conformance_test "works with 1 dim" do
    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 3}), axes: [1]) end,
      [],
      Nx.tensor([[2, 1, 0], [5, 4, 3]])
    )
  end

  conformance_test "works with 2 dims" do
    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 3, 4}), axes: [0, 2]) end,
      [],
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
  end

  conformance_test "works with 3 dims" do
    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 2, 1, 3, 4}), axes: [1, 2, 4]) end,
      [],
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
  end

  @tag :f32
  conformance_test "works across types" do
    assert_conforms(
      fn -> Nx.reverse(Nx.iota({2, 2, 3, 1, 2}, type: {:f, 32}), axes: [1, 2, 4]) end,
      [],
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
      )
    )
  end
end

conformance_describe "put_slice", {Nx, :put_slice, 3} do
  conformance_test "with mixed types and sizes" do
    assert_conforms(
      fn -> Nx.put_slice(Nx.tensor([0.0, 0.0]), [0], Nx.tensor([1])) end,
      [],
      Nx.tensor([1.0, 0.0])
    )
  end
end

conformance_describe "access", {Nx, :slice, 3} do
  conformance_test "supports an empty list" do
    tensor = Nx.tensor([1, 2, 3])
    assert_conforms(fn -> tensor[[]] end, [], tensor)
  end

  conformance_test "supports an dynamic tensor" do
    tensor = Nx.tensor([1, 2, 3], names: [:row])
    assert_conforms(fn -> tensor[Nx.tensor(1)] end, [], Nx.tensor(2))
    assert_conforms(fn -> tensor[[Nx.tensor(1)]] end, [], Nx.tensor(2))
    assert_conforms(fn -> tensor[row: Nx.tensor(1)] end, [], Nx.tensor(2))
    assert_conforms(fn -> tensor[Nx.tensor(-1)] end, [], Nx.tensor(1))
  end
end

conformance_describe "indexed_add", {Nx, :indexed_add, 3} do
  @tag :c64
  conformance_test "complex regression" do
    # BinaryBackend used to break on Enum.sum over a complex-valued list
    assert_conforms(
      fn ->
        Nx.indexed_add(
          Nx.broadcast(0, {2}),
          Nx.tensor([[1], [0]]),
          Nx.tensor([Complex.new(2), 1])
        )
      end,
      [],
      Nx.tensor([1, 2], type: {:c, 64})
    )
  end

  conformance_test "vectorized target and non-vectorized index" do
    t = Nx.tensor([[0, 1, 2], [3, 4, 5]]) |> Nx.vectorize(x: 2)
    index = Nx.tensor([[0], [1], [1], [0]])
    updates = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn -> Nx.indexed_add(t, index, updates) end,
      [],
      Nx.tensor([
        [5, 6, 2],
        [8, 9, 5]
      ])
      |> Nx.vectorize(x: 2)
    )
  end

  conformance_test "non-vectorized target and vectorized index+updates" do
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

    assert_conforms(
      fn -> Nx.indexed_add(t, index, updates) end,
      [],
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
  end
end

conformance_describe "indexed_put", {Nx, :indexed_put, 3} do
  @tag :c64
  conformance_test "complex regression" do
    # BinaryBackend used to break on Enum.sum over a complex-valued list
    assert_conforms(
      fn ->
        Nx.indexed_put(
          Nx.broadcast(0, {2}),
          Nx.tensor([[1], [0]]),
          Nx.tensor([Complex.new(2), 1])
        )
      end,
      [],
      Nx.tensor([1, 2], type: {:c, 64})
    )
  end
end

conformance_describe "reverse/2", {Nx, :reverse, 2} do
  conformance_test "does nothing when tensor is scalar" do
    t = Nx.tensor(1)
    assert_conforms(fn -> Nx.reverse(t) end, [], t)
  end
end

conformance_describe "take", {Nx, :take, 3} do
  conformance_test "accepts scalar and number as index" do
    assert_conforms(fn -> Nx.take(Nx.iota({4}), 2) end, [], Nx.tensor(2))
    assert_conforms(fn -> Nx.take(Nx.iota({4}), Nx.tensor(2)) end, [], Nx.tensor(2))

    assert_conforms(
      fn -> Nx.take(Nx.iota({4}), Nx.tensor([0, 2])) end,
      [],
      Nx.tensor([0, 2])
    )
  end
end

conformance_describe "take_diagonal/2", {Nx, :take_diagonal, 2} do
  conformance_test "extracts valid diagonal given no offset" do
    diag =
      {3, 3}
      |> Nx.iota()
      |> Nx.take_diagonal()

    assert_conforms(fn -> diag end, [], Nx.tensor([0, 4, 8]))
  end

  conformance_test "extracts valid diagonal when breadth is greater than length" do
    diag =
      {3, 4}
      |> Nx.iota()
      |> Nx.take_diagonal()

    assert_conforms(fn -> diag end, [], Nx.tensor([0, 5, 10]))
  end

  conformance_test "extracts valid diagonal when length is greater than breadth" do
    diag =
      {4, 3}
      |> Nx.iota()
      |> Nx.take_diagonal()

    assert_conforms(fn -> diag end, [], Nx.tensor([0, 4, 8]))
  end

  conformance_test "extracts valid diagonal given positive offset" do
    diag =
      {3, 3}
      |> Nx.iota()
      |> Nx.take_diagonal(offset: 1)

    assert_conforms(fn -> diag end, [], Nx.tensor([1, 5]))
  end

  conformance_test "extracts valid diagonal given negative offset" do
    diag =
      {3, 3}
      |> Nx.iota()
      |> Nx.take_diagonal(offset: -1)

    assert_conforms(fn -> diag end, [], Nx.tensor([3, 7]))
  end

  conformance_test "extracts valid diagonal given batched matrices" do
    diag =
      {2, 3, 3}
      |> Nx.iota()
      |> Nx.take_diagonal()

    assert_conforms(fn -> diag end, [], Nx.tensor([[0, 4, 8], [9, 13, 17]]))
  end
end

conformance_describe "make_diagonal/2", {Nx, :make_diagonal, 2} do
  conformance_test "constructs valid diagonal given no offset" do
    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> Nx.make_diagonal()

    assert_conforms(fn -> diag end, [], Nx.tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3]]))
  end

  conformance_test "constructs valid diagonal given positive offset" do
    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> Nx.make_diagonal(offset: 1)

    assert_conforms(
      fn -> diag end,
      [],
      Nx.tensor([[0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3], [0, 0, 0, 0]])
    )
  end

  conformance_test "constructs valid diagonal given negative offset" do
    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> Nx.make_diagonal(offset: -1)

    assert_conforms(
      fn -> diag end,
      [],
      Nx.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]])
    )
  end
end

conformance_describe "put_diagonal/2", {Nx, :put_diagonal, 2} do
  conformance_test "puts valid diagonal given no offset" do
    target = Nx.iota({3, 3})

    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> then(&Nx.put_diagonal(target, &1))

    assert_conforms(fn -> diag end, [], Nx.tensor([[1, 1, 2], [3, 2, 5], [6, 7, 3]]))
  end

  conformance_test "puts valid diagonal given positive offset" do
    target = Nx.broadcast(0, {4, 4})

    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> then(&Nx.put_diagonal(target, &1, offset: 1))

    assert_conforms(
      fn -> diag end,
      [],
      Nx.tensor([[0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3], [0, 0, 0, 0]])
    )
  end

  conformance_test "puts valid diagonal given negative offset" do
    target = Nx.broadcast(0, {4, 4})

    diag =
      [1, 2, 3]
      |> Nx.tensor()
      |> then(&Nx.put_diagonal(target, &1, offset: -1))

    assert_conforms(
      fn -> diag end,
      [],
      Nx.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]])
    )
  end
end

conformance_describe "indexed_add/3", {Nx, :indexed_add, 3} do
  conformance_test "works with all integer types in indices" do
    for kind <- [:u, :s], width <- [2, 4, 8, 16, 32, 64] do
      indices = Nx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], type: {kind, width})

      assert_conforms(
        fn -> Nx.add(Nx.iota({2, 2}), 1) end,
        [],
        Nx.indexed_add(Nx.broadcast(0, {2, 2}), indices, Nx.tensor([1, 2, 3, 4]))
      )
    end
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
