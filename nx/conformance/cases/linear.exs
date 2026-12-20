conformance_describe "dot/6 compiled examples", {Nx, :dot, 6} do
  conformance_test "computes a batched dot product" do
    assert_conforms(
      fn t1, t2 -> Nx.dot(t1, [1], [0], t2, [1], [0]) end,
      [Nx.iota({3, 2, 3}, type: {:f, 32}), Nx.iota({3, 2, 2}, type: {:f, 32})],
      Nx.tensor([
        [[6.0, 9.0], [8.0, 13.0], [10.0, 17.0]],
        [[78.0, 93.0], [88.0, 105.0], [98.0, 117.0]],
        [[246.0, 273.0], [264.0, 293.0], [282.0, 313.0]]
      ]),
      jit: true
    )
  end

  conformance_test "computes a general dot product" do
    assert_conforms(
      fn t1, t2 -> Nx.dot(t1, [0, 1], [], t2, [1, 2], []) end,
      [Nx.iota({4, 5, 2}, type: {:f, 32}), Nx.iota({2, 4, 5}, type: {:f, 32})],
      Nx.tensor([[4940.0, 12540.0], [5130.0, 13130.0]]),
      jit: true
    )
  end
end

conformance_describe "dot/2 compiled examples", {Nx, :dot, 2} do
  conformance_test "computes the dot product of scalars" do
    assert_conforms(fn a, b -> Nx.dot(a, b) end, [Nx.tensor(2), Nx.tensor(2)], Nx.tensor(4),
      jit: true
    )

    assert_conforms(fn a, b -> Nx.dot(a, b) end, [Nx.tensor(2.0), Nx.tensor(2.0)], Nx.tensor(4.0),
      jit: true
    )

    assert_conforms(fn a, b -> Nx.dot(a, b) end, [Nx.tensor(-2.0), Nx.tensor(-2)], Nx.tensor(4.0),
      jit: true
    )
  end

  conformance_test "computes the dot product of vectors" do
    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [Nx.tensor([1, 2, 3], type: {:s, 32}), Nx.tensor([4, 5, 6], type: {:s, 32})],
      Nx.tensor(32, type: {:s, 32}),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32}), Nx.tensor([4, 5, 6])],
      Nx.tensor(32.0),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor([4.0, 5.0, 6.0])],
      Nx.tensor(32.0),
      jit: true
    )
  end

  conformance_test "computes the dot product of matrices" do
    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [
        Nx.tensor([[1, 2, 3], [4, 5, 6]], type: {:s, 32}),
        Nx.tensor([[7, 8], [9, 10], [11, 12]], type: {:s, 32})
      ],
      Nx.tensor([[58, 64], [139, 154]], type: {:s, 32}),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        Nx.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
      ],
      Nx.tensor([[58.0, 64.0], [139.0, 154.0]]),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), Nx.tensor([[7, 8], [9, 10], [11, 12]])],
      Nx.tensor([[58.0, 64.0], [139.0, 154.0]]),
      jit: true
    )
  end

  conformance_test "computes the dot product of tensors" do
    assert_conforms(
      fn a, b -> Nx.dot(a, b) end,
      [
        Nx.tensor(
          [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
          type: {:s, 32}
        ),
        Nx.tensor(
          [[[1, 2, 3], [3, 4, 5], [5, 6, 7]]],
          type: {:s, 32}
        )
      ],
      Nx.tensor(
        [
          [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]],
          [[[22, 28, 34]], [[49, 64, 79]], [[76, 100, 124]]]
        ],
        type: {:s, 32}
      ),
      jit: true
    )
  end
end

conformance_describe {Nx, :dot, 2} do
  @tag :f32
  conformance_test "float scalars" do
    assert_conforms(
      &Nx.dot/2,
      [Nx.tensor(-2.0), Nx.tensor(5.0)],
      Nx.tensor(-10.0, type: :f32)
    )
  end

  @tag :f32
  conformance_test "integer and float scalars" do
    assert_conforms(&Nx.dot/2, [Nx.tensor(2), Nx.tensor(2.0)], Nx.tensor(4.0, type: :f32))
  end

  @tag :f32
  conformance_test "float vectors" do
    left = Nx.tensor([2.0, 4.0, 3.0, 5.0])
    right = Nx.tensor([1.0, 2.0, 3.0, 4.0])
    assert_conforms(&Nx.dot/2, [left, right], Nx.tensor(39.0, type: :f32))
  end

  @tag :f32
  conformance_test "float and integer vectors" do
    assert_conforms(
      &Nx.dot/2,
      [Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor([1, 2, 3])],
      Nx.tensor(14.0, type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "named float matrices" do
    left = Nx.tensor([[10.0, 13.0, 14.0, 15.0], [59.0, 20.0, 10.0, 30.0]], names: [:i, :j])
    right = Nx.tensor([[2.0, 4.0], [5.0, 1.0], [6.0, 8.0], [9.0, 10.0]], names: [:x, :y])

    assert_conforms(
      &Nx.dot/2,
      [left, right],
      Nx.tensor([[304.0, 315.0], [548.0, 636.0]], type: :f32, names: [:i, :y])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "named integer and float matrices" do
    left = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:i, :j])
    right = Nx.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], names: [:x, :y])

    assert_conforms(
      &Nx.dot/2,
      [left, right],
      Nx.tensor([[58.0, 64.0], [139.0, 154.0]], type: :f32, names: [:i, :y])
    )
  end
end

conformance_describe {Nx, :dot, 6} do
  @tag :s32
  @tag :named_axes
  conformance_test "contracts the last left axis with either right axis" do
    left = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
    right = Nx.tensor([[10, 20], [30, 40]], names: [:height, :width])

    for {axis, expected} <- [
          {0, Nx.tensor([[70, 100], [150, 220]], type: :s32, names: [:x, :width])},
          {1, Nx.tensor([[50, 110], [110, 250]], type: :s32, names: [:x, :height])}
        ] do
      assert_conforms(&Nx.dot(&1, [1], [], &2, [axis], []), [left, right], expected)
    end
  end
end

conformance_describe {Nx.LinAlg, :norm, 2} do
  @tag :s32
  conformance_test "negative infinity norm of a vector" do
    assert_conforms(
      &Nx.LinAlg.norm(&1, ord: :neg_inf),
      [Nx.tensor([3, -4])],
      Nx.tensor(3.0, type: :f32)
    )
  end

  @tag :s32
  conformance_test "minimum column sum" do
    input = Nx.tensor([[3, -1], [2, -4]])
    assert_conforms(&Nx.LinAlg.norm(&1, ord: -1), [input], Nx.tensor(5.0, type: :f32))
  end

  @tag :s32
  conformance_test "minimum row sum" do
    input = Nx.tensor([[3, -2], [2, -4]])
    assert_conforms(&Nx.LinAlg.norm(&1, ord: :neg_inf), [input], Nx.tensor(5.0, type: :f32))
  end

  @tag :s32
  conformance_test "explicit Frobenius norm" do
    input = Nx.tensor([[3, 0], [0, -4]])

    assert_conforms(
      &Nx.LinAlg.norm(&1, ord: :frobenius),
      [input],
      Nx.tensor(5.0, type: :f32)
    )
  end
end
