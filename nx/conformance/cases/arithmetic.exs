conformance_describe "clip/3 compiled examples", {Nx, :clip, 3} do
  conformance_test "works with both set" do
    assert_conforms(
      fn value -> Nx.clip(value, 2, 4) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]])],
      Nx.tensor([[2, 2, 3], [4, 4, 4]]),
      jit: true
    )
  end

  conformance_test "works with mxied types" do
    assert_conforms(
      fn value -> Nx.clip(value, 2.0, 3) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]])],
      Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]]),
      jit: true
    )
  end

  conformance_test "works with tensor min/max" do
    assert_conforms(
      fn value -> Nx.clip(value, Nx.tensor(2.0), Nx.max(1.0, 3.0)) end,
      [Nx.tensor([[1, 2, 3], [4, 5, 6]])],
      Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]]),
      jit: true
    )
  end

  conformance_test "works with floating point" do
    assert_conforms(
      fn value -> Nx.clip(value, 2, 4) end,
      [Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])],
      Nx.tensor([[2.0, 2.0, 3.0], [4.0, 4.0, 4.0]]),
      jit: true
    )
  end
end

conformance_describe "logical_not/1 compiled examples", {Nx, :logical_not, 1} do
  @tag :u8
  conformance_test "not" do
    assert_conforms(
      fn a -> Nx.logical_not(a) end,
      [Nx.tensor([-2, -1, 0, 1, 2])],
      Nx.tensor([0, 0, 1, 0, 0], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "logical_xor/2 compiled examples", {Nx, :logical_xor, 2} do
  @tag :u8
  conformance_test "xor" do
    assert_conforms(
      fn a, b -> Nx.logical_xor(a, b) end,
      [Nx.tensor([-1, 0, 1]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        type: {:u, 8}
      ),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.logical_xor(a, b) end,
      [Nx.tensor([-1.0, 0.0, 1.0]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        type: {:u, 8}
      ),
      jit: true
    )
  end
end

conformance_describe "logical_or/2 compiled examples", {Nx, :logical_or, 2} do
  @tag :u8
  conformance_test "or" do
    assert_conforms(
      fn a, b -> Nx.logical_or(a, b) end,
      [Nx.tensor([-1, 0, 1]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        type: {:u, 8}
      ),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.logical_or(a, b) end,
      [Nx.tensor([-1.0, 0.0, 1.0]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        type: {:u, 8}
      ),
      jit: true
    )
  end
end

conformance_describe "logical_and/2 compiled examples", {Nx, :logical_and, 2} do
  @tag :u8
  conformance_test "and" do
    assert_conforms(
      fn a, b -> Nx.logical_and(a, b) end,
      [Nx.tensor([-1, 0, 1]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[1, 0, 1], [0, 0, 0], [1, 0, 1]],
        type: {:u, 8}
      ),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.logical_and(a, b) end,
      [Nx.tensor([-1.0, 0.0, 1.0]), Nx.tensor([[-1], [0], [1]])],
      Nx.tensor(
        [[1, 0, 1], [0, 0, 0], [1, 0, 1]],
        type: {:u, 8}
      ),
      jit: true
    )
  end
end

conformance_describe "greater_equal/2 compiled examples", {Nx, :greater_equal, 2} do
  @tag :u8
  conformance_test "compares scalars" do
    assert_conforms(
      fn a, b -> Nx.greater_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(0, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.greater_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([1, 0, 0], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with mixed types" do
    assert_conforms(
      fn a, b -> Nx.greater_equal(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([1, 1, 1], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "less_equal/2 compiled examples", {Nx, :less_equal, 2} do
  @tag :u8
  conformance_test "compares scalars" do
    assert_conforms(
      fn a, b -> Nx.less_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.less_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([1, 1, 1], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with mixed types" do
    assert_conforms(
      fn a, b -> Nx.less_equal(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([1, 1, 1], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "greater/2 compiled examples", {Nx, :greater, 2} do
  @tag :u8
  conformance_test "compares scalars" do
    assert_conforms(
      fn a, b -> Nx.greater(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(0, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.greater(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([0, 0, 0], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with mixed types" do
    assert_conforms(
      fn a, b -> Nx.greater(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([0, 0, 0], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "less/2 compiled examples", {Nx, :less, 2} do
  @tag :u8
  conformance_test "compares scalars" do
    assert_conforms(
      fn a, b -> Nx.less(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.less(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([0, 1, 1], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "compares with mixed types" do
    assert_conforms(
      fn a, b -> Nx.less(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([0, 0, 0], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "not_equal/2 compiled examples", {Nx, :not_equal, 2} do
  @tag :u8
  conformance_test "computes equality of scalars" do
    assert_conforms(
      fn a, b -> Nx.not_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes equality with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.not_equal(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([0, 1, 1], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes equality with mixed types" do
    assert_conforms(
      fn a, b -> Nx.not_equal(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([0, 0, 0], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "equal/2 compiled examples", {Nx, :equal, 2} do
  @tag :u8
  conformance_test "computes equality of scalars" do
    assert_conforms(
      fn a, b -> Nx.equal(a, b) end,
      [Nx.tensor(1), Nx.tensor(2)],
      Nx.tensor(0, type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes equality with broadcasting" do
    assert_conforms(
      fn a, b -> Nx.equal(a, b) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3])],
      Nx.tensor([1, 0, 0], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes equality with mixed types" do
    assert_conforms(
      fn a, b -> Nx.equal(a, b) end,
      [Nx.tensor([1, 2, 3]), Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([1, 1, 1], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes successive comparisons" do
    assert_conforms(
      fn y_true, y_pred ->
        y_pred
        |> Nx.equal(y_pred)
        |> Nx.equal(y_true)
      end,
      [Nx.tensor(1), Nx.tensor(1)],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "add/2 compiled examples", {Nx, :add, 2} do
  conformance_test "same shape and type" do
    assert_conforms(fn a, b -> Nx.add(a, b) end, [1.0, 2.0], Nx.tensor(3.0), jit: true)
    assert_conforms(fn a, b -> Nx.add(a, b) end, [1, 2], Nx.tensor(3), jit: true)

    assert_conforms(
      fn a, b -> Nx.add(a, b) end,
      [Nx.tensor([1, 2]), Nx.tensor([3, 4])],
      Nx.tensor([4, 6]),
      jit: true
    )

    assert_conforms(
      fn a, b -> Nx.add(a, b) end,
      [Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0])],
      Nx.tensor([4.0, 6.0]),
      jit: true
    )
  end
end

conformance_describe "add/2 complex input", {Nx, :add, 2} do
  @tag :c64
  conformance_test "complex scalars" do
    assert_conforms(
      fn -> Nx.add(Nx.tensor(Complex.new(2, 3)), Nx.tensor(Complex.new(-2, 7))) end,
      [],
      Nx.tensor(Complex.new(0.0, 10.0), type: :c64)
    )
  end
end

conformance_describe "subtract/2 complex input", {Nx, :subtract, 2} do
  @tag :c64
  conformance_test "complex scalars" do
    assert_conforms(
      fn -> Nx.subtract(Nx.tensor(Complex.new(2, 3)), Nx.tensor(Complex.new(-2, 7))) end,
      [],
      Nx.tensor(Complex.new(4.0, -4.0), type: :c64)
    )
  end
end

conformance_describe "multiply/2 complex input", {Nx, :multiply, 2} do
  @tag :c64
  conformance_test "complex scalars" do
    assert_conforms(
      fn -> Nx.multiply(Nx.tensor(Complex.new(2, 3)), Nx.tensor(Complex.new(-2, 7))) end,
      [],
      Nx.tensor(Complex.new(-25.0, 8.0), type: :c64)
    )
  end
end

conformance_describe "pow/2 complex input", {Nx, :pow, 2} do
  @tag :c64
  conformance_test "complex scalars" do
    assert_conforms(
      fn -> Nx.pow(Nx.tensor(Complex.new(2, 3)), Nx.tensor(Complex.new(-2, 7))) end,
      [],
      Nx.tensor(Complex.new(5.903697e-5, 5.2679257e-5), type: :c64)
    )
  end
end

conformance_describe "divide/2 complex input", {Nx, :divide, 2} do
  @tag :c64
  conformance_test "complex scalars" do
    assert_conforms(
      fn -> Nx.divide(Nx.tensor(Complex.new(2, 3)), Nx.tensor(Complex.new(-2, 7))) end,
      [],
      Nx.tensor(Complex.new(0.3207547, -0.3773585), type: :c64)
    )
  end
end

conformance_describe "clip/3", {Nx, :clip, 3} do
  conformance_test "works with infinities" do
    t = Nx.tensor([1.0, 2.0, 3.0])

    assert_conforms(
      fn -> t end,
      [],
      Nx.clip(t, Nx.Constants.neg_infinity(), Nx.Constants.infinity())
    )
  end

  conformance_test "propagates NaN from any argument" do
    nan = Nx.Constants.nan()

    assert_conforms(
      fn -> Nx.clip(Nx.tensor([:nan, 1.0, 5.0]), 0.0, 2.0) end,
      [],
      Nx.tensor([:nan, 1.0, 2.0])
    )

    assert_conforms(fn -> Nx.clip(Nx.tensor(1.0), nan, 2.0) end, [], nan)
    assert_conforms(fn -> Nx.clip(Nx.tensor(1.0), 0.0, nan) end, [], nan)
  end
end

conformance_describe {Nx, :add, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "scalar on the left" do
    assert_conforms(
      &Nx.add(1, &1),
      [Nx.tensor([1, 2, 3], names: [:data])],
      Nx.tensor([2, 3, 4], type: :s32, names: [:data])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "float vector and integer scalar" do
    input = Nx.tensor([1.0, 2.0, 3.0], type: :f32, names: [:data])

    assert_conforms(
      &Nx.add(&1, 1),
      [input],
      Nx.tensor([2.0, 3.0, 4.0], type: :f32, names: [:data])
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "broadcasts a row over a column" do
    left = Nx.tensor([[10, 20]], names: [:x, nil])
    right = Nx.tensor([[1], [2]], names: [nil, :y])

    assert_conforms(
      &Nx.add/2,
      [left, right],
      Nx.tensor([[11, 21], [12, 22]], type: :s32, names: [:x, :y])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "broadcasts across distinct vectorized axes" do
    left = Nx.tensor([[1, 2], [3, 4]]) |> Nx.vectorize(:x)
    right = Nx.tensor([10, 20, 30]) |> Nx.vectorize(:y)

    assert_conforms(
      &Nx.add/2,
      [left, right],
      Nx.tensor([[[11, 12], [21, 22], [31, 32]], [[13, 14], [23, 24], [33, 34]]],
        type: :s32
      )
      |> Nx.vectorize(:x)
      |> Nx.vectorize(:y)
    )
  end
end

conformance_describe "add/2 examples", {Nx, :add, 2} do
  conformance_test "Nx.add(Nx.tensor([1, 2, 3], names: [:data]), 1.0)" do
    assert_conforms(
      fn ->
        Nx.add(Nx.tensor([1, 2, 3], names: [:data]), 1.0)
      end,
      [],
      Nx.tensor([2.0, 3.0, 4.0], type: :f32, names: [:data])
    )
  end

  @tag :s16
  @tag :u8
  conformance_test "Nx.add(Nx.tensor([0, 1, 2], type: :u8, names: [:data]), -1)" do
    assert_conforms(
      fn ->
        Nx.add(Nx.tensor([0, 1, 2], type: :u8, names: [:data]), -1)
      end,
      [],
      Nx.tensor([-1, 0, 1], type: :s16, names: [:data])
    )
  end
end

conformance_describe "bitwise_and/2 examples", {Nx, :bitwise_and, 2} do
  conformance_test "Nx.bitwise_and(Nx.tensor([0, 1, 2], names: [:data]), 1)" do
    assert_conforms(
      fn ->
        Nx.bitwise_and(Nx.tensor([0, 1, 2], names: [:data]), 1)
      end,
      [],
      Nx.tensor([0, 1, 0], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_and(Nx.tensor([0, -1, -2], names: [:data]), -1)" do
    assert_conforms(
      fn ->
        Nx.bitwise_and(Nx.tensor([0, -1, -2], names: [:data]), -1)
      end,
      [],
      Nx.tensor([0, -1, -2], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_and(Nx.tensor([0, 0, 1, 1], names: [:data]), Nx.tensor([0, 1, 0, 1]))" do
    assert_conforms(
      fn ->
        Nx.bitwise_and(Nx.tensor([0, 0, 1, 1], names: [:data]), Nx.tensor([0, 1, 0, 1]))
      end,
      [],
      Nx.tensor([0, 0, 0, 1], type: :s32, names: [:data])
    )
  end
end

conformance_describe "bitwise_or/2 examples", {Nx, :bitwise_or, 2} do
  conformance_test "Nx.bitwise_or(Nx.tensor([0, 1, 2], names: [:data]), 1)" do
    assert_conforms(
      fn ->
        Nx.bitwise_or(Nx.tensor([0, 1, 2], names: [:data]), 1)
      end,
      [],
      Nx.tensor([1, 1, 3], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_or(Nx.tensor([0, -1, -2], names: [:data]), -1)" do
    assert_conforms(
      fn ->
        Nx.bitwise_or(Nx.tensor([0, -1, -2], names: [:data]), -1)
      end,
      [],
      Nx.tensor([-1, -1, -1], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_or(Nx.tensor([0, 0, 1, 1], names: [:data]), Nx.tensor([0, 1, 0, 1]..." do
    assert_conforms(
      fn ->
        Nx.bitwise_or(
          Nx.tensor([0, 0, 1, 1], names: [:data]),
          Nx.tensor([0, 1, 0, 1], names: [:data])
        )
      end,
      [],
      Nx.tensor([0, 1, 1, 1], type: :s32, names: [:data])
    )
  end
end

conformance_describe "bitwise_xor/2 examples", {Nx, :bitwise_xor, 2} do
  conformance_test "Nx.bitwise_xor(Nx.tensor([1, 2, 3], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.bitwise_xor(Nx.tensor([1, 2, 3], names: [:data]), 2)
      end,
      [],
      Nx.tensor([3, 0, 1], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_xor(Nx.tensor([-1, -2, -3], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.bitwise_xor(Nx.tensor([-1, -2, -3], names: [:data]), 2)
      end,
      [],
      Nx.tensor([-3, -4, -1], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.bitwise_xor(Nx.tensor([0, 0, 1, 1]), Nx.tensor([0, 1, 0, 1], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.bitwise_xor(Nx.tensor([0, 0, 1, 1]), Nx.tensor([0, 1, 0, 1], names: [:data]))
      end,
      [],
      Nx.tensor([0, 1, 1, 0], type: :s32, names: [:data])
    )
  end
end

conformance_describe "clip/3 examples", {Nx, :clip, 3} do
  conformance_test "Nx.clip(t, 2, 4)" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

    assert_conforms(
      fn ->
        Nx.clip(t, 2, 4)
      end,
      [],
      Nx.tensor([[2, 2, 3], [4, 4, 4]], type: :s32, names: [:x, :y])
    )
  end

  conformance_test "Nx.clip(t, 2.0, 3)" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

    assert_conforms(
      fn ->
        Nx.clip(t, 2.0, 3)
      end,
      [],
      Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]], type: :f32, names: [:x, :y])
    )
  end

  conformance_test "Nx.clip(t, Nx.tensor(2.0), Nx.max(1.0, 3.0))" do
    t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

    assert_conforms(
      fn ->
        Nx.clip(t, Nx.tensor(2.0), Nx.max(1.0, 3.0))
      end,
      [],
      Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]], type: :f32, names: [:x, :y])
    )
  end

  @tag :f32
  conformance_test "Nx.clip(t, 1, 4)" do
    t =
      Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], type: :f32, names: [nil, :y])
      |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.clip(t, 1, 4)
      end,
      [],
      Nx.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]], type: :f32, names: [:x, :y])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "divide/2 examples", {Nx, :divide, 2} do
  conformance_test "Nx.divide(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.divide(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))
      end,
      [],
      Nx.tensor([1.0, 0.5, 0.33333334], type: :f32, names: [:data])
    )
  end
end

conformance_describe "equal/2 examples", {Nx, :equal, 2} do
  @tag :u8
  conformance_test "Nx.equal(left, right)" do
    left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, nil])
    right = Nx.tensor([1, 2, 3])

    assert_conforms(
      fn ->
        Nx.equal(left, right)
      end,
      [],
      Nx.tensor([[1, 1, 1], [0, 0, 0]], type: :u8, names: [:x, nil])
    )
  end
end

conformance_describe "greater/2 examples", {Nx, :greater, 2} do
  @tag :u8
  conformance_test "Nx.greater(left, right)" do
    left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])
    right = Nx.tensor([1, 2, 3])

    assert_conforms(
      fn ->
        Nx.greater(left, right)
      end,
      [],
      Nx.tensor([[0, 0, 0], [1, 1, 1]], type: :u8, names: [:x, :y])
    )
  end
end

conformance_describe "greater_equal/2 examples", {Nx, :greater_equal, 2} do
  @tag :u8
  conformance_test "Nx.greater_equal(left, right)" do
    left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])
    right = Nx.tensor([1, 2, 3])

    assert_conforms(
      fn ->
        Nx.greater_equal(left, right)
      end,
      [],
      Nx.tensor([[1, 1, 1], [1, 1, 1]], type: :u8, names: [:x, :y])
    )
  end
end

conformance_describe "left_shift/2 examples", {Nx, :left_shift, 2} do
  conformance_test "Nx.left_shift(Nx.tensor([1, 2, 3], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.left_shift(Nx.tensor([1, 2, 3], names: [:data]), 2)
      end,
      [],
      Nx.tensor([4, 8, 12], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.left_shift(left, right)" do
    left = Nx.tensor([1, 1, -1, -1], names: [:data])
    right = Nx.tensor([1, 2, 3, 4], names: [:data])

    assert_conforms(
      fn ->
        Nx.left_shift(left, right)
      end,
      [],
      Nx.tensor([2, 4, -8, -16], type: :s32, names: [:data])
    )
  end
end

conformance_describe "less/2 examples", {Nx, :less, 2} do
  @tag :u8
  conformance_test "Nx.less(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 2.0, 1.0]], names: [:x, :y]), Nx.te..." do
    assert_conforms(
      fn ->
        Nx.less(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 2.0, 1.0]], names: [:x, :y]),
          Nx.tensor([1, 2, 3])
        )
      end,
      [],
      Nx.tensor([[0, 0, 0], [0, 0, 1]], type: :u8, names: [:x, :y])
    )
  end
end

conformance_describe "less_equal/2 examples", {Nx, :less_equal, 2} do
  @tag :u8
  conformance_test "Nx.less_equal(left, right)" do
    left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    right = Nx.tensor([1, 2, 3], names: [:y])

    assert_conforms(
      fn ->
        Nx.less_equal(left, right)
      end,
      [],
      Nx.tensor([[1, 1, 1], [0, 0, 0]], type: :u8, names: [nil, :y])
    )
  end
end

conformance_describe "pow/2 examples", {Nx, :pow, 2} do
  conformance_test "Nx.pow(Nx.tensor([1, 2, 3], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.pow(Nx.tensor([1, 2, 3], names: [:data]), 2)
      end,
      [],
      Nx.tensor([1, 4, 9], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.pow(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.pow(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))
      end,
      [],
      Nx.tensor([2.0, 4.0, 8.0], type: :f32, names: [:data])
    )
  end

  conformance_test "Nx.pow(Nx.tensor([[2], [3]], names: [:x, nil]), Nx.tensor([[4, 5]], names: [n..." do
    assert_conforms(
      fn ->
        Nx.pow(
          Nx.tensor([[2], [3]], names: [:x, nil]),
          Nx.tensor([[4, 5]], names: [nil, :y])
        )
      end,
      [],
      Nx.tensor([[16, 32], [81, 243]], type: :s32, names: [:x, :y])
    )
  end
end

conformance_describe "quotient/2 examples", {Nx, :quotient, 2} do
  conformance_test "Nx.quotient(Nx.tensor([2, 4, 5], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.quotient(Nx.tensor([2, 4, 5], names: [:data]), 2)
      end,
      [],
      Nx.tensor([1, 2, 2], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.quotient(10, Nx.tensor([1, 2, 3], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.quotient(10, Nx.tensor([1, 2, 3], names: [:data]))
      end,
      [],
      Nx.tensor([10, 5, 3], type: :s32, names: [:data])
    )
  end

  @tag :u32
  @tag :u8
  conformance_test "Nx.quotient(left, right)" do
    left = Nx.tensor([[10, 20]], type: :u8, names: [:x, :y])
    right = Nx.tensor([[1], [2]], type: :u32)

    assert_conforms(
      fn ->
        Nx.quotient(left, right)
      end,
      [],
      Nx.tensor([[10, 20], [5, 10]], type: :u32, names: [:x, :y])
    )
  end
end

conformance_describe "remainder/2 examples", {Nx, :remainder, 2} do
  conformance_test "Nx.remainder(Nx.tensor([1, 2, 3], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.remainder(Nx.tensor([1, 2, 3], names: [:data]), 2)
      end,
      [],
      Nx.tensor([1, 0, 1], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.remainder(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.remainder(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))
      end,
      [],
      Nx.tensor([0.0, 0.0, 2.0], type: :f32, names: [:data])
    )
  end

  conformance_test "Nx.remainder(left, right)" do
    left = Nx.tensor([[10], [20]], names: [:x, :y])
    right = Nx.tensor([[3, 4]], names: [nil, :y])

    assert_conforms(
      fn ->
        Nx.remainder(left, right)
      end,
      [],
      Nx.tensor([[1, 2], [2, 0]], type: :s32, names: [:x, :y])
    )
  end

  @tag :s16
  @tag :u8
  @tag :s8
  conformance_test "Nx.remainder(left, right) (2)" do
    left = Nx.tensor(-11, type: :s8)
    right = Nx.tensor(10, type: :u8)

    assert_conforms(
      fn ->
        Nx.remainder(left, right)
      end,
      [],
      Nx.tensor(-1, type: :s16)
    )
  end

  @tag :s16
  @tag :u8
  @tag :s8
  conformance_test "Nx.remainder(Nx.add(left, Nx.tensor(20, type: :s8)), right)" do
    left = Nx.tensor(-11, type: :s8)
    right = Nx.tensor(10, type: :u8)

    assert_conforms(
      fn ->
        Nx.remainder(Nx.add(left, Nx.tensor(20, type: :s8)), right)
      end,
      [],
      Nx.tensor(9, type: :s16)
    )
  end

  @tag :u8
  conformance_test "Nx.remainder(positive_left, right)" do
    right = Nx.tensor(10, type: :u8)
    positive_left = Nx.tensor(9, type: :u8)

    assert_conforms(
      fn ->
        Nx.remainder(positive_left, right)
      end,
      [],
      Nx.tensor(9, type: :u8)
    )
  end

  @tag :u8
  conformance_test "Nx.remainder(Nx.add(positive_left, Nx.tensor(20, type: :u8)), right)" do
    right = Nx.tensor(10, type: :u8)
    positive_left = Nx.tensor(9, type: :u8)

    assert_conforms(
      fn ->
        Nx.remainder(Nx.add(positive_left, Nx.tensor(20, type: :u8)), right)
      end,
      [],
      Nx.tensor(9, type: :u8)
    )
  end
end

conformance_describe "right_shift/2 examples", {Nx, :right_shift, 2} do
  conformance_test "Nx.right_shift(Nx.tensor([2, 4, 8], names: [:data]), 2)" do
    assert_conforms(
      fn ->
        Nx.right_shift(Nx.tensor([2, 4, 8], names: [:data]), 2)
      end,
      [],
      Nx.tensor([0, 1, 2], type: :s32, names: [:data])
    )
  end

  conformance_test "Nx.right_shift(left, right)" do
    left = Nx.tensor([16, 32, -64, -128], names: [:data])
    right = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn ->
        Nx.right_shift(left, right)
      end,
      [],
      Nx.tensor([8, 8, -8, -8], type: :s32, names: [:data])
    )
  end
end

conformance_describe "subtract/2 examples", {Nx, :subtract, 2} do
  conformance_test "Nx.subtract(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))" do
    assert_conforms(
      fn ->
        Nx.subtract(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))
      end,
      [],
      Nx.tensor([0.0, -1.0, -2.0], type: :f32, names: [:data])
    )
  end
end

conformance_describe {Nx, :subtract, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :s8, names: [nil, :y])

    assert_conforms(
      &Nx.subtract/2,
      [left, right],
      Nx.tensor([[-9, -19], [-8, -18]], type: :s8, names: [:x, :y])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts float tensors" do
    left = Nx.tensor([[1], [2]], type: :f32, names: [nil, :y])
    right = Nx.tensor([[10, 20]], type: :f32, names: [:x, nil])

    assert_conforms(
      &Nx.subtract/2,
      [left, right],
      Nx.tensor([[-9.0, -19.0], [-8.0, -18.0]], type: :f32, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :multiply, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :s8, names: [nil, :y])

    assert_conforms(
      &Nx.multiply/2,
      [left, right],
      Nx.tensor([[10, 20], [20, 40]], type: :s8, names: [:x, :y])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts float tensors" do
    left = Nx.tensor([[1], [2]], type: :f32, names: [nil, :y])
    right = Nx.tensor([[10, 20]], type: :f32, names: [:x, nil])

    assert_conforms(
      &Nx.multiply/2,
      [left, right],
      Nx.tensor([[10.0, 20.0], [20.0, 40.0]], type: :f32, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :divide, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[1], [2]], type: :s8)
    right = Nx.tensor([[10, 20]], type: :s8, names: [:x, :y])

    assert_conforms(
      &Nx.divide/2,
      [left, right],
      Nx.tensor([[0.1, 0.05], [0.2, 0.1]], type: :f32, names: [:x, :y])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts float tensors" do
    left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

    assert_conforms(
      &Nx.divide/2,
      [left, right],
      Nx.tensor([[0.1, 0.05], [0.2, 0.1]], type: :f32, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :quotient, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[10, 20]], type: :s8, names: [:x, :y])
    right = Nx.tensor([[1], [2]], type: :s8)

    assert_conforms(
      &Nx.quotient/2,
      [left, right],
      Nx.tensor([[10, 20], [5, 10]], type: :s8, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :max, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :s8)

    assert_conforms(
      &Nx.max/2,
      [left, right],
      Nx.tensor([[10, 20], [10, 20]], type: :s8, names: [:x, nil])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts float tensors" do
    left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

    assert_conforms(
      &Nx.max/2,
      [left, right],
      Nx.tensor([[10.0, 20.0], [10.0, 20.0]], type: :f32, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :min, 2} do
  @tag :s8
  @tag :named_axes
  conformance_test "broadcasts s8 tensors" do
    left = Nx.tensor([[1], [2]], type: :s8, names: [:x, :y])
    right = Nx.tensor([[10, 20]], type: :s8)

    assert_conforms(
      &Nx.min/2,
      [left, right],
      Nx.tensor([[1, 1], [2, 2]], type: :s8, names: [:x, :y])
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts float tensors" do
    left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
    right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

    assert_conforms(
      &Nx.min/2,
      [left, right],
      Nx.tensor([[1.0, 1.0], [2.0, 2.0]], type: :f32, names: [:x, :y])
    )
  end
end

conformance_describe {Nx, :clip, 3} do
  @tag :f32
  @tag :named_axes
  conformance_test "clips a float matrix at either bound" do
    input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])

    for {{min, max}, expected} <- [
          {{2, 6.0}, Nx.tensor([[2.0, 2.0, 3.0], [4.0, 5.0, 6.0]], type: :f32, names: [:x, :y])},
          {{1, 4}, Nx.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]], type: :f32, names: [:x, :y])}
        ] do
      assert_conforms(&Nx.clip(&1, min, max), [input], expected)
    end
  end
end

conformance_describe {Nx, :equal, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    left = Nx.tensor([1, 2, 3], names: [:data])

    assert_conforms(
      &Nx.equal/2,
      [left, Nx.tensor([1, 2, 5])],
      Nx.tensor([1, 1, 0], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :not_equal, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    right = Nx.tensor([1, 2, 3], names: [:data])

    assert_conforms(
      &Nx.not_equal/2,
      [Nx.tensor([1, 1, 2]), right],
      Nx.tensor([0, 1, 1], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :greater, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    left = Nx.tensor([1, 2, 3], names: [:data])

    assert_conforms(
      &Nx.greater/2,
      [left, Nx.tensor([1, 2, 2])],
      Nx.tensor([0, 0, 1], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :less, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    right = Nx.tensor([1, 2, 2], names: [:data])

    assert_conforms(
      &Nx.less/2,
      [Nx.tensor([1, 2, 1]), right],
      Nx.tensor([0, 0, 1], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :greater_equal, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    left = Nx.tensor([1, 2, 3], names: [:data])

    assert_conforms(
      &Nx.greater_equal/2,
      [left, Nx.tensor([1, 2, 2])],
      Nx.tensor([1, 1, 1], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :less_equal, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "compares integer vectors" do
    left = Nx.tensor([1, 2, 3], names: [:data])

    assert_conforms(
      &Nx.less_equal/2,
      [left, Nx.tensor([1, 2, 2])],
      Nx.tensor([1, 1, 0], type: :u8, names: [:data])
    )
  end
end

conformance_describe {Nx, :logical_and, 2} do
  @tag :f32
  @tag :s32
  @tag :named_axes
  conformance_test "broadcasts a float vector and an integer column" do
    left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
    right = Nx.tensor([[-1], [0], [1]])

    assert_conforms(
      &Nx.logical_and/2,
      [left, right],
      Nx.tensor([[1, 0, 1], [0, 0, 0], [1, 0, 1]], type: :u8, names: [nil, :data])
    )
  end
end

conformance_describe {Nx, :logical_or, 2} do
  @tag :f32
  @tag :s32
  @tag :named_axes
  conformance_test "broadcasts a float vector and an integer column" do
    left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
    right = Nx.tensor([[-1], [0], [1]])

    assert_conforms(
      &Nx.logical_or/2,
      [left, right],
      Nx.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], type: :u8, names: [nil, :data])
    )
  end
end

conformance_describe {Nx, :logical_xor, 2} do
  @tag :f32
  @tag :s32
  @tag :named_axes
  conformance_test "broadcasts a float vector and an integer column" do
    left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
    right = Nx.tensor([[-1], [0], [1]])

    assert_conforms(
      &Nx.logical_xor/2,
      [left, right],
      Nx.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], type: :u8, names: [nil, :data])
    )
  end
end

conformance_describe {Nx, :logical_not, 1} do
  @tag :f32
  @tag :named_axes
  conformance_test "float vector" do
    assert_conforms(
      &Nx.logical_not/1,
      [Nx.tensor([-1.0, 0.0, 1.0], names: [:data])],
      Nx.tensor([0, 1, 0], type: :u8, names: [:data])
    )
  end
end
