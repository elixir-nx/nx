conformance_describe {Nx, :standard_deviation, 2} do
  @tag :f64
  conformance_test "sample deviation" do
    input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

    assert_conforms(
      &Nx.standard_deviation(&1, ddof: 1),
      [input],
      Nx.tensor(3.5612205304735998, type: :f64)
    )
  end

  @tag :f32
  conformance_test "population deviation" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

    assert_conforms(
      &Nx.standard_deviation(&1, []),
      [input],
      Nx.tensor(2.5495098, type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true, ddof: 1]

    assert_conforms(
      &Nx.standard_deviation(&1, opts),
      [input],
      Nx.tensor([[1.5275253], [0.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.standard_deviation(&1, axes: [0]),
      [input],
      Nx.tensor([1.0, 2.0], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

    assert_conforms(
      &Nx.standard_deviation(&1, axes: [1]),
      [input],
      Nx.tensor([1.0, 2.0], type: :f32),
      jit: true
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "small spread around a large mean" do
    input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])

    assert_conforms(
      &Nx.standard_deviation(&1, []),
      [input],
      Nx.tensor(0.40000075, type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :reduce, 4} do
  @describetag :callback_fun

  @tag :f32
  conformance_test "full reduction" do
    input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])

    assert_conforms(
      fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end,
      [input],
      Nx.tensor(3.0, type: :f32)
    )
  end

  @tag :f64
  conformance_test "sums repeated tenths" do
    input = Nx.broadcast(Nx.tensor(0.1, type: :f64), {128})

    assert_conforms(
      fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end,
      [input],
      Nx.tensor(12.79999999999997, type: :f64)
    )
  end

  @tag :s32
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1, -2, 3], [4, 5, 6]])
    opts = [axes: [1], keep_axes: true]

    assert_conforms(
      fn t -> Nx.reduce(t, 1, opts, &Nx.multiply/2) end,
      [input],
      Nx.tensor([[-6], [120]], type: :s32)
    )
  end
end
