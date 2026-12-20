conformance_describe {Nx, :acosh, 1} do
  @tag :f64
  conformance_test "near one" do
    input = Nx.tensor([1.0, 1.00000001, 1.5, 12.0], type: :f64)

    assert_conforms(
      &Nx.acosh/1,
      [input],
      Nx.tensor([0.0, 1.414213556897163e-4, 0.9624236501192069, 3.176313180591656],
        type: :f64
      )
    )
  end

  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.acosh/1,
      [Nx.tensor([1.0, 1.25, 2.0, 128.0])],
      Nx.tensor([0.0, 0.6931472, 1.316958, 5.545162], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(2, -1)], type: :c128)

    assert_conforms(
      &Nx.acosh/1,
      [input],
      Nx.tensor(
        [
          Complex.new(1.5285709194809982, 1.1437177404024206),
          Complex.new(1.4693517443681852, -0.5073563032171445)
        ],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 9.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.acosh/1,
      [input],
      Nx.tensor([[0.0, 1.7627472], [2.063437, 2.887271]], type: :f32)
      |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN, infinity and values below one" do
    assert_conforms(
      &Nx.acosh/1,
      [Nx.tensor([:nan, :infinity, 0.5, -1.0])],
      Nx.tensor([:nan, :infinity, :nan, :nan], type: :f32)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.acosh/1,
      [Nx.tensor([1.0, 1.5, 2.0])],
      Nx.tensor([0.0, 0.9624236, 1.316958], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :atan2, 2} do
  @tag :f64
  conformance_test "all four quadrants" do
    y = Nx.tensor([1, 1, -1, -1], type: :f64)
    x = Nx.tensor([2, -2, -2, 2], type: :f64)

    assert_conforms(
      &Nx.atan2/2,
      [y, x],
      Nx.tensor(
        [0.4636476090008061, 2.677945044588987, -2.677945044588987, -0.4636476090008061],
        type: :f64
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts a scalar over named axes" do
    y = Nx.tensor([[1.0, 0.0], [-1.0, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.atan2/2,
      [y, Nx.tensor(-2.0)],
      Nx.tensor([[2.6779451, 3.1415927], [-2.6779451, 2.3561945]],
        type: :f32,
        names: [:row, :column]
      )
    )
  end

  @tag :f64
  @tag :signed_zero
  conformance_test "signed zeros" do
    y = Nx.tensor([0.0, -0.0, 0.0, -0.0], type: :f64)
    x = Nx.tensor([0.0, 0.0, -0.0, -0.0], type: :f64)

    result =
      assert_conforms(
        &Nx.atan2/2,
        [y, x],
        Nx.tensor([0.0, -0.0, 3.141592653589793, -3.141592653589793], type: :f64)
      )

    assert <<0::native-64, 0x8000000000000000::native-64, _::binary>> = Nx.to_binary(result)
  end

  @tag :f32
  @tag :vectorized
  conformance_test "different vectorized axes" do
    y = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:rows)
    x = Nx.tensor([1.0, -1.0, 2.0]) |> Nx.vectorize(:columns)

    assert_conforms(
      &Nx.atan2/2,
      [y, x],
      Nx.tensor(
        [
          [[0.7853982, 1.1071488], [2.3561945, 2.0344439], [0.4636476, 0.7853982]],
          [[-0.7853982, -1.1071488], [-2.3561945, -2.0344439], [-0.4636476, -0.7853982]]
        ],
        type: :f32
      )
      |> Nx.vectorize(:rows)
      |> Nx.vectorize(:columns)
    )
  end
end

conformance_describe {Nx, :population_count, 1} do
  @tag :s8
  conformance_test "signed bytes" do
    assert_conforms(
      &Nx.population_count/1,
      [Nx.tensor([-128, -1, 0, 127], type: :s8)],
      Nx.tensor([1, 8, 0, 7], type: :s8)
    )
  end

  @tag :u8
  conformance_test "unsigned bytes" do
    assert_conforms(
      &Nx.population_count/1,
      [Nx.tensor([0, 1, 170, 255], type: :u8)],
      Nx.tensor([0, 1, 4, 8], type: :u8)
    )
  end

  @tag :s32
  conformance_test "signed 32-bit integers" do
    assert_conforms(
      &Nx.population_count/1,
      [Nx.tensor([-2_147_483_648, -1, 0, 42])],
      Nx.tensor([1, 32, 0, 3], type: :s32)
    )
  end

  @tag :s64
  conformance_test "signed 64-bit integers" do
    input = Nx.tensor([-9_223_372_036_854_775_808, -1, 0, 0xFFFFFFFF000000], type: :s64)
    assert_conforms(&Nx.population_count/1, [input], Nx.tensor([1, 64, 0, 32], type: :s64))
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0, 1], [-1, -2]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.population_count/1,
      [input],
      Nx.tensor([[0, 1], [32, 31]], type: :s32) |> Nx.vectorize(:batch)
    )
  end
end
