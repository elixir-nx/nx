conformance_describe "exp/1 compiled examples", {Nx, :exp, 1} do
  @tag :s8
  @tag :u8
  conformance_test "computes the exp across types" do
    assert_conforms(
      fn t -> Nx.exp(t) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.exp(t) end,
      [Nx.tensor([1, 2, 3], type: {:s, 8})],
      Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.exp(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.exp(t) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.exp(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
      jit: true
    )
  end
end

conformance_describe "acosh/1 f64 examples", {Nx, :acosh, 1} do
  @tag :f64
  conformance_test "scalar" do
    assert_conforms(
      &Nx.acosh/1,
      [Nx.tensor(1, type: :f64)],
      Nx.tensor(0.0, type: :f64)
    )
  end

  @tag :f64
  conformance_test "named tensor" do
    assert_conforms(
      &Nx.acosh/1,
      [Nx.tensor([1, 2, 3], names: [:x], type: :f64)],
      Nx.tensor([0.0, 1.3169578969248166, 1.762747174039086], names: [:x], type: :f64)
    )
  end
end

conformance_describe "exp/1 complex input", {Nx, :exp, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.exp(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(-7.31511, 1.0427437), type: :c64)
    )
  end
end

conformance_describe "log/1 complex input", {Nx, :log, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.log(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.2824746, 0.98279375), type: :c64)
    )
  end
end

conformance_describe "sigmoid/1 complex input", {Nx, :sigmoid, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.sigmoid(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.1541476, 0.02545268), type: :c64)
    )
  end
end

conformance_describe "cos/1 complex input", {Nx, :cos, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.cos(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(-4.1896257, -9.109228), type: :c64)
    )
  end
end

conformance_describe "sin/1 complex input", {Nx, :sin, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.sin(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(9.154499, -4.168907), type: :c64)
    )
  end
end

conformance_describe "tan/1 complex input", {Nx, :tan, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.tan(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(-0.0037640256, 1.0032387), type: :c64)
    )
  end
end

conformance_describe "cosh/1 complex input", {Nx, :cosh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.cosh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(-3.7245455, 0.5118226), type: :c64)
    )
  end
end

conformance_describe "sinh/1 complex input", {Nx, :sinh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.sinh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(-3.5905645, 0.5309211), type: :c64)
    )
  end
end

conformance_describe "tanh/1 complex input", {Nx, :tanh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.tanh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(0.96538585, -0.009884375), type: :c64)
    )
  end
end

conformance_describe "acos/1 complex input", {Nx, :acos, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.acos(Nx.tensor(Complex.new(1, 1))) end,
      [],
      Nx.tensor(Complex.new(0.9045569, -1.061275), type: :c64)
    )
  end
end

conformance_describe "asin/1 complex input", {Nx, :asin, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.asin(Nx.tensor(Complex.new(1, 1))) end,
      [],
      Nx.tensor(Complex.new(0.66623944, 1.061275), type: :c64)
    )
  end
end

conformance_describe "atan/1 complex input", {Nx, :atan, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.atan(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.409921, 0.22907269), type: :c64)
    )
  end
end

conformance_describe "acosh/1 complex input", {Nx, :acosh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.acosh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.983387, 1.0001435), type: :c64)
    )
  end
end

conformance_describe "asinh/1 complex input", {Nx, :asinh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.asinh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.968638, 0.9646585), type: :c64)
    )
  end
end

conformance_describe "atanh/1 complex input", {Nx, :atanh, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.atanh(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(0.14694667, 1.3389726), type: :c64)
    )
  end
end

conformance_describe "sqrt/1 complex input", {Nx, :sqrt, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.sqrt(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.6741493, 0.8959775), type: :c64)
    )
  end
end

conformance_describe "rsqrt/1 complex input", {Nx, :rsqrt, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.rsqrt(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(0.46432546, -0.24849944), type: :c64)
    )
  end
end

conformance_describe "cbrt/1 complex input", {Nx, :cbrt, 1} do
  @tag :c64
  conformance_test "complex scalar" do
    assert_conforms(
      fn -> Nx.cbrt(Nx.tensor(Complex.new(2, 3))) end,
      [],
      Nx.tensor(Complex.new(1.4518566, 0.49340352), type: :c64)
    )
  end
end

conformance_describe "log2/1", {Nx, :log2, 1} do
  @tag :f16
  @tag :f64
  @tag :c64
  conformance_test "equals log/2 with base 2" do
    for type <- [f: 16, f: 64, c: 64] do
      t = Nx.tensor([2, 8, 1024], type: type)
      assert_conforms(fn -> Nx.log2(t) end, [], Nx.log(t, 2))
    end
  end
end

conformance_describe "log10/1", {Nx, :log10, 1} do
  @tag :f16
  @tag :f64
  @tag :c64
  conformance_test "equals log/2 with base 10" do
    for type <- [f: 16, f: 64, c: 64] do
      t = Nx.tensor([10, 100, 1000], type: type)
      assert_conforms(fn -> Nx.log10(t) end, [], Nx.log(t, 10))
    end
  end
end

conformance_describe "log/2", {Nx, :log, 2} do
  @tag :f64
  conformance_test "keeps the input tensor's f64 precision when given a number base" do
    t = Nx.tensor([2.0, 8.0, 1024.0], type: :f64)

    assert_all_close(Nx.log(t, 2), Nx.tensor([1.0, 3.0, 10.0], type: :f64),
      atol: 1.0e-15,
      rtol: 1.0e-15
    )
  end

  @tag :f64
  conformance_test "merges types with a tensor base" do
    t = Nx.tensor([4.0, 8.0])
    result = Nx.log(t, Nx.tensor(2.0, type: :f64))

    assert Nx.type(result) == {:f, 64}
    assert_all_close(result, Nx.tensor([2.0, 3.0], type: :f64), atol: 1.0e-4, rtol: 1.0e-4)
  end
end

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

conformance_describe {Nx, :exp, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25])],
      Nx.tensor([0.082085, 0.60653067, 1.0, 2.7182817, 25.79034], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64)],
      Nx.tensor(
        [
          4.5399929762484854e-5,
          0.9048374180359595,
          1.1051709180756477,
          7.38905609893065,
          485_165_195.4097903
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)],
      Nx.tensor([1.0000000001, 0.9999999999, 1.00001000005, 0.9999900000499998], type: :f64)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "overflow and underflow" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([89.0, -110.0, 88.0, -87.0])],
      Nx.tensor([:infinity, 0.0, 1.6516363e38, 1.6458115e-38], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

    assert_conforms(
      &Nx.exp/1,
      [input],
      Nx.tensor([:nan, :infinity, 0.0, 2.7182817], type: :f32)
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([0, 1, -2, 3])],
      Nx.tensor([1.0, 2.7182817, 0.13533528, 20.085537], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

    assert_conforms(
      &Nx.exp/1,
      [input],
      Nx.tensor(
        [
          Complex.new(-1.1312043837568135, 2.4717266720048188),
          Complex.new(-0.6004608020736252, 0.08559361158720341)
        ],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

    assert_conforms(
      &Nx.exp/1,
      [input],
      Nx.tensor([[0.082085, 0.60653067], [1.0, 2.7182817]],
        type: :f32,
        names: [:row, :column]
      )
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.exp/1,
      [input],
      Nx.tensor([[1.6487212, 2.7182817], [7.389056, 54.59815]], type: :f32)
      |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.exp/1,
      [Nx.tensor([0.0, 0.5, 1.0])],
      Nx.tensor([1.0, 1.6487212, 2.7182817], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :expm1, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.expm1/1,
      [Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25])],
      Nx.tensor([-0.917915, -0.39346933, 0.0, 1.7182819, 24.79034], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.expm1/1,
      [Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64)],
      Nx.tensor(
        [
          -0.9999546000702375,
          -0.09516258196404048,
          0.10517091807564771,
          6.38905609893065,
          485_165_194.4097903
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.expm1/1,
      [
        Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)
      ],
      Nx.tensor(
        [
          1.000000082740371e-10,
          -1.000000082740371e-10,
          1.0000050000069649e-5,
          -9.999950000172397e-6
        ],
        type: :f64
      )
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "overflow and underflow" do
    assert_conforms(
      &Nx.expm1/1,
      [Nx.tensor([89.0, -110.0, 88.0, -20.0])],
      Nx.tensor([:infinity, -1.0, 1.6516363e38, -1.0], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

    assert_conforms(
      &Nx.expm1/1,
      [input],
      Nx.tensor([:nan, :infinity, -1.0, 1.7182819], type: :f32)
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.expm1/1,
      [Nx.tensor([0, 1, -2, 3])],
      Nx.tensor([0.0, 1.7182819, -0.86466473, 19.085537], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

    assert_conforms(
      &Nx.expm1/1,
      [input],
      Nx.tensor(
        [
          Complex.new(-2.1312043837568133, 2.4717266720048188),
          Complex.new(-1.6004608020736253, 0.08559361158720341)
        ],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

    assert_conforms(
      &Nx.expm1/1,
      [input],
      Nx.tensor([[-0.917915, -0.39346933], [0.0, 1.7182819]],
        type: :f32,
        names: [:row, :column]
      )
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.expm1/1,
      [input],
      Nx.tensor([[0.6487213, 1.7182819], [6.389056, 53.59815]], type: :f32)
      |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.expm1/1,
      [Nx.tensor([0.0, 0.5, 1.0])],
      Nx.tensor([0.0, 0.6487213, 1.7182819], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :log, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.log/1,
      [Nx.tensor([0.25, 0.5, 1.0, 2.0, 10.0])],
      Nx.tensor([-1.3862944, -0.6931472, 0.0, 0.6931472, 2.3025851], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.log/1,
      [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)],
      Nx.tensor(
        [
          -6.907755278982137,
          -0.10536051565782628,
          0.09531017980432493,
          2.0149030205422647,
          13.815510557964274
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.log/1,
      [
        Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
      ],
      Nx.tensor(
        [
          -69.07755278982137,
          -23.025850929940457,
          -1.000000500029089e-6,
          9.999994999180668e-7
        ],
        type: :f64
      )
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "zero and negative values" do
    assert_conforms(
      &Nx.log/1,
      [Nx.tensor([0.0, -1.0, 1.0, -0.0])],
      Nx.tensor([:neg_infinity, :nan, 0.0, :neg_infinity], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, 1.0])
    assert_conforms(&Nx.log/1, [input], Nx.tensor([:nan, :infinity, 0.0], type: :f32))
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.log/1,
      [Nx.tensor([1, 2, 5, 10])],
      Nx.tensor([0.0, 0.6931472, 1.609438, 2.3025851], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

    assert_conforms(
      &Nx.log/1,
      [input],
      Nx.tensor(
        [
          Complex.new(0.8047189562170503, 1.1071487177940904),
          Complex.new(1.1123117757621668, 1.7359450042095235)
        ],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[0.25, 0.5], [1.0, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.log/1,
      [input],
      Nx.tensor([[-1.3862944, -0.6931472], [0.0, 0.6931472]],
        type: :f32,
        names: [:row, :column]
      )
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.log/1,
      [input],
      Nx.tensor([[-0.6931472, 0.0], [0.6931472, 1.3862944]], type: :f32)
      |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.log/1,
      [Nx.tensor([0.5, 1.0, 2.0])],
      Nx.tensor([-0.6931472, 0.0, 0.6931472], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :log1p, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.log1p/1,
      [Nx.tensor([-0.75, -0.5, 0.0, 1.0, 9.0])],
      Nx.tensor([-1.3862944, -0.6931472, 0.0, 0.6931472, 2.3025851], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.log1p/1,
      [Nx.tensor([-0.9, -0.1, 0.1, 2.0, 1.0e6], type: :f64)],
      Nx.tensor(
        [
          -2.302585092994046,
          -0.10536051565782628,
          0.09531017980432493,
          1.0986122886681098,
          13.815511557963774
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.log1p/1,
      [
        Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)
      ],
      Nx.tensor(
        [
          1.000000082690371e-10,
          -1.000000082790371e-10,
          9.999950000398841e-6,
          -1.0000050000287824e-5
        ],
        type: :f64
      )
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "the lower domain boundary" do
    assert_conforms(
      &Nx.log1p/1,
      [Nx.tensor([-1.0, -2.0, 0.0, -0.9999])],
      Nx.tensor([:neg_infinity, :nan, 0.0, -9.210175], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, 1.0])

    assert_conforms(
      &Nx.log1p/1,
      [input],
      Nx.tensor([:nan, :infinity, 0.6931472], type: :f32)
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.log1p/1,
      [Nx.tensor([0, 1, 2, 9])],
      Nx.tensor([0.0, 0.6931472, 1.0986123, 2.3025851], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

    assert_conforms(
      &Nx.log1p/1,
      [input],
      Nx.tensor(
        [
          Complex.new(1.039720770839918, 0.7853981633974483),
          Complex.new(1.1123117757621668, 1.4056476493802699)
        ],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[-0.75, -0.5], [0.0, 1.0]], names: [:row, :column])

    assert_conforms(
      &Nx.log1p/1,
      [input],
      Nx.tensor([[-1.3862944, -0.6931472], [0.0, 0.6931472]],
        type: :f32,
        names: [:row, :column]
      )
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.log1p/1,
      [input],
      Nx.tensor([[0.4054651, 0.6931472], [1.0986123, 1.609438]], type: :f32)
      |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.log1p/1,
      [Nx.tensor([0.0, 0.5, 1.0])],
      Nx.tensor([0.0, 0.4054651, 0.6931472], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :sqrt, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.sqrt/1,
      [Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0])],
      Nx.tensor([0.5, 1.0, 1.4142135, 3.0, 10.0], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.sqrt/1,
      [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)],
      Nx.tensor(
        [
          0.03162277660168379,
          0.9486832980505138,
          1.0488088481701516,
          2.7386127875258306,
          1.0e3
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.sqrt/1,
      [
        Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
      ],
      Nx.tensor([1.0e-15, 1.0e-5, 0.999999499999875, 1.000000499999875], type: :f64)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "zero and negative values" do
    assert_conforms(
      &Nx.sqrt/1,
      [Nx.tensor([0.0, -0.0, -1.0, -1.0e-10])],
      Nx.tensor([0.0, -0.0, :nan, :nan], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

    assert_conforms(
      &Nx.sqrt/1,
      [input],
      Nx.tensor([:nan, :infinity, :nan, 1.0], type: :f32)
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.sqrt/1,
      [Nx.tensor([0, 1, 4, 10])],
      Nx.tensor([0.0, 1.0, 2.0, 3.1622777], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)

    assert_conforms(
      &Nx.sqrt/1,
      [input],
      Nx.tensor([Complex.new(1.272019649514069, 0.7861513777574233), Complex.new(0.0, 2.0)],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

    assert_conforms(
      &Nx.sqrt/1,
      [input],
      Nx.tensor([[0.5, 1.0], [1.4142135, 3.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.sqrt/1,
      [input],
      Nx.tensor([[0.70710677, 1.0], [1.4142135, 2.0]], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.sqrt/1,
      [Nx.tensor([0.25, 1.0, 4.0])],
      Nx.tensor([0.5, 1.0, 2.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :rsqrt, 1} do
  @tag :f32
  conformance_test "real values" do
    assert_conforms(
      &Nx.rsqrt/1,
      [Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0])],
      Nx.tensor([2.0, 1.0, 0.70710677, 0.33333334, 0.1], type: :f32)
    )
  end

  @tag :f64
  conformance_test "double precision" do
    assert_conforms(
      &Nx.rsqrt/1,
      [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)],
      Nx.tensor(
        [
          31.622776601683796,
          1.0540925533894598,
          0.9534625892455922,
          0.3651483716701107,
          0.001
        ],
        type: :f64
      )
    )
  end

  @tag :f64
  conformance_test "near zero or one" do
    assert_conforms(
      &Nx.rsqrt/1,
      [
        Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
      ],
      Nx.tensor(
        [999_999_999_999_999.9, 99999.99999999999, 1.0000005000003749, 0.999999500000375],
        type: :f64
      )
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "zero and negative values" do
    assert_conforms(
      &Nx.rsqrt/1,
      [Nx.tensor([0.0, -0.0, -1.0, -1.0e-10])],
      Nx.tensor([:infinity, :neg_infinity, :nan, :nan], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN and infinity" do
    input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])
    assert_conforms(&Nx.rsqrt/1, [input], Nx.tensor([:nan, 0.0, :nan, 1.0], type: :f32))
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    assert_conforms(
      &Nx.rsqrt/1,
      [Nx.tensor([1, 4, 9, 16])],
      Nx.tensor([1.0, 0.5, 0.33333334, 0.25], type: :f32)
    )
  end

  @tag :c128
  @tag :complex
  conformance_test "complex values" do
    input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)

    assert_conforms(
      &Nx.rsqrt/1,
      [input],
      Nx.tensor(
        [Complex.new(0.5688644810057831, -0.3515775842541429), Complex.new(0.0, -0.5)],
        type: :c128
      )
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps axis names" do
    input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

    assert_conforms(
      &Nx.rsqrt/1,
      [input],
      Nx.tensor([[2.0, 1.0], [0.70710677, 0.33333334]], type: :f32, names: [:row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.rsqrt/1,
      [input],
      Nx.tensor([[1.4142135, 1.0], [0.70710677, 0.5]], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    assert_conforms(
      &Nx.rsqrt/1,
      [Nx.tensor([0.25, 1.0, 4.0])],
      Nx.tensor([2.0, 1.0, 0.5], type: :f32),
      jit: true
    )
  end
end
