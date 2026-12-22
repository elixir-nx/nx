defmodule Nx.Conformance.ElementWiseTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.acosh/1" do
    @tag :f64
    test "near one", %{conformance: opts} do
      input = Nx.tensor([1.0, 1.00000001, 1.5, 12.0], type: :f64)

      assert_all_close(
        Nx.acosh(input),
        Nx.tensor([0.0, 1.414213556897163e-4, 0.9624236501192069, 3.176313180591656],
          type: :f64
        ),
        opts
      )
    end

    @tag :f32
    test "real values", %{conformance: opts} do
      assert_all_close(
        Nx.acosh(Nx.tensor([1.0, 1.25, 2.0, 128.0])),
        Nx.tensor([0.0, 0.6931472, 1.316958, 5.545162], type: :f32),
        opts
      )
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(2, -1)], type: :c128)

      assert_all_close(
        Nx.acosh(input),
        Nx.tensor(
          [
            Complex.new(1.5285709194809982, 1.1437177404024206),
            Complex.new(1.4693517443681852, -0.5073563032171445)
          ],
          type: :c128
        ),
        opts
      )
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 9.0]]) |> Nx.vectorize(:batch)

      assert_all_close(
        Nx.acosh(input),
        Nx.tensor([[0.0, 1.7627472], [2.063437, 2.887271]], type: :f32)
        |> Nx.vectorize(:batch),
        opts
      )
    end

    @tag :f32
    @tag :nan_inf
    test "NaN, infinity and values below one", %{conformance: opts} do
      assert_all_close(
        Nx.acosh(Nx.tensor([:nan, :infinity, 0.5, -1.0])),
        Nx.tensor([:nan, :infinity, :nan, :nan], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      assert_all_close(
        Nx.Defn.jit(&Nx.acosh/1).(Nx.tensor([1.0, 1.5, 2.0])),
        Nx.tensor([0.0, 0.9624236, 1.316958], type: :f32),
        opts
      )
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.acosh(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.0, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.acosh(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.0, 1.3169578969248166, 1.762747174039086], names: [:x], type: :f64),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end

    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.acosh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.983387, 1.0001435), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.atan2/2" do
    @tag :f64
    test "all four quadrants", %{conformance: opts} do
      y = Nx.tensor([1, 1, -1, -1], type: :f64)
      x = Nx.tensor([2, -2, -2, 2], type: :f64)

      assert_all_close(
        Nx.atan2(y, x),
        Nx.tensor(
          [0.4636476090008061, 2.677945044588987, -2.677945044588987, -0.4636476090008061],
          type: :f64
        ),
        opts
      )
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts a scalar over named axes", %{conformance: opts} do
      y = Nx.tensor([[1.0, 0.0], [-1.0, 2.0]], names: [:row, :column])

      result = Nx.atan2(y, Nx.tensor(-2.0))

      assert_all_close(
        result,
        Nx.tensor([[2.6779451, 3.1415927], [-2.6779451, 2.3561945]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )

      assert Nx.names(result) == [:row, :column]
    end

    @tag :f64
    @tag :signed_zero
    test "signed zeros", %{conformance: opts} do
      y = Nx.tensor([0.0, -0.0, 0.0, -0.0], type: :f64)
      x = Nx.tensor([0.0, 0.0, -0.0, -0.0], type: :f64)

      result = Nx.atan2(y, x)

      assert_all_close(
        result,
        Nx.tensor([0.0, -0.0, 3.141592653589793, -3.141592653589793], type: :f64),
        opts
      )

      # Equal floats do not tell 0.0 from -0.0, so compare the bits.
      assert_equal(
        result[0..1] |> Nx.bitcast(:s64),
        Nx.tensor([0, -9_223_372_036_854_775_808], type: :s64)
      )
    end

    @tag :f32
    @tag :vectorized
    test "different vectorized axes", %{conformance: opts} do
      y = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:rows)
      x = Nx.tensor([1.0, -1.0, 2.0]) |> Nx.vectorize(:columns)

      assert_all_close(
        Nx.atan2(y, x),
        Nx.tensor(
          [
            [[0.7853982, 1.1071488], [2.3561945, 2.0344439], [0.4636476, 0.7853982]],
            [[-0.7853982, -1.1071488], [-2.3561945, -2.0344439], [-0.4636476, -0.7853982]]
          ],
          type: :f32
        )
        |> Nx.vectorize(:rows)
        |> Nx.vectorize(:columns),
        opts
      )
    end

    @tag :f64
    test "signed zeros as columns and rows", %{conformance: opts} do
      neg_and_pos_zero_columns = Nx.tensor([[-0.0], [0.0]], type: :f64)

      neg_and_pos_zero_rows = Nx.tensor([-0.0, 0.0], type: :f64)

      result = Nx.atan2(neg_and_pos_zero_columns, neg_and_pos_zero_rows)

      assert_all_close(
        result,
        Nx.tensor([[-3.141592653589793, -0.0], [3.141592653589793, 0.0]], type: :f64),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2, 2}
    end

    @tag :skip_cuda
    test "between scalars", %{conformance: opts} do
      result = Nx.atan2(1, 2)

      assert_all_close(result, Nx.tensor(0.4636476), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :skip_cuda
    test "named tensor and scalar", %{conformance: opts} do
      result = Nx.atan2(Nx.tensor([1, 2, 3], names: [:data]), 1)

      assert_all_close(
        result,
        Nx.tensor([0.7853982, 1.1071488, 1.2490457], type: :f32, names: [:data]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :skip_cuda
    test "scalar and named tensor", %{conformance: opts} do
      result = Nx.atan2(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))

      assert_all_close(
        result,
        Nx.tensor([0.7853982, 0.4636476, 0.32175055], type: :f32, names: [:data]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.population_count/1" do
    @tag :s8
    test "signed bytes" do
      result = Nx.population_count(Nx.tensor([-128, -1, 0, 127], type: :s8))

      assert_equal(result, Nx.tensor([1, 8, 0, 7], type: :s8))
      assert Nx.type(result) == {:s, 8}
    end

    @tag :u8
    test "unsigned bytes" do
      result = Nx.population_count(Nx.tensor([0, 1, 170, 255], type: :u8))

      assert_equal(result, Nx.tensor([0, 1, 4, 8], type: :u8))
      assert Nx.type(result) == {:u, 8}
    end

    @tag :s32
    test "signed 32-bit integers" do
      result = Nx.population_count(Nx.tensor([-2_147_483_648, -1, 0, 42]))

      assert_equal(result, Nx.tensor([1, 32, 0, 3], type: :s32))
      assert Nx.type(result) == {:s, 32}
    end

    @tag :s64
    test "signed 64-bit integers" do
      input = Nx.tensor([-9_223_372_036_854_775_808, -1, 0, 0xFFFFFFFF000000], type: :s64)
      result = Nx.population_count(input)

      assert_equal(result, Nx.tensor([1, 64, 0, 32], type: :s64))
      assert Nx.type(result) == {:s, 64}
    end

    @tag :s32
    @tag :vectorized
    test "vectorized input" do
      input = Nx.tensor([[0, 1], [-1, -2]]) |> Nx.vectorize(:batch)
      result = Nx.population_count(input)

      assert_equal(result, Nx.tensor([[0, 1], [32, 31]], type: :s32) |> Nx.vectorize(:batch))
      assert Nx.type(result) == {:s, 32}
    end

    test "negative scalar" do
      result = Nx.population_count(-128)

      assert_equal(result, Nx.tensor(25, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "named tensor" do
      result = Nx.population_count(Nx.tensor([0, 1, 254, 255], names: [:x]))

      assert_equal(result, Nx.tensor([0, 1, 7, 8], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.bitcast/2" do
    @tag :jit
    test "compiled conversion to f32", %{conformance: opts} do
      result =
        Nx.Defn.jit(fn t -> Nx.bitcast(t, {:f, 32}) end).(Nx.tensor([0, 0, 0], type: {:s, 32}))

      assert_all_close(result, Nx.tensor([0.0, 0.0, 0.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :s32
    @tag :f32
    test "named s32 to f32", %{conformance: opts} do
      result = Nx.bitcast(Nx.tensor([0, 0, 0], names: [:data], type: :s32), :f32)

      assert_all_close(result, Nx.tensor([0.0, 0.0, 0.0], type: :f32, names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :s32
    @tag :f32
    test "named f32 to s32" do
      t = Nx.bitcast(Nx.tensor([0, 0, 0], names: [:data], type: :s32), :f32)

      result = Nx.bitcast(t, :s32)

      assert_equal(result, Nx.tensor([0, 0, 0], type: :s32, names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :u8
    @tag :s8
    test "vectorized s8 to u8" do
      t = Nx.vectorize(Nx.tensor([[0, -1], [1, -2], [2, -3]], type: :s8), :x)

      result = Nx.bitcast(t, :u8)

      assert_equal(
        result,
        Nx.tensor([[0, 255], [1, 254], [2, 253]], type: :u8, names: [:x, nil])
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.as_type/2" do
    @tag :jit
    test "compiled conversion to f32", %{conformance: opts} do
      result = Nx.Defn.jit(fn t -> Nx.as_type(t, {:f, 32}) end).(Nx.tensor([1, 2, 3]))

      assert_all_close(result, Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32}), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :c64
    test "integers to complex", %{conformance: opts} do
      result = Nx.as_type(Nx.tensor([1, -2]), :c64)

      assert_all_close(
        result,
        Nx.tensor([Complex.new(1.0, 0.0), Complex.new(-2.0, 0.0)], type: :c64),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :u8
    test "non-finite values to u8" do
      non_finite = Nx.tensor([:infinity, :nan, :neg_infinity])

      result = Nx.as_type(non_finite, :u8)

      assert_equal(result, Nx.tensor([255, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :s32
    test "non-finite values to s32" do
      non_finite = Nx.tensor([:infinity, :nan, :neg_infinity])

      result = Nx.as_type(non_finite, :s32)

      assert_equal(result, Nx.tensor([2_147_483_647, 0, -2_147_483_648], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f64
    test "non-finite values to f64", %{conformance: opts} do
      non_finite = Nx.tensor([:infinity, :nan])

      result = Nx.as_type(non_finite, :f64)

      assert_all_close(
        result,
        Nx.tensor([:infinity, :nan], type: :f64),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :f16
    test "non-finite values to f16", %{conformance: opts} do
      non_finite = Nx.tensor([:infinity, :nan])

      result = Nx.as_type(non_finite, :f16)

      assert_all_close(
        result,
        Nx.tensor([:infinity, :nan], type: :f16),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 16}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    test "tiny value to f32", %{conformance: opts} do
      result = Nx.as_type(1.0e-128, :f32)

      assert_all_close(result, Nx.tensor(0.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "tiny value to f64", %{conformance: opts} do
      result = Nx.as_type(1.0e-128, :f64)

      assert_all_close(result, Nx.tensor(1.0e-128, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :c64
    @tag :c128
    test "preserves the imaginary part between c64 and c128", %{conformance: opts} do
      t64 = Nx.tensor(Complex.new(1, 2), type: :c64)
      t128 = Nx.tensor(Complex.new(1, 2), type: :c128)

      to_c64 = Nx.as_type(t128, :c64)

      assert_all_close(to_c64, t64, opts)
      assert Nx.type(to_c64) == {:c, 64}
      assert Nx.shape(to_c64) == {}

      to_c128 = Nx.as_type(t64, :c128)

      assert_all_close(to_c128, t128, opts)
      assert Nx.type(to_c128) == {:c, 128}
      assert Nx.shape(to_c128) == {}
    end

    @tag :s8
    @tag :s16
    @tag :s32
    @tag :s64
    @tag :u8
    @tag :u16
    @tag :u32
    @tag :u64
    @tag :f32
    @tag :f64
    @tag :c64
    test "keeps only real part when downcasting complex to real", %{conformance: opts} do
      z = Complex.new(1, 2)
      input = Nx.tensor(z, type: :c64)

      for type <- [f: 32, f: 64] do
        result = Nx.as_type(input, type)

        assert_all_close(result, Nx.tensor(z.re, type: type), opts)
        assert Nx.type(result) == type
        assert Nx.shape(result) == {}
      end

      for type <- [s: 64, s: 32, s: 16, s: 8, u: 64, u: 32, u: 16, u: 8] do
        result = Nx.as_type(input, type)

        assert_equal(result, Nx.tensor(trunc(z.re), type: type))
        assert Nx.type(result) == type
        assert Nx.shape(result) == {}
      end
    end
  end

  describe "Nx.abs/1" do
    @tag :u8
    @tag :u16
    @tag :u32
    @tag :u64
    test "changes nothing for unsigned types" do
      for type <- [u: 8, u: 16, u: 32, u: 64] do
        input = Nx.tensor(10, type: type)

        result = Nx.abs(input)

        assert_equal(result, input)
        assert Nx.type(result) == type
        assert Nx.shape(result) == {}
      end
    end

    test "named integer tensor" do
      result = Nx.abs(Nx.tensor([-2, -1, 0, 1, 2], names: [:x]))

      assert_equal(result, Nx.tensor([2, 1, 0, 1, 2], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.sign/1" do
    test "returns NaN for NaN", %{conformance: opts} do
      result = Nx.sign(Nx.tensor([:nan, -2.0, 0.0, 2.0]))

      assert_all_close(
        result,
        Nx.tensor([:nan, -1.0, 0.0, 1.0]),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    test "named integer tensor" do
      result = Nx.sign(Nx.tensor([-2, -1, 0, 1, 2], names: [:x]))

      assert_equal(result, Nx.tensor([-1, -1, 0, 1, 1], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {5}
      assert Nx.names(result) == [:x]
    end

    test "infinities", %{conformance: opts} do
      result = Nx.sign(Nx.tensor([:neg_infinity, :infinity]))

      assert_all_close(result, Nx.tensor([-1.0, 1.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.fft/2" do
    @tag :c64
    test "four elements", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([1, 1, 0, 0]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(2.0, 0.0),
            Complex.new(1.0, -1.0),
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 1.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "six elements", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([1, 1, 1, 0, 1, 1]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(5.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(-1.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(-1.0, 0.0),
            Complex.new(1.0, 0.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {6}
    end

    @tag :c64
    test "axis -1", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1, 1, 0, 1, 1], [1, 1, 1, 0, 1, 1]])

      result = Nx.fft(tensor, axis: -1)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(5.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0)
            ],
            [
              Complex.new(5.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 6}
    end

    @tag :c64
    test "axis -2", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1, 1, 0, 1, 1], [1, 1, 1, 0, 1, 1]])

      result = Nx.fft(tensor, axis: -2)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(2.0, 0.0),
              Complex.new(2.0, 0.0),
              Complex.new(2.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(2.0, 0.0),
              Complex.new(2.0, 0.0)
            ],
            [
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 6}
    end

    @tag :c64
    test "pads to length 4", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([1, 1]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(2.0, 0.0),
            Complex.new(1.0, -1.0),
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 1.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "pads to a power of two", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([1, 1, 0]), length: :power_of_two)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(2.0, 0.0),
            Complex.new(1.0, -1.0),
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 1.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "trims to length 4", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([1, 1, 0, 0, 2, 3]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(2.0, 0.0),
            Complex.new(1.0, -1.0),
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 1.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "trims rows to length 4", %{conformance: opts} do
      result = Nx.fft(Nx.tensor([[1, 1, 0, 0, 2, 3], [1, 0, 0, 0, 2, 3]]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(2.0, 0.0),
              Complex.new(1.0, -1.0),
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "vectorized with length 4", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1, 0, 0, 2, 3], [1, 0, 0, 0, 2, 3]]) |> Nx.vectorize(:x)

      result = Nx.fft(tensor, length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(2.0, 0.0),
              Complex.new(1.0, -1.0),
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0)
            ]
          ],
          type: :c64,
          names: [:x, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "Bluestein clause", %{conformance: opts} do
      import Nx, only: [sigil_VEC: 2]

      # The length is not a power of two and is above 1024, which takes the
      # Bluestein path.
      input = Nx.tile(~VEC[1 1 1 0 0 0], [400])
      spectrum = Nx.fft(input)

      # NumPy gives these indices as the only non-zero values.
      non_zero_idx = Nx.tensor([0, 400, 1200, 2000])
      result = Nx.take(spectrum, non_zero_idx)

      assert_all_close(result, ~VEC[1200 400-692.820323i 400 400+692.820323i], opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}

      zeros_check = Nx.indexed_put(spectrum, Nx.new_axis(non_zero_idx, 1), ~VEC[0 0 0 0])
      zeros = Nx.broadcast(0, spectrum)
      assert_all_close(Nx.real(zeros_check), zeros, atol: 1.0e-9)
      assert_all_close(Nx.imag(zeros_check), zeros, atol: 1.0e-9)

      # ifft is built on fft, so the input checks the round trip.
      round_trip = Nx.ifft(spectrum)
      assert_all_close(input, Nx.real(round_trip), atol: 1.0e-8)
      assert_all_close(zeros, Nx.imag(round_trip), atol: 1.0e-8)
    end
  end

  describe "Nx.fft2/2" do
    @tag :c64
    test "two by four matrix", %{conformance: opts} do
      result = Nx.fft2(Nx.tensor([[1, 0, 1, 0], [1, 1, 1, 1]]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(6.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(2.0, 0.0),
              Complex.new(0.0, 0.0)
            ],
            [
              Complex.new(-2.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(2.0, 0.0),
              Complex.new(0.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "axes 0 and -1", %{conformance: opts} do
      tensor = Nx.tensor([[[1, 0, 1, 0]], [[1, 1, 1, 1]]])

      result = Nx.fft2(tensor, axes: [0, -1])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(6.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(2.0, 0.0),
                Complex.new(0.0, 0.0)
              ]
            ],
            [
              [
                Complex.new(-2.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(2.0, 0.0),
                Complex.new(0.0, 0.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "axes -2 and -1", %{conformance: opts} do
      tensor = Nx.tensor([[[1, 0, 1, 0]], [[1, 1, 1, 1]]])

      result = Nx.fft2(tensor, axes: [-2, -1])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(2.0, 0.0),
                Complex.new(0.0, 0.0)
              ]
            ],
            [
              [
                Complex.new(4.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(0.0, 0.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "lengths 2 and 4", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1], [1, 0]])

      result = Nx.fft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(3.0, 0.0),
              Complex.new(2.0, -1.0),
              Complex.new(1.0, 0.0),
              Complex.new(2.0, 1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(0.0, -1.0),
              Complex.new(-1.0, 0.0),
              Complex.new(0.0, 1.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "lengths 4 and 2", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1], [1, 0]])

      result = Nx.fft2(tensor, lengths: [4, 2])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [Complex.new(3.0, 0.0), Complex.new(1.0, 0.0)],
            [Complex.new(2.0, -1.0), Complex.new(0.0, -1.0)],
            [Complex.new(1.0, 0.0), Complex.new(-1.0, 0.0)],
            [Complex.new(2.0, 1.0), Complex.new(0.0, 1.0)]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4, 2}
    end

    @tag :c64
    test "pads to powers of two", %{conformance: opts} do
      result =
        Nx.fft2(Nx.tensor([[1, 1, 0], [1, 1, 0], [1, 1, -1]]),
          lengths: [:power_of_two, :power_of_two]
        )

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(5.0, 0.0),
              Complex.new(4.0, -3.0),
              Complex.new(-1.0, 0.0),
              Complex.new(4.0, 3.0)
            ],
            [
              Complex.new(1.0, -2.0),
              Complex.new(-2.0, -1.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, -1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(2.0, -1.0),
              Complex.new(-1.0, 0.0),
              Complex.new(2.0, 1.0)
            ],
            [
              Complex.new(1.0, 2.0),
              Complex.new(0.0, 1.0),
              Complex.new(1.0, 0.0),
              Complex.new(-2.0, 1.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4, 4}
    end

    @tag :c64
    test "axes 0 and 2 with lengths 2 and 4", %{conformance: opts} do
      result = Nx.fft2(Nx.tensor([[[1, 1, 0, 0, 2, 3]]]), axes: [0, 2], lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(1.0, -1.0),
                Complex.new(0.0, 0.0),
                Complex.new(1.0, 1.0)
              ]
            ],
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(1.0, -1.0),
                Complex.new(0.0, 0.0),
                Complex.new(1.0, 1.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "lengths 2 and 4 on four axes", %{conformance: opts} do
      tensor =
        Nx.tensor([
          [[[1, 0, 1, 0, 10, 10], [1, 1, 1, 1, 10, 10]]],
          [[[-2, -2, -2, -2, 20, 20], [0, 0, 0, 1, -20, -20]]]
        ])

      result = Nx.fft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [
                  Complex.new(6.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ],
                [
                  Complex.new(-2.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ]
              ]
            ],
            [
              [
                [
                  Complex.new(-7.0, 0.0),
                  Complex.new(0.0, 1.0),
                  Complex.new(-1.0, 0.0),
                  Complex.new(0.0, -1.0)
                ],
                [
                  Complex.new(-9.0, 0.0),
                  Complex.new(0.0, -1.0),
                  Complex.new(1.0, 0.0),
                  Complex.new(0.0, 1.0)
                ]
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 2, 4}
    end

    @tag :c64
    test "vectorized with lengths 2 and 4", %{conformance: opts} do
      tensor =
        Nx.tensor([
          [[[1, 0, 1, 0, 10, 10], [1, 1, 1, 1, 10, 10]]],
          [[[-2, -2, -2, -2, 20, 20], [0, 0, 0, 1, -20, -20]]]
        ])
        |> Nx.vectorize(:x)

      result = Nx.fft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [
                  Complex.new(6.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ],
                [
                  Complex.new(-2.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ]
              ]
            ],
            [
              [
                [
                  Complex.new(-7.0, 0.0),
                  Complex.new(0.0, 1.0),
                  Complex.new(-1.0, 0.0),
                  Complex.new(0.0, -1.0)
                ],
                [
                  Complex.new(-9.0, 0.0),
                  Complex.new(0.0, -1.0),
                  Complex.new(1.0, 0.0),
                  Complex.new(0.0, 1.0)
                ]
              ]
            ]
          ],
          type: :c64,
          names: [:x, nil, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {1, 2, 4}
    end
  end

  describe "Nx.ifft/2" do
    @tag :c64
    test "four elements", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([2, Complex.new(1, -1), 0, Complex.new(1, 1)]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(1.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(0.0, 0.0),
            Complex.new(0.0, 0.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "six elements", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([5, 1, -1, 1, -1, 1]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(1.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(1.0, 0.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {6}
    end

    @tag :c64
    test "axis -1", %{conformance: opts} do
      tensor = Nx.tensor([[5, 1, -1, 1, -1, 1], [5, 1, -1, 1, -1, 1]])

      result = Nx.ifft(tensor, axis: -1)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 6}
    end

    @tag :c64
    test "axis -2", %{conformance: opts} do
      tensor = Nx.tensor([[5, 1, -1, 1, -1, 1], [5, 1, -1, 1, -1, 1]])

      result = Nx.ifft(tensor, axis: -2)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(5.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(-1.0, 0.0),
              Complex.new(1.0, 0.0)
            ],
            [
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 6}
    end

    @tag :c64
    test "pads to length 4", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([1, 1]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(0.5, 0.0),
            Complex.new(0.25, 0.25),
            Complex.new(0.0, 0.0),
            Complex.new(0.25, -0.25)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "pads to a power of two", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([1, 1, 0]), length: :power_of_two)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(0.5, 0.0),
            Complex.new(0.25, 0.25),
            Complex.new(0.0, 0.0),
            Complex.new(0.25, -0.25)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "trims to length 4", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([1, 1, 0, 0, 2, 3]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(0.5, 0.0),
            Complex.new(0.25, 0.25),
            Complex.new(0.0, 0.0),
            Complex.new(0.25, -0.25)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "trims rows to length 4", %{conformance: opts} do
      result = Nx.ifft(Nx.tensor([[1, 1, 0, 0, 2, 3], [1, 0, 0, 0, 2, 3]]), length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(0.5, 0.0),
              Complex.new(0.25, 0.25),
              Complex.new(0.0, 0.0),
              Complex.new(0.25, -0.25)
            ],
            [
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "vectorized with length 4", %{conformance: opts} do
      tensor = Nx.tensor([[1, 1, 0, 0, 2, 3], [1, 0, 0, 0, 2, 3]]) |> Nx.vectorize(:x)

      result = Nx.ifft(tensor, length: 4)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(0.5, 0.0),
              Complex.new(0.25, 0.25),
              Complex.new(0.0, 0.0),
              Complex.new(0.25, -0.25)
            ],
            [
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0),
              Complex.new(0.25, 0.0)
            ]
          ],
          type: :c64,
          names: [:x, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.ifft2/2" do
    @tag :c64
    test "two by four matrix", %{conformance: opts} do
      result = Nx.ifft2(Nx.tensor([[6, 0, 2, 0], [-2, 0, 2, 0]]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(1.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "axes 0 and -1", %{conformance: opts} do
      tensor = Nx.tensor([[[6, 0, 2, 0]], [[-2, 0, 2, 0]]])

      result = Nx.ifft2(tensor, axes: [0, -1])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(1.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(1.0, 0.0),
                Complex.new(0.0, 0.0)
              ]
            ],
            [
              [
                Complex.new(1.0, 0.0),
                Complex.new(1.0, 0.0),
                Complex.new(1.0, 0.0),
                Complex.new(1.0, 0.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "axes -2 and -1", %{conformance: opts} do
      tensor = Nx.tensor([[[6, 0, 2, 0]], [[-2, 0, 2, 0]]])

      result = Nx.ifft2(tensor, axes: [-2, -1])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(1.0, 0.0),
                Complex.new(2.0, 0.0),
                Complex.new(1.0, 0.0)
              ]
            ],
            [
              [
                Complex.new(0.0, 0.0),
                Complex.new(-1.0, 0.0),
                Complex.new(0.0, 0.0),
                Complex.new(-1.0, 0.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "lengths 2 and 4", %{conformance: opts} do
      tensor = Nx.tensor([[8, 8], [8, 0]])

      result = Nx.ifft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(3.0, 0.0),
              Complex.new(2.0, 1.0),
              Complex.new(1.0, 0.0),
              Complex.new(2.0, -1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 1.0),
              Complex.new(-1.0, 0.0),
              Complex.new(0.0, -1.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "lengths 4 and 2", %{conformance: opts} do
      tensor = Nx.tensor([[8, 8], [8, 0]])

      result = Nx.ifft2(tensor, lengths: [4, 2])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [Complex.new(3.0, 0.0), Complex.new(1.0, 0.0)],
            [Complex.new(2.0, 1.0), Complex.new(0.0, 1.0)],
            [Complex.new(1.0, 0.0), Complex.new(-1.0, 0.0)],
            [Complex.new(2.0, -1.0), Complex.new(0.0, -1.0)]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4, 2}
    end

    @tag :c64
    test "pads to powers of two", %{conformance: opts} do
      result =
        Nx.ifft2(Nx.tensor([[16, 16, 0], [16, 16, 0], [16, 16, -16]]),
          lengths: [:power_of_two, :power_of_two]
        )

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(5.0, 0.0),
              Complex.new(4.0, 3.0),
              Complex.new(-1.0, 0.0),
              Complex.new(4.0, -3.0)
            ],
            [
              Complex.new(1.0, 2.0),
              Complex.new(-2.0, 1.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 1.0)
            ],
            [
              Complex.new(1.0, 0.0),
              Complex.new(2.0, 1.0),
              Complex.new(-1.0, 0.0),
              Complex.new(2.0, -1.0)
            ],
            [
              Complex.new(1.0, -2.0),
              Complex.new(0.0, -1.0),
              Complex.new(1.0, 0.0),
              Complex.new(-2.0, -1.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4, 4}
    end

    @tag :c64
    test "axes 0 and 2 with lengths 2 and 4", %{conformance: opts} do
      result = Nx.ifft2(Nx.tensor([[[8, 8, 0, 0, 2, 3]]]), axes: [0, 2], lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(1.0, 1.0),
                Complex.new(0.0, 0.0),
                Complex.new(1.0, -1.0)
              ]
            ],
            [
              [
                Complex.new(2.0, 0.0),
                Complex.new(1.0, 1.0),
                Complex.new(0.0, 0.0),
                Complex.new(1.0, -1.0)
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 4}
    end

    @tag :c64
    test "lengths 2 and 4 on four axes", %{conformance: opts} do
      tensor =
        Nx.tensor([
          [[[8, 0, 8, 0, 10, 10], [8, 8, 8, 8, 10, 10]]],
          [[[-16, -16, -16, -16, 20, 20], [0, 0, 0, 8, -20, -20]]]
        ])

      result = Nx.ifft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [
                  Complex.new(6.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ],
                [
                  Complex.new(-2.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ]
              ]
            ],
            [
              [
                [
                  Complex.new(-7.0, 0.0),
                  Complex.new(0.0, -1.0),
                  Complex.new(-1.0, 0.0),
                  Complex.new(0.0, 1.0)
                ],
                [
                  Complex.new(-9.0, 0.0),
                  Complex.new(0.0, 1.0),
                  Complex.new(1.0, 0.0),
                  Complex.new(0.0, -1.0)
                ]
              ]
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 1, 2, 4}
    end

    @tag :c64
    test "vectorized with lengths 2 and 4", %{conformance: opts} do
      tensor =
        Nx.tensor([
          [[[8, 0, 8, 0, 10, 10], [8, 8, 8, 8, 10, 10]]],
          [[[-16, -16, -16, -16, 20, 20], [0, 0, 0, 8, -20, -20]]]
        ])
        |> Nx.vectorize(:x)

      result = Nx.ifft2(tensor, lengths: [2, 4])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              [
                [
                  Complex.new(6.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ],
                [
                  Complex.new(-2.0, 0.0),
                  Complex.new(0.0, 0.0),
                  Complex.new(2.0, 0.0),
                  Complex.new(0.0, 0.0)
                ]
              ]
            ],
            [
              [
                [
                  Complex.new(-7.0, 0.0),
                  Complex.new(0.0, -1.0),
                  Complex.new(-1.0, 0.0),
                  Complex.new(0.0, 1.0)
                ],
                [
                  Complex.new(-9.0, 0.0),
                  Complex.new(0.0, 1.0),
                  Complex.new(1.0, 0.0),
                  Complex.new(0.0, -1.0)
                ]
              ]
            ]
          ],
          type: :c64,
          names: [:x, nil, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {1, 2, 4}
    end
  end

  describe "Nx.irfft/2" do
    test "three frequencies", %{conformance: opts} do
      result = Nx.irfft(Nx.tensor([2.0, Complex.new(1.0, -1.0), 0.0]))

      assert_all_close(result, Nx.tensor([1.0, 1.0, 0.0, 0.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    test "four frequencies", %{conformance: opts} do
      result = Nx.irfft(Nx.tensor([5.0, 1.0, -1.0, 1.0]))

      assert_all_close(result, Nx.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {6}
    end

    @tag :c64
    test "axis -1", %{conformance: opts} do
      tensor = Nx.tensor([[2.0, Complex.new(1.0, -1.0), 0.0], [4.0, 0.0, 0.0]])

      result = Nx.irfft(tensor, axis: -1)

      assert_all_close(
        result,
        Nx.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 4}
    end

    test "length 4", %{conformance: opts} do
      result = Nx.irfft(Nx.tensor([2.0, Complex.new(1.0, -1.0), 0.0]), length: 4)

      assert_all_close(result, Nx.tensor([1.0, 1.0, 0.0, 0.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "vectorized input", %{conformance: opts} do
      tensor =
        Nx.tensor([[2.0, Complex.new(1.0, -1.0), 0.0], [4.0, 0.0, 0.0]]) |> Nx.vectorize(:x)

      result = Nx.irfft(tensor)

      assert_all_close(
        result,
        Nx.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], type: :f32, names: [:x, nil])
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.rfft/2" do
    @tag :c64
    test "four elements", %{conformance: opts} do
      result = Nx.rfft(Nx.tensor([1.0, 1.0, 0.0, 0.0]))

      assert_all_close(
        result,
        Nx.tensor([Complex.new(2.0, 0.0), Complex.new(1.0, -1.0), Complex.new(0.0, 0.0)],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :c64
    test "six elements", %{conformance: opts} do
      result = Nx.rfft(Nx.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(5.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(-1.0, 0.0),
            Complex.new(1.0, 0.0)
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :c64
    test "axis -1", %{conformance: opts} do
      tensor = Nx.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

      result = Nx.rfft(tensor, axis: -1)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [Complex.new(2.0, 0.0), Complex.new(1.0, -1.0), Complex.new(0.0, 0.0)],
            [Complex.new(1.0, 0.0), Complex.new(1.0, 0.0), Complex.new(1.0, 0.0)]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :c64
    test "axis -2", %{conformance: opts} do
      tensor = Nx.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

      result = Nx.rfft(tensor, axis: -2)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [
              Complex.new(2.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0)
            ],
            [
              Complex.new(0.0, 0.0),
              Complex.new(1.0, 0.0),
              Complex.new(0.0, 0.0),
              Complex.new(0.0, 0.0)
            ]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 4}
    end

    @tag :c64
    test "pads to length 4", %{conformance: opts} do
      result = Nx.rfft(Nx.tensor([1.0, 1.0]), length: 4)

      assert_all_close(
        result,
        Nx.tensor([Complex.new(2.0, 0.0), Complex.new(1.0, -1.0), Complex.new(0.0, 0.0)],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :c64
    test "pads to a power of two", %{conformance: opts} do
      result = Nx.rfft(Nx.tensor([1.0, 1.0, 0.0]), length: :power_of_two)

      assert_all_close(
        result,
        Nx.tensor([Complex.new(2.0, 0.0), Complex.new(1.0, -1.0), Complex.new(0.0, 0.0)],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :c64
    test "vectorized input", %{conformance: opts} do
      tensor = Nx.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]) |> Nx.vectorize(:x)

      result = Nx.rfft(tensor)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [Complex.new(2.0, 0.0), Complex.new(1.0, -1.0), Complex.new(0.0, 0.0)],
            [Complex.new(1.0, 0.0), Complex.new(1.0, 0.0), Complex.new(1.0, 0.0)]
          ],
          type: :c64,
          names: [:x, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.exp/1" do
    @tag :s8
    @tag :u8
    @tag :jit
    test "compiled across types", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([1, 2, 3]))

      assert_all_close(
        result,
        Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([1, 2, 3], type: {:s, 8}))

      assert_all_close(
        result,
        Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([1, 2, 3], type: {:u, 8}))

      assert_all_close(
        result,
        Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([1.0, 2.0, 3.0]))

      assert_all_close(
        result,
        Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32}))

      assert_all_close(
        result,
        Nx.tensor([2.718281828459045, 7.38905609893065, 20.085536923187668], type: {:f, 32}),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.exp(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(-7.31511, 1.0427437), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.exp(Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25]))

      assert_all_close(
        result,
        Nx.tensor([0.082085, 0.60653067, 1.0, 2.7182817, 25.79034], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.exp(Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            4.5399929762484854e-5,
            0.9048374180359595,
            1.1051709180756477,
            7.38905609893065,
            485_165_195.4097903
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.exp(Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.0000000001, 0.9999999999, 1.00001000005, 0.9999900000499998], type: :f64),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "overflow and underflow", %{conformance: opts} do
      result = Nx.exp(Nx.tensor([89.0, -110.0, 88.0, -87.0]))

      assert_all_close(
        result,
        Nx.tensor([:infinity, 0.0, 1.6516363e38, 1.6458115e-38], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

      result = Nx.exp(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, 0.0, 2.7182817], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.exp(Nx.tensor([0, 1, -2, 3]))

      assert_all_close(
        result,
        Nx.tensor([1.0, 2.7182817, 0.13533528, 20.085537], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

      result = Nx.exp(input)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(-1.1312043837568135, 2.4717266720048188),
            Complex.new(-0.6004608020736252, 0.08559361158720341)
          ],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

      result = Nx.exp(input)

      assert_all_close(
        result,
        Nx.tensor([[0.082085, 0.60653067], [1.0, 2.7182817]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.exp(input)

      assert_all_close(
        result,
        Nx.tensor([[1.6487212, 2.7182817], [7.389056, 54.59815]], type: :f32)
        |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.exp/1).(Nx.tensor([0.0, 0.5, 1.0]))

      assert_all_close(result, Nx.tensor([1.0, 1.6487212, 2.7182817], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.imag/1" do
    @tag :jit
    test "compiled imaginary part", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.imag/1).(Nx.tensor(Complex.new(1, 2)))

      assert_all_close(result, Nx.tensor(2.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.imag/1).(Nx.tensor(1))

      assert_all_close(result, Nx.tensor(0.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.imag/1).(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(result, Nx.tensor([2.0, -4.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    test "integer", %{conformance: opts} do
      result = Nx.imag(Nx.tensor(1))

      assert_all_close(result, Nx.tensor(0.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :bf16
    test "bf16 input", %{conformance: opts} do
      result = Nx.imag(Nx.tensor(1, type: :bf16))

      assert_all_close(result, Nx.tensor(0.0, type: :bf16), opts)
      assert Nx.type(result) == {:bf, 16}
      assert Nx.shape(result) == {}
    end

    test "complex tensor", %{conformance: opts} do
      result = Nx.imag(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(result, Nx.tensor([2.0, -4.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.real/1" do
    @tag :jit
    test "compiled real part", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.real/1).(Nx.tensor(Complex.new(1, 2)))

      assert_all_close(result, Nx.tensor(1.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.real/1).(Nx.tensor(1))

      assert_all_close(result, Nx.tensor(1.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.real/1).(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(result, Nx.tensor([1.0, 2.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    test "integer", %{conformance: opts} do
      result = Nx.real(Nx.tensor(1))

      assert_all_close(result, Nx.tensor(1.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :bf16
    test "bf16 input", %{conformance: opts} do
      result = Nx.real(Nx.tensor(1, type: :bf16))

      assert_all_close(result, Nx.tensor(1.0, type: :bf16), opts)
      assert Nx.type(result) == {:bf, 16}
      assert Nx.shape(result) == {}
    end

    test "complex tensor", %{conformance: opts} do
      result = Nx.real(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(result, Nx.tensor([1.0, 2.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.conjugate/1" do
    @tag :jit
    test "compiled conjugate", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.conjugate/1).(Nx.tensor(Complex.new(1, 2)))

      assert_all_close(result, Nx.tensor(Complex.new(1, -2)), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.conjugate/1).(Nx.tensor(1))

      assert_all_close(result, Nx.tensor(Complex.new(1, -0.0)), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(&Nx.conjugate/1).(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(result, Nx.tensor([Complex.new(1, -2), Complex.new(2, 4)]), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end

    @tag :c64
    test "integer", %{conformance: opts} do
      result = Nx.conjugate(1)

      assert_all_close(result, Nx.tensor(Complex.new(1.0, -0.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :c64
    test "complex tensor", %{conformance: opts} do
      result = Nx.conjugate(Nx.tensor([Complex.new(1, 2), Complex.new(2, -4)]))

      assert_all_close(
        result,
        Nx.tensor([Complex.new(1.0, -2.0), Complex.new(2.0, 4.0)], type: :c64),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.complex/2" do
    @tag :jit
    test "compiled complex results", %{conformance: opts} do
      result = Nx.Defn.jit(fn -> Nx.complex(1, 2) end).()

      assert_all_close(result, Nx.tensor(Complex.new(1, 2)), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}

      result = Nx.Defn.jit(fn -> Nx.broadcast(Nx.complex(1, 2), {3, 3, 3}) end).()

      assert_all_close(result, Nx.broadcast(Complex.new(1, 2), {3, 3, 3}), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3, 3, 3}
    end

    @tag :c64
    test "scalars", %{conformance: opts} do
      result = Nx.complex(Nx.tensor(1), Nx.tensor(2))

      assert_all_close(result, Nx.tensor(Complex.new(1.0, 2.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :c64
    test "tensors", %{conformance: opts} do
      result = Nx.complex(Nx.tensor([1, 2]), Nx.tensor([3, 4]))

      assert_all_close(
        result,
        Nx.tensor([Complex.new(1.0, 3.0), Complex.new(2.0, 4.0)], type: :c64),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.log/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.log(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.2824746, 0.98279375), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.log(Nx.tensor([0.25, 0.5, 1.0, 2.0, 10.0]))

      assert_all_close(
        result,
        Nx.tensor([-1.3862944, -0.6931472, 0.0, 0.6931472, 2.3025851], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.log(Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            -6.907755278982137,
            -0.10536051565782628,
            0.09531017980432493,
            2.0149030205422647,
            13.815510557964274
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.log(Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            -69.07755278982137,
            -23.025850929940457,
            -1.000000500029089e-6,
            9.999994999180668e-7
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "zero and negative values", %{conformance: opts} do
      result = Nx.log(Nx.tensor([0.0, -1.0, 1.0, -0.0]))

      assert_all_close(
        result,
        Nx.tensor([:neg_infinity, :nan, 0.0, :neg_infinity], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, 1.0])

      result = Nx.log(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, 0.0], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.log(Nx.tensor([1, 2, 5, 10]))

      assert_all_close(result, Nx.tensor([0.0, 0.6931472, 1.609438, 2.3025851], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

      result = Nx.log(input)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(0.8047189562170503, 1.1071487177940904),
            Complex.new(1.1123117757621668, 1.7359450042095235)
          ],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[0.25, 0.5], [1.0, 2.0]], names: [:row, :column])

      result = Nx.log(input)

      assert_all_close(
        result,
        Nx.tensor([[-1.3862944, -0.6931472], [0.0, 0.6931472]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.log(input)

      assert_all_close(
        result,
        Nx.tensor([[-0.6931472, 0.0], [0.6931472, 1.3862944]], type: :f32)
        |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.log/1).(Nx.tensor([0.5, 1.0, 2.0]))

      assert_all_close(result, Nx.tensor([-0.6931472, 0.0, 0.6931472], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.sigmoid/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.sigmoid(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.1541476, 0.02545268), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.sigmoid(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.7310585786300049, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.sigmoid(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.7310585786300049, 0.8807970779778823, 0.9525741268224334],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.cos/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.cos(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(-4.1896257, -9.109228), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.cos(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.5403023058681398, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.cos(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.5403023058681398, -0.4161468365471424, -0.9899924966004454],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.sin/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.sin(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(9.154499, -4.168907), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.sin(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.8414709848078965, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.sin(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.8414709848078965, 0.9092974268256817, 0.1411200080598672],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.tan/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.tan(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(-0.0037640256, 1.0032387), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.tan(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(1.557407724654902, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.tan(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.557407724654902, -2.185039863261519, -0.1425465430742778],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.cosh/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.cosh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(-3.7245455, 0.5118226), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.cosh(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(1.5430806348152437, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.cosh(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.5430806348152437, 3.7621956910836314, 10.067661995777765],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.sinh/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.sinh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(-3.5905645, 0.5309211), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.sinh(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(1.1752011936438014, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.sinh(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.1752011936438014, 3.6268604078470186, 10.017874927409903],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.tanh/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.tanh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(0.96538585, -0.009884375), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.tanh(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.7615941559557649, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.tanh(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.7615941559557649, 0.9640275800758169, 0.9950547536867305],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.acos/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.acos(Nx.tensor(Complex.new(1, 1)))

      assert_all_close(result, Nx.tensor(Complex.new(0.9045569, -1.061275), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.acos(Nx.tensor(0.1, type: :f64))

      assert_all_close(result, Nx.tensor(1.4706289056333368, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.acos(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.4706289056333368, 1.0471975511965976, 0.45102681179626236],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.asin/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.asin(Nx.tensor(Complex.new(1, 1)))

      assert_all_close(result, Nx.tensor(Complex.new(0.66623944, 1.061275), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.asin(Nx.tensor(0.1, type: :f64))

      assert_all_close(result, Nx.tensor(0.1001674211615598, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.asin(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.1001674211615598, 0.5235987755982988, 1.1197695149986342],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.atan/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.atan(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.409921, 0.22907269), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.atan(Nx.tensor(0.1, type: :f64))

      assert_all_close(result, Nx.tensor(0.09966865249116204, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.atan(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.09966865249116204, 0.46364760900080615, 0.7328151017865067],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.asinh/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.asinh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.968638, 0.9646585), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.asinh(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.881373587019543, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.asinh(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.881373587019543, 1.4436354751788103, 1.8184464592320668],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.atanh/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.atanh(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(0.14694667, 1.3389726), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.atanh(Nx.tensor(0.1, type: :f64))

      assert_all_close(result, Nx.tensor(0.10033534773107558, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.atanh(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.10033534773107558, 0.5493061443340549, 1.4722194895832204],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.sqrt/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.6741493, 0.8959775), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0]))

      assert_all_close(result, Nx.tensor([0.5, 1.0, 1.4142135, 3.0, 10.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            0.03162277660168379,
            0.9486832980505138,
            1.0488088481701516,
            2.7386127875258306,
            1.0e3
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.0e-15, 1.0e-5, 0.999999499999875, 1.000000499999875], type: :f64),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "zero and negative values", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor([0.0, -0.0, -1.0, -1.0e-10]))

      assert_all_close(
        result,
        Nx.tensor([0.0, -0.0, :nan, :nan], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

      result = Nx.sqrt(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, :nan, 1.0], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.sqrt(Nx.tensor([0, 1, 4, 10]))

      assert_all_close(result, Nx.tensor([0.0, 1.0, 2.0, 3.1622777], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)

      result = Nx.sqrt(input)

      assert_all_close(
        result,
        Nx.tensor([Complex.new(1.272019649514069, 0.7861513777574233), Complex.new(0.0, 2.0)],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

      result = Nx.sqrt(input)

      assert_all_close(
        result,
        Nx.tensor([[0.5, 1.0], [1.4142135, 3.0]], type: :f32, names: [:row, :column]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.sqrt(input)

      assert_all_close(
        result,
        Nx.tensor([[0.70710677, 1.0], [1.4142135, 2.0]], type: :f32) |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.sqrt/1).(Nx.tensor([0.25, 1.0, 4.0]))

      assert_all_close(result, Nx.tensor([0.5, 1.0, 2.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.rsqrt/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(0.46432546, -0.24849944), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0]))

      assert_all_close(
        result,
        Nx.tensor([2.0, 1.0, 0.70710677, 0.33333334, 0.1], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            31.622776601683796,
            1.0540925533894598,
            0.9534625892455922,
            0.3651483716701107,
            0.001
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [999_999_999_999_999.9, 99999.99999999999, 1.0000005000003749, 0.999999500000375],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "zero and negative values", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor([0.0, -0.0, -1.0, -1.0e-10]))

      assert_all_close(
        result,
        Nx.tensor([:infinity, :neg_infinity, :nan, :nan], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

      result = Nx.rsqrt(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, 0.0, :nan, 1.0], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.rsqrt(Nx.tensor([1, 4, 9, 16]))

      assert_all_close(result, Nx.tensor([1.0, 0.5, 0.33333334, 0.25], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)

      result = Nx.rsqrt(input)

      assert_all_close(
        result,
        Nx.tensor(
          [Complex.new(0.5688644810057831, -0.3515775842541429), Complex.new(0.0, -0.5)],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

      result = Nx.rsqrt(input)

      assert_all_close(
        result,
        Nx.tensor([[2.0, 1.0], [0.70710677, 0.33333334]], type: :f32, names: [:row, :column]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.rsqrt(input)

      assert_all_close(
        result,
        Nx.tensor([[1.4142135, 1.0], [0.70710677, 0.5]], type: :f32) |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.rsqrt/1).(Nx.tensor([0.25, 1.0, 4.0]))

      assert_all_close(result, Nx.tensor([2.0, 1.0, 0.5], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.cbrt/1" do
    @tag :c64
    test "complex scalar", %{conformance: opts} do
      result = Nx.cbrt(Nx.tensor(Complex.new(2, 3)))

      assert_all_close(result, Nx.tensor(Complex.new(1.4518566, 0.49340352), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.cbrt(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(1.0, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.cbrt(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([1.0, 1.2599210498948732, 1.4422495703074083], type: :f64, names: [:x]),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.log2/1" do
    @tag :f16
    @tag :f64
    @tag :c64
    test "equals log/2 with base 2", %{conformance: opts} do
      for type <- [f: 16, f: 64, c: 64] do
        input = Nx.tensor([2, 8, 1024], type: type)

        result = Nx.log2(input)

        assert_all_close(result, Nx.log(input, 2), opts)
        assert Nx.type(result) == type
        assert Nx.shape(result) == {3}
      end
    end

    test "powers of two", %{conformance: opts} do
      result = Nx.log2(Nx.tensor([1, 2, 4, 8]))

      assert_all_close(result, Nx.tensor([0.0, 1.0, 2.0, 3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.log10/1" do
    @tag :f16
    @tag :f64
    @tag :c64
    test "equals log/2 with base 10", %{conformance: opts} do
      for type <- [f: 16, f: 64, c: 64] do
        input = Nx.tensor([10, 100, 1000], type: type)

        result = Nx.log10(input)

        assert_all_close(result, Nx.log(input, 10), opts)
        assert Nx.type(result) == type
        assert Nx.shape(result) == {3}
      end
    end

    test "powers of ten", %{conformance: opts} do
      result = Nx.log10(Nx.tensor([1, 10, 100, 1000]))

      assert_all_close(result, Nx.tensor([0.0, 1.0, 2.0, 3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end
  end

  describe "Nx.bitwise_not/1" do
    @tag :s8
    test "named s8 tensor" do
      result = Nx.bitwise_not(Nx.tensor([-1, 0, 1], type: :s8, names: [:x]))

      assert_equal(result, Nx.tensor([0, -1, -2], type: :s8, names: [:x]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end

    @tag :u8
    test "named u8 tensor" do
      result = Nx.bitwise_not(Nx.tensor([0, 1, 254, 255], type: :u8, names: [:x]))

      assert_equal(result, Nx.tensor([255, 254, 1, 0], type: :u8, names: [:x]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.ceil/1" do
    test "named tensor", %{conformance: opts} do
      result = Nx.ceil(Nx.tensor([-1.5, -0.5, 0.5, 1.5], names: [:x]))

      assert_all_close(result, Nx.tensor([-1.0, -0.0, 1.0, 2.0], type: :f32, names: [:x]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    test "NaN and infinities", %{conformance: opts} do
      result = Nx.ceil(Nx.tensor([:nan, :infinity, :neg_infinity]))

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, :neg_infinity], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.count_leading_zeros/1" do
    test "one" do
      result = Nx.count_leading_zeros(1)

      assert_equal(result, Nx.tensor(31, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "negative one" do
      result = Nx.count_leading_zeros(-1)

      assert_equal(result, Nx.tensor(0, type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}
    end

    test "named s32 tensor" do
      result = Nx.count_leading_zeros(Nx.tensor([0, 0xF, 0xFF, 0xFFFF], names: [:x]))

      assert_equal(result, Nx.tensor([32, 28, 24, 16], type: :s32, names: [:x]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    @tag :u32
    test "u32 values" do
      result =
        Nx.count_leading_zeros(Nx.tensor([0xF0000000, 0x0F000000], type: :u32, names: [:x]))

      assert_equal(result, Nx.tensor([0, 4], type: :u32, names: [:x]))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [:x]
    end

    @tag :s64
    test "s64 values" do
      result = Nx.count_leading_zeros(Nx.tensor([0, 0xF, 0xFF, 0xFFFF], type: :s64, names: [:x]))

      assert_equal(result, Nx.tensor([64, 60, 56, 48], type: :s64, names: [:x]))
      assert Nx.type(result) == {:s, 64}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    @tag :s16
    test "s16 values" do
      result = Nx.count_leading_zeros(Nx.tensor([0, 0xF, 0xFF, -1], type: :s16, names: [:x]))

      assert_equal(result, Nx.tensor([16, 12, 8, 0], type: :s16, names: [:x]))
      assert Nx.type(result) == {:s, 16}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    @tag :s8
    test "s8 values" do
      result =
        Nx.count_leading_zeros(
          Nx.tensor([0, 1, 2, 4, 8, 16, 32, 64, -1, -128], type: :s8, names: [:x])
        )

      assert_equal(result, Nx.tensor([8, 7, 6, 5, 4, 3, 2, 1, 0, 0], type: :s8, names: [:x]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {10}
      assert Nx.names(result) == [:x]
    end

    @tag :u8
    test "u8 values" do
      result =
        Nx.count_leading_zeros(
          Nx.tensor([0, 1, 2, 4, 8, 16, 32, 64, 128], type: :u8, names: [:x])
        )

      assert_equal(result, Nx.tensor([8, 7, 6, 5, 4, 3, 2, 1, 0], type: :u8, names: [:x]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {9}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.erf/1" do
    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.erf(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.8427007929497148, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.erf(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.8427007929497148, 0.9953222650189527, 0.9999779095030015],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.erf_inv/1" do
    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.erf_inv(Nx.tensor(0.1, type: :f64))

      assert_all_close(result, Nx.tensor(0.08885599049425767, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.erf_inv(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.08885599049425767, 0.47693627620446977, 1.1630871536766743],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.erfc/1" do
    @tag :f64
    test "scalar", %{conformance: opts} do
      result = Nx.erfc(Nx.tensor(1, type: :f64))

      assert_all_close(result, Nx.tensor(0.15729920705028516, type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "named tensor", %{conformance: opts} do
      result = Nx.erfc(Nx.tensor([1, 2, 3], names: [:x], type: :f64))

      assert_all_close(
        result,
        Nx.tensor([0.15729920705028516, 0.0046777349810472645, 2.2090496998585438e-5],
          type: :f64,
          names: [:x]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.floor/1" do
    test "named tensor", %{conformance: opts} do
      result = Nx.floor(Nx.tensor([-1.5, -0.5, 0.5, 1.5], names: [:x]))

      assert_all_close(result, Nx.tensor([-2.0, -1.0, 0.0, 1.0], type: :f32, names: [:x]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    test "NaN and infinities", %{conformance: opts} do
      result = Nx.floor(Nx.tensor([:nan, :infinity, :neg_infinity]))

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, :neg_infinity], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.is_infinity/1" do
    @tag :u8
    test "real values" do
      result = Nx.is_infinity(Nx.tensor([:infinity, :nan, :neg_infinity, 1, 0]))

      assert_equal(result, Nx.tensor([1, 0, 1, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {5}
    end

    @tag :u8
    test "complex values" do
      result = Nx.is_infinity(Nx.tensor([:infinity, 1, Complex.new(0, :infinity), :neg_infinity]))

      assert_equal(result, Nx.tensor([1, 0, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {4}
    end

    @tag :u8
    test "integers" do
      result = Nx.is_infinity(Nx.tensor([1, 0]))

      assert_equal(result, Nx.tensor([0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.is_nan/1" do
    @tag :u8
    test "real values" do
      result = Nx.is_nan(Nx.tensor([:nan, 1, 0]))

      assert_equal(result, Nx.tensor([1, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :u8
    test "complex values" do
      result = Nx.is_nan(Nx.tensor([:nan, :infinity, Complex.new(0, :nan)]))

      assert_equal(result, Nx.tensor([1, 0, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :u8
    test "integers" do
      result = Nx.is_nan(Nx.tensor([1, 0]))

      assert_equal(result, Nx.tensor([0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.log/2" do
    test "integer base", %{conformance: opts} do
      result = Nx.log(Nx.tensor([3, 9, 27, 81]), 3)

      assert_all_close(result, Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f64
    test "keeps the input tensor's f64 precision when given a number base" do
      input = Nx.tensor([2.0, 8.0, 1024.0], type: :f64)

      result = Nx.log(input, 2)

      assert_all_close(result, Nx.tensor([1.0, 3.0, 10.0], type: :f64),
        atol: 1.0e-15,
        rtol: 1.0e-15
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :f64
    test "merges types with a tensor base" do
      input = Nx.tensor([4.0, 8.0])

      result = Nx.log(input, Nx.tensor(2.0, type: :f64))

      assert_all_close(result, Nx.tensor([2.0, 3.0], type: :f64), atol: 1.0e-4, rtol: 1.0e-4)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.negate/1" do
    test "s32 tensor" do
      result = Nx.negate(Nx.tensor([-1, 0, 1]))

      assert_equal(result, Nx.tensor([1, 0, -1], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    test "f32 tensor", %{conformance: opts} do
      result = Nx.negate(Nx.tensor([1.0, 2.0, 3.0], type: :f32))

      assert_all_close(result, Nx.tensor([-1.0, -2.0, -3.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :u8
    test "named u8 tensor" do
      result = Nx.negate(Nx.tensor([0, 1, 2], type: :u8, names: [:x]))

      assert_equal(result, Nx.tensor([0, 255, 254], type: :u8, names: [:x]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:x]
    end
  end

  describe "Nx.phase/1" do
    @tag :skip_cuda
    test "complex number", %{conformance: opts} do
      result = Nx.phase(Complex.new(1, 2))

      assert_all_close(result, Nx.tensor(1.1071488, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "integer", %{conformance: opts} do
      result = Nx.phase(1)

      assert_all_close(result, Nx.tensor(0.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :skip_cuda
    test "complex tensor", %{conformance: opts} do
      import Nx, only: [sigil_VEC: 2]

      result = Nx.phase(~VEC[1+2i -2+1i])

      assert_all_close(result, Nx.tensor([1.1071488, 2.6779451], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end
  end

  describe "Nx.round/1" do
    test "named tensor", %{conformance: opts} do
      result = Nx.round(Nx.tensor([-1.5, -0.5, 0.5, 1.5], names: [:x]))

      assert_all_close(result, Nx.tensor([-2.0, -1.0, 1.0, 2.0], type: :f32, names: [:x]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:x]
    end

    test "NaN and infinities", %{conformance: opts} do
      result = Nx.round(Nx.tensor([:nan, :infinity, :neg_infinity]))

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, :neg_infinity], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.expm1/1" do
    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.expm1(Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25]))

      assert_all_close(
        result,
        Nx.tensor([-0.917915, -0.39346933, 0.0, 1.7182819, 24.79034], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.expm1(Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            -0.9999546000702375,
            -0.09516258196404048,
            0.10517091807564771,
            6.38905609893065,
            485_165_194.4097903
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.expm1(Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            1.000000082740371e-10,
            -1.000000082740371e-10,
            1.0000050000069649e-5,
            -9.999950000172397e-6
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "overflow and underflow", %{conformance: opts} do
      result = Nx.expm1(Nx.tensor([89.0, -110.0, 88.0, -20.0]))

      assert_all_close(result, Nx.tensor([:infinity, -1.0, 1.6516363e38, -1.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])

      result = Nx.expm1(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, -1.0, 1.7182819], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.expm1(Nx.tensor([0, 1, -2, 3]))

      assert_all_close(
        result,
        Nx.tensor([0.0, 1.7182819, -0.86466473, 19.085537], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

      result = Nx.expm1(input)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(-2.1312043837568133, 2.4717266720048188),
            Complex.new(-1.6004608020736253, 0.08559361158720341)
          ],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

      result = Nx.expm1(input)

      assert_all_close(
        result,
        Nx.tensor([[-0.917915, -0.39346933], [0.0, 1.7182819]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.expm1(input)

      assert_all_close(
        result,
        Nx.tensor([[0.6487213, 1.7182819], [6.389056, 53.59815]], type: :f32)
        |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.expm1/1).(Nx.tensor([0.0, 0.5, 1.0]))

      assert_all_close(result, Nx.tensor([0.0, 0.6487213, 1.7182819], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end

  describe "Nx.log1p/1" do
    @tag :f32
    test "real values", %{conformance: opts} do
      result = Nx.log1p(Nx.tensor([-0.75, -0.5, 0.0, 1.0, 9.0]))

      assert_all_close(
        result,
        Nx.tensor([-1.3862944, -0.6931472, 0.0, 0.6931472, 2.3025851], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "double precision", %{conformance: opts} do
      result = Nx.log1p(Nx.tensor([-0.9, -0.1, 0.1, 2.0, 1.0e6], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            -2.302585092994046,
            -0.10536051565782628,
            0.09531017980432493,
            1.0986122886681098,
            13.815511557963774
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {5}
    end

    @tag :f64
    test "near zero or one", %{conformance: opts} do
      result = Nx.log1p(Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64))

      assert_all_close(
        result,
        Nx.tensor(
          [
            1.000000082690371e-10,
            -1.000000082790371e-10,
            9.999950000398841e-6,
            -1.0000050000287824e-5
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "the lower domain boundary", %{conformance: opts} do
      result = Nx.log1p(Nx.tensor([-1.0, -2.0, 0.0, -0.9999]))

      assert_all_close(
        result,
        Nx.tensor([:neg_infinity, :nan, 0.0, -9.210175], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f32
    @tag :nan_inf
    test "NaN and infinity", %{conformance: opts} do
      input = Nx.tensor([:nan, :infinity, 1.0])

      result = Nx.log1p(input)

      assert_all_close(
        result,
        Nx.tensor([:nan, :infinity, 0.6931472], type: :f32),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :s32
    test "promotes integers to floats", %{conformance: opts} do
      result = Nx.log1p(Nx.tensor([0, 1, 2, 9]))

      assert_all_close(
        result,
        Nx.tensor([0.0, 0.6931472, 1.0986123, 2.3025851], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :c128
    @tag :complex
    test "complex values", %{conformance: opts} do
      input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)

      result = Nx.log1p(input)

      assert_all_close(
        result,
        Nx.tensor(
          [
            Complex.new(1.039720770839918, 0.7853981633974483),
            Complex.new(1.1123117757621668, 1.4056476493802699)
          ],
          type: :c128
        ),
        opts
      )

      assert Nx.type(result) == {:c, 128}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "keeps axis names", %{conformance: opts} do
      input = Nx.tensor([[-0.75, -0.5], [0.0, 1.0]], names: [:row, :column])

      result = Nx.log1p(input)

      assert_all_close(
        result,
        Nx.tensor([[-1.3862944, -0.6931472], [0.0, 0.6931472]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)

      result = Nx.log1p(input)

      assert_all_close(
        result,
        Nx.tensor([[0.4054651, 0.6931472], [1.0986123, 1.609438]], type: :f32)
        |> Nx.vectorize(:batch),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      result = Nx.Defn.jit(&Nx.log1p/1).(Nx.tensor([0.0, 0.5, 1.0]))

      assert_all_close(result, Nx.tensor([0.0, 0.4054651, 0.6931472], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end
  end
end
