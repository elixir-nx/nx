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
  end
end
