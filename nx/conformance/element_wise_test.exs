defmodule Nx.Conformance.ElementWiseTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, __conformance__: 1]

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

      assert_all_close(
        Nx.atan2(y, Nx.tensor(-2.0)),
        Nx.tensor([[2.6779451, 3.1415927], [-2.6779451, 2.3561945]],
          type: :f32,
          names: [:row, :column]
        ),
        opts
      )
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

      assert <<0::native-64, 0x8000000000000000::native-64, _::binary>> = Nx.to_binary(result)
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
    test "signed bytes", %{conformance: opts} do
      assert_all_close(
        Nx.population_count(Nx.tensor([-128, -1, 0, 127], type: :s8)),
        Nx.tensor([1, 8, 0, 7], type: :s8),
        opts
      )
    end

    @tag :u8
    test "unsigned bytes", %{conformance: opts} do
      assert_all_close(
        Nx.population_count(Nx.tensor([0, 1, 170, 255], type: :u8)),
        Nx.tensor([0, 1, 4, 8], type: :u8),
        opts
      )
    end

    @tag :s32
    test "signed 32-bit integers", %{conformance: opts} do
      assert_all_close(
        Nx.population_count(Nx.tensor([-2_147_483_648, -1, 0, 42])),
        Nx.tensor([1, 32, 0, 3], type: :s32),
        opts
      )
    end

    @tag :s64
    test "signed 64-bit integers", %{conformance: opts} do
      input = Nx.tensor([-9_223_372_036_854_775_808, -1, 0, 0xFFFFFFFF000000], type: :s64)
      assert_all_close(Nx.population_count(input), Nx.tensor([1, 64, 0, 32], type: :s64), opts)
    end

    @tag :s32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[0, 1], [-1, -2]]) |> Nx.vectorize(:batch)

      assert_all_close(
        Nx.population_count(input),
        Nx.tensor([[0, 1], [32, 31]], type: :s32) |> Nx.vectorize(:batch),
        opts
      )
    end
  end
end
