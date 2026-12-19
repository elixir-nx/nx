defmodule Nx.Conformance.ElementWise do
  @moduledoc false

  defmacro __using__(_) do
    quote do
      @moduletag group: :element_wise

      conformance_describe {Nx, :acosh, 1} do
        @tag :f64
        conformance_test "near one" do
          input = Nx.tensor([1.0, 1.00000001, 1.5, 12.0], type: :f64)
          assert_conforms(&Nx.acosh/1, [input])
        end

        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.acosh/1, [Nx.tensor([1.0, 1.25, 2.0, 128.0])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(2, -1)], type: :c128)
          assert_conforms(&Nx.acosh/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 9.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.acosh/1, [input])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN, infinity and values below one" do
          assert_conforms(&Nx.acosh/1, [Nx.tensor([:nan, :infinity, 0.5, -1.0])])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.acosh/1, [Nx.tensor([1.0, 1.5, 2.0])], jit: true)
        end
      end

      conformance_describe {Nx, :atan2, 2} do
        @tag :f64
        conformance_test "all four quadrants" do
          y = Nx.tensor([1, 1, -1, -1], type: :f64)
          x = Nx.tensor([2, -2, -2, 2], type: :f64)
          assert_conforms(&Nx.atan2/2, [y, x])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "broadcasts a scalar over named axes" do
          y = Nx.tensor([[1.0, 0.0], [-1.0, 2.0]], names: [:row, :column])
          assert_conforms(&Nx.atan2/2, [y, Nx.tensor(-2.0)])
        end

        @tag :f64
        @tag :signed_zero
        conformance_test "signed zeros" do
          y = Nx.tensor([0.0, -0.0, 0.0, -0.0], type: :f64)
          x = Nx.tensor([0.0, 0.0, -0.0, -0.0], type: :f64)
          result = assert_conforms(&Nx.atan2/2, [y, x])
          assert <<0::native-64, 0x8000000000000000::native-64, _::binary>> = Nx.to_binary(result)
        end

        @tag :f32
        @tag :vectorized
        conformance_test "different vectorized axes" do
          y = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:rows)
          x = Nx.tensor([1.0, -1.0, 2.0]) |> Nx.vectorize(:columns)
          assert_conforms(&Nx.atan2/2, [y, x])
        end
      end

      conformance_describe {Nx, :population_count, 1} do
        @tag :s8
        conformance_test "signed bytes" do
          assert_conforms(&Nx.population_count/1, [Nx.tensor([-128, -1, 0, 127], type: :s8)])
        end

        @tag :u8
        conformance_test "unsigned bytes" do
          assert_conforms(&Nx.population_count/1, [Nx.tensor([0, 1, 170, 255], type: :u8)])
        end

        @tag :s32
        conformance_test "signed 32-bit integers" do
          assert_conforms(&Nx.population_count/1, [Nx.tensor([-2_147_483_648, -1, 0, 42])])
        end

        @tag :s64
        conformance_test "signed 64-bit integers" do
          input = Nx.tensor([-9_223_372_036_854_775_808, -1, 0, 0xFFFFFFFF000000], type: :s64)
          assert_conforms(&Nx.population_count/1, [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0, 1], [-1, -2]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.population_count/1, [input])
        end
      end

      conformance_describe {Nx, :exp, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "overflow and underflow" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([89.0, -110.0, 88.0, -87.0])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])
          assert_conforms(&Nx.exp/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([0, 1, -2, 3])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)
          assert_conforms(&Nx.exp/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

          assert_conforms(&Nx.exp/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.exp/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.exp/1, [Nx.tensor([0.0, 0.5, 1.0])], jit: true)
        end
      end

      conformance_describe {Nx, :expm1, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.expm1/1, [Nx.tensor([-2.5, -0.5, 0.0, 1.0, 3.25])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.expm1/1, [Nx.tensor([-10.0, -0.1, 0.1, 2.0, 20.0], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.expm1/1, [
            Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)
          ])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "overflow and underflow" do
          assert_conforms(&Nx.expm1/1, [Nx.tensor([89.0, -110.0, 88.0, -20.0])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])
          assert_conforms(&Nx.expm1/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.expm1/1, [Nx.tensor([0, 1, -2, 3])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)
          assert_conforms(&Nx.expm1/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[-2.5, -0.5], [0.0, 1.0]], names: [:row, :column])

          assert_conforms(&Nx.expm1/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.expm1/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.expm1/1, [Nx.tensor([0.0, 0.5, 1.0])], jit: true)
        end
      end

      conformance_describe {Nx, :log, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.log/1, [Nx.tensor([0.25, 0.5, 1.0, 2.0, 10.0])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.log/1, [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.log/1, [
            Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
          ])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "zero and negative values" do
          assert_conforms(&Nx.log/1, [Nx.tensor([0.0, -1.0, 1.0, -0.0])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, 1.0])
          assert_conforms(&Nx.log/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.log/1, [Nx.tensor([1, 2, 5, 10])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)
          assert_conforms(&Nx.log/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[0.25, 0.5], [1.0, 2.0]], names: [:row, :column])

          assert_conforms(&Nx.log/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.log/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.log/1, [Nx.tensor([0.5, 1.0, 2.0])], jit: true)
        end
      end

      conformance_describe {Nx, :log1p, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.log1p/1, [Nx.tensor([-0.75, -0.5, 0.0, 1.0, 9.0])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.log1p/1, [Nx.tensor([-0.9, -0.1, 0.1, 2.0, 1.0e6], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.log1p/1, [
            Nx.tensor([1.0e-10, -1.0e-10, 1.0e-5, -1.0e-5], type: :f64)
          ])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "the lower domain boundary" do
          assert_conforms(&Nx.log1p/1, [Nx.tensor([-1.0, -2.0, 0.0, -0.9999])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, 1.0])
          assert_conforms(&Nx.log1p/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.log1p/1, [Nx.tensor([0, 1, 2, 9])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-0.5, 3)], type: :c128)
          assert_conforms(&Nx.log1p/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[-0.75, -0.5], [0.0, 1.0]], names: [:row, :column])

          assert_conforms(&Nx.log1p/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.log1p/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.log1p/1, [Nx.tensor([0.0, 0.5, 1.0])], jit: true)
        end
      end

      conformance_describe {Nx, :sqrt, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.sqrt/1, [Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.sqrt/1, [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.sqrt/1, [
            Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
          ])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "zero and negative values" do
          assert_conforms(&Nx.sqrt/1, [Nx.tensor([0.0, -0.0, -1.0, -1.0e-10])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])
          assert_conforms(&Nx.sqrt/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.sqrt/1, [Nx.tensor([0, 1, 4, 10])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)
          assert_conforms(&Nx.sqrt/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

          assert_conforms(&Nx.sqrt/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.sqrt/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.sqrt/1, [Nx.tensor([0.25, 1.0, 4.0])], jit: true)
        end
      end

      conformance_describe {Nx, :rsqrt, 1} do
        @tag :f32
        conformance_test "real values" do
          assert_conforms(&Nx.rsqrt/1, [Nx.tensor([0.25, 1.0, 2.0, 9.0, 100.0])])
        end

        @tag :f64
        conformance_test "double precision" do
          assert_conforms(&Nx.rsqrt/1, [Nx.tensor([1.0e-3, 0.9, 1.1, 7.5, 1.0e6], type: :f64)])
        end

        @tag :f64
        conformance_test "near zero or one" do
          assert_conforms(&Nx.rsqrt/1, [
            Nx.tensor([1.0e-30, 1.0e-10, 0.999999, 1.000001], type: :f64)
          ])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "zero and negative values" do
          assert_conforms(&Nx.rsqrt/1, [Nx.tensor([0.0, -0.0, -1.0, -1.0e-10])])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "NaN and infinity" do
          input = Nx.tensor([:nan, :infinity, :neg_infinity, 1.0])
          assert_conforms(&Nx.rsqrt/1, [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          assert_conforms(&Nx.rsqrt/1, [Nx.tensor([1, 4, 9, 16])])
        end

        @tag :c128
        @tag :complex
        conformance_test "complex values" do
          input = Nx.tensor([Complex.new(1, 2), Complex.new(-4, 0)], type: :c128)
          assert_conforms(&Nx.rsqrt/1, [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps axis names" do
          input = Nx.tensor([[0.25, 1.0], [2.0, 9.0]], names: [:row, :column])

          assert_conforms(&Nx.rsqrt/1, [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0.5, 1.0], [2.0, 4.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.rsqrt/1, [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          assert_conforms(&Nx.rsqrt/1, [Nx.tensor([0.25, 1.0, 4.0])], jit: true)
        end
      end
    end
  end
end
