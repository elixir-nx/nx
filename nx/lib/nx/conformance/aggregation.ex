defmodule Nx.Conformance.Aggregation do
  @moduledoc false

  defmacro __using__(_) do
    quote do
      @moduletag group: :aggregation

      conformance_describe {Nx, :standard_deviation, 2} do
        @tag :f64
        conformance_test "sample deviation" do
          input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)
          assert_conforms(&Nx.standard_deviation(&1, ddof: 1), [input])
        end

        @tag :f32
        conformance_test "population deviation" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.standard_deviation(&1, []), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true, ddof: 1]
          assert_conforms(&Nx.standard_deviation(&1, opts), [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.standard_deviation(&1, axes: [0]), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.standard_deviation(&1, axes: [1]), [input], jit: true)
        end

        @tag :f32
        @tag :jit
        conformance_test "small spread around a large mean" do
          input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])
          assert_conforms(&Nx.standard_deviation(&1, []), [input], jit: true)
        end
      end

      conformance_describe {Nx, :reduce, 4} do
        @describetag :callback_fun

        @tag :f32
        conformance_test "full reduction" do
          input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])
          assert_conforms(fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end, [input])
        end

        @tag :f64
        conformance_test "sums repeated tenths" do
          input = Nx.broadcast(Nx.tensor(0.1, type: :f64), {128})
          assert_conforms(fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end, [input])
        end

        @tag :s32
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1, -2, 3], [4, 5, 6]])
          opts = [axes: [1], keep_axes: true]
          assert_conforms(fn t -> Nx.reduce(t, 1, opts, &Nx.multiply/2) end, [input])
        end
      end
    end
  end
end
