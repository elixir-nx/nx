defmodule Nx.Conformance.AggregationTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.standard_deviation/2" do
    @tag :f64
    test "sample deviation", %{conformance: opts} do
      input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

      result = Nx.standard_deviation(input, ddof: 1)

      assert_all_close(result, Nx.tensor(3.5612205304735998, type: :f64), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f32
    test "population deviation", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      result = Nx.standard_deviation(input, [])

      assert_all_close(result, Nx.tensor(2.5495098, type: :f32), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "keeps the reduced axis", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])

      result = Nx.standard_deviation(input, axes: [:column], keep_axes: true, ddof: 1)

      assert_all_close(
        result,
        Nx.tensor([[1.5275253], [0.0]], type: :f32, names: [:row, :column]),
        opts
      )

      assert Nx.names(result) == [:row, :column]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

      assert_all_close(
        Nx.standard_deviation(input, axes: [0]),
        Nx.tensor([1.0, 2.0], type: :f32) |> Nx.vectorize(:batch),
        opts
      )
    end

    @tag :f32
    @tag :jit
    test "compiled", %{conformance: opts} do
      input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

      assert_all_close(
        Nx.Defn.jit(&Nx.standard_deviation(&1, axes: [1])).(input),
        Nx.tensor([1.0, 2.0], type: :f32),
        opts
      )
    end

    @tag :f32
    @tag :jit
    test "small spread around a large mean", %{conformance: opts} do
      input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])

      result = Nx.Defn.jit(&Nx.standard_deviation(&1, [])).(input)

      assert_all_close(result, Nx.tensor(0.40000075, type: :f32), opts)
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.reduce/4" do
    @describetag :callback_fun

    @tag :f32
    test "full reduction", %{conformance: opts} do
      input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])

      result = Nx.reduce(input, 0.0, [], &Nx.add/2)

      assert_all_close(result, Nx.tensor(3.0, type: :f32), opts)
      assert Nx.shape(result) == {}
    end

    @tag :f64
    test "keeps f64 precision" do
      # f32 rounds each element to 1.0, and the f64 sum is exact in any order
      input = Nx.broadcast(Nx.tensor(1.0 + 2 ** -40, type: :f64), {128})

      result = Nx.reduce(input, 0.0, [], &Nx.add/2)

      assert_equal(result, Nx.tensor(128.0 + 2 ** -33, type: :f64))
      assert Nx.shape(result) == {}
    end

    @tag :s32
    test "keeps the reduced axis" do
      input = Nx.tensor([[1, -2, 3], [4, 5, 6]])

      result = Nx.reduce(input, 1, [axes: [1], keep_axes: true], &Nx.multiply/2)

      assert_equal(result, Nx.tensor([[-6], [120]], type: :s32))
      assert Nx.type(result) == {:s, 32}
    end
  end
end
