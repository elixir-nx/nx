defmodule Nx.Conformance.ArithmeticTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]

  setup :__conformance__

  describe "Nx.clip/3" do
    @tag :jit
    test "compiled with both bounds" do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]])

      result = Nx.Defn.jit(fn value -> Nx.clip(value, 2, 4) end).(input)

      assert_equal(result, Nx.tensor([[2, 2, 3], [4, 4, 4]]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]])

      result = Nx.Defn.jit(fn value -> Nx.clip(value, 2.0, 3) end).(input)

      assert_all_close(result, Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled with tensor bounds", %{conformance: opts} do
      input = Nx.tensor([[1, 2, 3], [4, 5, 6]])

      result =
        Nx.Defn.jit(fn value -> Nx.clip(value, Nx.tensor(2.0), Nx.max(1.0, 3.0)) end).(input)

      assert_all_close(result, Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :jit
    test "compiled with float input", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

      result = Nx.Defn.jit(fn value -> Nx.clip(value, 2, 4) end).(input)

      assert_all_close(result, Nx.tensor([[2.0, 2.0, 3.0], [4.0, 4.0, 4.0]]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f32
    @tag :nan_inf
    test "infinite bounds", %{conformance: opts} do
      input = Nx.tensor([1.0, 2.0, 3.0])

      result = Nx.clip(input, Nx.Constants.neg_infinity(), Nx.Constants.infinity())

      assert_all_close(result, input, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :nan_inf
    test "propagates NaN from any argument", %{conformance: opts} do
      nan = Nx.Constants.nan()
      opts = Keyword.merge([equal_nan: true], opts)

      result = Nx.clip(Nx.tensor([:nan, 1.0, 5.0]), 0.0, 2.0)

      assert_all_close(result, Nx.tensor([:nan, 1.0, 2.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}

      for {min, max} <- [{nan, 2.0}, {0.0, nan}] do
        result = Nx.clip(Nx.tensor(1.0), min, max)

        assert_all_close(result, nan, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {}
      end
    end

    @tag :named_axes
    test "named integer matrix" do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

      result = Nx.clip(t, 2, 4)

      assert_equal(result, Nx.tensor([[2, 2, 3], [4, 4, 4]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "named matrix with mixed bounds", %{conformance: opts} do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

      result = Nx.clip(t, 2.0, 3)

      assert_all_close(
        result,
        Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]], names: [:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "named matrix with tensor bounds", %{conformance: opts} do
      t = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

      result = Nx.clip(t, Nx.tensor(2.0), Nx.max(1.0, 3.0))

      assert_all_close(
        result,
        Nx.tensor([[2.0, 2.0, 3.0], [3.0, 3.0, 3.0]], names: [:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :vectorized
    test "vectorized float input", %{conformance: opts} do
      input =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [nil, :y])
        |> Nx.vectorize(:x)

      result = Nx.clip(input, 1, 4)

      expected =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]], names: [:x, :y])
        |> Nx.vectorize([:x])

      assert_all_close(result, expected, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:y]
    end

    @tag :f32
    @tag :named_axes
    test "clips a float matrix at either bound", %{conformance: opts} do
      input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])

      cases = [
        {{2, 6.0}, Nx.tensor([[2.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])},
        {{1, 4}, Nx.tensor([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]], names: [:x, :y])}
      ]

      for {{min, max}, expected} <- cases do
        result = Nx.clip(input, min, max)

        assert_all_close(result, expected, opts)
        assert Nx.type(result) == {:f, 32}
        assert Nx.shape(result) == {2, 3}
        assert Nx.names(result) == [:x, :y]
      end
    end
  end

  describe "Nx.logical_not/1" do
    @tag :jit
    test "compiled" do
      input = Nx.tensor([-2, -1, 0, 1, 2])

      result = Nx.Defn.jit(fn a -> Nx.logical_not(a) end).(input)

      assert_equal(result, Nx.tensor([0, 0, 1, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {5}
    end

    @tag :f32
    @tag :named_axes
    test "float vector" do
      input = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])

      result = Nx.logical_not(input)

      assert_equal(result, Nx.tensor([0, 1, 0], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.logical_and/2" do
    @tag :jit
    test "compiled with integer and float vectors" do
      column = Nx.tensor([[-1], [0], [1]])
      expected = Nx.tensor([[1, 0, 1], [0, 0, 0], [1, 0, 1]], type: :u8)

      for left <- [Nx.tensor([-1, 0, 1]), Nx.tensor([-1.0, 0.0, 1.0])] do
        result = Nx.Defn.jit(fn a, b -> Nx.logical_and(a, b) end).(left, column)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == {3, 3}
      end
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts a float vector and an integer column" do
      left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
      right = Nx.tensor([[-1], [0], [1]])

      result = Nx.logical_and(left, right)

      assert_equal(
        result,
        Nx.tensor([[1, 0, 1], [0, 0, 0], [1, 0, 1]], type: :u8, names: [nil, :data])
      )

      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, :data]
    end
  end

  describe "Nx.logical_or/2" do
    @tag :jit
    test "compiled with integer and float vectors" do
      column = Nx.tensor([[-1], [0], [1]])
      expected = Nx.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], type: :u8)

      for left <- [Nx.tensor([-1, 0, 1]), Nx.tensor([-1.0, 0.0, 1.0])] do
        result = Nx.Defn.jit(fn a, b -> Nx.logical_or(a, b) end).(left, column)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == {3, 3}
      end
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts a float vector and an integer column" do
      left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
      right = Nx.tensor([[-1], [0], [1]])

      result = Nx.logical_or(left, right)

      assert_equal(
        result,
        Nx.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], type: :u8, names: [nil, :data])
      )

      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, :data]
    end
  end

  describe "Nx.logical_xor/2" do
    @tag :jit
    test "compiled with integer and float vectors" do
      column = Nx.tensor([[-1], [0], [1]])
      expected = Nx.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], type: :u8)

      for left <- [Nx.tensor([-1, 0, 1]), Nx.tensor([-1.0, 0.0, 1.0])] do
        result = Nx.Defn.jit(fn a, b -> Nx.logical_xor(a, b) end).(left, column)

        assert_equal(result, expected)
        assert Nx.type(result) == {:u, 8}
        assert Nx.shape(result) == {3, 3}
      end
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts a float vector and an integer column" do
      left = Nx.tensor([-1.0, 0.0, 1.0], names: [:data])
      right = Nx.tensor([[-1], [0], [1]])

      result = Nx.logical_xor(left, right)

      assert_equal(
        result,
        Nx.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], type: :u8, names: [nil, :data])
      )

      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, :data]
    end
  end

  describe "Nx.greater_equal/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.greater_equal(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.greater_equal(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([1, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.greater_equal(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([1, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :named_axes
    test "float matrix and integer vector" do
      left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])
      right = Nx.tensor([1, 2, 3])

      result = Nx.greater_equal(left, right)

      assert_equal(result, Nx.tensor([[1, 1, 1], [1, 1, 1]], type: :u8, names: [:x, :y]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 2, 3], names: [:data])
      right = Nx.tensor([1, 2, 2])

      result = Nx.greater_equal(left, right)

      assert_equal(result, Nx.tensor([1, 1, 1], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.less_equal/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.less_equal(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.less_equal(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([1, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.less_equal(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([1, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :named_axes
    test "float matrix and integer vector" do
      left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
      right = Nx.tensor([1, 2, 3], names: [:y])

      result = Nx.less_equal(left, right)

      assert_equal(result, Nx.tensor([[1, 1, 1], [0, 0, 0]], type: :u8, names: [nil, :y]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [nil, :y]
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 2, 3], names: [:data])
      right = Nx.tensor([1, 2, 2])

      result = Nx.less_equal(left, right)

      assert_equal(result, Nx.tensor([1, 1, 0], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.greater/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.greater(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result = Nx.Defn.jit(fn a, b -> Nx.greater(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([0, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.greater(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([0, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :named_axes
    test "float matrix and integer vector" do
      left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, :y])
      right = Nx.tensor([1, 2, 3])

      result = Nx.greater(left, right)

      assert_equal(result, Nx.tensor([[0, 0, 0], [1, 1, 1]], type: :u8, names: [:x, :y]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 2, 3], names: [:data])
      right = Nx.tensor([1, 2, 2])

      result = Nx.greater(left, right)

      assert_equal(result, Nx.tensor([0, 0, 1], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.less/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.less(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result = Nx.Defn.jit(fn a, b -> Nx.less(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([0, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.less(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([0, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :named_axes
    test "float matrix and integer vector" do
      left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 2.0, 1.0]], names: [:x, :y])
      right = Nx.tensor([1, 2, 3])

      result = Nx.less(left, right)

      assert_equal(result, Nx.tensor([[0, 0, 0], [0, 0, 1]], type: :u8, names: [:x, :y]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 2, 1])
      right = Nx.tensor([1, 2, 2], names: [:data])

      result = Nx.less(left, right)

      assert_equal(result, Nx.tensor([0, 0, 1], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.not_equal/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.not_equal(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result = Nx.Defn.jit(fn a, b -> Nx.not_equal(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([0, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.not_equal(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([0, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 1, 2])
      right = Nx.tensor([1, 2, 3], names: [:data])

      result = Nx.not_equal(left, right)

      assert_equal(result, Nx.tensor([0, 1, 1], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.equal/2" do
    @tag :jit
    test "compiled with scalars" do
      result = Nx.Defn.jit(fn a, b -> Nx.equal(a, b) end).(Nx.tensor(1), Nx.tensor(2))

      assert_equal(result, Nx.tensor(0, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :jit
    test "compiled with broadcasting" do
      result = Nx.Defn.jit(fn a, b -> Nx.equal(a, b) end).(Nx.tensor(1), Nx.tensor([1, 2, 3]))

      assert_equal(result, Nx.tensor([1, 0, 0], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :f32
    @tag :jit
    test "compiled with mixed types" do
      result =
        Nx.Defn.jit(fn a, b -> Nx.equal(a, b) end).(
          Nx.tensor([1, 2, 3]),
          Nx.tensor([1.0, 2.0, 3.0])
        )

      assert_equal(result, Nx.tensor([1, 1, 1], type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
    end

    @tag :jit
    test "compiled successive comparisons" do
      fun = fn y_true, y_pred ->
        y_pred
        |> Nx.equal(y_pred)
        |> Nx.equal(y_true)
      end

      result = Nx.Defn.jit(fun).(Nx.tensor(1), Nx.tensor(1))

      assert_equal(result, Nx.tensor(1, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "float matrix and integer vector" do
      left = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:x, nil])
      right = Nx.tensor([1, 2, 3])

      result = Nx.equal(left, right)

      assert_equal(result, Nx.tensor([[1, 1, 1], [0, 0, 0]], type: :u8, names: [:x, nil]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {2, 3}
      assert Nx.names(result) == [:x, nil]
    end

    @tag :named_axes
    test "compares integer vectors" do
      left = Nx.tensor([1, 2, 3], names: [:data])
      right = Nx.tensor([1, 2, 5])

      result = Nx.equal(left, right)

      assert_equal(result, Nx.tensor([1, 1, 0], type: :u8, names: [:data]))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.add/2" do
    @tag :f32
    @tag :jit
    test "compiled with numbers and tensors", %{conformance: opts} do
      add = Nx.Defn.jit(fn a, b -> Nx.add(a, b) end)

      result = add.(1.0, 2.0)

      assert_all_close(result, Nx.tensor(3.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      result = add.(1, 2)

      assert_equal(result, Nx.tensor(3))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {}

      result = add.(Nx.tensor([1, 2]), Nx.tensor([3, 4]))

      assert_equal(result, Nx.tensor([4, 6]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}

      result = add.(Nx.tensor([1.0, 2.0]), Nx.tensor([3.0, 4.0]))

      assert_all_close(result, Nx.tensor([4.0, 6.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :complex
    test "complex scalars", %{conformance: opts} do
      left = Nx.tensor(Complex.new(2, 3))
      right = Nx.tensor(Complex.new(-2, 7))

      result = Nx.add(left, right)

      assert_all_close(result, Nx.tensor(Complex.new(0.0, 10.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "scalar on the left" do
      result = Nx.add(1, Nx.tensor([1, 2, 3], names: [:data]))

      assert_equal(result, Nx.tensor([2, 3, 4], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :f32
    @tag :named_axes
    test "float vector and integer scalar", %{conformance: opts} do
      result = Nx.add(Nx.tensor([1.0, 2.0, 3.0], names: [:data]), 1)

      assert_all_close(result, Nx.tensor([2.0, 3.0, 4.0], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "broadcasts a row over a column" do
      left = Nx.tensor([[10, 20]], names: [:x, nil])
      right = Nx.tensor([[1], [2]], names: [nil, :y])

      result = Nx.add(left, right)

      assert_equal(result, Nx.tensor([[11, 21], [12, 22]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :vectorized
    test "broadcasts across distinct vectorized axes" do
      left = Nx.tensor([[1, 2], [3, 4]]) |> Nx.vectorize(:x)
      right = Nx.tensor([10, 20, 30]) |> Nx.vectorize(:y)

      result = Nx.add(left, right)

      expected =
        Nx.tensor([[[11, 12], [21, 22], [31, 32]], [[13, 14], [23, 24], [33, 34]]])
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      assert_equal(result, expected)
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2}
    end

    @tag :f32
    @tag :named_axes
    test "integer vector and float scalar", %{conformance: opts} do
      result = Nx.add(Nx.tensor([1, 2, 3], names: [:data]), 1.0)

      assert_all_close(result, Nx.tensor([2.0, 3.0, 4.0], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "u8 vector and negative integer" do
      result = Nx.add(Nx.tensor([0, 1, 2], type: :u8, names: [:data]), -1)

      assert_equal(result, Nx.tensor([-1, 0, 1], type: :s16, names: [:data]))
      assert Nx.type(result) == {:s, 16}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :vectorized
    test "vectorized scalars with a non-vectorized operand" do
      v = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
      t = Nx.iota({2, 3})

      expected =
        Nx.tensor([
          [
            [0, 1, 2],
            [3, 4, 5]
          ],
          [
            [1, 2, 3],
            [4, 5, 6]
          ]
        ])
        |> Nx.vectorize(x: 2)

      for result <- [Nx.add(t, v), Nx.add(v, t)] do
        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
      end
    end

    @tag :vectorized
    test "vectorized vectors with a non-vectorized operand" do
      v = Nx.tensor([[0, 1, 2], [10, 20, 30]]) |> Nx.vectorize(x: 2)
      t = Nx.iota({2, 3})

      expected =
        Nx.tensor([
          [
            [0, 2, 4],
            [3, 5, 7]
          ],
          [
            [10, 21, 32],
            [13, 24, 35]
          ]
        ])
        |> Nx.vectorize(x: 2)

      for result <- [Nx.add(t, v), Nx.add(v, t)] do
        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
      end
    end

    @tag :vectorized
    test "vectorized scalars with a vectorized operand" do
      v = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
      t = Nx.iota({2, 3}, vectorized_axes: [x: 1, y: 2])

      expected =
        Nx.tensor([
          [
            [
              [0, 1, 2],
              [3, 4, 5]
            ],
            [
              [0, 1, 2],
              [3, 4, 5]
            ]
          ],
          [
            [
              [1, 2, 3],
              [4, 5, 6]
            ],
            [
              [1, 2, 3],
              [4, 5, 6]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2, y: 2)

      for result <- [Nx.add(t, v), Nx.add(v, t)] do
        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
      end
    end

    @tag :vectorized
    test "vectorized vectors with a vectorized operand" do
      v = Nx.tensor([[0, 1, 2], [10, 20, 30]]) |> Nx.vectorize(x: 2)
      t = Nx.iota({2, 3}, vectorized_axes: [x: 1, y: 2])

      expected =
        Nx.tensor([
          [
            [
              [0, 2, 4],
              [3, 5, 7]
            ],
            [
              [0, 2, 4],
              [3, 5, 7]
            ]
          ],
          [
            [
              [10, 21, 32],
              [13, 24, 35]
            ],
            [
              [10, 21, 32],
              [13, 24, 35]
            ]
          ]
        ])
        |> Nx.vectorize(x: 2, y: 2)

      for result <- [Nx.add(t, v), Nx.add(v, t)] do
        assert_equal(result, expected)
        assert Nx.type(result) == {:s, 32}
        assert Nx.shape(result) == {2, 3}
      end
    end

    # Each entry encodes its own indices, so a wrong pairing changes the result.
    @tag :vectorized
    test "vectorized inputs that share only one axis" do
      left = Nx.tensor([0, 100]) |> Nx.vectorize(:x)
      right = Nx.tensor([[0, 1], [10, 11], [20, 21]]) |> Nx.vectorize([:y, :x])
      expected = Nx.tensor([[0, 101], [10, 111], [20, 121]]) |> Nx.vectorize([:y, :x])

      assert_equal(Nx.add(left, right), expected)
      assert_equal(Nx.add(right, left), expected)
    end

    @tag :vectorized
    test "vectorized inputs with axes in opposite orders" do
      left = Nx.tensor([[0, 10, 20], [100, 110, 120]]) |> Nx.vectorize([:x, :y])
      right = Nx.tensor([[0, 1], [2, 3], [4, 5]]) |> Nx.vectorize([:y, :x])

      left_first = Nx.tensor([[0, 12, 24], [101, 113, 125]]) |> Nx.vectorize([:x, :y])
      right_first = Nx.tensor([[0, 101], [12, 113], [24, 125]]) |> Nx.vectorize([:y, :x])

      assert_equal(Nx.add(left, right), left_first)
      assert_equal(Nx.add(right, left), right_first)
    end

    # left[z][x] is 10000 * z + 1000 * x and right[y][x][z] is 100 * y + 10 * x + z.
    @tag :vectorized
    test "vectorized [z, x] and [y, x, z] keep y first and take x and z from the first input" do
      left = Nx.tensor([[0, 1000], [10000, 11000], [20000, 21000]]) |> Nx.vectorize([:z, :x])

      right =
        Nx.tensor([[[0, 1, 2], [10, 11, 12]], [[100, 101, 102], [110, 111, 112]]])
        |> Nx.vectorize([:y, :x, :z])

      assert_equal(
        Nx.add(left, right),
        Nx.tensor([
          [[0, 1010], [10001, 11011], [20002, 21012]],
          [[100, 1110], [10101, 11111], [20102, 21112]]
        ])
        |> Nx.vectorize([:y, :z, :x])
      )

      assert_equal(
        Nx.add(right, left),
        Nx.tensor([
          [[0, 10001, 20002], [1010, 11011, 21012]],
          [[100, 10101, 20102], [1110, 11111, 21112]]
        ])
        |> Nx.vectorize([:y, :x, :z])
      )
    end

    # Rotating three axes is not its own inverse, unlike swapping two.
    @tag :vectorized
    test "vectorized [x, y, z] and [y, z, x]" do
      left = Nx.broadcast(0, {2, 2, 2}) |> Nx.vectorize([:x, :y, :z])
      right = Nx.iota({2, 2, 2}) |> Nx.vectorize([:y, :z, :x])

      assert_equal(
        Nx.add(left, right),
        Nx.tensor([[[0, 2], [4, 6]], [[1, 3], [5, 7]]]) |> Nx.vectorize([:x, :y, :z])
      )
    end

    # left[z][x] is 10000 * z + 1000 * x and right[z][y][x] is 100 * z + 10 * y + x.
    @tag :vectorized
    test "vectorized [z, x] and [z, y, x] give [z, y, x] for both argument orders" do
      left = Nx.tensor([[0, 1000], [10000, 11000], [20000, 21000]]) |> Nx.vectorize([:z, :x])

      right =
        Nx.tensor([[[0, 1], [10, 11]], [[100, 101], [110, 111]], [[200, 201], [210, 211]]])
        |> Nx.vectorize([:z, :y, :x])

      expected =
        Nx.tensor([
          [[0, 1001], [10, 1011]],
          [[10100, 11101], [10110, 11111]],
          [[20200, 21201], [20210, 21211]]
        ])
        |> Nx.vectorize([:z, :y, :x])

      assert_equal(Nx.add(left, right), expected)
      assert_equal(Nx.add(right, left), expected)
    end

    @tag :vectorized
    @tag :jit
    test "compiled with vectorized axes in opposite orders" do
      left = Nx.tensor([[0, 10, 20], [100, 110, 120]]) |> Nx.vectorize([:x, :y])
      right = Nx.tensor([[0, 1], [2, 3], [4, 5]]) |> Nx.vectorize([:y, :x])

      assert_equal(
        Nx.Defn.jit(&Nx.add/2).(left, right),
        Nx.tensor([[0, 12, 24], [101, 113, 125]]) |> Nx.vectorize([:x, :y])
      )
    end
  end

  describe "Nx.bitwise_and/2" do
    @tag :named_axes
    test "with a positive scalar" do
      result = Nx.bitwise_and(Nx.tensor([0, 1, 2], names: [:data]), 1)

      assert_equal(result, Nx.tensor([0, 1, 0], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "with a negative scalar" do
      result = Nx.bitwise_and(Nx.tensor([0, -1, -2], names: [:data]), -1)

      assert_equal(result, Nx.tensor([0, -1, -2], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "two tensors" do
      result = Nx.bitwise_and(Nx.tensor([0, 0, 1, 1], names: [:data]), Nx.tensor([0, 1, 0, 1]))

      assert_equal(result, Nx.tensor([0, 0, 0, 1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.bitwise_or/2" do
    @tag :named_axes
    test "with a positive scalar" do
      result = Nx.bitwise_or(Nx.tensor([0, 1, 2], names: [:data]), 1)

      assert_equal(result, Nx.tensor([1, 1, 3], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "with a negative scalar" do
      result = Nx.bitwise_or(Nx.tensor([0, -1, -2], names: [:data]), -1)

      assert_equal(result, Nx.tensor([-1, -1, -1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "two tensors" do
      result =
        Nx.bitwise_or(
          Nx.tensor([0, 0, 1, 1], names: [:data]),
          Nx.tensor([0, 1, 0, 1], names: [:data])
        )

      assert_equal(result, Nx.tensor([0, 1, 1, 1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.bitwise_xor/2" do
    @tag :named_axes
    test "with a positive scalar" do
      result = Nx.bitwise_xor(Nx.tensor([1, 2, 3], names: [:data]), 2)

      assert_equal(result, Nx.tensor([3, 0, 1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "negative values with a scalar" do
      result = Nx.bitwise_xor(Nx.tensor([-1, -2, -3], names: [:data]), 2)

      assert_equal(result, Nx.tensor([-3, -4, -1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "two tensors" do
      result = Nx.bitwise_xor(Nx.tensor([0, 0, 1, 1]), Nx.tensor([0, 1, 0, 1], names: [:data]))

      assert_equal(result, Nx.tensor([0, 1, 1, 0], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.divide/2" do
    @tag :complex
    test "complex scalars", %{conformance: opts} do
      left = Nx.tensor(Complex.new(2, 3))
      right = Nx.tensor(Complex.new(-2, 7))

      result = Nx.divide(left, right)

      assert_all_close(result, Nx.tensor(Complex.new(0.3207547, -0.3773585), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "number by a float vector", %{conformance: opts} do
      result = Nx.divide(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))

      assert_all_close(result, Nx.tensor([1.0, 0.5, 0.33333334], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts s8 tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :s8)
      right = Nx.tensor([[10, 20]], type: :s8, names: [:x, :y])

      result = Nx.divide(left, right)

      assert_all_close(result, Nx.tensor([[0.1, 0.05], [0.2, 0.1]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts float tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

      result = Nx.divide(left, right)

      assert_all_close(result, Nx.tensor([[0.1, 0.05], [0.2, 0.1]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.left_shift/2" do
    @tag :named_axes
    test "by a scalar" do
      result = Nx.left_shift(Nx.tensor([1, 2, 3], names: [:data]), 2)

      assert_equal(result, Nx.tensor([4, 8, 12], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "two tensors" do
      left = Nx.tensor([1, 1, -1, -1], names: [:data])
      right = Nx.tensor([1, 2, 3, 4], names: [:data])

      result = Nx.left_shift(left, right)

      assert_equal(result, Nx.tensor([2, 4, -8, -16], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.right_shift/2" do
    @tag :named_axes
    test "by a scalar" do
      result = Nx.right_shift(Nx.tensor([2, 4, 8], names: [:data]), 2)

      assert_equal(result, Nx.tensor([0, 1, 2], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "two tensors" do
      left = Nx.tensor([16, 32, -64, -128], names: [:data])
      right = Nx.tensor([1, 2, 3, 4])

      result = Nx.right_shift(left, right)

      assert_equal(result, Nx.tensor([8, 8, -8, -8], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {4}
      assert Nx.names(result) == [:data]
    end
  end

  describe "Nx.max/2" do
    @tag :named_axes
    test "broadcasts s8 tensors" do
      left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :s8)

      result = Nx.max(left, right)

      assert_equal(result, Nx.tensor([[10, 20], [10, 20]], type: :s8, names: [:x, nil]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, nil]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts float tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

      result = Nx.max(left, right)

      assert_all_close(result, Nx.tensor([[10.0, 20.0], [10.0, 20.0]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.min/2" do
    @tag :named_axes
    test "broadcasts s8 tensors" do
      left = Nx.tensor([[1], [2]], type: :s8, names: [:x, :y])
      right = Nx.tensor([[10, 20]], type: :s8)

      result = Nx.min(left, right)

      assert_equal(result, Nx.tensor([[1, 1], [2, 2]], type: :s8, names: [:x, :y]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts float tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :f32, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :f32, names: [nil, :y])

      result = Nx.min(left, right)

      assert_all_close(result, Nx.tensor([[1.0, 1.0], [2.0, 2.0]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.multiply/2" do
    @tag :complex
    test "complex scalars", %{conformance: opts} do
      left = Nx.tensor(Complex.new(2, 3))
      right = Nx.tensor(Complex.new(-2, 7))

      result = Nx.multiply(left, right)

      assert_all_close(result, Nx.tensor(Complex.new(-25.0, 8.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "broadcasts s8 tensors" do
      left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :s8, names: [nil, :y])

      result = Nx.multiply(left, right)

      assert_equal(result, Nx.tensor([[10, 20], [20, 40]], type: :s8, names: [:x, :y]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts float tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :f32, names: [nil, :y])
      right = Nx.tensor([[10, 20]], type: :f32, names: [:x, nil])

      result = Nx.multiply(left, right)

      assert_all_close(result, Nx.tensor([[10.0, 20.0], [20.0, 40.0]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.subtract/2" do
    @tag :complex
    test "complex scalars", %{conformance: opts} do
      left = Nx.tensor(Complex.new(2, 3))
      right = Nx.tensor(Complex.new(-2, 7))

      result = Nx.subtract(left, right)

      assert_all_close(result, Nx.tensor(Complex.new(4.0, -4.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :f32
    @tag :named_axes
    test "number minus a float vector", %{conformance: opts} do
      result = Nx.subtract(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))

      assert_all_close(result, Nx.tensor([0.0, -1.0, -2.0], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "broadcasts s8 tensors" do
      left = Nx.tensor([[1], [2]], type: :s8, names: [:x, nil])
      right = Nx.tensor([[10, 20]], type: :s8, names: [nil, :y])

      result = Nx.subtract(left, right)

      assert_equal(result, Nx.tensor([[-9, -19], [-8, -18]], type: :s8, names: [:x, :y]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :f32
    @tag :named_axes
    test "broadcasts float tensors", %{conformance: opts} do
      left = Nx.tensor([[1], [2]], type: :f32, names: [nil, :y])
      right = Nx.tensor([[10, 20]], type: :f32, names: [:x, nil])

      result = Nx.subtract(left, right)

      assert_all_close(result, Nx.tensor([[-9.0, -19.0], [-8.0, -18.0]], names: [:x, :y]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.pow/2" do
    @tag :complex
    test "complex scalars", %{conformance: opts} do
      left = Nx.tensor(Complex.new(2, 3))
      right = Nx.tensor(Complex.new(-2, 7))

      result = Nx.pow(left, right)

      assert_all_close(
        result,
        Nx.tensor(Complex.new(5.903697e-5, 5.2679257e-5), type: :c64),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "integer vector to a scalar" do
      result = Nx.pow(Nx.tensor([1, 2, 3], names: [:data]), 2)

      assert_equal(result, Nx.tensor([1, 4, 9], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :f32
    @tag :named_axes
    test "number to a float vector", %{conformance: opts} do
      result = Nx.pow(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))

      assert_all_close(result, Nx.tensor([2.0, 4.0, 8.0], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "broadcasts a column over a row" do
      result =
        Nx.pow(Nx.tensor([[2], [3]], names: [:x, nil]), Nx.tensor([[4, 5]], names: [nil, :y]))

      assert_equal(result, Nx.tensor([[16, 32], [81, 243]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.quotient/2" do
    @tag :named_axes
    test "integer vector by a scalar" do
      result = Nx.quotient(Nx.tensor([2, 4, 5], names: [:data]), 2)

      assert_equal(result, Nx.tensor([1, 2, 2], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "number by an integer vector" do
      result = Nx.quotient(10, Nx.tensor([1, 2, 3], names: [:data]))

      assert_equal(result, Nx.tensor([10, 5, 3], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "u8 by u32" do
      left = Nx.tensor([[10, 20]], type: :u8, names: [:x, :y])
      right = Nx.tensor([[1], [2]], type: :u32)

      result = Nx.quotient(left, right)

      assert_equal(result, Nx.tensor([[10, 20], [5, 10]], type: :u32, names: [:x, :y]))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    @tag :named_axes
    test "broadcasts s8 tensors" do
      left = Nx.tensor([[10, 20]], type: :s8, names: [:x, :y])
      right = Nx.tensor([[1], [2]], type: :s8)

      result = Nx.quotient(left, right)

      assert_equal(result, Nx.tensor([[10, 20], [5, 10]], type: :s8, names: [:x, :y]))
      assert Nx.type(result) == {:s, 8}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end
  end

  describe "Nx.remainder/2" do
    @tag :named_axes
    test "integer vector by a scalar" do
      result = Nx.remainder(Nx.tensor([1, 2, 3], names: [:data]), 2)

      assert_equal(result, Nx.tensor([1, 0, 1], names: [:data]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :f32
    @tag :named_axes
    test "number by a float vector", %{conformance: opts} do
      result = Nx.remainder(2, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))

      assert_all_close(result, Nx.tensor([0.0, 0.0, 2.0], names: [:data]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [:data]
    end

    @tag :named_axes
    test "broadcasts a column over a row" do
      left = Nx.tensor([[10], [20]], names: [:x, :y])
      right = Nx.tensor([[3, 4]], names: [nil, :y])

      result = Nx.remainder(left, right)

      assert_equal(result, Nx.tensor([[1, 2], [2, 0]], names: [:x, :y]))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [:x, :y]
    end

    test "negative s8 by u8" do
      left = Nx.tensor(-11, type: :s8)
      right = Nx.tensor(10, type: :u8)

      result = Nx.remainder(left, right)

      assert_equal(result, Nx.tensor(-1, type: :s16))
      assert Nx.type(result) == {:s, 16}
      assert Nx.shape(result) == {}
    end

    test "shifted s8 by u8" do
      left = Nx.tensor(-11, type: :s8)
      right = Nx.tensor(10, type: :u8)

      result = Nx.remainder(Nx.add(left, Nx.tensor(20, type: :s8)), right)

      assert_equal(result, Nx.tensor(9, type: :s16))
      assert Nx.type(result) == {:s, 16}
      assert Nx.shape(result) == {}
    end

    test "u8 by u8" do
      left = Nx.tensor(9, type: :u8)
      right = Nx.tensor(10, type: :u8)

      result = Nx.remainder(left, right)

      assert_equal(result, Nx.tensor(9, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end

    test "shifted u8 by u8" do
      left = Nx.tensor(9, type: :u8)
      right = Nx.tensor(10, type: :u8)

      result = Nx.remainder(Nx.add(left, Nx.tensor(20, type: :u8)), right)

      assert_equal(result, Nx.tensor(9, type: :u8))
      assert Nx.type(result) == {:u, 8}
      assert Nx.shape(result) == {}
    end
  end
end
