defmodule Nx.VectorizeTest do
  use ExUnit.Case, async: true

  import Nx, only: :sigils
  import Nx.Defn

  @base Nx.tensor([
          [[0, 1, 2]],
          [[3, 4, 5]],
          [[6, 7, 8]]
        ])

  @vectorized Nx.vectorize(@base, :rows)

  @base_unary Nx.tensor([
                [[0.1, 0.2, 0.3]],
                [[0.4, 0.5, 0.6]],
                [[0.7, 0.8, 0.9]]
              ])

  @vectorized_unary Nx.vectorize(@base_unary, :rows)

  describe "vectorize" do
    test "adds new vectorization axes to the end of the list" do
      v = Nx.vectorize(@vectorized, :cols)
      assert v.vectorized_axes == [rows: 3, cols: 1]
      assert v.shape == {3}
    end
  end

  describe "unary math ops" do
    for {name, _} <- Nx.Shared.unary_math_funs(), name != :acosh do
      test "Nx.#{name}/1 works on vectorized tensor" do
        result =
          @base_unary
          |> Nx.unquote(name)()
          |> Nx.vectorize(:rows)

        assert result == Nx.unquote(name)(@vectorized_unary)
      end
    end

    test "Nx.acosh/1 works on vectorized tensor" do
      result =
        @base_unary
        |> Nx.add(1)
        |> Nx.acosh()
        |> Nx.vectorize(:rows)

      assert result == Nx.acosh(Nx.add(@vectorized_unary, 1))
    end
  end

  describe "binary operations" do
    test "left addition by scalar" do
      result = Nx.add(2, @vectorized)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[2, 3, 4]], [[5, 6, 7]], [[8, 9, 10]]]),
                 :rows
               )
    end

    test "right addition by scalar" do
      result = Nx.add(@vectorized, 2)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[2, 3, 4]], [[5, 6, 7]], [[8, 9, 10]]]),
                 :rows
               )
    end

    test "left addition by rank-1" do
      result = Nx.add(Nx.tensor([2]), @vectorized)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[2, 3, 4]], [[5, 6, 7]], [[8, 9, 10]]]),
                 :rows
               )
    end

    test "right addition by rank-1" do
      result = Nx.add(@vectorized, Nx.tensor([2]))
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[2, 3, 4]], [[5, 6, 7]], [[8, 9, 10]]]),
                 :rows
               )
    end

    test "left addition by rank-2" do
      result = Nx.add(Nx.tensor([[1], [2]]), @vectorized)
      assert result.shape == {2, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([
                   [[1, 2, 3], [2, 3, 4]],
                   [[4, 5, 6], [5, 6, 7]],
                   [[7, 8, 9], [8, 9, 10]]
                 ]),
                 :rows
               )
    end

    test "right addition by rank-2" do
      result = Nx.add(@vectorized, Nx.tensor([[1], [2]]))
      assert result.shape == {2, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([
                   [[1, 2, 3], [2, 3, 4]],
                   [[4, 5, 6], [5, 6, 7]],
                   [[7, 8, 9], [8, 9, 10]]
                 ]),
                 :rows
               )
    end

    test "addition by vectorized with same axes" do
      assert Nx.vectorize(Nx.add(@base, @base), :rows) == Nx.add(@vectorized, @vectorized)
    end

    test "addition by vectorized with different axes" do
      v2 = Nx.vectorize(@base, :cols)

      result =
        Nx.stack([
          Nx.add(@base, Nx.tensor([[0, 1, 2]])),
          Nx.add(@base, Nx.tensor([[3, 4, 5]])),
          Nx.add(@base, Nx.tensor([[6, 7, 8]]))
        ])
        |> Nx.vectorize(:rows)
        |> Nx.vectorize(:cols)

      assert result == Nx.add(@vectorized, v2)
    end

    test "addition by vectorized with common axes" do
      base_2 = Nx.iota({1, 2, 3, 1, 3})
      v2 = base_2 |> Nx.vectorize(:x) |> Nx.vectorize(:y) |> Nx.vectorize(:rows)

      # v2 has its axes in the order [x, y, rows], the result has [rows, x, y]
      result =
        @base
        |> Nx.reshape({3, 1, 1, 1, 3})
        |> Nx.add(Nx.transpose(base_2, axes: [2, 0, 1, 3, 4]))
        |> Nx.vectorize(:rows)
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      assert result == Nx.add(@vectorized, v2)
    end

    test "addition by vectorized with common axes in a different order" do
      rows_then_cols = Nx.tensor([[1, 2], [3, 4], [5, 6]]) |> Nx.vectorize(rows: 3, cols: 2)
      cols = Nx.tensor([10, 20]) |> Nx.vectorize(:cols)

      # Each entry of rows_then_cols is added to the entry of cols with the same :cols index
      assert Nx.add(rows_then_cols, cols) ==
               Nx.tensor([[11, 22], [13, 24], [15, 26]]) |> Nx.vectorize(rows: 3, cols: 2)

      assert Nx.add(cols, rows_then_cols) ==
               Nx.tensor([[11, 13, 15], [22, 24, 26]]) |> Nx.vectorize(cols: 2, rows: 3)
    end

    test "addition by vectorized with common axes of the same size in a different order" do
      rows_then_cols = Nx.tensor([[1, 2], [3, 4]]) |> Nx.vectorize(rows: 2, cols: 2)
      cols = Nx.tensor([10, 20]) |> Nx.vectorize(:cols)

      assert Nx.add(cols, rows_then_cols) ==
               Nx.tensor([[11, 13], [22, 24]]) |> Nx.vectorize(cols: 2, rows: 2)
    end
  end

  describe "predicate operations" do
    test "left Nx.equal by scalar" do
      result = Nx.equal(2, @vectorized)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[0, 0, 1]], [[0, 0, 0]], [[0, 0, 0]]], type: :u8),
                 :rows
               )
    end

    test "right Nx.equal by scalar" do
      result = Nx.equal(@vectorized, 2)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[0, 0, 1]], [[0, 0, 0]], [[0, 0, 0]]], type: :u8),
                 :rows
               )
    end

    test "left Nx.equal by rank-1" do
      result = Nx.equal(Nx.tensor([2]), @vectorized)
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[0, 0, 1]], [[0, 0, 0]], [[0, 0, 0]]], type: :u8),
                 :rows
               )
    end

    test "right Nx.equal by rank-1" do
      result = Nx.equal(@vectorized, Nx.tensor([2]))
      assert result.shape == {1, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor([[[0, 0, 1]], [[0, 0, 0]], [[0, 0, 0]]], type: :u8),
                 :rows
               )
    end

    test "left Nx.equal by rank-2" do
      result = Nx.equal(Nx.tensor([[1], [2]]), @vectorized)
      assert result.shape == {2, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor(
                   [
                     [[0, 1, 0], [0, 0, 1]],
                     [[0, 0, 0], [0, 0, 0]],
                     [[0, 0, 0], [0, 0, 0]]
                   ],
                   type: :u8
                 ),
                 :rows
               )
    end

    test "right Nx.equal by rank-2" do
      result = Nx.equal(@vectorized, Nx.tensor([[1], [2]]))
      assert result.shape == {2, 3}

      assert result ==
               Nx.vectorize(
                 Nx.tensor(
                   [
                     [[0, 1, 0], [0, 0, 1]],
                     [[0, 0, 0], [0, 0, 0]],
                     [[0, 0, 0], [0, 0, 0]]
                   ],
                   type: :u8
                 ),
                 :rows
               )
    end

    test "Nx.equal by vectorized with same axes" do
      assert Nx.vectorize(Nx.broadcast(Nx.tensor(1, type: :u8), @base), :rows) ==
               Nx.equal(@vectorized, @vectorized)
    end

    test "Nx.equal by vectorized with different axes" do
      v2 = Nx.vectorize(@base, :cols)

      result =
        Nx.stack([
          Nx.equal(@base, Nx.tensor([[0, 1, 2]])),
          Nx.equal(@base, Nx.tensor([[3, 4, 5]])),
          Nx.equal(@base, Nx.tensor([[6, 7, 8]]))
        ])
        |> Nx.vectorize(:rows)
        |> Nx.vectorize(:cols)

      assert result == Nx.equal(@vectorized, v2)
    end

    test "Nx.equal by vectorized with common axes" do
      base_2 = Nx.iota({1, 2, 3, 1, 3})
      v2 = base_2 |> Nx.vectorize(:x) |> Nx.vectorize(:y) |> Nx.vectorize(:rows)

      # v2 has its axes in the order [x, y, rows], the result has [rows, x, y]
      result =
        @base
        |> Nx.reshape({3, 1, 1, 1, 3})
        |> Nx.equal(Nx.transpose(base_2, axes: [2, 0, 1, 3, 4]))
        |> Nx.vectorize(:rows)
        |> Nx.vectorize(:x)
        |> Nx.vectorize(:y)

      assert result == Nx.equal(@vectorized, v2)
    end
  end

  describe "unary operations" do
    for op <- [
          :logical_not,
          :is_nan,
          :is_infinity,
          :negate
        ] do
      test "#{op}" do
        result =
          @base_unary
          |> Nx.unquote(op)()
          |> Nx.vectorize(:rows)

        assert result == Nx.unquote(op)(@vectorized_unary)
      end
    end

    test "sign" do
      input = Nx.tensor([-10, 0, 10]) |> Nx.vectorize(:rows)
      result = Nx.vectorize(Nx.tensor([-1, 0, 1]), :rows)
      assert result == Nx.sign(input)
    end

    test "abs" do
      input = Nx.tensor([-10, 0, 10]) |> Nx.vectorize(:rows)
      result = Nx.vectorize(Nx.tensor([10, 0, 10]), :rows)
      assert result == Nx.abs(input)
    end

    test "conjugate" do
      input = ~VEC[-1i 1i 10-i] |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[1i -1i 10+i], :rows)
      assert result == Nx.conjugate(input)
    end

    test "phase" do
      input = ~VEC[1i 0 10] |> Nx.vectorize(:rows)
      result = Nx.vectorize(Nx.tensor([:math.pi() / 2, 0, 0]), :rows)
      assert result == Nx.phase(input)
    end

    test "real" do
      input = ~VEC[-1i 0 10] |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[0 0 10]f32, :rows)
      assert result == Nx.real(input)
    end

    test "imag" do
      input = ~VEC[-1i 0 10] |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[-1 0 0]f32, :rows)
      assert result == Nx.imag(input)
    end

    test "bitwise_not" do
      input = ~VEC[15 240 0]u8 |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[240 15 255]u8, :rows)
      assert result == Nx.bitwise_not(input)
    end

    test "population_count" do
      input = ~VEC[15 240 3]u8 |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[4 4 2]u8, :rows)
      assert result == Nx.population_count(input)
    end

    test "count_leading_zeros" do
      input = ~VEC[15 240 3]u8 |> Nx.vectorize(:rows)
      result = Nx.vectorize(~VEC[4 0 6]u8, :rows)
      assert result == Nx.count_leading_zeros(input)
    end

    test "sort" do
      input = ~MAT[
        1 2 3
        3 2 1
      ] |> Nx.vectorize(:rows)

      result = ~MAT[
        1 2 3
        1 2 3
      ] |> Nx.vectorize(:rows)

      assert result == Nx.sort(input, axis: 0)
    end

    test "argsort" do
      input = ~MAT[
        1 2 3
        3 2 1
      ] |> Nx.vectorize(:rows)

      result = ~MAT[
        0 1 2
        2 1 0
      ] |> Nx.vectorize(:rows)

      assert result == Nx.argsort(input, axis: 0)
    end

    test "top_k" do
      input =
        Nx.tensor([
          [[1, 2, 3]],
          [[5, 4, 3]]
        ])
        |> Nx.vectorize(:rows)

      result_values =
        Nx.tensor([
          [[3, 2]],
          [[5, 4]]
        ])
        |> Nx.vectorize(:rows)

      result_idx =
        Nx.tensor([
          [[2, 1]],
          [[0, 1]]
        ])
        |> Nx.vectorize(:rows)

      assert {result_values, result_idx} == Nx.top_k(input, k: 2)
    end

    test "reflect" do
      input = ~MAT[
        0 1 2
        5 4 3
      ] |> Nx.vectorize(:rows)

      result = ~MAT[
        1 2 1 0 1 2 1
        4 3 4 5 4 3 4
      ] |> Nx.vectorize(:rows)

      assert result == Nx.pad_outer(input, :reflect, [{3, 1}])
    end
  end

  describe "while/3" do
    defn double_n_times(x, n) do
      {_i, v} =
        while {i = n, v = x}, i > 0 do
          {i - 1, v * 2}
        end

      v
    end

    defn double_x_triple_y_n_times(x, y, n) do
      {_i, v, z} =
        while {i = n, v = x, z = y}, i > 0 do
          {i - 1, v * 2, z * 3}
        end

      {v, z}
    end

    defn y_plus_each_x(x, y) do
      while y, t <- x do
        y + t
      end
    end

    test "simple" do
      assert double_n_times(Nx.tensor(3), Nx.tensor(5)) == Nx.tensor(96)

      x = Nx.vectorize(~VEC[1 2 3], :x)
      n = Nx.vectorize(~VEC[5 6 3], :x)

      assert double_n_times(x, n) == Nx.vectorize(~VEC[32 128 24], :x)
    end

    test "different axes" do
      x = Nx.vectorize(~VEC[1 2 3], :init)
      n = Nx.vectorize(~VEC[4 5], :pred)

      assert double_n_times(x, n) ==
               Nx.vectorize(
                 ~MAT[
                  16 32 48
                  32 64 96
                 ],
                 pred: 2,
                 init: 3
               )
    end

    test "mix of common and different axes" do
      x =
        Nx.vectorize(
          ~MAT[
          1 2
          3 4
          5 6
        ],
          other: 3,
          pred: 2
        )

      y = Nx.vectorize(~VEC[1 2], :pred)
      n = Nx.vectorize(~VEC[3 4], :pred)

      assert double_x_triple_y_n_times(x, y, n) == {
               Nx.vectorize(
                 ~MAT[
                   8 24 40
                   32 64 96
                 ],
                 pred: 2,
                 other: 3
               ),
               Nx.vectorize(~VEC[27 162], pred: 2)
             }
    end

    test "simple with multiple pred axes" do
      x = Nx.vectorize(~VEC[1 2 3], :x)
      n = Nx.vectorize(~MAT[
        0 1 2
        5 6 3
      ], y: 2, x: 3)

      assert double_n_times(x, n) ==
               Nx.vectorize(
                 ~MAT[
                  1 4 12
                  32 128 24
                ],
                 y: 2,
                 x: 3
               )
    end

    test "vectorized generator" do
      x_devec = Nx.iota({3, 4})
      x = Nx.vectorize(x_devec, x: 3)
      y = Nx.tensor([[10, 20, 30, 40], [-10, -20, -30, -40]]) |> Nx.vectorize(y: 2)

      res1 = y_plus_each_x(x_devec[0], y)
      res2 = y_plus_each_x(x_devec[1], y)
      res3 = y_plus_each_x(x_devec[2], y)

      result = y_plus_each_x(x, y)

      assert result ==
               {res1, res2, res3}
               |> Nx.devectorize()
               |> Nx.stack(axis: 0)
               |> Nx.vectorize(x: 3, y: 2)
    end
  end

  describe "cond" do
    defn vectorized_if(pred, then, other) do
      cond do
        pred -> print_value(then, label: "if")
        true -> print_value(other, label: "else")
      end
    end

    defn vectorized_cond(pred1, clause1, pred2, clause2, clause3) do
      cond do
        pred1 -> print_value(clause1, label: "clause_1")
        pred2 -> print_value(clause2, label: "clause_2")
        true -> print_value(clause3, label: "clause_3")
      end
    end

    defn vectorized_cond_with_number_literal(value) do
      cond do
        value == 1 -> {value + 1, 2, Nx.Constants.i()}
        true -> {value - 1, 1, 0}
      end
    end

    test "simple if" do
      # this tests the case where we have a single vectorized predicate
      pred = Nx.vectorize(~VEC[0 1 0], :pred)

      io =
        ExUnit.CaptureIO.capture_io(fn ->
          assert vectorized_if(pred, 1, 2) == Nx.vectorize(~VEC[2 1 2], :pred)
        end)

      assert io ==
               IO.iodata_to_binary([
                 "if: ",
                 inspect(Nx.tensor(1)),
                 "\n",
                 "else: ",
                 inspect(Nx.tensor(2)),
                 "\n"
               ])
    end

    test "simple cond" do
      # this tests the case where we have two vectorized predicates
      pred1 = Nx.vectorize(~VEC[1 0 0], :pred)
      pred2 = Nx.vectorize(~VEC[0 0 0], :pred)

      io =
        ExUnit.CaptureIO.capture_io(fn ->
          assert vectorized_cond(pred1, 1, pred2, 2, 3) == Nx.vectorize(~VEC[1 3 3], :pred)
        end)

      # This assertion ensures that the clause for pred2 is never executed
      assert io ==
               IO.iodata_to_binary([
                 "clause_1: #{inspect(Nx.tensor(1))}\n",
                 "clause_3: #{inspect(Nx.tensor(3))}\n"
               ])
    end

    test "if with container result" do
      pred1 = Nx.vectorize(~VEC[2 0 0], :pred)

      io =
        ExUnit.CaptureIO.capture_io(fn ->
          result =
            vectorized_if(
              pred1,
              {1, 2, 3},
              {7, 8, Nx.vectorize(~VEC[9 10 11], :x)}
            )

          assert result == {
                   Nx.vectorize(~VEC[1 7 7], :pred),
                   Nx.vectorize(~VEC[2 8 8], :pred),
                   Nx.vectorize(~MAT[
                  3 3 3
                  9 10 11
                  9 10 11
                ], pred: 3, x: 3)
                 }
        end)

      # This assertion ensures that the clause for pred2 is never executed
      assert String.replace(io, ",\n", ",") ==
               IO.iodata_to_binary([
                 "if: ",
                 inspect({Nx.tensor(1), Nx.tensor(2), Nx.tensor(3)}),
                 "\n",
                 "else: ",
                 inspect({Nx.tensor(7), Nx.tensor(8), Nx.tensor([9, 10, 11], names: [:x])}),
                 "\n"
               ])
    end

    defn cond4(p1, c1, p2, c2, p3, c3, c4) do
      cond do
        p1 -> send_value(c1, clause: "c1")
        p2 -> send_value(c2, clause: "c2")
        p3 -> send_value(c3, clause: "c3")
        true -> send_value(c4, clause: "c4")
      end
    end

    deftransformp send_value(val, opts \\ []) do
      Nx.Defn.Kernel.io_call(val, &send(self(), {&1, opts}))
    end

    test "only executes selected branches" do
      t = Nx.vectorize(~VEC[1], :pred)
      f = Nx.vectorize(~VEC[0], :pred)

      assert = fn res, val, clause ->
        t = Nx.tensor(val)
        assert Nx.vectorize(Nx.new_axis(t, 0), :pred) == res
        assert_received {^t, clause: ^clause}
        refute_received _
      end

      assert.(cond4(t, 10, 0, 20, 0, 30, 40), 10, "c1")
      assert.(cond4(0, 10, t, 20, 0, 30, 40), 20, "c2")
      assert.(cond4(0, 10, 0, 20, t, 30, 40), 30, "c3")
      assert.(cond4(f, 10, 0, 20, 0, 30, 40), 40, "c4")
    end

    test "1 vectorized pred in the beginning" do
      assert cond4(Nx.vectorize(~VEC[0 1], :pred), 10, 0, 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[40 10], :pred)

      assert cond4(Nx.vectorize(~VEC[0 0], :pred), 10, 1, 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[20 20], :pred)

      assert cond4(Nx.vectorize(~VEC[0 0], :pred), 10, 0, 20, 1, 30, 40) ==
               Nx.vectorize(~VEC[30 30], :pred)

      assert cond4(Nx.vectorize(~VEC[0 0], :pred), 10, 0, 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[40 40], :pred)
    end

    test "1 vectorized pred in the second but not last position" do
      assert cond4(0, 10, Nx.vectorize(~VEC[0 1], :pred), 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[40 20], :pred)

      assert cond4(1, 10, Nx.vectorize(~VEC[0 1], :pred), 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[10 10], :pred)

      assert cond4(0, 10, Nx.vectorize(~VEC[0 0], :pred), 20, 1, 30, 40) ==
               Nx.vectorize(~VEC[30 30], :pred)

      assert cond4(0, 10, Nx.vectorize(~VEC[0 0], :pred), 20, 0, 30, 40) ==
               Nx.vectorize(~VEC[40 40], :pred)
    end

    test "1 vectorized pred in the last position" do
      assert cond4(0, 10, 0, 20, Nx.vectorize(~VEC[0 1], :pred), 30, 40) ==
               Nx.vectorize(~VEC[40 30], :pred)

      assert cond4(1, 10, 0, 20, Nx.vectorize(~VEC[0 1], :pred), 30, 40) ==
               Nx.vectorize(~VEC[10 10], :pred)

      assert cond4(0, 10, 1, 20, Nx.vectorize(~VEC[0 1], :pred), 30, 40) ==
               Nx.vectorize(~VEC[20 20], :pred)

      assert cond4(0, 10, 0, 20, Nx.vectorize(~VEC[0 0], :pred), 30, 40) ==
               Nx.vectorize(~VEC[40 40], :pred)
    end

    test "2 vectorized preds with different axes" do
      assert cond4(
               Nx.vectorize(~VEC[0 1 0], :pred1),
               10,
               Nx.vectorize(~VEC[1 0], :pred2),
               20,
               0,
               30,
               40
             ) ==
               Nx.vectorize(~MAT[
              20 40
              10 10
              20 40
            ], pred1: 3, pred2: 2)
    end

    test "2 vectorized preds with different axes + clauses that match either" do
      assert cond4(
               Nx.vectorize(~VEC[0 1 0], :pred1),
               Nx.vectorize(~VEC[10 100], :pred2),
               Nx.vectorize(~VEC[1 0], :pred2),
               Nx.vectorize(~VEC[20 200 2000], :pred1),
               0,
               30,
               40
             ) ==
               Nx.vectorize(~MAT[
              20 40
              10 100
              2000 40
            ], pred1: 3, pred2: 2)
    end

    test "vectorized pred and clause with common axes in a different order" do
      pred = Nx.vectorize(~VEC[1 0], :pred)
      clause = Nx.vectorize(~MAT[
        1 2
        3 4
        5 6
      ], other: 3, pred: 2)

      io =
        ExUnit.CaptureIO.capture_io(fn ->
          assert vectorized_if(pred, clause, 0) ==
                   Nx.vectorize(~MAT[
                     1 3 5
                     0 0 0
                   ], pred: 2, other: 3)
        end)

      assert io =~ "if: "
    end

    test "vectorized pred with number literal" do
      t = Nx.tensor([1, 2]) |> Nx.vectorize(:x)

      assert vectorized_cond_with_number_literal(t) ==
               {
                 Nx.tensor([2, 1]) |> Nx.vectorize(:x),
                 Nx.tensor([2, 1]) |> Nx.vectorize(:x),
                 Nx.tensor([Complex.new(0, 1), 0]) |> Nx.vectorize(:x)
               }
    end
  end

  describe "access" do
    test "get vectorized tensor, unvectorized indices" do
      t = Nx.iota({3}, vectorized_axes: [x: 2])

      assert t[0] == Nx.vectorize(Nx.tensor([0, 0]), x: 2)
      assert t[1] == Nx.vectorize(Nx.tensor([1, 1]), x: 2)
      assert t[2] == Nx.vectorize(Nx.tensor([2, 2]), x: 2)

      t = Nx.iota({3, 4}, vectorized_axes: [x: 2])

      assert t[[0, 1..2]] == Nx.vectorize(Nx.tensor([[1, 2], [1, 2]]), x: 2)
      assert t[[1, 1..1]] == Nx.vectorize(Nx.tensor([[5], [5]]), x: 2)
      assert t[[2, 2..3]] == Nx.vectorize(Nx.tensor([[10, 11], [10, 11]]), x: 2)
    end

    test "get unvectorized tensor, vectorized indices" do
      t = Nx.iota({6})
      i = Nx.tensor([0, 2, 4]) |> Nx.vectorize(:i)

      assert t[i] == Nx.vectorize(Nx.tensor([0, 2, 4]), i: 3)

      t = Nx.iota({6, 2})

      i = Nx.tensor([0, 2, 4]) |> Nx.vectorize(:i)

      assert t[[i, 0..1]] ==
               Nx.vectorize(
                 Nx.tensor([
                   [0, 1],
                   [4, 5],
                   [8, 9]
                 ]),
                 i: 3
               )
    end

    test "get vectorized tensor, vectorized indices" do
      t = Nx.iota({3, 6}) |> Nx.vectorize(i: 3)
      i = Nx.tensor([0, 2, 4]) |> Nx.vectorize(i: 3)

      assert t[i] == Nx.vectorize(Nx.tensor([0, 8, 16]), i: 3)

      t = Nx.iota({2, 6, 2}) |> Nx.vectorize(j: 2)

      assert t[[i, 0..1]] ==
               Nx.vectorize(
                 Nx.tensor([
                   [[0, 1], [4, 5], [8, 9]],
                   [[12, 13], [16, 17], [20, 21]]
                 ]),
                 j: 2,
                 i: 3
               )
    end

    test "broadcast regression" do
      t = Nx.iota({2, 3, 4}) |> Nx.vectorize([:a, :b])

      result = Nx.broadcast(t[0], Nx.shape(t), names: Nx.names(t))

      expected =
        Nx.tensor([
          [
            [0, 0, 0, 0],
            [4, 4, 4, 4],
            [8, 8, 8, 8]
          ],
          [
            [12, 12, 12, 12],
            [16, 16, 16, 16],
            [20, 20, 20, 20]
          ]
        ])

      assert result == Nx.vectorize(expected, a: 2, b: 3)
    end
  end

  describe "reshape_vectors" do
    test "keeps each entry under its axis names when the axes are in a different order" do
      cols = Nx.tensor([10, 20]) |> Nx.vectorize(:cols)
      rows_then_cols = Nx.tensor([[1, 2], [3, 4], [5, 6]]) |> Nx.vectorize(rows: 3, cols: 2)

      assert [reshaped_cols, reshaped] = Nx.reshape_vectors([cols, rows_then_cols])

      assert reshaped_cols == Nx.tensor([[10], [20]]) |> Nx.vectorize(cols: 2, rows: 1)
      assert reshaped == Nx.tensor([[1, 3, 5], [2, 4, 6]]) |> Nx.vectorize(cols: 2, rows: 3)
    end

    test "keeps the inner shape when the axes are in a different order" do
      first = Nx.iota({2, 3, 4}) |> Nx.vectorize(x: 2, y: 3)
      second = Nx.iota({3, 2, 4}) |> Nx.vectorize(y: 3, x: 2)

      assert [^first, reshaped] = Nx.reshape_vectors([first, second])

      assert reshaped ==
               Nx.iota({3, 2, 4}) |> Nx.transpose(axes: [1, 0, 2]) |> Nx.vectorize(x: 2, y: 3)
    end
  end

  describe "broadcast_vectors" do
    test "keeps each entry under its axis names when the axes are in a different order" do
      cols = Nx.tensor([10, 20]) |> Nx.vectorize(:cols)
      rows_then_cols = Nx.tensor([[1, 2], [3, 4], [5, 6]]) |> Nx.vectorize(rows: 3, cols: 2)

      assert [broadcast_cols, broadcast] = Nx.broadcast_vectors([cols, rows_then_cols])

      assert broadcast_cols ==
               Nx.tensor([[10, 10, 10], [20, 20, 20]]) |> Nx.vectorize(cols: 2, rows: 3)

      assert broadcast == Nx.tensor([[1, 3, 5], [2, 4, 6]]) |> Nx.vectorize(cols: 2, rows: 3)
    end
  end

  describe "revectorize" do
    test "raises ArgumentError for more than one :auto across target_axes and :target_shape" do
      t = Nx.iota({24}) |> Nx.vectorize(:x)

      message =
        "cannot have more than one `:auto` occurrence between target_axes and the :target_shape option"

      assert_raise ArgumentError, message, fn ->
        Nx.revectorize(t, a: :auto, b: :auto)
      end

      assert_raise ArgumentError, message, fn ->
        Nx.revectorize(t, [a: :auto], target_shape: {:auto, 2})
      end

      assert_raise ArgumentError, message, fn ->
        Nx.revectorize(t, [a: 2], target_shape: {:auto, :auto})
      end
    end
  end
end
