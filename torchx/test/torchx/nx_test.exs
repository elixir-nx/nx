defmodule Torchx.NxTest do
  use Torchx.Case, async: true

  import Nx, only: :sigils

  alias Torchx.Backend, as: TB
  doctest TB

  @types [{:s, 8}, {:u, 8}, {:s, 16}, {:s, 32}, {:s, 64}, {:bf, 16}, {:f, 32}, {:f, 64}]
  @bf16_and_ints [{:s, 8}, {:u, 8}, {:s, 16}, {:s, 32}, {:s, 64}, {:bf, 16}]
  @ints [{:s, 8}, {:u, 8}, {:s, 16}, {:s, 32}, {:s, 64}]
  @ops [:add, :subtract, :divide, :remainder, :multiply, :pow, :atan2, :min, :max]
  @ops_unimplemented_for_bfloat [:remainder, :atan2, :pow]
  @ops_with_bfloat_specific_result [:divide]
  @bitwise_ops [:bitwise_and, :bitwise_or, :bitwise_xor, :left_shift, :right_shift]
  @logical_ops [
    :equal,
    :not_equal,
    :greater,
    :less,
    :greater_equal,
    :less_equal,
    :logical_and,
    :logical_or,
    :logical_xor
  ]
  @unary_ops [:abs, :bitwise_not, :ceil, :floor, :negate, :round, :sign, :argmax, :argmin]

  defp test_binary_op(op, data_a \\ [[5, 6], [7, 8]], data_b \\ [[1, 2], [3, 4]], type_a, type_b) do
    a = Nx.tensor(data_a, type: type_a)
    b = Nx.tensor(data_b, type: type_b)
    c = Kernel.apply(Nx, op, [a, b])

    binary_a = Nx.backend_copy(a, Nx.BinaryBackend)
    binary_b = Nx.backend_transfer(b, Nx.BinaryBackend)
    binary_c = Kernel.apply(Nx, op, [binary_a, binary_b])
    assert_all_close(c, binary_c)

    mixed_c = Kernel.apply(Nx, op, [a, binary_b])
    assert_all_close(mixed_c, binary_c)
  end

  defp test_unary_op(op, data \\ [[1, 2], [3, 4]], type) do
    t = Nx.tensor(data, type: type)
    r = Kernel.apply(Nx, op, [t])

    binary_t = Nx.backend_copy(t, Nx.BinaryBackend)
    binary_r = Kernel.apply(Nx, op, [binary_t])
    assert_equal(r, binary_r)
  end

  describe "binary ops" do
    for op <- @ops ++ @logical_ops,
        type_a <- @types,
        type_b <- @types,
        not (op in (@ops_unimplemented_for_bfloat ++ @ops_with_bfloat_specific_result) and
               Nx.Type.merge(type_a, type_b) == {:bf, 16}) do
      if type_a == {:f, 64} or type_b == {:f, 64} or type_a == {:c, 128} or type_b == {:c, 128} do
        @tag :mps_f64_not_supported
      end

      test "#{op}(#{Nx.Type.to_string(type_a)}, #{Nx.Type.to_string(type_b)})" do
        op = unquote(op)
        type_a = unquote(type_a)
        type_b = unquote(type_b)

        test_binary_op(op, type_a, type_b)
      end
    end

    # to avoid exploding numbers, we'll not test broadcast with type mixing
    for op <- @ops ++ @logical_ops,
        type <- @types,
        not (op in (@ops_unimplemented_for_bfloat ++ @ops_with_bfloat_specific_result) and
               type == {:bf, 16}) do
      if type == {:f, 64} or type == {:c, 128} do
        @tag :mps_f64_not_supported
      end

      test "#{op}(#{Nx.Type.to_string(type)}, #{Nx.Type.to_string(type)}) broadcast" do
        op = unquote(op)
        type = unquote(type)

        data_a = 1
        data_b = [1, 2, 3]

        # assert that scalars broadcast both on the left and the right
        test_binary_op(op, data_a, data_b, type, type)
        test_binary_op(op, data_b, data_a, type, type)

        # assert that multi-dim tensors will broadcast as well
        data_a = [[1], [2]]
        data_b = [[1, 2, 3], [4, 5, 6]]
        test_binary_op(op, data_a, data_b, type, type)
        test_binary_op(op, data_b, data_a, type, type)
      end
    end

    test "broadcast add leaves the operand unchanged" do
      row = Nx.tensor([[1.0, 2.0, 3.0]])
      col = Nx.tensor([[10.0], [20.0]])

      assert_equal(Nx.add(row, col), Nx.tensor([[11.0, 12.0, 13.0], [21.0, 22.0, 23.0]]))
      assert_equal(row, Nx.tensor([[1.0, 2.0, 3.0]]))
      assert_equal(col, Nx.tensor([[10.0], [20.0]]))
    end

    test "u64 remainder across the signed boundary" do
      high_bit = 0x8000_0000_0000_0000
      max = 0xFFFF_FFFF_FFFF_FFFF
      dividends = [10, high_bit - 1, high_bit, high_bit + 1, max]
      divisors = [1, 10, high_bit - 1, high_bit, high_bit + 1, max]
      row = Nx.tensor([dividends], type: :u64)
      col = Nx.tensor(Enum.map(divisors, &[&1]), type: :u64)

      expected = for divisor <- divisors, dividend <- dividends, do: rem(dividend, divisor)
      assert Nx.to_flat_list(Nx.remainder(row, col)) == expected
    end

    test "u64 remainder by signed integers" do
      dividends = [
        10,
        2_706_001_704_013_606_892,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF
      ]

      row = Nx.tensor([dividends], type: :u64)

      for bits <- [8, 16, 32, 64] do
        large = if bits >= 32, do: [585_843_760, -585_843_760], else: []
        divisors = [3, -7, 10, -Integer.pow(2, bits - 1)] ++ large
        col = Nx.tensor(Enum.map(divisors, &[&1]), type: {:s, bits})

        expected =
          for divisor <- divisors do
            for dividend <- dividends, do: rem(dividend, divisor)
          end

        assert_equal(Nx.remainder(row, col), Nx.tensor(expected, type: :s64))
      end
    end

    test "remainder with emulated u64 operands" do
      a = Nx.tensor([9_223_372_036_854_775_808, 18_446_744_073_709_551_321], type: :u64)
      b = Nx.tensor(10, type: :u64)

      assert_equal(Nx.remainder(a, b), Nx.tensor([8, 1]))

      row = Nx.tensor([[9_223_372_036_854_775_808, 18_446_744_073_709_551_321]], type: :u64)
      col = Nx.tensor([[10], [10]], type: :u64)

      expected =
        Nx.remainder(
          Nx.backend_copy(row, Nx.BinaryBackend),
          Nx.backend_copy(col, Nx.BinaryBackend)
        )

      assert_equal(Nx.remainder(row, col), expected)
    end
  end

  # quotient/2 works only with integers, so we put it here.
  describe "binary bitwise ops" do
    for op <- @bitwise_ops ++ [:quotient],
        type_a <- @ints,
        type_b <- @ints do
      test "#{op}(#{Nx.Type.to_string(type_a)}, #{Nx.Type.to_string(type_b)})" do
        op = unquote(op)
        type_a = unquote(type_a)
        type_b = unquote(type_b)

        test_binary_op(op, type_a, type_b)
      end
    end
  end

  describe "unary ops" do
    test "argmax and argmin break global ties at the highest flattened index" do
      t = Nx.tensor([[3, 1, 3], [1, 2, 2]])
      assert_equal(Nx.argmax(t, tie_break: :high), 2)
      assert_equal(Nx.argmin(t, tie_break: :high), 3)
      assert_equal(Nx.argmax(t, tie_break: :high, keep_axis: true), Nx.tensor([[2]]))
      assert_equal(Nx.argmax(Nx.tensor(7), tie_break: :high), 0)
      assert_equal(Nx.argmax(t, axis: -1, tie_break: :high), Nx.tensor([2, 2]))
    end

    for op <- @unary_ops -- [:bitwise_not],
        type <- @types do
      if type == {:f, 64} or type == {:c, 128} do
        @tag :mps_f64_not_supported
      end

      test "#{op}(#{Nx.Type.to_string(type)})" do
        test_unary_op(unquote(op), unquote(type))
      end
    end

    for type <- @ints do
      test "bitwise_not(#{Nx.Type.to_string(type)})" do
        test_unary_op(:bitwise_not, unquote(type))
      end
    end

    test "all does not fail when more than one axis is passed" do
      assert_all_close(
        Nx.all(
          Nx.tensor([[[[1]]]]),
          axes: [0, 1]
        ),
        Nx.tensor([[1]])
      )
    end

    test "fft" do
      assert_all_close(
        Nx.fft(Nx.tensor([1, 1, 0, 0]), length: 5),
        ~VEC[2.0+0.0i 1.3090-0.9511i 0.1909-0.5877i 0.1909+0.5877i 1.3090+0.9510i]
      )

      assert_all_close(
        Nx.fft(Nx.tensor([1, 1, 0, 0, 2, 3]), length: 4),
        ~VEC[2.0+0.0i 1.0-1.0i 0.0+0.0i 1.0+1.0i]
      )

      assert_all_close(
        Nx.fft(Nx.tensor([1, 1, 0]), length: :power_of_two),
        ~VEC[2.0+0.0i 1.0-1.0i 0.0+0.0i 1.0+1.0i]
      )
    end

    test "fft - n dim tensor" do
      assert_all_close(
        Nx.fft(
          Nx.tensor([
            [
              [1, 1, 0, 0],
              [1, 0, 0, 0],
              [0, 1, 0, 0]
            ],
            [
              [0, 1, 0, 0],
              [1, 0, 0, 0],
              [1, 1, 0, 0]
            ]
          ]),
          length: :power_of_two
        ),
        Nx.stack([
          ~MAT[
                2 1.0-1.0i 0 1.0+1.0i
                1 1 1 1
                1 -1i -1 1i
              ],
          ~MAT[
                1 -1i -1 1i
                1 1 1 1
                2 1.0-1.0i 0 1.0+1.0i
              ]
        ])
      )

      assert_all_close(
        Nx.fft(
          Nx.tensor([
            [
              [1, 1, 0, 0, 1, 2],
              [1, 0, 0, 0, 3, 4],
              [0, 1, 0, 0, 5, 6]
            ],
            [
              [0, 1, 0, 0, 7, 8],
              [1, 0, 0, 0, 9, 10],
              [1, 1, 0, 0, 11, 12]
            ]
          ]),
          length: 4
        ),
        Nx.stack([
          ~MAT[
                2 1.0-1.0i 0 1.0+1.0i
                1 1 1 1
                1 -1i -1 1i
              ],
          ~MAT[
                1 -1i -1 1i
                1 1 1 1
                2 1.0-1.0i 0 1.0+1.0i
              ]
        ])
      )

      assert_all_close(
        Nx.fft(
          Nx.tensor([
            [
              [1, 1, 0],
              [1, 0, 0],
              [0, 1, 0]
            ],
            [
              [0, 1, 0],
              [1, 0, 0],
              [1, 1, 0]
            ]
          ]),
          length: 4
        ),
        Nx.stack([
          ~MAT[
                2 1.0-1.0i 0 1.0+1.0i
                1 1 1 1
                1 -1i -1 1i
              ],
          ~MAT[
                1 -1i -1 1i
                1 1 1 1
                2 1.0-1.0i 0 1.0+1.0i
              ]
        ])
      )
    end

    test "ifft" do
      assert_all_close(
        Nx.ifft(~VEC[5 5 5 5 5],
          length: 5
        ),
        Nx.tensor([5, 0, 0, 0, 0])
      )

      assert_all_close(
        Nx.ifft(~VEC[2.0+0.0i 1.0-1.0i 0.0+0.0i 1.0+1.0i 5 6], length: 4),
        Nx.tensor([1, 1, 0, 0])
      )

      assert_all_close(
        Nx.ifft(~VEC[2 0 0], length: :power_of_two),
        Nx.tensor([0.5, 0.5, 0.5, 0.5])
      )
    end

    test "ifft - n dim tensor" do
      assert_all_close(
        Nx.ifft(
          Nx.stack([
            ~MAT[
                2 1.0-1.0i 0 1.0+1.0i
                1 1 1 1
                1 -1i -1 1i
              ],
            ~MAT[
                1 -1i -1 1i
                1 1 1 1
                2 1.0-1.0i 0 1.0+1.0i
              ]
          ]),
          length: :power_of_two
        ),
        Nx.tensor([
          [
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0]
          ],
          [
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0]
          ]
        ])
      )

      assert_all_close(
        Nx.ifft(
          Nx.tensor([
            [
              [4, 4, 0, 0, 1, 2],
              [4, 0, 0, 0, 3, 4],
              [0, 4, 0, 0, 5, 6]
            ],
            [
              [0, 4, 0, 0, 7, 8],
              [4, 0, 0, 0, 9, 10],
              [4, 4, 0, 0, 11, 12]
            ]
          ]),
          length: 4
        ),
        Nx.stack([
          ~MAT[
                2 1.0+1.0i 0 1.0-1.0i
                1 1 1 1
                1 1i -1 -1i
              ],
          ~MAT[
                1 1i -1 -1i
                1 1 1 1
                2 1.0+1.0i 0 1.0-1.0i
              ]
        ])
      )

      assert_all_close(
        Nx.ifft(
          Nx.tensor([
            [
              [4, 4, 0],
              [4, 0, 0],
              [0, 4, 0]
            ],
            [
              [0, 4, 0],
              [4, 0, 0],
              [4, 4, 0]
            ]
          ]),
          length: 4
        ),
        Nx.stack([
          ~MAT[
                2 1.0+1.0i 0 1.0-1.0i
                1 1 1 1
                1 1i -1 -1i
              ],
          ~MAT[
                1 1i -1 -1i
                1 1 1 1
                2 1.0+1.0i 0 1.0-1.0i
              ]
        ])
      )
    end
  end

  # Division and power with bfloat16 are special cases in PyTorch,
  # because it upcasts bfloat16 args to float for numerical accuracy purposes.
  # So, e.g., the result of division is different from what direct bf16 by bf16 division gives us.
  # I.e. 1/5 == 0.19921875 in direct bf16 division and 0.2001953125 when dividing floats
  # converting them to bf16 afterwards (PyTorch style).
  describe "bfloat16" do
    for type_a <- @bf16_and_ints,
        type_b <- @bf16_and_ints,
        type_a == {:bf, 16} or type_b == {:bf, 16} do
      test "divide(#{Nx.Type.to_string(type_a)}, #{Nx.Type.to_string(type_b)})" do
        type_a = unquote(type_a)
        type_b = unquote(type_b)

        a = Nx.tensor([[1, 2], [3, 4]], type: type_a)
        b = Nx.tensor([[5, 6], [7, 8]], type: type_b)

        c = Nx.divide(a, b)

        assert_equal(
          c,
          Nx.tensor([[0.2001953125, 0.333984375], [0.427734375, 0.5]])
        )
      end
    end
  end

  describe "creation" do
    test "eye" do
      t = Nx.eye({9, 9}) |> Nx.backend_transfer()
      one = Nx.tensor(1, backend: Nx.BinaryBackend)
      zero = Nx.tensor(0, backend: Nx.BinaryBackend)

      for i <- 0..8, j <- 0..8 do
        assert (i == j and t[i][j] == one) or t[i][j] == zero
      end
    end

    test "iota" do
      t = Nx.iota({2, 3})

      assert_equal(t, Nx.tensor([[0, 1, 2], [3, 4, 5]]))
    end

    test "broadcast without axes" do
      out = Nx.broadcast(1, {1, 2, 3})
      assert_equal(out, Nx.tensor([[[1, 1, 1], [1, 1, 1]]]))
    end

    test "broadcast with axes" do
      t = Nx.tensor([1, 2, 3])
      out = Nx.broadcast(t, {3, 2}, axes: [0])
      assert_equal(out, Nx.tensor([[1, 1], [2, 2], [3, 3]]))
    end

    test "indexed_add accumulates repeated indices" do
      indices = Nx.tensor([[0], [2], [0]])

      for type <-
            [u: 8, s: 8, s: 16, u: 16, u: 32, s: 32, s: 64, u: 64] ++
              [f: 16, bf: 16, f: 32, c: 64] do
        target = Nx.tensor([1, 1, 1], type: type)
        updates = Nx.tensor([1, 2, 3], type: type)

        assert_equal(
          Nx.indexed_add(target, indices, updates),
          Nx.tensor([5, 1, 3], type: type)
        )
      end

      # This value has no exact f64 representation.
      target = Nx.tensor([9_007_199_254_740_993], type: :s64)
      updates = Nx.tensor([1], type: :s64)
      result = Nx.indexed_add(target, Nx.tensor([[0]]), updates)

      assert Nx.to_flat_list(result) == [9_007_199_254_740_994]
    end

    test "concatenate and stack mix real and complex tensors" do
      complex = Nx.tensor([Complex.new(0, 1)])

      for type <- [:u8, :s32, :f32] do
        real = Nx.tensor([1], type: type)
        expected = Nx.tensor([Complex.new(1, 0), Complex.new(0, 1)])

        assert_equal(Nx.concatenate([real, complex]), expected)
        assert_equal(Nx.stack([real[0], complex[0]]), expected)
      end
    end

    test "dot with vectors" do
      t1 = Nx.tensor([1, 2, 3])
      t2 = Nx.tensor([4, 5, 6])

      out = Nx.dot(t1, t2)

      assert_equal(out, Nx.tensor(32))
    end

    test "dot with matrices" do
      t1 = Nx.tensor([[1, 2], [3, 4]])
      t2 = Nx.tensor([[5, 6], [7, 8]])

      out = Nx.dot(t1, t2)

      assert_equal(out, Nx.tensor([[19, 22], [43, 50]]))
    end

    test "dot with vector and scalar" do
      t = Nx.tensor([[1, 2, 3]])
      assert Nx.shape(t) == {1, 3}
      out = Nx.dot(t, 3)

      assert Nx.shape(out) == {1, 3}
      assert_equal(out, Nx.tensor([[3, 6, 9]]))
    end

    test "dot with multiple batch axes" do
      u = Nx.tensor([[[1, 1]], [[2, 2]]])
      v = Nx.tensor([[[1, 2]], [[1, 2]]])

      assert_equal(Nx.tensor([[3], [6]]), Nx.dot(u, [2], [0, 1], v, [2], [0, 1]))
    end

    test "dot does not re-sort the contracting axes" do
      t1 = Nx.iota({2, 7, 8, 3, 1})
      t2 = Nx.iota({1, 8, 3, 7, 3})

      out = Nx.dot(t1, [3, 1, 2], t2, [2, 3, 1])

      assert {2, 1, 1, 3} == out.shape

      assert_equal(
        out,
        Nx.tensor([
          [
            [
              [3_731_448, 3_745_476, 3_759_504]
            ]
          ],
          [
            [
              [10_801_560, 10_843_812, 10_886_064]
            ]
          ]
        ])
      )
    end

    test "dot with mixed backends" do
      t1 = Nx.tensor([1, 2, 3], backend: Torchx.Backend)
      t2 = Nx.tensor([4, 5, 6], backend: Nx.BinaryBackend)

      assert_equal(Nx.dot(t1, t2), Nx.tensor(32))

      assert_equal(Nx.dot(t2, t1), Nx.tensor(32))
    end

    test "make_diagonal" do
      t =
        [1, 2, 3]
        |> Nx.tensor()
        |> Nx.make_diagonal()

      assert_equal(t, Nx.tensor([[1, 0, 0], [0, 2, 0], [0, 0, 3]]))
    end

    test "mean with a scalar" do
      t = Nx.tensor(42)
      out = Nx.mean(t)

      assert_equal(out, t)
    end

    test "mean with a vector" do
      t = Nx.tensor([1, 2, 3])
      out = Nx.mean(t)

      assert_equal(out, Nx.tensor(2))
    end

    test "mean aggregating over an axis" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      out = Nx.mean(t, axes: [:x])

      assert_equal(out, Nx.tensor([[4, 5, 6], [7, 8, 9]]))
    end

    test "mean keeping axes" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      out = Nx.mean(t, axes: [-1], keep_axes: true)

      assert_equal(out, Nx.tensor([[[2], [5]], [[8], [11]]]))
    end

    test "mean works with emulated u64 when using unsigned integers" do
      t = Nx.tensor([1, 2, 3], type: {:u, 8}, names: [:x])

      assert_equal(Nx.mean(t, axes: [:x]), Nx.tensor(2))
    end

    test "quotient when dividing scalars" do
      out = Nx.quotient(11, 2)

      assert_equal(out, Nx.tensor(5))
    end

    test "quotient when dividing tensors and scalars" do
      t1 = Nx.tensor([2, 4, 5])

      out = Nx.quotient(t1, 2)

      assert_equal(out, Nx.tensor([1, 2, 2]))
    end

    test "quotient when dividing tensors" do
      left = Nx.tensor([[10, 20]])
      right = Nx.tensor([[1], [2]])

      out = Nx.quotient(left, right)

      assert_equal(out, Nx.tensor([[10, 20], [5, 10]]))
    end

    test "quotient fails when using unsigned integers" do
      assert_equal(
        Nx.tensor([[10, 20], [5, 10]], type: {:u, 32}),
        Nx.quotient(
          Nx.tensor([[10, 20]], type: {:u, 8}),
          Nx.tensor([[1], [2]], type: {:u, 32})
        )
      )
    end
  end

  describe "rounding error tests" do
    test "atanh/1" do
      assert_all_close(Nx.tensor(0.5493), Nx.atanh(Nx.tensor(0.5)))
    end

    test "ceil/1" do
      assert_all_close(Nx.tensor(-0.0), Nx.ceil(Nx.tensor(-0.5)))
      assert_all_close(Nx.tensor(1.0), Nx.ceil(Nx.tensor(0.5)))
    end

    test "cos/1" do
      assert_all_close(
        Nx.tensor([-1.0, 0.4999, -1.0]),
        Nx.cos(Nx.tensor([-:math.pi(), :math.pi() / 3, :math.pi()]))
      )
    end

    test "cosh/1" do
      assert_all_close(
        Nx.tensor([11.5919, 1.6002, 11.5919]),
        Nx.cosh(Nx.tensor([-:math.pi(), :math.pi() / 3, :math.pi()]))
      )
    end

    test "erfc/1" do
      assert_all_close(
        Nx.tensor([1.0, 0.4795, 0.0]),
        Nx.erfc(Nx.tensor([0, 0.5, 10_000]))
      )
    end

    test "erf_inv/1" do
      assert_all_close(
        Nx.tensor([0.0, 0.4769, 0.8134]),
        Nx.erf_inv(Nx.tensor([0, 0.5, 0.75]))
      )
    end

    test "round/1" do
      assert_all_close(
        Nx.tensor([-2.0, -0.0, 0.0, 2.0]),
        Nx.round(Nx.tensor([-1.5, -0.5, 0.5, 1.5]))
      )
    end

    test "sigmoid/1" do
      assert_all_close(
        Nx.tensor([0.1824, 0.6224]),
        Nx.sigmoid(Nx.tensor([-1.5, 0.5]))
      )
    end
  end

  describe "Nx.as_type" do
    test "basic conversions" do
      assert Nx.as_type(Nx.tensor([0, 1, 2]), {:f, 32}) |> Nx.backend_transfer() ==
               Nx.tensor([0.0, 1.0, 2.0], backend: Nx.BinaryBackend)

      assert Nx.as_type(Nx.tensor([0.0, 1.0, 2.0]), {:s, 32}) |> Nx.backend_transfer() ==
               Nx.tensor([0, 1, 2], backend: Nx.BinaryBackend)

      assert Nx.as_type(Nx.tensor([0.0, 1.0, 2.0]), {:bf, 16}) |> Nx.backend_transfer() ==
               Nx.tensor([0.0, 1.0, 2.0], type: {:bf, 16}, backend: Nx.BinaryBackend)
    end

    @tag :skip_apple_arm64
    test "non-finite to integer conversions" do
      non_finite =
        Nx.stack([Nx.Constants.infinity(), Nx.Constants.nan(), Nx.Constants.neg_infinity()])

      assert Nx.as_type(non_finite, {:u, 8}) |> Nx.backend_transfer() ==
               Nx.tensor([0, 0, 0], type: {:u, 8}, backend: Nx.BinaryBackend)

      assert Nx.as_type(non_finite, {:s, 16}) |> Nx.backend_transfer() ==
               Nx.tensor([0, 0, 0], type: {:s, 16}, backend: Nx.BinaryBackend)

      assert Nx.as_type(non_finite, {:s, 32}) |> Nx.backend_transfer() ==
               Nx.tensor([-2_147_483_648, -2_147_483_648, -2_147_483_648],
                 type: {:s, 32},
                 backend: Nx.BinaryBackend
               )
    end

    @tag :mps_f64_not_supported
    test "non-finite to between floats conversions" do
      non_finite = Nx.stack([Nx.Constants.infinity(), Nx.Constants.neg_infinity()])
      non_finite_binary_backend = Nx.backend_copy(non_finite)

      assert Nx.as_type(non_finite, {:f, 16}) |> Nx.backend_transfer() ==
               Nx.as_type(non_finite_binary_backend, {:f, 16})

      assert Nx.as_type(non_finite, {:f, 64}) |> Nx.backend_transfer() ==
               Nx.as_type(non_finite_binary_backend, {:f, 64})
    end
  end

  describe "Nx.product" do
    test "full tensor products" do
      Nx.tensor(42)
      |> Nx.product()
      |> assert_all_close(Nx.tensor(42))

      Nx.tensor([1, 2, 3], names: [:x])
      |> Nx.product()
      |> assert_all_close(Nx.tensor(6))

      Nx.tensor([[1.0, 2.0], [3.0, 4.0]], names: [:x, :y])
      |> Nx.product()
      |> assert_all_close(Nx.tensor(24))

      Nx.tensor([[1.0, 2.0], [3.0, 4.0]], names: [:x, :y])
      |> Nx.product(axes: [:x, :y])
      |> assert_all_close(Nx.tensor(24))
    end

    test "aggregating over single axis" do
      Nx.tensor([1, 2, 3], names: [:x])
      |> Nx.product(axes: [0])
      |> assert_all_close(Nx.tensor(6))

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:x])
      |> assert_all_close(
        Nx.tensor([
          [7, 16, 27],
          [40, 55, 72]
        ])
      )

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:y])
      |> assert_all_close(
        Nx.tensor([
          [4, 10, 18],
          [70, 88, 108]
        ])
      )

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:x, :z])
      |> assert_all_close(Nx.tensor([3024, 158_400]))

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:z])
      |> assert_all_close(
        Nx.tensor([
          [6, 120],
          [504, 1320]
        ])
      )

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [-3])
      |> assert_all_close(
        Nx.tensor([
          [7, 16, 27],
          [40, 55, 72]
        ])
      )
    end

    test "keep_axes: true" do
      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:z], keep_axes: true)
      |> assert_all_close(
        Nx.tensor([
          [
            [6],
            [120]
          ],
          [
            [504],
            [1320]
          ]
        ])
      )

      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])
      |> Nx.product(axes: [:x, :y, :z], keep_axes: true)
      |> assert_all_close(
        Nx.tensor([
          [
            [479_001_600]
          ]
        ])
      )
    end

    test "validates axis" do
      assert_raise ArgumentError, "given axis (2) invalid for shape with rank 2", fn ->
        Nx.product(Nx.tensor([[1, 2]]), axes: [2])
      end
    end
  end

  describe "pad" do
    test "uses the pad value between elements and at the edges" do
      Nx.tensor([1, 2, 3])
      |> Nx.pad(0.5, [{1, 0, 2}])
      |> assert_equal(Nx.tensor([0.5, 1.0, 0.5, 0.5, 2.0, 0.5, 0.5, 3.0]))
    end

    test "pads in the merged type of tensor and pad value" do
      Nx.tensor([1])
      |> Nx.pad(0.5, [{1, 0, 0}])
      |> assert_equal(Nx.tensor([0.5, 1.0]))

      Nx.tensor([1, 2], type: :u8)
      |> Nx.pad(-1, [{1, 1, 0}])
      |> assert_equal(Nx.tensor([-1, 1, 2, -1], type: :s16))
    end

    @tag :mps_f64_not_supported
    test "pads an f32 tensor with an f64 pad value" do
      Nx.tensor([1.0], type: :f32)
      |> Nx.pad(Nx.tensor(1.0, type: :f64), [{1, 0, 0}])
      |> assert_equal(Nx.tensor([1.0, 1.0], type: :f64))
    end

    test "2d" do
      Nx.tensor(1)
      |> Nx.pad(0, [])
      |> assert_all_close(Nx.tensor(1))

      Nx.tensor([1, 2, 3], names: [:data])
      |> Nx.pad(0, [{1, 1, 0}])
      |> assert_all_close(Nx.tensor([0, 1, 2, 3, 0]))

      Nx.tensor([[1, 2, 3], [4, 5, 6]])
      |> Nx.pad(0, [{1, 1, 0}, {1, 1, 0}])
      |> assert_all_close(
        Nx.tensor([
          [0, 0, 0, 0, 0],
          [0, 1, 2, 3, 0],
          [0, 4, 5, 6, 0],
          [0, 0, 0, 0, 0]
        ])
      )
    end

    test "3d" do
      Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
      |> Nx.pad(0, [{0, 2, 0}, {1, 1, 0}, {1, 0, 0}])
      |> assert_all_close(
        Nx.tensor([
          [
            [0, 0, 0],
            [0, 1, 2],
            [0, 3, 4],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [0, 5, 6],
            [0, 7, 8],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
          ]
        ])
      )

      Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
      |> Nx.pad(0, [{1, 0, 0}, {1, 1, 0}, {0, 1, 0}])
      |> assert_all_close(
        Nx.tensor([
          [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [1, 2, 0],
            [3, 4, 0],
            [0, 0, 0]
          ],
          [
            [0, 0, 0],
            [5, 6, 0],
            [7, 8, 0],
            [0, 0, 0]
          ]
        ])
      )

      Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
      |> Nx.pad(0.0, [{1, 2, 0}, {1, 0, 0}, {0, 1, 0}])
      |> assert_all_close(
        Nx.tensor([
          [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
          ],
          [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [3.0, 4.0, 0.0]
          ],
          [
            [0.0, 0.0, 0.0],
            [5.0, 6.0, 0.0],
            [7.0, 8.0, 0.0]
          ],
          [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
          ],
          [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
          ]
        ])
      )
    end
  end

  describe "conv" do
    test "test input_permutation" do
      left = Nx.iota({9})
      left = Nx.reshape(left, {1, 1, 3, 3})
      right = Nx.iota({8})
      right = Nx.reshape(right, {4, 1, 2, 1})

      result =
        Nx.conv(left, right,
          strides: 2,
          padding: :same,
          kernel_dilation: [2, 1],
          input_permutation: [3, 1, 2, 0]
        )

      assert result.shape == {3, 4, 2, 1}

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [3.0],
              [0.0]
            ],
            [
              [9.0],
              [6.0]
            ],
            [
              [15.0],
              [12.0]
            ],
            [
              [21.0],
              [18.0]
            ]
          ],
          [
            [
              [4.0],
              [0.0]
            ],
            [
              [12.0],
              [8.0]
            ],
            [
              [20.0],
              [16.0]
            ],
            [
              [28.0],
              [24.0]
            ]
          ],
          [
            [
              [5.0],
              [0.0]
            ],
            [
              [15.0],
              [10.0]
            ],
            [
              [25.0],
              [20.0]
            ],
            [
              [35.0],
              [30.0]
            ]
          ]
        ])
      )
    end

    test "output_permutation" do
      result =
        Nx.conv(Nx.iota({1, 3, 3, 6}), Nx.broadcast(1, {2, 6, 1, 1}),
          input_permutation: [0, 3, 1, 2],
          output_permutation: [0, 3, 1, 2]
        )

      assert result.shape == {1, 3, 3, 2}

      assert_all_close(
        result,
        Nx.tensor([
          [
            [
              [15.0, 15.0],
              [51.0, 51.0],
              [87.0, 87.0]
            ],
            [
              [123.0, 123.0],
              [159.0, 159.0],
              [195.0, 195.0]
            ],
            [
              [231.0, 231.0],
              [267.0, 267.0],
              [303.0, 303.0]
            ]
          ]
        ])
      )
    end

    test "input_dilation" do
      t = Nx.iota({1, 1, 1, 2, 3})
      k = Nx.tensor([[[[[1, -1], [-1, 1]]]]])

      result = Nx.conv(t, k, input_dilation: [1, 2, 3])

      assert result.shape == {1, 1, 1, 2, 6}

      assert_equal(
        result,
        Nx.tensor([[[[[0, 0, -1, 1, 0, -2], [-3, 0, 4, -4, 0, 5]]]]])
      )
    end
  end

  describe "window_max" do
    test "works with default opts" do
      result =
        Nx.window_max(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), {1, 2, 1})

      assert_all_close(
        result,
        Nx.tensor([
          [
            [4, 5, 6]
          ],
          [
            [4, 5, 6]
          ]
        ])
      )
    end

    test "supports padding" do
      t = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      result = Nx.window_max(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [:neg_infinity, 4.0, 2.0, 3.0, :neg_infinity],
            [:neg_infinity, 2.0, 5.0, 6.5, :neg_infinity]
          ],
          [
            [
              :neg_infinity,
              1.2000000476837158,
              2.200000047683716,
              3.200000047683716,
              :neg_infinity
            ],
            [:neg_infinity, 4.0, 5.0, 6.199999809265137, :neg_infinity]
          ]
        ])
      )
    end

    test "works with non-default options" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_max(t, {1, 1, 2}, opts)

      assert_all_close(
        result,
        Nx.tensor([
          [
            [4, 3],
            [4, 7]
          ]
        ])
      )
    end
  end

  describe "window_min" do
    test "works with default opts" do
      result =
        Nx.window_min(Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]]), {1, 2, 1})

      assert_all_close(
        result,
        Nx.tensor([
          [
            [1, 2, 3]
          ],
          [
            [1, 2, 3]
          ]
        ])
      )
    end

    test "fails with non-zero padding" do
      t = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      result = Nx.window_min(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [:infinity, 4.0, 2.0, 3.0, :infinity],
            [:infinity, 2.0, 5.0, 6.5, :infinity]
          ],
          [
            [
              :infinity,
              1.2000000476837158,
              2.200000047683716,
              3.200000047683716,
              :infinity
            ],
            [:infinity, 4.0, 5.0, 6.199999809265137, :infinity]
          ]
        ])
      )
    end

    test "works with non-default options" do
      t = Nx.tensor([[[4, 2, 1, 3], [4, 2, 1, 7]], [[1, 2, 5, 7], [1, 8, 9, 2]]])
      opts = [strides: [2, 1, 1], padding: :valid, window_dilations: [1, 2, 2]]
      result = Nx.window_min(t, {1, 1, 2}, opts)

      assert_all_close(
        result,
        Nx.tensor([
          [
            [1, 2],
            [1, 2]
          ]
        ])
      )
    end
  end

  describe "window_sum" do
    test "works with simple params" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_sum(t, {1, 2, 1})

      assert_all_close(
        result,
        Nx.tensor([
          [
            [5, 7, 9]
          ],
          [
            [5, 7, 9]
          ]
        ])
      )
    end

    test "works with non default options" do
      t = Nx.tensor([[[4.0, 2.0, 3.0], [2.0, 5.0, 6.5]], [[1.2, 2.2, 3.2], [4.0, 5.0, 6.2]]])
      result = Nx.window_sum(t, {2, 1, 1}, strides: [2, 1, 1], padding: [{1, 1}, {0, 0}, {1, 1}])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [0.0, 4.0, 2.0, 3.0, 0.0],
            [0.0, 2.0, 5.0, 6.5, 0.0]
          ],
          [
            [0.0, 1.2000000476837158, 2.200000047683716, 3.200000047683716, 0.0],
            [0.0, 4.0, 5.0, 6.199999809265137, 0.0]
          ]
        ])
      )
    end

    test "supports window dilations" do
      result = Nx.window_sum(Nx.iota({4, 4}), {2, 2}, window_dilations: [2, 1])

      assert_equal(
        result,
        Nx.tensor([
          [18, 22, 26],
          [34, 38, 42]
        ])
      )
    end
  end

  describe "window_product" do
    test "works with simple params" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])
      result = Nx.window_product(t, {1, 2, 1})

      assert_all_close(
        result,
        Nx.tensor([
          [
            [4, 10, 18]
          ],
          [
            [4, 10, 18]
          ]
        ])
      )
    end

    test "works with non default options" do
      t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])

      result =
        Nx.window_product(t, {2, 2, 1}, strides: [1, 2, 3], padding: [{0, 1}, {2, 0}, {1, 1}])

      assert_all_close(
        result,
        Nx.tensor([
          [
            [1, 1],
            [1, 324]
          ],
          [
            [1, 1],
            [1, 18]
          ]
        ])
      )
    end

    test "supports window dilations" do
      result = Nx.window_product(Nx.iota({4, 4}), {2, 2}, window_dilations: [2, 1])

      assert_equal(
        result,
        Nx.tensor([
          [0, 180, 660],
          [3120, 5460, 8820]
        ])
      )
    end
  end

  describe "window_scatter_min/max" do
    test "same padding" do
      t =
        Nx.tensor([
          [1, 2, 3, 4, 5],
          [6, 7, 8, 9, 10],
          [11, 12, 13, 14, 15]
        ])

      source = Nx.tensor([[1, 2], [3, 4]])
      opts = [padding: :same, strides: [2, 3]]

      assert_equal(
        Nx.window_scatter_max(t, source, 0, {2, 3}, opts),
        Nx.tensor([
          [0, 0, 0, 0, 0],
          [0, 1, 0, 0, 2],
          [0, 3, 0, 0, 4]
        ])
      )

      assert_equal(
        Nx.window_scatter_min(t, source, 0, {2, 3}, opts),
        Nx.tensor([
          [1, 0, 2, 0, 0],
          [0, 0, 0, 0, 0],
          [3, 0, 4, 0, 0]
        ])
      )
    end

    test "never selects padding" do
      source = Nx.tensor([10, 20])
      opts = [padding: [{1, 1}], strides: [2]]

      # Ties with the value the padding is filled with
      t = Nx.tensor([0, 0], type: :u8)

      assert_equal(
        Nx.window_scatter_max(t, source, 0, {2}, opts),
        Nx.tensor([10, 20])
      )

      t = Nx.tensor([255, 255, 255], type: :u8)

      assert_equal(
        Nx.window_scatter_min(t, source, 0, {3}, opts),
        Nx.tensor([0, 10, 20])
      )

      for type <- [:s64, :u64] do
        t = Nx.tensor([1, 2], type: type)

        assert_equal(
          Nx.window_scatter_min(t, Nx.tensor([10]), 0, {3}, padding: [{0, 1}]),
          Nx.tensor([10, 0])
        )
      end

      # A window that only covers padding scatters nothing
      t = Nx.tensor([1])

      assert_equal(
        Nx.window_scatter_min(t, Nx.tensor([10, 20, 30]), 5, {1}, padding: [{1, 1}]),
        Nx.tensor([25])
      )
    end

    test "selects the last of equal values" do
      t = Nx.tensor([5, 5, 5, 5])
      source = Nx.tensor([1, 2])
      expected = Nx.tensor([0, 1, 0, 2])

      assert_equal(Nx.window_scatter_max(t, source, 0, {2}, strides: [2]), expected)
      assert_equal(Nx.window_scatter_min(t, source, 0, {2}, strides: [2]), expected)
    end

    test "scatters floats with an integer init value" do
      t = Nx.tensor([3.0, 1.0, 2.0, 4.0])
      source = Nx.tensor([1.5, 2.5])

      assert_equal(
        Nx.window_scatter_max(t, source, 0, {2}, strides: [2]),
        Nx.tensor([1.5, 0.0, 0.0, 2.5])
      )

      assert_equal(
        Nx.window_scatter_min(t, source, 0, {2}, strides: [2]),
        Nx.tensor([0.0, 1.5, 2.5, 0.0])
      )
    end

    test "addresses positions that do not fit in the output type" do
      # Every value ties, so the last position, 299, is selected
      t = Nx.broadcast(Nx.tensor(1, type: :u8), {300})
      source = Nx.tensor([7], type: :u8)
      init = Nx.tensor(0, type: :u8)

      result = Nx.window_scatter_max(t, source, init, {300})

      assert Nx.type(result) == {:u, 8}
      assert_equal(result[299], Nx.tensor(7, type: :u8))
      assert_equal(Nx.sum(result), Nx.tensor(7))
    end

    test "keeps the init value" do
      for device <- [:cpu, :cuda, :mps], Torchx.device_available?(device) do
        backend = {TB, device: device}
        t = Nx.tensor([1, 3, 2, 4], backend: backend)
        source = Nx.tensor([5, 6], backend: backend)
        init = Nx.tensor(0, backend: backend)

        Nx.window_scatter_max(t, source, init, {2}, strides: [2])
        Nx.window_scatter_min(t, source, init, {2}, strides: [2])

        assert_equal(init, Nx.tensor(0, backend: backend))
      end
    end
  end

  describe "take_along_axis" do
    test "accepts signed and unsigned indices" do
      t = Nx.iota({10})
      i = Nx.iota({3}, type: {:s, 8})
      result = Nx.iota({3})
      assert_equal(result, Nx.take_along_axis(t, i))
      assert_equal(result, Nx.take_along_axis(t, Nx.as_type(i, {:u, 8})))
    end
  end

  describe "squeeze" do
    test "squeezes only the given axes" do
      t = Nx.iota({1, 1, 1, 2, 3, 1})
      result = Nx.iota({1, 2, 3, 1})

      assert_equal(result, Nx.squeeze(t, axes: [1, 2]))
    end
  end

  describe "all_close" do
    test "returns a tensor on the device of its inputs" do
      for device <- [:cpu, :cuda, :mps], Torchx.device_available?(device) do
        backend = {TB, device: device}
        t = Nx.tensor([1, 2, 3], backend: backend)
        mask = Nx.tensor([1, 0, 1], type: :u8, backend: backend)

        result = t |> Nx.all_close(t) |> Nx.logical_and(mask)

        assert_equal(result, Nx.tensor([1, 0, 1], type: :u8, backend: backend))
      end
    end

    test "keeps its inputs readable" do
      for device <- [:cpu, :cuda, :mps], Torchx.device_available?(device) do
        t = Nx.tensor([1, 2, 3], backend: {TB, device: device})
        vectorized = Nx.vectorize(t, :x)

        Nx.all_close(t, t)
        Nx.all_close(vectorized, vectorized)

        assert Nx.to_flat_list(t) == [1, 2, 3]
        assert Nx.to_flat_list(vectorized) == [1, 2, 3]
      end
    end

    test "evaluates vectorized integers under jit" do
      for device <- [:cpu, :cuda, :mps], Torchx.device_available?(device) do
        backend = {TB, device: device}
        x = Nx.tensor([0, 1], type: :u8, backend: backend) |> Nx.vectorize(:x)
        y = Nx.tensor([1, 1], type: :u8, backend: backend) |> Nx.vectorize(:x)
        fun = Nx.Defn.jit(&Nx.all_close(&1, &2, atol: 0, rtol: 0), compiler: Nx.Defn.Evaluator)

        expected = Nx.tensor([0, 1], type: :u8, backend: backend) |> Nx.vectorize(:x)

        assert_equal(fun.(x, y), expected)
      end
    end
  end

  describe "to_binary" do
    test "for unsigned integers" do
      assert Nx.tensor(1, type: :u8) |> Nx.to_binary() == <<1::native>>
      assert Nx.tensor(1, type: :u16) |> Nx.to_binary() == <<1::native-16>>
      assert Nx.tensor(1, type: :u32) |> Nx.to_binary() == <<1::native-32>>
      assert Nx.tensor(1, type: :u64) |> Nx.to_binary() == <<1::native-64>>
    end
  end
end
