defmodule Torchx.ComplexTest do
  @moduledoc """
  Responsible for testing all basic Nx functionality with
  complex number arguments.
  """
  use Torchx.Case, async: true

  @arg Complex.new(2, 3)
  @arg2 Complex.new(-2, 7)

  describe "creation" do
    @tag :focus
    test "constant" do
      t = Nx.tensor(@arg)
      assert {:c, 64} == t.type
      assert @arg == Nx.to_number(t)
    end

    test "complex-only list" do
      l = [@arg, @arg2]
      t = Nx.tensor(l)
      assert {:c, 64} == t.type
      assert l == Nx.to_flat_list(t)
    end

    test "mixed list" do
      l = [1, @arg, @arg2]
      t = Nx.tensor(l)
      assert {:c, 64} == t.type
      assert [Complex.new(1), @arg, @arg2] == Nx.to_flat_list(t)
    end

    @tag :mps_f64_not_supported
    test "c128 list" do
      l = [@arg, @arg2]

      for _ <- 1..100 do
        t = Nx.tensor(l, type: :c128)
        assert {:c, 128} == t.type
        assert l == Nx.to_flat_list(t)
      end
    end
  end

  describe "unary operations" do
    test "expm1" do
      assert_raise ArithmeticError, "Torchx does not support complex values for expm1", fn ->
        Nx.expm1(@arg)
      end
    end

    test "log1p" do
      assert_raise ArithmeticError, "Torchx does not support complex values for log1p", fn ->
        Nx.log1p(@arg)
      end
    end

    test "acos" do
      assert_all_close(Nx.acos(@arg), Complex.new(1.0001, -1.9833))
    end

    test "asin" do
      assert_all_close(Nx.asin(@arg), Complex.new(0.57065, 1.98338))
    end

    for fun <- [:erf, :erfc, :erf_inv, :round, :floor, :ceil] do
      test "#{fun}" do
        assert_raise ArgumentError, "Nx.#{unquote(fun)}/1 does not support complex inputs", fn ->
          Nx.unquote(fun)(@arg)
        end
      end
    end
  end

  describe "binary operations" do
    test "atan2" do
      assert_raise ArithmeticError, "Torchx does not support complex values for atan2", fn ->
        Nx.atan2(7, @arg)
      end
    end

    test "quotient" do
      assert_raise ArgumentError,
                   "quotient expects integer tensors as inputs and outputs an integer tensor, got: {:c, 64}",
                   fn ->
                     Nx.quotient(@arg, @arg2)
                   end
    end

    for op <- [:remainder, :max, :min] do
      test "#{op}" do
        assert_raise ArgumentError, "Nx.#{unquote(op)}/2 does not support complex inputs", fn ->
          Nx.unquote(op)(@arg, @arg2)
        end
      end
    end

    for op <- [
          :bitwise_and,
          :bitwise_or,
          :bitwise_xor,
          :left_shift,
          :right_shift
        ] do
      test "#{op}" do
        assert_raise ArgumentError,
                     "bitwise operators expect integer tensors as inputs and outputs an integer tensor, got: {:c, 64}",
                     fn ->
                       Nx.unquote(op)(@arg, @arg2)
                     end
      end
    end
  end

  describe "LinAlg not yet implemented" do
    for function <- [:svd] do
      test "#{function}" do
        t = Nx.broadcast(Nx.tensor(1, type: {:c, 64}), {3, 3})

        assert_raise ArgumentError,
                     "Nx.LinAlg.#{unquote(function)}/2 is not yet implemented for complex inputs",
                     fn ->
                       Nx.LinAlg.unquote(function)(t)
                     end
      end
    end
  end
end
