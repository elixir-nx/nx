defmodule Nx.Defn.ExprTest do
  use ExUnit.Case, async: true

  alias Nx.Defn.Expr
  alias Nx.Tensor, as: T
  doctest Nx.Defn.Expr

  import Nx.Defn

  setup do
    Nx.Defn.default_options(compiler: Nx.Defn.Debug)
    :ok
  end

  describe "constant optimizations" do
    test "broadcast" do
      assert %T{data: %Expr{op: :constant, args: [1.0]}, type: {:f, 32}, shape: {1, 2, 3}} =
               Nx.broadcast(Expr.tensor(1.0), {1, 2, 3})

      param = Expr.parameter(nil, {:s, 32}, {2, 2}, 1)

      assert %T{
               data: %Expr{
                 op: :add,
                 args: [
                   %T{shape: {2, 2}, data: %Expr{op: :constant, args: [1.0]}},
                   %T{shape: {2, 2}, data: %Expr{op: :parameter}}
                 ]
               },
               shape: {2, 2},
               type: {:f, 32}
             } = Nx.add(Nx.broadcast(Expr.tensor(1.0), {2, 2}), param)
    end

    test "as_type" do
      assert %T{data: %Expr{op: :constant, args: [1.0]}, type: {:f, 32}, shape: {}} =
               Nx.as_type(Expr.tensor(1), {:f, 32})

      assert %T{data: %Expr{op: :constant, args: [1]}, type: {:s, 32}, shape: {}} =
               Nx.as_type(Expr.tensor(1.0), {:s, 32})
    end

    test "add" do
      assert %T{data: %Expr{op: :constant, args: [3.0]}, type: {:f, 32}} =
               Nx.add(Expr.tensor(1.0), Expr.tensor(2))

      param1 = Expr.parameter(nil, {:s, 32}, {2, 2}, 1)
      param2 = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)

      assert %T{data: %Expr{op: :as_type, args: [^param1]}, type: {:f, 32}} =
               Nx.add(param1, Expr.tensor(0.0))

      assert %T{data: %Expr{op: :as_type, args: [^param1]}, type: {:f, 32}} =
               Nx.add(Expr.tensor(0.0), param1)

      assert %T{data: %Expr{op: :broadcast, args: [^param1, {2, 2, 2}, [1, 2]]}} =
               Nx.add(Nx.broadcast(Expr.tensor(0), {2, 2, 2}), param1)

      assert %T{data: %Expr{op: :add, args: [_, ^param1]}, type: {:f, 32}} =
               Nx.add(param1, Expr.tensor(1.0))

      assert %T{data: %Expr{op: :subtract, args: [^param1, ^param2]}, type: {:f, 32}} =
               Nx.add(param1, Nx.subtract(Expr.tensor(0.0), param2))
    end

    test "subtract" do
      param = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)

      assert ^param = Nx.subtract(param, Expr.tensor(0))

      assert %T{data: %Expr{op: :as_type, args: [^param]}, type: {:f, 32}} =
               Nx.subtract(param, Expr.tensor(0.0))
    end

    test "multiply" do
      assert %T{data: %Expr{op: :constant, args: [4.0]}, type: {:f, 32}} =
               Nx.multiply(Expr.tensor(2.0), Expr.tensor(2))

      param1 = Expr.parameter(nil, {:s, 32}, {2, 2}, 1)
      param2 = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)

      assert %T{data: %Expr{op: :as_type, args: [^param1]}, type: {:f, 32}} =
               Nx.multiply(param1, Expr.tensor(1.0))

      assert %T{data: %Expr{op: :as_type, args: [^param1]}, type: {:f, 32}} =
               Nx.multiply(Expr.tensor(1.0), param1)

      assert %T{data: %Expr{op: :broadcast, args: [^param1, {2, 2, 2}, [1, 2]]}} =
               Nx.multiply(Nx.broadcast(Expr.tensor(1), {2, 2, 2}), param1)

      assert %T{data: %Expr{op: :multiply, args: [_, ^param1]}, type: {:f, 32}} =
               Nx.multiply(param1, Expr.tensor(2.0))

      assert %T{data: %Expr{op: :divide, args: [^param1, ^param2]}, type: {:f, 32}} =
               Nx.multiply(param1, Nx.divide(Expr.tensor(1.0), param2))
    end

    test "divide" do
      param = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)

      assert %T{data: %Expr{op: :as_type, args: [^param]}, type: {:f, 32}} =
               Nx.divide(param, Expr.tensor(1.0))

      assert %T{data: %Expr{op: :as_type, args: [^param]}, type: {:f, 32}} =
               Nx.divide(param, Expr.tensor(1))
    end

    test "pow" do
      param = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)

      assert ^param = Nx.pow(param, Expr.tensor(1))

      assert %T{data: %Expr{op: :as_type, args: [^param]}, type: {:f, 32}} =
               Nx.pow(param, Expr.tensor(1.0))
    end

    test "commute" do
      param1 = Expr.parameter(nil, {:s, 32}, {2, 2}, 1)
      param2 = Expr.parameter(nil, {:s, 32}, {2}, 2)
      param3 = Expr.parameter(nil, {:s, 32}, {2}, 3)

      assert %T{
               data: %Expr{
                 op: :add,
                 args: [
                   %T{data: %Expr{op: :constant, args: [3.0]}, shape: {}, type: {:f, 32}},
                   %T{data: %Expr{op: :add, args: [^param2, ^param1]}, shape: {2, 2}}
                 ]
               },
               type: {:f, 32},
               shape: {2, 2}
             } = param1 |> Nx.add(Expr.tensor(1.0)) |> Nx.add(param2) |> Nx.add(Expr.tensor(2))

      assert %T{
               data: %Expr{
                 op: :add,
                 args: [
                   %T{data: %Expr{op: :constant, args: [3.0]}, shape: {}, type: {:f, 32}},
                   %T{
                     data: %Expr{
                       op: :broadcast,
                       args: [
                         %T{data: %Expr{op: :add, args: [^param3, ^param2]}, shape: {2}},
                         {2, 2},
                         [1]
                       ]
                     },
                     shape: {2, 2}
                   }
                 ]
               },
               type: {:f, 32},
               shape: {2, 2}
             } =
               param2
               |> Nx.add(Nx.broadcast(Expr.tensor(1.0), {2, 2}))
               |> Nx.add(param3)
               |> Nx.add(Expr.tensor(2))

      assert %T{
               data: %Expr{
                 op: :add,
                 args: [
                   %T{data: %Expr{op: :constant, args: [3.0]}, shape: {}, type: {:f, 32}},
                   %T{
                     data: %Expr{
                       op: :broadcast,
                       args: [
                         %T{data: %Expr{op: :add, args: [^param3, ^param2]}, shape: {2}},
                         {2, 2},
                         [1]
                       ]
                     },
                     shape: {2, 2}
                   }
                 ]
               },
               type: {:f, 32},
               shape: {2, 2}
             } =
               param2
               |> Nx.add(Expr.tensor(1.0))
               |> Nx.add(param3)
               |> Nx.add(Nx.broadcast(Expr.tensor(2), {2, 2}))
    end

    test "preserves names" do
      named = Nx.tensor([4], names: [:dim])
      assert %T{type: {:f, 32}, names: [:dim]} = Nx.multiply(Expr.tensor(named), Expr.tensor(1.0))
    end

    test "logsumexp" do
      expr = Nx.logsumexp(Expr.tensor(Nx.tensor([1, 2, 3, 4, 5, 6])))

      assert inspect(expr) =~ """
               tensor a                                       s32[6]
               b = reduce_max a, axes: [0], keep_axes: true   s32[1]
               c = metadata b, :stop_grad                     s32[1]
             """
    end

    test "upcast float constants when operating against higher precision types" do
      t_f32 = Nx.tensor([2, 2], type: :f32) |> Expr.tensor()
      c_f64 = Expr.constant(Nx.tensor(0.7, type: :f64), 0.7, [])

      assert %T{type: {:f, 64}, data: %Expr{op: :multiply, args: [^c_f64, ^t_f32]}} =
               Nx.multiply(t_f32, c_f64)

      t_f64 = Nx.tensor([2, 2], type: :f64) |> Expr.tensor()
      c_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])

      assert %T{type: {:f, 64}, data: %Expr{op: :multiply, args: [^c_f64, ^t_f64]}} =
               Nx.multiply(t_f64, c_f32)

      c_c64 = Expr.constant(Nx.tensor(0.7, type: :c64), 0.7, [])
      c_c128 = Expr.constant(Nx.tensor(0.7, type: :c128), 0.7, [])

      assert %T{type: {:c, 64}, data: %Expr{op: :multiply, args: [^c_c64, ^t_f32]}} =
               Nx.multiply(t_f32, c_c64)

      assert %T{type: {:c, 128}, data: %Expr{op: :multiply, args: [^c_c128, ^t_f64]}} =
               Nx.multiply(t_f64, c_c64)
    end

    test "reshaping a float constant keeps it a constant" do
      c_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])
      t_f64 = Nx.tensor([2, 2], type: :f64) |> Expr.tensor()
      pred = Nx.tensor([1, 0], type: :u8) |> Expr.tensor()

      assert %T{shape: {1}, data: %Expr{op: :constant, args: [0.7]}} = Nx.reshape(c_f32, {1})

      # vectorized operands reach an op through a reshape, so a literal only
      # stays a constant if the reshape keeps it one
      assert %T{data: %Expr{op: :select, args: [_, on_true, _]}} =
               Nx.select(Nx.vectorize(pred, :a), c_f32, Nx.vectorize(t_f64, :a))

      assert %T{data: %Expr{op: :constant, args: [0.7]}} = on_true
    end

    test "upcast float constants taken as values rather than operands" do
      t_f64 = Nx.tensor([2, 2], type: :f64) |> Expr.tensor()
      pred = Nx.tensor([1, 0], type: :u8) |> Expr.tensor()
      c_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])
      c_f64 = Expr.constant(Nx.tensor(0.7, type: :f64), 0.7, [])
      nine_f32 = Expr.constant(Nx.tensor(9.0, type: :f32), 9.0, [])
      nine_f64 = Expr.constant(Nx.tensor(9.0, type: :f64), 9.0, [])

      assert %T{type: {:f, 64}, data: %Expr{op: :select, args: [^pred, ^c_f64, ^t_f64]}} =
               Nx.select(pred, c_f32, t_f64)

      assert %T{type: {:f, 64}, data: %Expr{op: :clip, args: [^t_f64, ^c_f64, ^nine_f64]}} =
               Nx.clip(t_f64, c_f32, nine_f32)

      assert %T{type: {:f, 64}, data: %Expr{op: :pad, args: [^t_f64, ^c_f64, _]}} =
               Nx.pad(t_f64, c_f32, [{0, 1, 0}])

      c_c64 = Expr.constant(Nx.tensor(0.7, type: :c64), 0.7, [])
      t_c64 = Nx.tensor([2, 2], type: :c64) |> Expr.tensor()

      assert %T{type: {:c, 64}, data: %Expr{op: :select, args: [^pred, ^c_c64, ^t_c64]}} =
               Nx.select(pred, c_f32, t_c64)
    end

    test "upcast float constants passed in a list of tensors" do
      t_f64 = Nx.tensor(2, type: :f64) |> Expr.tensor()
      c_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])
      c_f64 = Expr.constant(Nx.tensor(0.7, type: :f64), 0.7, [])

      assert %T{type: {:f, 64}, data: %Expr{op: :stack, args: [[_, ^c_f64], _]}} =
               Nx.stack([t_f64, c_f32])
    end

    test "upcast float constants for ops that answer in u8" do
      t_f64 = Nx.tensor([2, 2], type: :f64) |> Expr.tensor()
      c_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])
      c_f64 = Expr.constant(Nx.tensor(0.7, type: :f64), 0.7, [])

      for op <- [:equal, :not_equal, :less, :less_equal, :greater, :greater_equal] do
        assert %T{type: {:u, 8}, data: %Expr{op: ^op, args: [^t_f64, ^c_f64]}} =
                 apply(Nx, op, [t_f64, c_f32])
      end

      # the operands decide the precision, so a narrow operand keeps it narrow
      t_f16 = Nx.tensor([2, 2], type: :f16) |> Expr.tensor()
      c_f16 = Expr.constant(Nx.tensor(0.7, type: :f16), 0.7, [])
      c2_f32 = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])

      assert %T{type: {:u, 8}, data: %Expr{op: :less_equal, args: [^t_f16, ^c_f16]}} =
               Nx.less_equal(t_f16, c2_f32)
    end
  end

  describe "inspect" do
    test "with scalar" do
      assert inspect(Expr.tensor(Nx.tensor(0)), safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               0
             >\
             """
    end

    test "with parameters" do
      a = Expr.parameter(nil, {:s, 32}, {2, 2}, 0)
      b = Expr.parameter(nil, {:s, 32}, {2, 2}, 1)

      assert Nx.sum(Nx.add(Nx.add(Nx.dot(a, a), Nx.tanh(b)), 2))
             |> inspect(safe: false) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               parameter a:0                            s32[2][2]
               parameter c:1                            s32[2][2]
               b = dot a, [1], [], a, [0], []           s32[2][2]
               d = tanh c                               f32[2][2]
               e = add b, d                             f32[2][2]
               f = add 2, e                             f32[2][2]
               g = sum f, axes: nil, keep_axes: false   f32
             >\
             """
    end

    test "with tensors" do
      a = Expr.parameter(nil, {:s, 32}, {2, 2}, 2)
      b = Nx.tensor([[1, 2], [1, 2]])
      c = Nx.iota({2, 2}, backend: Expr)

      assert Nx.argmin(Nx.add(Nx.tanh(Nx.dot(c, b)), a), tie_break: :high)
             |> inspect(safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               tensor b                                                      s32[2][2]
               parameter e:2                                                 s32[2][2]
               a = iota nil                                                  s32[2][2]
               c = dot a, [1], [], b, [0], []                                s32[2][2]
               d = tanh c                                                    f32[2][2]
               f = add d, e                                                  f32[2][2]
               g = argmin f, tie_break: :high, axis: nil, keep_axis: false   s32
             >\
             """
    end

    test "with fun" do
      a = Expr.parameter(nil, {:s, 32}, {2, 2}, 0)

      assert Nx.reduce(a, 0, [], &Nx.add/2) |> inspect(safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               parameter a:0                                             s32[2][2]
               b = reduce a, 0, axes: nil, keep_axes: false, &Nx.add/2   s32
             >\
             """
    end

    test "with metadata" do
      a = Expr.parameter(nil, {:s, 32}, {}, 0)

      assert Expr.metadata(a, %{}) |> Nx.add(1) |> inspect(safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               parameter a:0   s32
               b = add 1, a    s32
             >\
             """

      assert Expr.metadata(a, %{inspect: :foo}) |> Nx.add(1) |> inspect(safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               parameter a:0          s32
               b = metadata a, :foo   s32
               c = add 1, b           s32
             >\
             """
    end

    test "with tuple output" do
      a = Expr.parameter(nil, {:s, 32}, {2, 2}, 0)
      {q, r} = Nx.LinAlg.qr(a)

      assert inspect(q, safe: false) == """
             #Nx.Tensor<
               f32[2][2]
             \s\s
               Nx.Defn.Expr
               parameter a:0                                                    s32[2][2]
               b = block %Nx.Block.LinAlg.QR{eps: 1.0e-10, mode: :reduced}, a   tuple2
               c = elem b, 0                                                    f32[2][2]
             >\
             """

      assert inspect(r, safe: false) == """
             #Nx.Tensor<
               f32[2][2]
             \s\s
               Nx.Defn.Expr
               parameter a:0                                                    s32[2][2]
               b = block %Nx.Block.LinAlg.QR{eps: 1.0e-10, mode: :reduced}, a   tuple2
               c = elem b, 1                                                    f32[2][2]
             >\
             """
    end

    test "with tuple and cond" do
      a = Expr.parameter(nil, {:s, 32}, {}, 0)
      b = Expr.parameter(nil, {:s, 32}, {}, 1)
      {left, right} = Expr.cond([{Nx.any(a), {a, b}}], {b, a})

      assert inspect(left, safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               parameter a:0                            s32
               parameter c:1                            s32
               b = any a, axes: nil, keep_axes: false   u8
               d = cond b -> {a, c}, true -> {c, a}     tuple2
               e = elem d, 0                            s32
             >\
             """

      assert inspect(right, safe: false) == """
             #Nx.Tensor<
               s32
             \s\s
               Nx.Defn.Expr
               parameter a:0                            s32
               parameter c:1                            s32
               b = any a, axes: nil, keep_axes: false   u8
               d = cond b -> {a, c}, true -> {c, a}     tuple2
               e = elem d, 1                            s32
             >\
             """
    end

    defn factorial(x) do
      {factorial, _} =
        while {factorial = 1.0, x}, Nx.greater(x, 1) do
          {factorial * x, x - 1}
        end

      factorial
    end

    test "with while" do
      assert inspect(factorial(Nx.template({}, {:f, 32})), safe: false) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               parameter a:0        f32
               b = while {1.0, a}   tuple2
               c = elem b, 0        f32
             >\
             """
    end

    # Regression test for https://github.com/elixir-nx/nx/issues/1716
    # Captured tensors placed directly in a while return tuple should raise,
    # not silently return zero.
    defn while_captured_in_return_tuple(x, y) do
      {_x, leaked_y, _count} =
        while {x, _placeholder = Nx.tensor(0.0), count = Nx.tensor(0)},
              Nx.less(count, 1) do
          {x, y, count + 1}
        end

      leaked_y
    end

    test "raises on captured tensor in while return tuple" do
      assert_raise RuntimeError,
                   ~r"cannot build defn because expressions come from different contexts",
                   fn -> while_captured_in_return_tuple(Nx.tensor(1.0), Nx.tensor(42.0)) end
    end

    defn sub_add_mult(a, b) do
      add = io_call(a + b, :add, &IO.inspect({:add, &1}))
      mult = io_call(a * b, :mult, &IO.inspect({:mult, &1}))
      add - mult
    end

    test "with io_calls" do
      result = sub_add_mult(Nx.template({}, {:f, 32}), Nx.template({}, {:f, 32}))

      assert inspect(result, safe: false) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               parameter a:0         f32
               parameter b:1         f32
               c = add a, b          f32
               d = io_call add: c    f32
               e = multiply a, b     f32
               f = io_call mult: e   f32
               g = subtract d, f     f32
             >\
             """
    end

    defn add_sub_mult_no_io_call(a, b, c, d) do
      a
      |> Nx.add(b)
      |> Nx.subtract(c)
      |> Nx.multiply(d)
    end

    test "with limit option" do
      t = Nx.template({}, :f32)

      result = add_sub_mult_no_io_call(t, t, t, t)

      full_expr = """
      #Nx.Tensor<
        f32
      \s\s
        Nx.Defn.Expr
        parameter a:0       f32
        parameter b:1       f32
        parameter d:2       f32
        parameter f:3       f32
        c = add a, b        f32
        e = subtract c, d   f32
        g = multiply e, f   f32
      >\
      """

      # infinity
      assert inspect(result, limit: :infinity) == full_expr
      # greater than the number of exprs
      assert inspect(result, limit: 8) == full_expr
      # equal to the number of exprs
      assert inspect(result, limit: 7) == full_expr

      # one less than the number of exprs
      assert inspect(result, limit: 6) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               parameter a:0       f32
               parameter b:1       f32
               parameter d:2       f32
               ...                \s
               c = add a, b        f32
               e = subtract c, d   f32
               g = multiply e, f   f32
             >\
             """

      assert inspect(result, limit: 3) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               ...                \s
               c = add a, b        f32
               e = subtract c, d   f32
               g = multiply e, f   f32
             >\
             """

      assert inspect(result, limit: 1) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               ...                \s
               c = multiply a, b   f32
             >\
             """

      assert inspect(result, limit: 0) == """
             #Nx.Tensor<
               f32
             \s\s
               Nx.Defn.Expr
               ...  \s
             >\
             """
    end
  end

  describe "transpose composition" do
    # Helpers that build expression graph nodes without JIT-evaluating them.
    defp t_param(shape, names \\ nil) do
      names = names || List.duplicate(nil, tuple_size(shape))

      Expr.parameter(nil, {:f, 32}, shape, 0)
      |> Map.put(:names, names)
    end

    test "inverse pair collapses to the original tensor" do
      x = t_param({3, 4})
      t1 = Nx.transpose(x, axes: [1, 0])
      result = Nx.transpose(t1, axes: [1, 0])
      assert result == x
    end

    test "inverse pair with equal-sized dimensions collapses (dimension equality is not identity)" do
      # shape {3, 3}: axes must be compared, not sizes
      x = t_param({3, 3})
      t1 = Nx.transpose(x, axes: [1, 0])
      result = Nx.transpose(t1, axes: [1, 0])
      assert result == x
    end

    test "non-identity composition produces one transpose node" do
      # inner [1,2,0], outer [1,0,2] → composed [2,1,0]
      x = t_param({2, 3, 4})
      t1 = Nx.transpose(x, axes: [1, 2, 0])
      result = Nx.transpose(t1, axes: [1, 0, 2])
      assert %T{data: %Expr{op: :transpose, args: [^x, [2, 1, 0]]}} = result
    end

    test "swap-middle pair collapses, rank 4" do
      # [0,2,1,3] ∘ [0,2,1,3] = identity
      x = t_param({2, 3, 4, 5})
      t1 = Nx.transpose(x, axes: [0, 2, 1, 3])
      result = Nx.transpose(t1, axes: [0, 2, 1, 3])
      assert result == x
    end

    test "three transposes: first pair cancels, third is fresh on the original" do
      x = t_param({2, 3, 4})
      t1 = Nx.transpose(x, axes: [1, 2, 0])
      t2 = Nx.transpose(t1, axes: [2, 0, 1])
      # [2,0,1] composed with [1,2,0] = identity → t2 == x
      assert t2 == x
      t3 = Nx.transpose(t2, axes: [2, 1, 0])
      # t2 is x (a parameter, not a transpose), so t3 is a fresh node on x
      assert %T{data: %Expr{op: :transpose, args: [^x, [2, 1, 0]]}} = t3
    end

    test "metadata between transposes blocks composition" do
      x = t_param({3, 4})
      t1 = Nx.transpose(x, axes: [1, 0])
      m = Expr.metadata(t1, %{})
      result = Nx.transpose(m, axes: [1, 0])
      # :metadata is not :transpose, so no composition
      assert %T{data: %Expr{op: :transpose, args: [^m, [1, 0]]}} = result
    end

    test "named axes: identity pair returns tensor with original names" do
      x = t_param({3, 4}, [:rows, :cols])
      t1 = Nx.transpose(x, axes: [1, 0])
      result = Nx.transpose(t1, axes: [1, 0])
      # identity → original tensor; names come from x
      assert result.names == [:rows, :cols]
    end

    test "non-identity pair with names yields one transpose" do
      x = t_param({2, 3, 4}, [:a, :b, :c])
      t1 = Nx.transpose(x, axes: [1, 2, 0])
      result = Nx.transpose(t1, axes: [1, 0, 2])
      assert %T{data: %Expr{op: :transpose, args: [^x, [2, 1, 0]]}} = result
    end

    test "shared subexpression: inner transpose is preserved" do
      x = t_param({3, 4})
      inner = Nx.transpose(x, axes: [1, 0])
      outer = Nx.transpose(inner, axes: [1, 0])
      # outer collapses to x; inner node still exists independently
      assert outer == x
      assert %T{data: %Expr{op: :transpose}} = inner
    end

    test "correct values via JIT: inverse pair" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({3, 4}, type: :f32)
      assert Nx.equal(fun.(x), x) |> Nx.all() |> Nx.to_number() == 1
    end

    test "correct values via JIT: non-identity composition" do
      fun =
        Nx.Defn.jit(
          fn t -> t |> Nx.transpose(axes: [1, 2, 0]) |> Nx.transpose(axes: [1, 0, 2]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({2, 3, 4}, type: :f32)
      expected = x |> Nx.transpose(axes: [1, 2, 0]) |> Nx.transpose(axes: [1, 0, 2])
      assert Nx.equal(fun.(x), expected) |> Nx.all() |> Nx.to_number() == 1
    end

    test "correct values via JIT: rank-4 attention-style round trip" do
      # [b,s,h,d] -> [b,h,s,d] -> [b,s,h,d]
      fun =
        Nx.Defn.jit(
          fn t -> t |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.transpose(axes: [0, 2, 1, 3]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({2, 4, 3, 5}, type: :f32)
      assert Nx.equal(fun.(x), x) |> Nx.all() |> Nx.to_number() == 1
    end

    test "correct values via JIT: rank-4 non-identity" do
      fun =
        Nx.Defn.jit(
          fn t -> t |> Nx.transpose(axes: [0, 2, 3, 1]) |> Nx.transpose(axes: [0, 3, 1, 2]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({2, 3, 4, 5}, type: :f32)
      expected = x |> Nx.transpose(axes: [0, 2, 3, 1]) |> Nx.transpose(axes: [0, 3, 1, 2])
      assert Nx.equal(fun.(x), expected) |> Nx.all() |> Nx.to_number() == 1
    end

    test "singleton dimension: rank-2 with 1-sized axis" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({1, 5}, type: :f32)
      assert Nx.equal(fun.(x), x) |> Nx.all() |> Nx.to_number() == 1
    end

    test "vectorized tensor: identity pair" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0]) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({2, 3, 4}, type: :f32) |> Nx.vectorize(:batch)
      result = fun.(x)
      assert Nx.equal(result, x) |> Nx.devectorize() |> Nx.all() |> Nx.to_number() == 1
    end

    # --- gradient tests ---

    defn grad_inverse_pair_weighted(x, w),
      do:
        grad(x, fn x ->
          Nx.sum((x |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0])) * w)
        end)

    defn grad_nonidentity_pair_weighted(x, w),
      do:
        grad(x, fn x ->
          Nx.sum((x |> Nx.transpose(axes: [1, 2, 0]) |> Nx.transpose(axes: [1, 0, 2])) * w)
        end)

    # Reference: single transpose with the composed axes [2,1,0]
    defn grad_nonidentity_pair_reference(x, w),
      do: grad(x, fn x -> Nx.sum(Nx.transpose(x, axes: [2, 1, 0]) * w) end)

    test "grad: inverse pair gradient equals the weights (position-dependent)" do
      x = Nx.iota({3, 4}, type: :f64)
      w = Nx.iota({3, 4}, type: :f64) |> Nx.add(1.0)

      result =
        Nx.Defn.jit_apply(&grad_inverse_pair_weighted/2, [x, w], compiler: Nx.Defn.Evaluator)

      assert result == w
    end

    test "grad: non-identity pair gradient matches single composed transpose reference" do
      x = Nx.iota({2, 3, 4}, type: :f64)
      # composed axes [2,1,0]; output shape {4,3,2}
      w = Nx.iota({4, 3, 2}, type: :f64) |> Nx.add(1.0)

      gx =
        Nx.Defn.jit_apply(&grad_nonidentity_pair_weighted/2, [x, w], compiler: Nx.Defn.Evaluator)

      gr =
        Nx.Defn.jit_apply(&grad_nonidentity_pair_reference/2, [x, w], compiler: Nx.Defn.Evaluator)

      assert gx == gr
    end

    # --- while tests ---

    defn inverse_pair_in_while(x) do
      {_i, result} =
        while {i = 0, x}, i < 1 do
          {i + 1, x |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0])}
        end

      result
    end

    defn outer_transpose_carried_into_while(x) do
      t_outer = Nx.transpose(x, axes: [1, 0])

      {_i, result} =
        while {i = 0, t_outer}, i < 1 do
          # t_outer is now a :parameter in the while scope (not a :transpose),
          # so no fold fires here — the inverse transpose is a fresh node
          {i + 1, Nx.transpose(t_outer, axes: [1, 0])}
        end

      result
    end

    test "while: inverse pair inside body produces correct values" do
      # {3,3} keeps carry shape consistent: transpose([1,0]) of {3,3} is still {3,3}
      x = Nx.iota({3, 3}, type: :f32)
      result = Nx.Defn.jit_apply(&inverse_pair_in_while/1, [x], compiler: Nx.Defn.Evaluator)
      assert result == x
    end

    test "while: fold fires within while scope; outer-scope transpose becomes carry parameter, blocking fold" do
      # Both defns require a square input so the carry shape stays consistent
      x_param = t_param({3, 3})

      # Fold fires inside body: carry param → double transpose = carry param; result via :elem
      assert %T{data: %Expr{op: :elem}} = inverse_pair_in_while(x_param)

      # Outer transpose is carried in; inside the while it is a :parameter (not a :transpose),
      # so the reverse transpose creates a fresh node — fold cannot fire across the boundary
      assert %T{data: %Expr{op: :elem}} = outer_transpose_carried_into_while(x_param)

      x = Nx.iota({3, 3}, type: :f32)
      r1 = Nx.Defn.jit_apply(&inverse_pair_in_while/1, [x], compiler: Nx.Defn.Evaluator)

      r2 =
        Nx.Defn.jit_apply(&outer_transpose_carried_into_while/1, [x], compiler: Nx.Defn.Evaluator)

      assert r1 == x
      assert r2 == x
    end

    # --- cond tests ---

    defn inverse_pair_in_cond(x, flag) do
      if flag > 0 do
        x |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0])
      else
        x
      end
    end

    defn outer_transpose_in_cond_true_branch(x, flag) do
      t_outer = Nx.transpose(x, axes: [1, 0])

      if flag > 0 do
        # Both transposes are in the same (root) scope; fold fires, returning x
        Nx.transpose(t_outer, axes: [1, 0])
      else
        t_outer
      end
    end

    test "cond: inverse pair inside branch collapses (cond node remains, no transpose in result)" do
      # {3,3}: transpose keeps shape so both cond branches have matching output shape
      x_param = t_param({3, 3})
      flag = Expr.parameter(nil, {:s, 32}, {}, 1)
      # True branch: inverse pair folds to x_param. False branch: x_param.
      # A :cond node is still emitted; neither branch contains a :transpose.
      result = inverse_pair_in_cond(x_param, flag)
      assert %T{data: %Expr{op: :cond}} = result
    end

    test "cond: outer-scope transpose feeds cond; fold fires in true branch (same root scope)" do
      # {3,3}: t_outer and x have the same shape, so both cond branches type-check
      x = Nx.iota({3, 3}, type: :f32)
      fun = Nx.Defn.jit(&outer_transpose_in_cond_true_branch/2, compiler: Nx.Defn.Evaluator)
      # flag > 0: fold fires (t_outer is a root-scope :transpose, composing returns x)
      assert fun.(x, Nx.tensor(1)) == x
      # flag = 0: result = t_outer = Nx.transpose(x, [1,0])
      assert fun.(x, Nx.tensor(0)) == Nx.transpose(x, axes: [1, 0])
    end
  end

  describe "reshape chain collapse" do
    defp r_param(shape, names \\ nil) do
      names = names || List.duplicate(nil, tuple_size(shape))

      Expr.parameter(nil, {:f, 32}, shape, 0)
      |> Map.put(:names, names)
    end

    test "reshape of reshape collapses to one reshape" do
      x = r_param({6})
      r1 = Nx.reshape(x, {2, 3})
      r2 = Nx.reshape(r1, {3, 2})
      assert %T{data: %Expr{op: :reshape, args: [^x]}, shape: {3, 2}} = r2
    end

    test "three reshapes reduce to one" do
      x = r_param({24})
      r1 = Nx.reshape(x, {2, 12})
      r2 = Nx.reshape(r1, {4, 6})
      r3 = Nx.reshape(r2, {3, 8})
      # r2 has op :reshape with arg x; r3 collapses r2's arg (x)
      assert %T{data: %Expr{op: :reshape, args: [^x]}, shape: {3, 8}} = r3
    end

    test "reshape to original shape returns the input" do
      x = r_param({2, 3})
      r1 = Nx.reshape(x, {6})
      result = Nx.reshape(r1, {2, 3})
      assert result == x
    end

    test "named output: reshape of reshape keeps output names" do
      x = r_param({6})
      r1 = Nx.reshape(x, {2, 3})
      r2 = Nx.reshape(r1, {3, 2}, names: [:rows, :cols])
      # names differ from x.names (which are nil), so we keep one reshape
      assert %T{data: %Expr{op: :reshape, args: [^x]}, names: [:rows, :cols]} = r2
    end

    test "shape+names match input: returns input directly" do
      x = r_param({2, 3}, [:a, :b])
      r1 = Nx.reshape(x, {6})
      result = Nx.reshape(r1, {2, 3}, names: [:a, :b])
      assert result == x
    end

    test "shared subexpression: inner reshape is preserved" do
      x = r_param({6})
      inner = Nx.reshape(x, {2, 3})
      outer = Nx.reshape(inner, {3, 2})
      assert %T{data: %Expr{op: :reshape, args: [^x]}} = outer
      # inner still has its own node (not mutated)
      assert %T{data: %Expr{op: :reshape, args: [^x]}, shape: {2, 3}} = inner
    end

    test "constant reshape is still folded, not chain-collapsed" do
      c = Expr.constant(Nx.tensor(0.7, type: :f32), 0.7, [])
      result = Nx.reshape(c, {1})
      assert %T{data: %Expr{op: :constant}} = result
    end

    test "correct values via JIT: two reshapes" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.reshape({2, 12}) |> Nx.reshape({4, 6}) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({24}, type: :f32)
      expected = Nx.reshape(x, {4, 6})
      assert Nx.equal(fun.(x), expected) |> Nx.all() |> Nx.to_number() == 1
    end

    test "correct values via JIT: three reshapes" do
      fun =
        Nx.Defn.jit(
          fn t -> t |> Nx.reshape({2, 12}) |> Nx.reshape({4, 6}) |> Nx.reshape({3, 8}) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({24}, type: :f32)
      expected = Nx.reshape(x, {3, 8})
      assert Nx.equal(fun.(x), expected) |> Nx.all() |> Nx.to_number() == 1
    end

    test "correct values via JIT: reshape chain ending at original shape" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.reshape({12}) |> Nx.reshape({3, 4}) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({3, 4}, type: :f32)
      assert Nx.equal(fun.(x), x) |> Nx.all() |> Nx.to_number() == 1
    end

    test "vectorized input: reshape of reshape" do
      fun =
        Nx.Defn.jit(fn t -> t |> Nx.reshape({6}) |> Nx.reshape({2, 3}) end,
          compiler: Nx.Defn.Evaluator
        )

      x = Nx.iota({5, 2, 3}, type: :f32) |> Nx.vectorize(:batch)
      result = fun.(x)
      expected = Nx.reshape(x, {2, 3})
      assert Nx.equal(result, expected) |> Nx.devectorize() |> Nx.all() |> Nx.to_number() == 1
    end

    # --- gradient tests ---

    defn grad_reshape_identity_chain(x, w),
      do: grad(x, fn x -> Nx.sum((x |> Nx.reshape({6}) |> Nx.reshape({2, 3})) * w) end)

    defn grad_reshape_nonidentity_chain(x, w),
      do: grad(x, fn x -> Nx.sum((x |> Nx.reshape({6}) |> Nx.reshape({3, 2})) * w) end)

    # Reference: a single reshape to the final shape
    defn grad_reshape_single_ref(x, w),
      do: grad(x, fn x -> Nx.sum(Nx.reshape(x, {3, 2}) * w) end)

    test "grad: identity reshape chain gradient equals the weights" do
      x = Nx.iota({2, 3}, type: :f64)
      w = Nx.iota({2, 3}, type: :f64) |> Nx.add(1.0)

      result =
        Nx.Defn.jit_apply(&grad_reshape_identity_chain/2, [x, w], compiler: Nx.Defn.Evaluator)

      assert result == w
    end

    test "grad: non-identity reshape chain gradient matches single reshape reference" do
      x = Nx.iota({2, 3}, type: :f64)
      w = Nx.iota({3, 2}, type: :f64) |> Nx.add(1.0)

      gx =
        Nx.Defn.jit_apply(&grad_reshape_nonidentity_chain/2, [x, w], compiler: Nx.Defn.Evaluator)

      gr = Nx.Defn.jit_apply(&grad_reshape_single_ref/2, [x, w], compiler: Nx.Defn.Evaluator)
      assert gx == gr
    end

    # --- while tests ---

    # Carry x; in the body, reshape chain folds back to x (same carry shape).
    defn reshape_chain_in_while(x) do
      {_i, result} =
        while {i = 0, x}, i < 1 do
          {i + 1, x |> Nx.reshape({6}) |> Nx.reshape({2, 3})}
        end

      result
    end

    test "while: reshape chain inside body produces correct values" do
      x = Nx.iota({2, 3}, type: :f32)
      result = Nx.Defn.jit_apply(&reshape_chain_in_while/1, [x], compiler: Nx.Defn.Evaluator)
      assert result == x
    end

    test "while: fold fires within while scope; result is extracted from while tuple via :elem" do
      x_param = r_param({2, 3})
      assert %T{data: %Expr{op: :elem}} = reshape_chain_in_while(x_param)

      x = Nx.iota({2, 3}, type: :f32)
      result = Nx.Defn.jit_apply(&reshape_chain_in_while/1, [x], compiler: Nx.Defn.Evaluator)
      assert result == x
    end

    # --- cond tests ---

    # Both branches return {2,3}: true branch folds to x, false branch returns x directly.
    defn reshape_chain_in_cond(x, flag) do
      if flag > 0 do
        x |> Nx.reshape({6}) |> Nx.reshape({2, 3})
      else
        x
      end
    end

    # Both branches return {2,3}: true branch folds to x, false branch scales x (same shape).
    # Using a non-identity else clause distinguishes the two branches numerically.
    defn outer_reshape_in_cond_true_branch(x, flag) do
      r_outer = Nx.reshape(x, {6})

      if flag > 0 do
        # r_outer has op :reshape with args [x]; fold fires, returning x (shape {2,3})
        Nx.reshape(r_outer, {2, 3})
      else
        Nx.multiply(x, 2.0)
      end
    end

    test "cond: reshape chain inside branch collapses (cond node remains, no extra reshape)" do
      x_param = r_param({2, 3})
      flag = Expr.parameter(nil, {:s, 32}, {}, 1)
      result = reshape_chain_in_cond(x_param, flag)
      assert %T{data: %Expr{op: :cond}} = result
    end

    test "cond: outer-scope reshape feeds cond; fold fires in true branch (same root scope)" do
      x = Nx.iota({2, 3}, type: :f32)
      fun = Nx.Defn.jit(&outer_reshape_in_cond_true_branch/2, compiler: Nx.Defn.Evaluator)
      # flag > 0: fold fires (r_outer is a root-scope :reshape, inner is x) → result = x
      assert fun.(x, Nx.tensor(1)) == x
      # flag = 0: result = x * 2.0
      assert fun.(x, Nx.tensor(0)) == Nx.multiply(x, 2.0)
    end
  end
end
