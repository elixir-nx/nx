defmodule Nx.Defn.GradTest do
  use ExUnit.Case, async: true

  import Nx.Defn
  import Nx.Helpers
  import Nx.Testing
  import Nx, only: :sigils

  @iters 1..25
  @types [{:f, 64}, {:c, 128}]

  defp random_uniform(min, max, opts) do
    rand =
      if Nx.Type.float?(opts[:type] || {:f, 32}) do
        :rand.uniform() * (max - min) + min
      else
        round(:rand.uniform() * (max - min) + min)
      end

    Nx.tensor(rand, opts)
  end

  describe "simple" do
    defn grad_itself(t), do: grad(t, fn t -> t end)
    defn grad_tensor(t), do: grad(t, fn _t -> Nx.tensor(1.0) end)
    defn grad_constant(t), do: grad(t, fn _t -> 10 end)
    defn grad_unrelated(t, a), do: grad(t, fn _t -> a end)
    defn grad_invalid(_t), do: grad(:invalid, fn t -> t end)
    defn grad_old_node(t), do: grad(t, fn _t -> t end)

    test "computes gradient for scalars" do
      assert grad_itself(Nx.tensor(1.0)) == Nx.tensor(1.0)
      assert grad_tensor(Nx.tensor(1.0)) == Nx.tensor(0.0)
      assert grad_constant(Nx.tensor(1.0)) == Nx.tensor(0.0)
      assert grad_unrelated(Nx.tensor(1.0), Nx.tensor(2.0)) == Nx.tensor(0.0)
      assert grad_old_node(Nx.tensor(1.0)) == Nx.tensor(0.0)
    end

    test "computes gradient for tensors" do
      assert grad_constant(Nx.tensor([1.0, 2.0, 3.0])) ==
               Nx.tensor([0.0, 0.0, 0.0])

      assert grad_unrelated(Nx.tensor([1.0, 2.0, 3.0]), Nx.tensor(2.0)) ==
               Nx.tensor([0.0, 0.0, 0.0])
    end

    test "computes gradient for multidimensional" do
      assert grad_itself(Nx.tensor([1.0, 2.0])) == Nx.tensor([1.0, 1.0])
      assert grad_tensor(Nx.tensor([1.0, 2.0])) == Nx.tensor([0.0, 0.0])
      assert grad_constant(Nx.tensor([1.0, 2.0])) == Nx.tensor([0.0, 0.0])
      assert grad_unrelated(Nx.tensor([1.0, 2.0]), Nx.tensor([2.0, 3.0])) == Nx.tensor([0.0, 0.0])
      assert grad_old_node(Nx.tensor([1.0, 2.0])) == Nx.tensor([0.0, 0.0])
    end

    test "raises on invalid" do
      assert_raise Protocol.UndefinedError, fn -> grad_invalid(Nx.tensor(1)) end
    end
  end

  describe "value and grad" do
    defn vg(a, b) do
      value_and_grad({a, b}, fn {a, b} -> Nx.tanh(a) + Nx.pow(b, 2) end)
    end

    test "computes value and grad" do
      assert vg(1, 2) ==
               {Nx.tensor(4.761594155955764, type: {:f, 32}),
                {Nx.tensor(0.41997434161402614), Nx.tensor(4.0)}}
    end
  end

  describe "io_calls" do
    defn grad_io_call(t), do: value_and_grad(t, fn t -> io_call(Nx.pow(t, 2), :grad) end)

    test "computes grad with io_call" do
      parent = self()

      fun = Nx.Defn.jit(&grad_io_call/1, hooks: %{grad: &send(parent, {:io_call, &1})})
      assert fun.(Nx.tensor(3)) == {Nx.tensor(9), Nx.tensor(6.0)}

      assert_receive {:io_call, tensor}
      assert tensor == Nx.tensor(9)
    end

    defn io_call_grad(t), do: io_call(grad(t, &Nx.pow(&1, 2)), :grad)

    test "computes io_call with grad" do
      parent = self()

      fun = Nx.Defn.jit(&io_call_grad/1, hooks: %{grad: &send(parent, {:io_call, &1})})
      assert fun.(Nx.tensor(3)) == Nx.tensor(6.0)

      assert_receive {:io_call, tensor}
      assert tensor == Nx.tensor(6.0)
    end

    defn io_call_tuple_pair(x) do
      r = {Nx.multiply(x, 2.0), Nx.multiply(x, 3.0)}

      io_call(
        custom_grad(r, [x], fn {ga, gb} ->
          n = Nx.axis_size(ga, -2)
          [Nx.add(Nx.multiply(ga, n * 1.0), gb)]
        end),
        :tuple_grad
      )
    end

    defn io_call_tuple_both(x) do
      grad(x, fn x ->
        {p, q} = io_call_tuple_pair(x)
        Nx.sum(p) + Nx.sum(q)
      end)
    end

    defn io_call_tuple_first(x) do
      grad(x, fn x ->
        {p, _} = io_call_tuple_pair(x)
        Nx.sum(p)
      end)
    end

    defn io_call_tuple_second(x) do
      grad(x, fn x ->
        {_, q} = io_call_tuple_pair(x)
        Nx.sum(q)
      end)
    end

    test "computes grad when only one tuple output is consumed" do
      a = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(
        Nx.add(io_call_tuple_first(a), io_call_tuple_second(a)),
        io_call_tuple_both(a)
      )
    end

    defn value_and_grad_runtime_raise(t) do
      value_and_grad(t, fn t ->
        if t < 0 do
          runtime_raise("negative input")
        else
          Nx.pow(t, 2)
        end
      end)
    end

    test "runtime_raise in if passes gradients through and runs on the primal path" do
      assert value_and_grad_runtime_raise(Nx.tensor(3.0)) == {Nx.tensor(9.0), Nx.tensor(6.0)}

      assert_raise RuntimeError, "negative input", fn ->
        value_and_grad_runtime_raise(Nx.tensor(-1.0))
      end
    end
  end

  describe "metadata" do
    defn stop_grad_meta(t),
      do: grad(t, &stop_grad(Nx.exp(&1)))

    defn stop_grad_tuple_meta(a, b),
      do: grad({a, b}, fn {a, b} -> stop_grad(Nx.exp(a) + Nx.exp(b)) end)

    test "stops computing gradient" do
      assert stop_grad_meta(Nx.tensor(1)) == Nx.tensor(0.0)
      assert stop_grad_tuple_meta(Nx.tensor(1), Nx.tensor(1)) == {Nx.tensor(0.0), Nx.tensor(0.0)}
    end

    defn custom_grad_meta(t) do
      cos = grad(t, &Nx.cos/1)

      custom_cos =
        grad(t, fn t ->
          custom_grad(Nx.cos(t), [t], fn g ->
            [g * -Nx.sin(t)]
          end)
        end)

      {cos, custom_cos}
    end

    test "computes custom grad" do
      assert {x, x} = custom_grad_meta(Nx.tensor(1))
    end

    defn custom_grad_tuple_pair(x) do
      r = {Nx.multiply(x, 2.0), Nx.multiply(x, 3.0)}

      custom_grad(r, [x], fn {ga, gb} ->
        n = Nx.axis_size(ga, -2)
        [Nx.add(Nx.multiply(ga, n * 1.0), gb)]
      end)
    end

    defn custom_grad_tuple_both(x) do
      grad(x, fn x ->
        {p, q} = custom_grad_tuple_pair(x)
        Nx.sum(p) + Nx.sum(q)
      end)
    end

    defn custom_grad_tuple_first(x) do
      grad(x, fn x ->
        {p, _} = custom_grad_tuple_pair(x)
        Nx.sum(p)
      end)
    end

    defn custom_grad_tuple_second(x) do
      grad(x, fn x ->
        {_, q} = custom_grad_tuple_pair(x)
        Nx.sum(q)
      end)
    end

    test "computes custom grad when only one tuple output is consumed" do
      a = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(
        Nx.add(custom_grad_tuple_first(a), custom_grad_tuple_second(a)),
        custom_grad_tuple_both(a)
      )
    end

    defn random_meta(t), do: grad(t, fn t -> t |> Nx.exp() |> random_meta_transform() end)

    deftransformp random_meta_transform(t) do
      Nx.Defn.Expr.metadata(t, %{oops: true})
    end

    test "ignores unknown metadata" do
      assert random_meta(Nx.tensor(1)) == Nx.exp(1)
    end

    defn tuple_meta(t) do
      grad(t, fn t ->
        {input, sine} = tuple_meta_transform({t, Nx.sin(t)})
        Nx.sum(input * Nx.exp(sine))
      end)
    end

    defn tuple_meta_plain(t), do: grad(t, fn t -> Nx.sum(t * Nx.exp(Nx.sin(t))) end)

    deftransformp tuple_meta_transform(container) do
      Nx.Defn.Expr.metadata(container, %{oops: true})
    end

    test "passes gradients through metadata on a tuple" do
      t = Nx.tensor([0.1, 0.5, -1.0])
      assert_all_close(tuple_meta(t), tuple_meta_plain(t))
    end

    test "passes gradients through metadata on a tuple of vectorized tensors" do
      t = Nx.tensor([[0.1, 0.5], [-1.0, 2.0]]) |> Nx.vectorize(:x)

      check_vectorized_grad(t, fn t ->
        {input, sine} = tuple_meta_transform({t, Nx.sin(t)})
        Nx.sum(Nx.multiply(input, Nx.exp(sine)))
      end)
    end

    defn tuple_meta_two_inputs(a, b) do
      grad({a, b}, fn {a, b} ->
        {a, b} = tuple_meta_transform({a, b})
        Nx.sum(a * Nx.exp(b))
      end)
    end

    defn tuple_meta_two_inputs_plain(a, b) do
      grad({a, b}, fn {a, b} -> Nx.sum(a * Nx.exp(b)) end)
    end

    test "gives each element of a metadata tuple its own gradient" do
      a = Nx.tensor([0.1, 0.5, -1.0])
      b = Nx.tensor([2.0, -0.5, 1.5])
      {grad_a, grad_b} = tuple_meta_two_inputs(a, b)
      {plain_a, plain_b} = tuple_meta_two_inputs_plain(a, b)
      assert_all_close(grad_a, plain_a)
      assert_all_close(grad_b, plain_b)
    end

    defn tuple_meta_unused(t) do
      grad(t, fn t ->
        {input, _sine} = tuple_meta_transform({t, Nx.sin(t)})
        Nx.sum(Nx.exp(input))
      end)
    end

    test "passes gradients through a metadata tuple with an unused element" do
      t = Nx.tensor([0.1, 0.5, -1.0])
      assert_all_close(tuple_meta_unused(t), Nx.exp(t))
    end

    defn tuple_meta_second_order(t) do
      grad(t, fn t ->
        grad(t, fn t ->
          {input, sine} = tuple_meta_transform({t, Nx.sin(t)})
          Nx.sum(input * Nx.exp(sine))
        end)
        |> Nx.sum()
      end)
    end

    defn tuple_meta_second_order_plain(t) do
      grad(t, fn t -> grad(t, fn t -> Nx.sum(t * Nx.exp(Nx.sin(t))) end) |> Nx.sum() end)
    end

    test "passes second-order gradients through a metadata tuple" do
      t = Nx.tensor([0.1, 0.5, -1.0])
      assert_all_close(tuple_meta_second_order(t), tuple_meta_second_order_plain(t))
    end
  end

  describe "cache" do
    defn subexpressions(x, y) do
      z = x * y
      Nx.sum(z - (z |> Nx.exp() |> Nx.sum(axes: [0]) |> Nx.log()))
    end

    defn grad_subexpressions(x, y), do: grad(x, &subexpressions(&1, y))

    test "considers current g" do
      assert grad_subexpressions(Nx.tensor([1, 2, 3]), Nx.tensor([1, 2, 3])) ==
               Nx.tensor([0.9990006807109719, 1.9598562710443452, -5.936786448699433])
    end
  end

  describe "addition rule" do
    defn addition_rule(t), do: Nx.tanh(Nx.tanh(Nx.add(Nx.pow(t, 2), Nx.pow(t, 3))))
    defn grad_addition_rule(t), do: grad(t, &addition_rule/1)

    test "computes gradient of compound rules" do
      assert grad_addition_rule(Nx.tensor(1.0)) == Nx.tensor(0.15662670135498047)

      for _ <- @iters, type <- @types do
        check_grads!(
          &addition_rule/1,
          &grad_addition_rule/1,
          random_uniform(-5.0, 5.0, type: type)
        )
      end
    end
  end

  describe "product rule" do
    defn product_rule(t), do: Nx.tanh(Nx.tanh(Nx.multiply(Nx.pow(t, 2), Nx.pow(t, 3))))
    defn grad_product_rule(t), do: grad(t, &product_rule/1)

    test "computes gradient for scalars" do
      assert grad_product_rule(Nx.tensor(1.0)) == Nx.tensor(1.2343397629215758)

      for _ <- @iters, type <- @types do
        check_grads!(
          &product_rule/1,
          &grad_product_rule/1,
          random_uniform(-0.5, 0.5, type: type)
        )
      end
    end

    defn sum_product_rule(t), do: Nx.sum(Nx.multiply(Nx.pow(t, 2), Nx.pow(t, 3)))
    defn grad_sum_product_rule(t), do: grad(t, &sum_product_rule/1)

    test "computes gradient for tensors" do
      assert grad_sum_product_rule(Nx.tensor([[1.0, 2.0], [3.0, 4.0]])) ==
               Nx.tensor([[5.0, 80.0], [405.0, 1280.0]])
    end
  end

  describe "division rule" do
    defn division_rule(t), do: Nx.divide(Nx.tanh(t), t)
    defn grad_division_rule(t), do: grad(t, &division_rule/1)

    test "computes gradient" do
      assert grad_division_rule(Nx.tensor(1.0)) == Nx.tensor(-0.3416198492050171)

      for _ <- @iters, type <- @types do
        check_grads!(
          &division_rule/1,
          &grad_division_rule/1,
          random_uniform(0.0, 10.0, type: type)
        )
      end
    end

    defn division_num_rule(t), do: Nx.divide(Nx.tanh(t), 2)
    defn grad_division_num_rule(t), do: grad(t, &division_num_rule/1)

    test "computes gradient for constant denominator" do
      for _ <- @iters do
        check_grads!(
          &division_num_rule/1,
          &grad_division_num_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end

    defn division_den_rule(t), do: Nx.divide(2, Nx.exp(t))
    defn grad_division_den_rule(t), do: grad(t, &division_den_rule/1)

    test "computes gradient for constant numerator" do
      for _ <- @iters do
        check_grads!(
          &division_den_rule/1,
          &grad_division_den_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end
  end

  describe "remainder rule" do
    defn remainder_rule(t), do: Nx.remainder(Nx.tanh(t), t)
    defn grad_remainder_rule(t), do: grad(t, &remainder_rule/1)

    test "computes gradient" do
      assert grad_remainder_rule(Nx.tensor(1.0)) == Nx.tensor(0.41997434161402614)

      for _ <- @iters do
        check_grads!(
          &remainder_rule/1,
          &grad_remainder_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end

    defn remainder_num_rule(t), do: Nx.remainder(Nx.tanh(t), 2)
    defn grad_remainder_num_rule(t), do: grad(t, &remainder_num_rule/1)

    test "computes gradient for constant denominator" do
      for _ <- @iters do
        check_grads!(
          &remainder_num_rule/1,
          &grad_remainder_num_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end

    defn remainder_den_rule(t), do: Nx.remainder(2, Nx.exp(t))
    defn grad_remainder_den_rule(t), do: grad(t, &remainder_den_rule/1)

    test "computes gradient for constant numerator" do
      for _ <- @iters do
        check_grads!(
          &remainder_den_rule/1,
          &grad_remainder_den_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end
  end

  describe "power rule" do
    defn power_rule(t), do: Nx.pow(t, 3)
    defn grad_power_rule(t), do: grad(t, &power_rule/1)

    test "computes gradient" do
      assert grad_power_rule(Nx.tensor(5.0)) == Nx.tensor(75.0)

      for _ <- @iters, type <- @types do
        check_grads!(
          &power_rule/1,
          &grad_power_rule/1,
          random_uniform(0.0, 10.0, type: type)
        )
      end
    end
  end

  describe "exponential rule" do
    defn exp_rule(t), do: Nx.add(Nx.pow(Nx.tanh(t), 2), Nx.pow(Nx.tanh(t), 3))
    defn grad_exp_rule(t), do: grad(t, &exp_rule/1)

    test "computes gradient" do
      assert grad_exp_rule(Nx.tensor(1.0)) == Nx.tensor(1.3704876904488987)

      for _ <- @iters, type <- @types do
        check_grads!(
          &exp_rule/1,
          &grad_exp_rule/1,
          random_uniform(0.0, 10.0, type: type)
        )
      end
    end
  end

  describe "atan2 rule" do
    defn atan2_rule(t), do: Nx.atan2(Nx.tanh(t), t)
    defn grad_atan2_rule(t), do: grad(t, &atan2_rule/1)

    test "computes gradient" do
      assert grad_atan2_rule(Nx.tensor(1.0)) == Nx.tensor(-0.21621156120382867)

      for _ <- @iters do
        check_grads!(
          &atan2_rule/1,
          &grad_atan2_rule/1,
          random_uniform(0.0, 10.0, type: {:f, 64})
        )
      end
    end
  end

  describe "dot rule" do
    defn grad_dot_lhs_rule(x, y), do: grad(x, &Nx.sum(Nx.dot(&1, y)))

    test "computes gradient for tensors on lhs" do
      assert grad_dot_lhs_rule(Nx.tensor([[1.0], [2.0], [3.0]]), Nx.tensor([[1, 2, 3, 4, 5]])) ==
               Nx.tensor([[15.0], [15.0], [15.0]])

      assert grad_dot_lhs_rule(
               Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
               Nx.tensor([1.0, 2.0])
             ) ==
               Nx.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])

      assert grad_dot_lhs_rule(
               Nx.tensor([1.0, 2.0]),
               Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
             ) ==
               Nx.tensor([6.0, 15.0])

      assert grad_dot_lhs_rule(
               Nx.tensor([Complex.new(0, 3), -2, Complex.new(0, 1)]),
               Nx.tensor([1.0, Complex.new(0, 2), 3.0])
             ) ==
               Nx.tensor([1, Complex.new(0, 2), 3])
    end

    defn grad_dot_rhs_rule(x, y), do: grad(y, &Nx.sum(Nx.dot(x, &1)))

    test "computes gradient for tensors on rhs" do
      assert grad_dot_rhs_rule(Nx.tensor([[1.0], [2.0], [3.0]]), Nx.tensor([[1, 2, 3, 4, 5]])) ==
               Nx.tensor([[6.0, 6.0, 6.0, 6.0, 6.0]])

      assert grad_dot_rhs_rule(
               Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
               Nx.tensor([1.0, 2.0])
             ) ==
               Nx.tensor([9.0, 12.0])

      assert grad_dot_rhs_rule(
               Nx.tensor([1.0, 2.0]),
               Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
             ) ==
               Nx.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    end

    defn grad_dot_both_rule(x), do: grad(x, &Nx.sum(Nx.dot(Nx.pow(&1, 2), Nx.pow(&1, 3))))

    test "computes gradient for tensors on both sides" do
      assert grad_dot_both_rule(Nx.iota({3, 3, 3})) ==
               Nx.tensor([
                 [
                   [0.0, 83430.0, 263_952.0],
                   [198_207.0, 410_616.0, 759_375.0],
                   [533_952.0, 884_142.0, 1_410_048.0]
                 ],
                 [
                   [873_828.0, 1_330_020.0, 1_997_028.0],
                   [1_460_592.0, 2_057_913.0, 2_905_308.0],
                   [2.268e6, 3_016_224.0, 4_053_888.0]
                 ],
                 [
                   [2_639_952.0, 3_468_906.0, 4.6224e6],
                   [3_724_623.0, 4_706_856.0, 6_052_887.0],
                   [5_121_792.0, 6_268_050.0, 7_817_472.0]
                 ]
               ])

      assert grad_dot_both_rule(Nx.tensor([1, 2, 3])) == Nx.tensor([5.0, 80.0, 405.0])
    end

    defn grad_dot_dot_rule(x, w1, b1, w2, b2, labels) do
      grad(
        x,
        fn x ->
          x
          |> Nx.dot(w1)
          |> Nx.add(b1)
          |> Nx.dot(w2)
          |> Nx.add(b2)
          |> Nx.multiply(labels)
          |> Nx.sum()
        end
      )
    end

    test "computes gradient with dot after dot" do
      assert grad_dot_dot_rule(
               Nx.iota({5, 4}),
               Nx.iota({4, 3}),
               Nx.iota({3}),
               Nx.iota({3, 2}),
               Nx.iota({2}),
               Nx.iota({5, 2})
             ) ==
               Nx.tensor([
                 [13.0, 40.0, 67.0, 94.0],
                 [59.0, 176.0, 293.0, 410.0],
                 [105.0, 312.0, 519.0, 726.0],
                 [151.0, 448.0, 745.0, 1042.0],
                 [197.0, 584.0, 971.0, 1358.0]
               ])
    end

    defn grad_dot_implicit_bcast_rule(b1, w2, labels) do
      grad(
        b1,
        fn b1 ->
          b1
          |> Nx.dot(w2)
          |> Nx.multiply(labels)
          |> Nx.sum()
        end
      )
    end

    test "computes gradient with dot with implicit broadcast" do
      assert grad_dot_implicit_bcast_rule(
               Nx.iota({3}),
               Nx.iota({3, 2}),
               Nx.iota({5, 2})
             ) ==
               Nx.tensor([25.0, 115.0, 205.0])
    end

    defn grad_batched_dot_rule_lhs(t1, t2) do
      grad(t1, &Nx.sum(Nx.dot(&1, [1], [0], t2, [2], [0])))
    end

    test "computes the gradient with dot with batching" do
      assert grad_batched_dot_rule_lhs(
               Nx.iota({3, 2, 4}, type: {:f, 32}),
               Nx.iota({3, 3, 2}, type: {:f, 32})
             ) ==
               Nx.tensor([
                 [[6.0, 6.0, 6.0, 6.0], [9.0, 9.0, 9.0, 9.0]],
                 [[24.0, 24.0, 24.0, 24.0], [27.0, 27.0, 27.0, 27.0]],
                 [[42.0, 42.0, 42.0, 42.0], [45.0, 45.0, 45.0, 45.0]]
               ])
    end
  end

  describe "conv rule" do
    defn grad_sum_conv_x(x, y), do: grad(x, &Nx.sum(Nx.conv(&1, y)))
    defn grad_sum_conv_y(x, y), do: grad(y, &Nx.sum(Nx.conv(x, &1)))

    test "computes the gradient of the both sides, no padding, no stride" do
      lhs = Nx.iota({1, 3, 2, 2}, type: {:f, 32})
      rhs = Nx.iota({6, 3, 2, 1}, type: {:f, 32})

      assert grad_sum_conv_x(lhs, rhs) ==
               Nx.tensor([
                 [
                   [[90.0, 90.0], [96.0, 96.0]],
                   [[102.0, 102.0], [108.0, 108.0]],
                   [[114.0, 114.0], [120.0, 120.0]]
                 ]
               ])

      assert grad_sum_conv_y(lhs, rhs) ==
               Nx.tensor([
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]],
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]],
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]],
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]],
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]],
                 [[[1.0], [5.0]], [[9.0], [13.0]], [[17.0], [21.0]]]
               ])
    end

    defn grad_sum_conv_x_cos_x_sin_y(x, y), do: grad(x, &Nx.sum(Nx.conv(Nx.cos(&1), Nx.sin(y))))
    defn grad_sum_conv_y_cos_x_sin_y(x, y), do: grad(y, &Nx.sum(Nx.conv(Nx.cos(x), Nx.sin(&1))))

    test "computes the gradient of both sides, no padding, no stride, inner function" do
      x = Nx.iota({1, 3, 2, 2}, type: {:f, 32})
      y = Nx.iota({6, 3, 2, 1}, type: {:f, 32})

      lhs = grad_sum_conv_x_cos_x_sin_y(x, y)

      rhs =
        Nx.tensor([
          [
            [[0.0, 2.9119823], [-1.3931458, -0.21621169]],
            [[3.8719478, 4.906042], [1.1166755, -2.625627]],
            [[0.789102, 0.3287015], [-2.6430445, -4.858301]]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_cos_x_sin_y(x, y)

      rhs =
        Nx.tensor([
          [
            [[1.5403023], [-0.7597403]],
            [[0.15396659], [-1.6969188]],
            [[0.6906596], [-0.23675747]]
          ],
          [
            [[1.4789524], [-1.0600916]],
            [[0.05383231], [-1.5617433]],
            [[0.88658834], [-0.00369389]]
          ],
          [
            [[1.2997901], [-1.2759967]],
            [[-0.05059023], [-1.3021601]],
            [[1.011892], [0.22966394]]
          ],
          [
            [[1.0170873], [-1.3902565]],
            [[-0.15098278], [-0.93884766]],
            [[1.0565889], [0.44472685]]
          ],
          [
            [[0.6533639], [-1.3937694]],
            [[-0.23934811], [-0.5007471]],
            [[1.0171185], [0.62436306]]
          ],
          [
            [[0.23759387], [-1.2862552]],
            [[-0.30864716], [-0.02275731]],
            [[0.89662504], [0.7542629]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_same_padding(x, y), do: grad(x, &Nx.sum(Nx.conv(&1, y, padding: :same)))
    defn grad_sum_conv_y_same_padding(x, y), do: grad(y, &Nx.sum(Nx.conv(x, &1, padding: :same)))

    test "computes the gradient of both sides, padding, no stride" do
      x = Nx.iota({2, 1, 5, 5}, type: {:f, 32})
      y = Nx.iota({8, 1, 2, 2}, type: {:f, 32})

      lhs = grad_sum_conv_x_same_padding(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [112.0, 232.0, 232.0, 232.0, 232.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0]
            ]
          ],
          [
            [
              [112.0, 232.0, 232.0, 232.0, 232.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0],
              [240.0, 496.0, 496.0, 496.0, 496.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_same_padding(x, y)

      rhs =
        Nx.tensor([
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]],
          [[[1225.0, 1000.0], [1080.0, 880.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_general_stride_lhs_dilated(x, y) do
      grad(
        x,
        &Nx.sum(
          Nx.conv(&1, y, strides: [1, 2], padding: [{1, 2}, {-1, 0}], input_dilation: [2, 1])
        )
      )
    end

    defn grad_sum_conv_y_general_stride_lhs_dilated(x, y) do
      grad(
        y,
        &Nx.sum(
          Nx.conv(x, &1, strides: [1, 2], padding: [{1, 2}, {-1, 0}], input_dilation: [2, 1])
        )
      )
    end

    test "computes the gradient of both sides, general padding, stride, lhs dilated" do
      x = Nx.iota({1, 1, 8, 5}, type: {:f, 32})
      y = Nx.iota({2, 1, 2, 2}, type: {:f, 32})

      lhs = grad_sum_conv_x_general_stride_lhs_dilated(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0],
              [0.0, 12.0, 16.0, 12.0, 16.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_general_stride_lhs_dilated(x, y)
      rhs = Nx.tensor([[[[312.0, 328.0], [312.0, 328.0]]], [[[312.0, 328.0], [312.0, 328.0]]]])

      assert_all_close(lhs, rhs)
    end

    defn grad_mean_conv_x_general_stride_rhs_dilated(x, y) do
      grad(
        x,
        &Nx.mean(
          Nx.conv(&1, y, strides: [1, 2], padding: [{1, 2}, {-1, 0}], kernel_dilation: [1, 2])
        )
      )
    end

    defn grad_mean_conv_y_general_stride_rhs_dilated(x, y) do
      grad(
        y,
        &Nx.mean(
          Nx.conv(x, &1, strides: [1, 2], padding: [{1, 2}, {-1, 0}], kernel_dilation: [1, 2])
        )
      )
    end

    test "computes the gradient of both sides, general padding, stride, rhs dilated" do
      x = Nx.iota({1, 1, 8, 5}, type: {:f, 32})
      y = Nx.iota({2, 1, 2, 2}, type: {:f, 32})

      lhs = grad_mean_conv_x_general_stride_rhs_dilated(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0],
              [0.0, 0.6, 0.0, 0.8, 0.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_mean_conv_y_general_stride_rhs_dilated(x, y)

      rhs =
        Nx.tensor([
          [[[7.4000006, 8.2], [7.4000006, 8.2]]],
          [[[7.4000006, 8.2], [7.4000006, 8.2]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_channels_last(x, y) do
      grad(
        x,
        &Nx.sum(Nx.conv(&1, y, input_permutation: [0, 3, 1, 2], output_permutation: [0, 3, 1, 2]))
      )
    end

    defn grad_sum_conv_y_channels_last(x, y) do
      grad(
        y,
        &Nx.sum(Nx.conv(x, &1, input_permutation: [0, 3, 1, 2], output_permutation: [0, 3, 1, 2]))
      )
    end

    test "computes the gradient of both sides, valid padding, channels last" do
      x = Nx.iota({3, 4, 4, 2}, type: {:f, 32})
      y = Nx.iota({4, 2, 2, 2}, type: {:f, 32})

      lhs = grad_sum_conv_x_channels_last(x, y)

      rhs =
        Nx.tensor([
          [
            [[48.0, 64.0], [100.0, 132.0], [100.0, 132.0], [52.0, 68.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[56.0, 72.0], [116.0, 148.0], [116.0, 148.0], [60.0, 76.0]]
          ],
          [
            [[48.0, 64.0], [100.0, 132.0], [100.0, 132.0], [52.0, 68.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[56.0, 72.0], [116.0, 148.0], [116.0, 148.0], [60.0, 76.0]]
          ],
          [
            [[48.0, 64.0], [100.0, 132.0], [100.0, 132.0], [52.0, 68.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[104.0, 136.0], [216.0, 280.0], [216.0, 280.0], [112.0, 144.0]],
            [[56.0, 72.0], [116.0, 148.0], [116.0, 148.0], [60.0, 76.0]]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_channels_last(x, y)

      rhs =
        Nx.tensor([
          [[[1134.0, 1188.0], [1350.0, 1404.0]], [[1161.0, 1215.0], [1377.0, 1431.0]]],
          [[[1134.0, 1188.0], [1350.0, 1404.0]], [[1161.0, 1215.0], [1377.0, 1431.0]]],
          [[[1134.0, 1188.0], [1350.0, 1404.0]], [[1161.0, 1215.0], [1377.0, 1431.0]]],
          [[[1134.0, 1188.0], [1350.0, 1404.0]], [[1161.0, 1215.0], [1377.0, 1431.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_feature_groups(x, y),
      do: grad(x, &Nx.sum(Nx.conv(&1, y, feature_group_size: 2)))

    defn grad_sum_conv_y_feature_groups(x, y),
      do: grad(y, &Nx.sum(Nx.conv(x, &1, feature_group_size: 2)))

    test "computes the gradient for both sides, feature grouped" do
      x = Nx.iota({1, 4, 4, 4})
      y = Nx.iota({2, 2, 2, 2})

      lhs = grad_sum_conv_x_feature_groups(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [0.0, 1.0, 1.0, 1.0],
              [2.0, 6.0, 6.0, 4.0],
              [2.0, 6.0, 6.0, 4.0],
              [2.0, 5.0, 5.0, 3.0]
            ],
            [
              [4.0, 9.0, 9.0, 5.0],
              [10.0, 22.0, 22.0, 12.0],
              [10.0, 22.0, 22.0, 12.0],
              [6.0, 13.0, 13.0, 7.0]
            ],
            [
              [8.0, 17.0, 17.0, 9.0],
              [18.0, 38.0, 38.0, 20.0],
              [18.0, 38.0, 38.0, 20.0],
              [10.0, 21.0, 21.0, 11.0]
            ],
            [
              [12.0, 25.0, 25.0, 13.0],
              [26.0, 54.0, 54.0, 28.0],
              [26.0, 54.0, 54.0, 28.0],
              [14.0, 29.0, 29.0, 15.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_feature_groups(x, y)

      rhs =
        Nx.tensor([
          [[[45.0, 54.0], [81.0, 90.0]], [[189.0, 198.0], [225.0, 234.0]]],
          [[[333.0, 342.0], [369.0, 378.0]], [[477.0, 486.0], [513.0, 522.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_batch_groups(x, y) do
      grad(
        x,
        &Nx.sum(Nx.conv(&1, y, batch_group_size: 3, padding: :same, kernel_dilation: [2, 1]))
      )
    end

    defn grad_sum_conv_y_batch_groups(x, y) do
      grad(
        y,
        &Nx.sum(Nx.conv(x, &1, batch_group_size: 3, padding: :same, kernel_dilation: [2, 1]))
      )
    end

    test "computes the gradient for both sides, batch grouped" do
      x = Nx.iota({6, 1, 3, 3})
      y = Nx.iota({3, 1, 2, 2})

      lhs = grad_sum_conv_x_batch_groups(x, y)

      rhs =
        Nx.tensor([
          [[[0.0, 1.0, 1.0], [2.0, 6.0, 6.0], [2.0, 5.0, 5.0]]],
          [[[0.0, 1.0, 1.0], [2.0, 6.0, 6.0], [2.0, 5.0, 5.0]]],
          [[[4.0, 9.0, 9.0], [10.0, 22.0, 22.0], [6.0, 13.0, 13.0]]],
          [[[4.0, 9.0, 9.0], [10.0, 22.0, 22.0], [6.0, 13.0, 13.0]]],
          [[[8.0, 17.0, 17.0], [18.0, 38.0, 38.0], [10.0, 21.0, 21.0]]],
          [[[8.0, 17.0, 17.0], [18.0, 38.0, 38.0], [10.0, 21.0, 21.0]]]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_batch_groups(x, y)

      rhs =
        Nx.tensor([
          [[[84.0, 60.0], [120.0, 84.0]]],
          [[[300.0, 204.0], [336.0, 228.0]]],
          [[[516.0, 348.0], [552.0, 372.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_x_arbitrary_permutation(x, y) do
      grad(
        x,
        &Nx.sum(
          Nx.conv(&1, y,
            input_permutation: [1, 2, 0, 3],
            kernel_permutation: [2, 0, 1, 3],
            output_permutation: [3, 0, 2, 1]
          )
        )
      )
    end

    defn grad_sum_conv_y_arbitrary_permutation(x, y) do
      grad(
        y,
        &Nx.sum(
          Nx.conv(x, &1,
            input_permutation: [1, 2, 0, 3],
            kernel_permutation: [2, 0, 1, 3],
            output_permutation: [3, 0, 2, 1]
          )
        )
      )
    end

    test "computes the gradient of both sides with arbitrary permutations" do
      x = Nx.iota({6, 3, 3, 6})
      y = Nx.iota({3, 2, 6, 3})

      lhs = grad_sum_conv_x_arbitrary_permutation(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [45.0, 96.0, 153.0, 153.0, 108.0, 57.0],
              [261.0, 528.0, 801.0, 801.0, 540.0, 273.0],
              [477.0, 960.0, 1449.0, 1449.0, 972.0, 489.0]
            ],
            [
              [45.0, 96.0, 153.0, 153.0, 108.0, 57.0],
              [261.0, 528.0, 801.0, 801.0, 540.0, 273.0],
              [477.0, 960.0, 1449.0, 1449.0, 972.0, 489.0]
            ],
            [
              [45.0, 96.0, 153.0, 153.0, 108.0, 57.0],
              [261.0, 528.0, 801.0, 801.0, 540.0, 273.0],
              [477.0, 960.0, 1449.0, 1449.0, 972.0, 489.0]
            ]
          ],
          [
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ]
          ],
          [
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ]
          ],
          [
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ]
          ],
          [
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ],
            [
              [198.0, 408.0, 630.0, 630.0, 432.0, 222.0],
              [630.0, 1272.0, 1926.0, 1926.0, 1296.0, 654.0],
              [1062.0, 2136.0, 3222.0, 3222.0, 2160.0, 1086.0]
            ]
          ],
          [
            [
              [153.0, 312.0, 477.0, 477.0, 324.0, 165.0],
              [369.0, 744.0, 1125.0, 1125.0, 756.0, 381.0],
              [585.0, 1176.0, 1773.0, 1773.0, 1188.0, 597.0]
            ],
            [
              [153.0, 312.0, 477.0, 477.0, 324.0, 165.0],
              [369.0, 744.0, 1125.0, 1125.0, 756.0, 381.0],
              [585.0, 1176.0, 1773.0, 1773.0, 1188.0, 597.0]
            ],
            [
              [153.0, 312.0, 477.0, 477.0, 324.0, 165.0],
              [369.0, 744.0, 1125.0, 1125.0, 756.0, 381.0],
              [585.0, 1176.0, 1773.0, 1773.0, 1188.0, 597.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_conv_y_arbitrary_permutation(x, y)

      rhs =
        Nx.tensor([
          [
            [
              [7650.0, 7710.0, 7770.0],
              [7650.0, 7710.0, 7770.0],
              [7650.0, 7710.0, 7770.0],
              [7650.0, 7710.0, 7770.0],
              [7650.0, 7710.0, 7770.0],
              [7650.0, 7710.0, 7770.0]
            ],
            [
              [10890.0, 10950.0, 11010.0],
              [10890.0, 10950.0, 11010.0],
              [10890.0, 10950.0, 11010.0],
              [10890.0, 10950.0, 11010.0],
              [10890.0, 10950.0, 11010.0],
              [10890.0, 10950.0, 11010.0]
            ]
          ],
          [
            [
              [8010.0, 8070.0, 8130.0],
              [8010.0, 8070.0, 8130.0],
              [8010.0, 8070.0, 8130.0],
              [8010.0, 8070.0, 8130.0],
              [8010.0, 8070.0, 8130.0],
              [8010.0, 8070.0, 8130.0]
            ],
            [
              [11250.0, 11310.0, 11370.0],
              [11250.0, 11310.0, 11370.0],
              [11250.0, 11310.0, 11370.0],
              [11250.0, 11310.0, 11370.0],
              [11250.0, 11310.0, 11370.0],
              [11250.0, 11310.0, 11370.0]
            ]
          ],
          [
            [
              [8370.0, 8430.0, 8490.0],
              [8370.0, 8430.0, 8490.0],
              [8370.0, 8430.0, 8490.0],
              [8370.0, 8430.0, 8490.0],
              [8370.0, 8430.0, 8490.0],
              [8370.0, 8430.0, 8490.0]
            ],
            [
              [11610.0, 11670.0, 11730.0],
              [11610.0, 11670.0, 11730.0],
              [11610.0, 11670.0, 11730.0],
              [11610.0, 11670.0, 11730.0],
              [11610.0, 11670.0, 11730.0],
              [11610.0, 11670.0, 11730.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient of kernel when image is a constant closure variable" do
      image =
        Nx.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        |> Nx.new_axis(0)
        |> Nx.new_axis(0)

      kernel =
        Nx.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        |> Nx.new_axis(0)
        |> Nx.new_axis(0)

      {grad_k} =
        Nx.Defn.grad({kernel}, fn {k} ->
          Nx.conv(image, k) |> Nx.sum()
        end)

      # grad of sum(conv(image, k)) w.r.t. k should equal image
      # (valid conv with same-sized kernel = inner product, so d/dk = image)
      assert_all_close(grad_k, image)
    end

    test "works with complex numbers" do
      t = Nx.reshape(~VEC[1+1i 2 3-3i], {1, 1, 3})
      k = Nx.reshape(~VEC[1 2i 3i], {1, 1, 3})

      assert_all_close(
        Nx.reshape(~VEC[1 2i 3i], {1, 1, 3}),
        grad_sum_conv_x(t, k)
      )

      assert_all_close(
        Nx.reshape(~VEC[1+1i 2 3-3i], {1, 1, 3}),
        grad_sum_conv_y(t, k)
      )

      assert_all_close(
        Nx.reshape(~VEC[-1.0926-0.5343i -3.2978i 99.3534-14.2328i], {1, 1, 3}),
        grad_sum_conv_x_cos_x_sin_y(t, k)
      )

      assert_all_close(
        Nx.reshape(~VEC[0.45046-0.5343i -1.56562 -100.3435+14.2328i], {1, 1, 3}),
        grad_sum_conv_y_cos_x_sin_y(t, k)
      )
    end
  end

  describe "window sum rule" do
    defn grad_sum_window_sum(t), do: grad(t, &Nx.sum(Nx.window_sum(&1, {2, 1, 2, 1})))

    test "computes the gradient of a basic window sum" do
      x = Nx.iota({2, 1, 3, 3}, type: {:f, 32})

      lhs = grad_sum_window_sum(x)

      rhs =
        Nx.tensor([
          [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]],
          [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_cos(t), do: grad(t, &Nx.sum(Nx.window_sum(Nx.cos(&1), {2, 1, 2, 1})))

    test "computes the gradient with an inner function" do
      x = Nx.iota({2, 1, 3, 3}, type: {:f, 32})

      lhs = grad_sum_window_sum_cos(x)

      rhs =
        Nx.tensor([
          [
            [
              [0.0, -0.84147096, -0.9092974],
              [-0.28224, 1.513605, 1.9178486],
              [0.2794155, -0.6569866, -0.98935825]
            ]
          ],
          [
            [
              [-0.4121185, 0.5440211, 0.9999902],
              [1.0731459, -0.84033406, -1.9812148],
              [-0.65028787, 0.2879033, 0.96139747]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_dilated(x),
      do: grad(x, &Nx.sum(Nx.window_sum(&1, {1, 1, 3, 2}, window_dilations: [2, 2, 1, 1])))

    test "computes the gradient with dilations" do
      x = Nx.iota({4, 2, 4, 2}, type: {:f, 32})

      lhs = grad_sum_window_sum_dilated(x)

      rhs =
        Nx.tensor([
          [
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]],
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]]
          ],
          [
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]],
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]]
          ],
          [
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]],
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]]
          ],
          [
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]],
            [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_padding(x) do
      grad(x, &Nx.sum(Nx.window_sum(&1, {2, 1, 1, 2}, padding: [{0, 1}, {2, 1}, {3, 0}, {0, 0}])))
    end

    test "computes the gradien with general padding" do
      x = Nx.iota({3, 2, 1, 2})

      lhs = grad_sum_window_sum_padding(x)

      rhs =
        Nx.tensor([
          [[[1.0, 1.0]], [[1.0, 1.0]]],
          [[[2.0, 2.0]], [[2.0, 2.0]]],
          [[[2.0, 2.0]], [[2.0, 2.0]]]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_stride_padding_dilated(x) do
      grad(
        x,
        &Nx.sum(
          Nx.window_sum(Nx.cos(Nx.sin(&1)), {2, 1, 1, 2},
            strides: [1, 2, 2, 1],
            padding: [{0, 1}, {2, 1}, {3, 0}, {0, 0}],
            window_dilations: [1, 2, 1, 1]
          )
        )
      )
    end

    test "computes the gradient with stride, padding, dilation, inner function" do
      x = Nx.iota({3, 2, 3, 2})

      lhs = grad_sum_window_sum_stride_padding_dilated(x)

      rhs =
        Nx.tensor([
          [
            [[0.0, 0.0], [0.32836998, 0.1392445], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
          ],
          [
            [[0.0, 0.0], [-0.22872283, 0.9198537], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
          ],
          [
            [[0.0, 0.0], [-0.89374965, 0.47741777], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_nested_window_sum(x) do
      grad(x, &Nx.sum(Nx.window_sum(Nx.window_sum(&1, {2, 1, 1, 1}), {1, 2, 1, 1})))
    end

    test "works with nested window sums" do
      x = Nx.iota({4, 3, 4, 4})

      lhs = grad_nested_window_sum(x)

      rhs =
        Nx.tensor([
          [
            [
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0]
            ],
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ],
            [
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0]
            ]
          ],
          [
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ],
            [
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0]
            ],
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ]
          ],
          [
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ],
            [
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0],
              [4.0, 4.0, 4.0, 4.0]
            ],
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ]
          ],
          [
            [
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0]
            ],
            [
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0],
              [2.0, 2.0, 2.0, 2.0]
            ],
            [
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 1.0]
            ]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    test "works with complex" do
      x =
        {2, 1, 3, 3}
        |> Nx.iota(type: {:c, 64})
        |> Nx.multiply(Nx.Constants.i())

      lhs = grad_sum_window_sum(x)

      rhs =
        Nx.tensor([
          [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]],
          [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]]
        ])

      assert_all_close(lhs, rhs)
    end
  end

  describe "window_min/max rule" do
    defn grad_sum_window_max(t), do: grad(t, &Nx.sum(Nx.window_max(&1, {1, 2, 1, 2})))

    test "works with window max, no padding no stride" do
      x = Nx.iota({2, 3, 3, 2}, type: {:f, 32})
      lhs = grad_sum_window_max(x)

      rhs =
        Nx.tensor([
          [
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
          ],
          [
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_min(t), do: grad(t, &Nx.sum(Nx.window_min(&1, {1, 2, 1, 2})))

    test "works with window min, no padding no stride" do
      x = Nx.iota({2, 3, 3, 2}, type: {:f, 32})
      lhs = grad_sum_window_min(x)

      rhs =
        Nx.tensor([
          [
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
          ],
          [
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_cos(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(Nx.cos(&1), {1, 1, 2, 2}, padding: :same, strides: [1, 1, 2, 2]))
      )
    end

    test "works with window max, inner function, same padding, stride" do
      x = Nx.iota({1, 4, 4, 2}, type: {:f, 32})
      lhs = grad_sum_window_max_cos(x)

      rhs =
        Nx.tensor([
          [
            [[-0.0, -0.0], [-0.0, -0.0], [0.0, 0.0], [0.2794155, -0.0]],
            [[-0.0, -0.0], [0.0, 0.9999902], [0.0, -0.42016703], [-0.0, -0.0]],
            [[0.0, 0.0], [0.0, -0.1498772], [-0.9129453, -0.0], [0.0, 0.0]],
            [[0.0, 0.13235176], [-0.0, -0.0], [-0.0, 0.0], [0.0, 0.40403765]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_same_large_kernel(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
      )
    end

    test "works with window max, same padding, large kernel relative to input" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_same_large_kernel(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_sin_window_max_cos_same(t) do
      grad(
        t,
        &Nx.sum(
          Nx.sin(Nx.window_max(Nx.cos(&1), {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
        )
      )
    end

    test "works with window max, non-linear composition, same padding" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_sin_window_max_cos_same(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [0.0], [0.32042277], [0.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [-0.25872183], [0.0], [0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_same_asymmetric(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {1, 2, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
      )
    end

    test "works with window max, same padding, asymmetric kernel" do
      x = Nx.iota({1, 4, 6, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_same_asymmetric(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]],
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_min_cos(t) do
      grad(
        t,
        &Nx.sum(Nx.window_min(Nx.cos(&1), {1, 1, 2, 2}, padding: :same, strides: [1, 1, 2, 2]))
      )
    end

    test "works with window min, inner function, same padding, stride" do
      x = Nx.iota({1, 4, 4, 2}, type: {:f, 32})
      lhs = grad_sum_window_min_cos(x)

      rhs =
        Nx.tensor([
          [
            [[-0.0, -0.0], [-0.0, -0.14112000167369843], [0.756802499294281, 0.0], [0.0, -0.0]],
            [[-0.0, -0.41211849451065063], [0.0, 0.0], [0.0, -0.0], [-0.0, -0.6502878665924072]],
            [[0.2879033088684082, 0.0], [0.0, -0.0], [-0.0, -0.0], [0.008851309306919575, 0.0]],
            [[0.0, 0.0], [-0.0, -0.9563759565353394], [-0.2709057927131653, 0.0], [0.0, 0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_min_same_large_kernel(t) do
      grad(
        t,
        &Nx.sum(Nx.window_min(&1, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
      )
    end

    test "works with window min, same padding, large kernel" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_min_same_large_kernel(x)

      rhs =
        Nx.tensor([
          [
            [[1.0], [1.0], [0.0], [0.0]],
            [[1.0], [1.0], [0.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_explicit_padding(t) do
      grad(
        t,
        &Nx.sum(
          Nx.window_max(&1, {1, 3, 3, 1},
            padding: [{0, 0}, {1, 1}, {1, 1}, {0, 0}],
            strides: [1, 2, 2, 1]
          )
        )
      )
    end

    test "works with window max, explicit symmetric padding" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_explicit_padding(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_asymmetric_explicit_padding(t) do
      grad(
        t,
        &Nx.sum(
          Nx.window_max(&1, {1, 3, 3, 1},
            padding: [{0, 0}, {2, 0}, {0, 2}, {0, 0}],
            strides: [1, 2, 2, 1]
          )
        )
      )
    end

    test "works with window max, explicit asymmetric padding" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_asymmetric_explicit_padding(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [1.0], [1.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [0.0], [1.0], [1.0]],
            [[0.0], [0.0], [0.0], [0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_extreme_ratio(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {1, 3, 3, 1}, padding: :same, strides: [1, 1, 1, 1]))
      )
    end

    test "works with window max, kernel larger than input" do
      x = Nx.iota({1, 2, 2, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_extreme_ratio(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0]],
            [[0.0], [4.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    test "works with window max, 1x1 input with large kernel" do
      x = Nx.tensor([[[[5.0]]]])
      lhs = grad_sum_window_max_extreme_ratio(x)
      assert_all_close(lhs, Nx.tensor([[[[1.0]]]]))
    end

    defn grad_sum_window_max_kernel_eq_input(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {4, 4}, padding: :same, strides: [2, 2]))
      )
    end

    test "works with window max, kernel equals input size" do
      x = Nx.iota({4, 4}, type: {:f, 32})
      lhs = grad_sum_window_max_kernel_eq_input(x)

      rhs =
        Nx.tensor([
          [0.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 1.0, 1.0],
          [0.0, 0.0, 1.0, 1.0]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_1d(t) do
      grad(t, &Nx.sum(Nx.window_max(&1, {3}, padding: :same, strides: [2])))
    end

    test "works with window max, 1D same padding" do
      x = Nx.iota({8}, type: {:f, 32})
      lhs = grad_sum_window_max_1d(x)
      rhs = Nx.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_2d(t) do
      grad(t, &Nx.sum(Nx.window_max(&1, {3, 3}, padding: :same, strides: [2, 2])))
    end

    test "works with window max, 2D same padding" do
      x = Nx.iota({4, 4}, type: {:f, 32})
      lhs = grad_sum_window_max_2d(x)

      rhs =
        Nx.tensor([
          [0.0, 0.0, 0.0, 0.0],
          [0.0, 1.0, 0.0, 1.0],
          [0.0, 0.0, 0.0, 0.0],
          [0.0, 1.0, 0.0, 1.0]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_stride_gt_kernel(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {1, 2, 2, 1}, padding: :same, strides: [1, 3, 3, 1]))
      )
    end

    test "works with window max, stride larger than kernel" do
      x = Nx.iota({1, 6, 6, 1}, type: {:f, 32})
      lhs = grad_sum_window_max_stride_gt_kernel(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [0.0], [1.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [0.0], [1.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_same(t) do
      grad(
        t,
        &Nx.sum(Nx.window_sum(&1, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
      )
    end

    test "works with window sum, same padding, large kernel" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_sum_same(x)

      rhs =
        Nx.tensor([
          [
            [[1.0], [2.0], [1.0], [1.0]],
            [[2.0], [4.0], [2.0], [2.0]],
            [[1.0], [2.0], [1.0], [1.0]],
            [[1.0], [2.0], [1.0], [1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_dilations_strides_same(t) do
      grad(
        t,
        &Nx.sum(
          Nx.window_sum(&1, {1, 2, 2, 1},
            padding: :same,
            strides: [1, 2, 2, 1],
            window_dilations: [1, 2, 2, 1]
          )
        )
      )
    end

    test "works with window sum, dilations + strides + same padding" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_sum_dilations_strides_same(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [4.0], [0.0], [2.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[0.0], [2.0], [0.0], [1.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_dilations_explicit(t) do
      grad(
        t,
        &Nx.sum(
          Nx.window_sum(&1, {1, 2, 2, 1},
            padding: [{0, 0}, {1, 0}, {0, 1}, {0, 0}],
            strides: [1, 2, 2, 1],
            window_dilations: [1, 2, 2, 1]
          )
        )
      )
    end

    test "works with window sum, dilations + strides + explicit padding" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 32})
      lhs = grad_sum_window_sum_dilations_explicit(x)

      rhs =
        Nx.tensor([
          [
            [[0.0], [0.0], [0.0], [0.0]],
            [[2.0], [0.0], [4.0], [0.0]],
            [[0.0], [0.0], [0.0], [0.0]],
            [[1.0], [0.0], [2.0], [0.0]]
          ]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_sum_1d_dilations(t) do
      grad(t, &Nx.sum(Nx.window_sum(&1, {3}, padding: :same, window_dilations: [2])))
    end

    test "works with window sum, 1D dilations gradient" do
      x = Nx.iota({8}, type: {:f, 32})
      lhs = grad_sum_window_sum_1d_dilations(x)
      rhs = Nx.tensor([2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 2.0, 2.0])
      assert_all_close(lhs, rhs)
    end

    defn grad_sum_window_max_same_f64(t) do
      grad(
        t,
        &Nx.sum(Nx.window_max(&1, {1, 3, 3, 1}, padding: :same, strides: [1, 2, 2, 1]))
      )
    end

    test "works with window max, same padding, f64 precision" do
      x = Nx.iota({1, 4, 4, 1}, type: {:f, 64})
      lhs = grad_sum_window_max_same_f64(x)

      rhs =
        Nx.tensor(
          [
            [
              [[0.0], [0.0], [0.0], [0.0]],
              [[0.0], [1.0], [0.0], [1.0]],
              [[0.0], [0.0], [0.0], [0.0]],
              [[0.0], [1.0], [0.0], [1.0]]
            ]
          ],
          type: {:f, 32}
        )

      assert_all_close(lhs, rhs)
    end

    test "works with window max, same padding, bf16 precision" do
      x = Nx.iota({1, 4, 4, 1}, type: {:bf, 16})
      lhs = grad_sum_window_max_same_large_kernel(x)

      rhs =
        Nx.tensor(
          [
            [
              [[0.0], [0.0], [0.0], [0.0]],
              [[0.0], [1.0], [0.0], [1.0]],
              [[0.0], [0.0], [0.0], [0.0]],
              [[0.0], [1.0], [0.0], [1.0]]
            ]
          ],
          type: {:f, 32}
        )

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_pad_symmetric(t) do
      grad(t, &Nx.sum(Nx.pad(&1, 0.0, [{1, 1, 0}, {2, 2, 0}])))
    end

    test "works with pad, symmetric padding gradient" do
      x = Nx.iota({3, 4}, type: {:f, 32})
      lhs = grad_sum_pad_symmetric(x)
      rhs = Nx.broadcast(1.0, {3, 4})
      assert_all_close(lhs, rhs)
    end

    defn grad_sum_pad_interior(t) do
      grad(t, &Nx.sum(Nx.pad(&1, 0.0, [{0, 0, 1}, {0, 0, 2}])))
    end

    test "works with pad, interior padding gradient" do
      x = Nx.iota({3, 4}, type: {:f, 32})
      lhs = grad_sum_pad_interior(x)
      rhs = Nx.broadcast(1.0, {3, 4})
      assert_all_close(lhs, rhs)
    end

    defn grad_sum_cos_pad(t) do
      grad(t, &Nx.sum(Nx.cos(Nx.pad(&1, 0.0, [{1, 1, 0}, {1, 1, 0}]))))
    end

    test "works with pad + cos composition gradient" do
      x = Nx.iota({3, 4}, type: {:f, 32})
      lhs = grad_sum_cos_pad(x)

      rhs =
        Nx.tensor([
          [-0.0, -0.84147096, -0.9092974, -0.14112],
          [0.7568025, 0.9589243, 0.2794155, -0.6569866],
          [-0.98935825, -0.4121185, 0.5440211, 0.9999902]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_conv_dilated_same(t) do
      kernel = Nx.broadcast(1.0, {1, 1, 3, 3})
      grad(t, &Nx.sum(Nx.conv(&1, kernel, padding: :same, kernel_dilation: [2, 2])))
    end

    test "works with conv gradient, dilated kernel + same padding" do
      x = Nx.iota({1, 1, 4, 4}, type: {:f, 32})
      lhs = grad_sum_conv_dilated_same(x)
      rhs = Nx.broadcast(4.0, {1, 1, 4, 4})
      assert_all_close(lhs, rhs)
    end

    test "works with conv gradient, dilated kernel + same padding, small input" do
      x = Nx.iota({1, 1, 2, 2}, type: {:f, 32})
      lhs = grad_sum_conv_dilated_same(x)
      rhs = Nx.broadcast(1.0, {1, 1, 2, 2})
      assert_all_close(lhs, rhs)
    end
  end

  describe "chain rule" do
    defn grad_tanh_exp(t), do: grad(t, &Nx.tanh(Nx.exp(&1)))

    test "computes gradient" do
      assert grad_tanh_exp(Nx.tensor(1.0)) == Nx.tensor(0.046936701983213425)

      for _ <- @iters do
        t = random_uniform(0.0, 10.0, type: {:f, 64})
        check_grads!(&Nx.tanh(Nx.exp(&1)), &grad_tanh_exp/1, t)
      end
    end
  end

  describe "grad grad" do
    defn grad_tanh_base(t), do: grad(t, &Nx.tanh(&1))
    defn grad_grad_tanh(t), do: grad(t, &grad(&1, fn t -> Nx.tanh(t) end))

    test "computes gradient" do
      assert grad_grad_tanh(Nx.tensor(1.0)) == Nx.tensor(-0.6397000084492246)

      for _ <- @iters do
        t = random_uniform(0.0, 10.0, type: {:f, 64})
        check_grads!(&grad_tanh_base/1, &grad_grad_tanh/1, t)
      end
    end

    test "computes gradient when the inner variable is a tensor from outside the function" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      b = Nx.tensor([0.5, -1.0, 2.0])

      # The inner gradient is a * cos(b), so the gradient of its sum is cos(b).
      grad =
        Nx.Defn.grad(a, fn a ->
          b |> Nx.Defn.grad(fn b -> Nx.sum(Nx.multiply(a, Nx.sin(b))) end) |> Nx.sum()
        end)

      assert_all_close(grad, Nx.cos(b))
    end

    test "computes gradient when one inner variable of a tuple is from outside the function" do
      a = Nx.tensor([1.0, 2.0, 3.0])
      b = Nx.tensor([0.5, -1.0, 2.0])

      # The inner gradients are {sin(b), a * cos(b)}. Only the second depends on a.
      grad =
        Nx.Defn.grad(a, fn a ->
          {_sin_b, a_cos_b} =
            Nx.Defn.grad({a, b}, fn {a, b} -> Nx.sum(Nx.multiply(a, Nx.sin(b))) end)

          Nx.sum(a_cos_b)
        end)

      assert_all_close(grad, Nx.cos(b))
    end
  end

  describe "tuples" do
    defnp tuple_pattern({a, b}), do: Nx.pow(a, 2) + b
    defn grad_tuple_pattern(t), do: grad(t, &tuple_pattern({&1, 2.0}))

    test "as patterns" do
      assert grad_tuple_pattern(Nx.tensor(1.0)) == Nx.tensor(2.0)
    end

    defn grad_tuple_input(a, b) do
      grad({a, b}, fn {a, b} -> Nx.pow(a, 2) * Nx.pow(b, 3) end)
    end

    defn grad_tuple_input(a, b, c) do
      grad({a, b, c}, fn {a, b, c} -> Nx.pow(a, 2) * Nx.pow(b, 3) * Nx.pow(c, 4) end)
    end

    defn grad_tuple_unused(a, b) do
      grad({a, b}, fn {a, _b} -> Nx.pow(a, a) end)
    end

    test "as multiple inputs" do
      assert grad_tuple_input(Nx.tensor(1.0), Nx.tensor(1.0)) ==
               {Nx.tensor(2.0), Nx.tensor(3.0)}

      assert grad_tuple_input(Nx.tensor(1.0), Nx.tensor(1.0), Nx.tensor(1.0)) ==
               {Nx.tensor(2.0), Nx.tensor(3.0), Nx.tensor(4.0)}

      assert grad_tuple_unused(Nx.tensor(1.0), Nx.tensor(1.0)) ==
               {Nx.tensor(1.0), Nx.tensor(0.0)}
    end

    defn grad_tuple_output(a), do: grad(a, &{&1 + 1, &1 - 1})

    test "raises on tuple output" do
      assert_raise ArgumentError, ~r"expected a tensor or a number", fn ->
        grad_tuple_output(Nx.tensor(1.0))
      end
    end
  end

  for fun <-
        [:cbrt, :cos, :exp, :expm1, :log, :log1p] ++
          [:mean, :negate, :rsqrt, :sin, :sqrt, :sum, :tanh] do
    describe "#{fun}" do
      grad_fun = :"grad_#{fun}"
      defn unquote(grad_fun)(t), do: grad(t, &(Nx.unquote(fun) / 1))

      test "computes gradient" do
        for _ <- @iters, type <- @types do
          t = random_uniform(0.1, 10.0, type: type)
          check_grads!(&Nx.unquote(fun)(&1), &(__MODULE__.unquote(grad_fun) / 1), t)
        end
      end
    end
  end

  for fun <- [:real, :imag, :conjugate] do
    describe "#{fun}" do
      grad_fun = :"grad_#{fun}"
      defn unquote(grad_fun)(t), do: grad(t, &(Nx.unquote(fun) / 1))

      test "computes gradient" do
        for _ <- @iters do
          t = random_uniform(0.1, 10.0, type: {:c, 128})
          check_grads!(&Nx.unquote(fun)(&1), &(__MODULE__.unquote(grad_fun) / 1), t)
        end
      end
    end
  end

  describe "sigmoid" do
    defn grad_sigmoid(t), do: grad(t, &Nx.sigmoid/1)
    defn grad_x_times_sigmoid(t), do: grad(t, &Nx.sum(&1 * Nx.sigmoid(&1)))

    test "computes gradient" do
      for _ <- @iters, type <- @types do
        t = random_uniform(0.1, 10.0, type: type)
        check_grads!(&Nx.sigmoid/1, &grad_sigmoid/1, t)
      end
    end

    test "is finite at the extremes of each float type" do
      for type <- [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] do
        t =
          Nx.stack([
            Nx.Constants.neg_infinity(type),
            Nx.Constants.min_finite(type),
            Nx.tensor(-100.0, type: type),
            Nx.Constants.max_finite(type),
            Nx.Constants.infinity(type)
          ])

        assert_all_close(grad_sigmoid(t), Nx.tensor([0.0, 0.0, 0.0, 0.0, 0.0], type: type))

        t =
          Nx.stack([
            Nx.Constants.min_finite(type),
            Nx.tensor(-100.0, type: type),
            Nx.Constants.max_finite(type)
          ])

        assert_all_close(grad_x_times_sigmoid(t), Nx.tensor([0.0, 0.0, 1.0], type: type))
      end
    end
  end

  describe "tan" do
    defn grad_tan(t), do: grad(t, &Nx.tan/1)

    test "computes gradient" do
      for _ <- @iters, type <- @types do
        # check_grads!/4 fails for values close to the asymptotes
        # of tan's gradient, so we select t to avoid them.
        multiplier = random_uniform(0, 10, type: {:u, 32})
        offset = random_uniform(-1.5, 1.5, type: type)
        t = 3.14159 |> Nx.multiply(multiplier) |> Nx.add(offset)
        check_grads!(&Nx.tan/1, &grad_tan/1, t)
      end
    end
  end

  describe "inverse trig family" do
    defn grad_asin(t), do: grad(t, &Nx.asin/1)
    defn grad_acos(t), do: grad(t, &Nx.acos/1)
    defn grad_atan(t), do: grad(t, &Nx.atan/1)

    test "computes gradient of inverse trig functions" do
      for _ <- @iters, type <- @types do
        t = random_uniform(-0.999, 0.999, type: type)
        check_grads!(&Nx.asin/1, &grad_asin/1, t, atol: 1.0e-5, rtol: 1.0e-2)
        check_grads!(&Nx.atan/1, &grad_atan/1, t, atol: 0.1, rtol: 1.0e-2)
        check_grads!(&Nx.atan/1, &grad_atan/1, Nx.multiply(1000.0, t), atol: 1.0e-2)
      end
    end

    test "computes gradient for acos" do
      # acos/1 needs to be tested separately because
      # check_grads! yields the wrong result, even though
      # the formula is in accordance to references.

      for _ <- @iters, type <- @types do
        t = random_uniform(-0.999, 0.999, type: type)

        expected = t |> Nx.pow(2) |> Nx.negate() |> Nx.add(1) |> Nx.rsqrt() |> Nx.negate()

        assert_all_close(grad_acos(t), expected)
      end
    end
  end

  describe "hyperbolics" do
    defn grad_sinh(t), do: grad(t, &Nx.sinh/1)
    defn grad_cosh(t), do: grad(t, &Nx.cosh/1)

    test "computes gradient" do
      for _ <- @iters, type <- @types do
        t = random_uniform(-10, 10, type: type)
        check_grads!(&Nx.sinh/1, &grad_sinh/1, t)
        check_grads!(&Nx.cosh/1, &grad_cosh/1, t)
      end
    end
  end

  describe "inverse hyperbolic functions" do
    defn grad_asinh(t), do: grad(t, &Nx.asinh/1)
    defn grad_acosh(t), do: grad(t, &Nx.acosh/1)
    defn grad_atanh(t), do: grad(t, &Nx.atanh/1)

    test "computes gradient of inverse hyperbolic functions" do
      for _ <- @iters, type <- @types do
        t = random_uniform(-100.0, 100.0, type: type)
        check_grads!(&Nx.asinh/1, &grad_asinh/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end

      for _ <- @iters, type <- @types do
        t = random_uniform(1.01, 100.0, type: type)
        check_grads!(&Nx.acosh/1, &grad_acosh/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end

      for _ <- @iters, type <- @types do
        t = random_uniform(-0.999, 0.999, type: type)
        check_grads!(&Nx.atanh/1, &grad_atanh/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end
    end
  end

  describe "erf" do
    defn grad_erf(t), do: grad(t, &Nx.erf/1)

    test "computes the gradient" do
      for _ <- @iters do
        t = random_uniform(-100.0, 100.0, type: {:f, 64})
        check_grads!(&Nx.erf/1, &grad_erf/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end
    end
  end

  describe "erfc" do
    defn grad_erfc(t), do: grad(t, &Nx.erfc/1)

    test "computes the gradient" do
      for _ <- @iters do
        t = random_uniform(-100.0, 100.0, type: {:f, 64})
        check_grads!(&Nx.erfc/1, &grad_erfc/1, t, atol: 1.0e-4)
      end
    end
  end

  describe "erf_inv" do
    defn grad_erf_inv(t), do: grad(t, &Nx.erf_inv/1)

    test "computes gradient close to 0.0" do
      for _ <- @iters do
        t = random_uniform(0.0, 0.9, type: {:f, 64})
        check_grads!(&Nx.erf_inv/1, &grad_erf_inv/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end
    end

    test "computes gradient between 0.9 and 0.95" do
      for _ <- @iters do
        t = random_uniform(0.9, 0.95, type: {:f, 64})
        check_grads!(&Nx.erf_inv/1, &grad_erf_inv/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end
    end

    test "computes gradient between 0.95 and 0.98" do
      for _ <- @iters do
        t = random_uniform(0.95, 0.98, type: {:f, 64})
        check_grads!(&Nx.erf_inv/1, &grad_erf_inv/1, t, atol: 1.0e-5, rtol: 1.0e-2)
      end
    end

    test "computes gradient approaching 1.0 but is sharply curved" do
      # check_grads! does not work near 1 due to sharp curve between close x's
      coords = [
        {0.9, 3.43},
        {0.98, 13.26},
        {0.99, 24.45},
        {0.991, 26.85},
        {0.992, 29.84},
        {0.993, 33.64},
        {0.994, 38.64},
        {0.995, 45.56},
        {0.999, 198.94}
      ]

      for {x, y} <- coords do
        assert_in_delta(Nx.to_number(grad_erf_inv(x)), y, 0.01)
      end
    end
  end

  describe "broadcast" do
    defn grad_sum_broadcast(t), do: grad(t, &Nx.sum(Nx.broadcast(&1, {3, 2, 2})))

    test "computes gradient" do
      for {multiplier, type} <- [{1, {:f, 32}}, {Complex.new(0, 1), {:c, 64}}] do
        assert grad_sum_broadcast({3, 2, 2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(1.0, type: type), {3, 2, 2})

        assert grad_sum_broadcast({1, 2, 2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(3.0, type: type), {1, 2, 2})

        assert grad_sum_broadcast({3, 1, 2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(2.0, type: type), {3, 1, 2})

        assert grad_sum_broadcast({3, 2, 1} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(2.0, type: type), {3, 2, 1})

        assert grad_sum_broadcast({3, 1, 1} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(4.0, type: type), {3, 1, 1})

        assert grad_sum_broadcast({1, 1, 1} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(12.0, type: type), {1, 1, 1})

        assert grad_sum_broadcast({2, 2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(3.0, type: type), {2, 2})

        assert grad_sum_broadcast({1, 2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(6.0, type: type), {1, 2})

        assert grad_sum_broadcast({2, 1} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(6.0, type: type), {2, 1})

        assert grad_sum_broadcast({2} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(6.0, type: type), {2})

        assert grad_sum_broadcast({} |> Nx.iota() |> Nx.multiply(multiplier)) ==
                 Nx.broadcast(Nx.tensor(12.0, type: type), {})
      end
    end
  end

  describe "concatenate" do
    defn concatenate_grad(t) do
      grad(t, &Nx.sum(Nx.concatenate([&1, &1], axis: 0)))
    end

    defn concatenate_grad_power(t) do
      grad(
        t,
        &Nx.sum(Nx.concatenate([Nx.pow(&1, 2), Nx.pow(&1, 3)], axis: 0))
      )
    end

    defn concatenate_grad_composed(t) do
      grad(
        t,
        &Nx.sum(Nx.concatenate([Nx.log(Nx.pow(&1, 2)), Nx.log(Nx.pow(&1, 3))], axis: 3))
      )
    end

    defn concatenate_grad_log1p(t) do
      grad(
        t,
        &Nx.sum(Nx.log1p(Nx.concatenate([Nx.pow(&1, 2), Nx.pow(&1, 3)], axis: 3)))
      )
    end

    test "computes grad for {1}-tensor" do
      assert concatenate_grad(Nx.tensor([1.0])) == Nx.tensor([2.0])
    end

    test "computes grad for {2, 2} tensor" do
      assert concatenate_grad(Nx.tensor([[1.0, 2.0], [3.0, 4.0]])) ==
               Nx.tensor([[2.0, 2.0], [2.0, 2.0]])
    end

    test "computes grad for powers of a {2, 2}-tensor" do
      assert concatenate_grad_power(Nx.tensor([[1.0, 2.0], [3.0, 4.0]])) ==
               Nx.tensor([[5.0, 16.0], [33.0, 56.0]])

      assert concatenate_grad_power(~MAT[
        1i 2
        3 4i
      ]) == ~MAT[
        -3+2i 16
        33 -48+8i
      ]
    end

    test "computes grad for composed functions on a multidim tensor" do
      assert concatenate_grad_composed(Nx.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]])) ==
               Nx.tensor([[[[5.0, 2.5], [1.6666667, 1.25], [1.0, 0.8333334]]]])
    end

    test "computes grad for composed functions applied to concatenate" do
      assert concatenate_grad_log1p(Nx.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]])) ==
               Nx.tensor([[[[2.5, 2.1333334], [1.5642858, 1.2090498], [0.9798535, 0.8220202]]]])
    end
  end

  describe "stack" do
    test "works on compound functions for more than 1 axis" do
      # This is a test that ensures that the added axis from the
      # stack operation is correctly squeezed back out by
      # the gradient computation.
      x = 2.0

      assert grad(Nx.tensor([[x]]), fn t ->
               a = Nx.pow(t, 2)
               b = Nx.pow(t, 3)
               c = Nx.pow(t, 4)

               Nx.stack([a, b, c], axis: 1)
               |> Nx.sum()
             end) == Nx.tensor([[2 * x + 3 * x ** 2 + 4 * x ** 3]])
    end
  end

  describe "eigh" do
    defn eigh_evals_grad(t) do
      grad(t, fn x ->
        {evals, _} = Nx.LinAlg.eigh(x)
        Nx.sum(evals)
      end)
    end

    defn eigh_sum_grad(t) do
      grad(t, fn x ->
        {evals, evecs} = Nx.LinAlg.eigh(x)
        Nx.sum(evals) + Nx.sum(evecs)
      end)
    end

    test "computes grad of eigenvalue sum as identity" do
      t = Nx.tensor([[4.0, 2.0], [2.0, 5.0]], type: :f32)
      assert_all_close(eigh_evals_grad(t), Nx.eye(2, type: :f32))
    end

    test "computes grad of eigenvalue sum as identity for f64" do
      t = Nx.tensor([[4.0, 2.0], [2.0, 5.0]], type: :f64)
      assert_all_close(eigh_evals_grad(t), Nx.eye(2, type: :f64))
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[4.0, 2.0], [2.0, 5.0]],
          [[9.0, 3.0], [3.0, 10.0]]
        ])

      assert_equal(
        eigh_evals_grad(t),
        Nx.stack([eigh_evals_grad(t[0]), eigh_evals_grad(t[1])])
      )

      assert_equal(eigh_sum_grad(t), Nx.stack([eigh_sum_grad(t[0]), eigh_sum_grad(t[1])]))
    end

    test "computes grad for batched f64 tensor" do
      t =
        Nx.tensor(
          [
            [[4.0, 2.0], [2.0, 5.0]],
            [[9.0, 3.0], [3.0, 10.0]]
          ],
          type: :f64
        )

      assert_equal(
        eigh_evals_grad(t),
        Nx.stack([eigh_evals_grad(t[0]), eigh_evals_grad(t[1])])
      )
    end

    defn eigh_evecs_grad(t) do
      grad(t, fn x ->
        {_evals, evecs} = Nx.LinAlg.eigh(x)
        Nx.sum(evecs)
      end)
    end

    test "computes the grad when only one output is consumed" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(Nx.add(eigh_evals_grad(t), eigh_evecs_grad(t)), eigh_sum_grad(t))
    end

    test "grad of the eigenvalue sum is the identity" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(eigh_evals_grad(t), Nx.eye(3, type: :f32))
    end
  end

  describe "cholesky" do
    defn cholesky_grad(t) do
      grad(t, fn x -> x |> Nx.LinAlg.cholesky() |> Nx.sum() end)
    end

    defn cholesky_cos_grad(t) do
      grad(t, fn x -> x |> Nx.LinAlg.cholesky() |> Nx.cos() |> Nx.sum() end)
    end

    defn exp_cholesky_grad(t) do
      grad(t, fn x -> x |> Nx.exp() |> Nx.LinAlg.cholesky() |> Nx.sum() end)
    end

    test "computes for 2x2 complex matrix" do
      t = ~MAT[
        1 -2i
        2i 5
      ]

      assert cholesky_grad(t) == ~MAT[
        2.5-1i -1i
        1+1i 0.5
      ]

      assert_all_close(cholesky_cos_grad(t), ~MAT[
        -5.7305   0.8414i
        -4.4683i -0.4207
      ])
    end

    test "computes grad for {2, 2}-tensor" do
      t = Nx.tensor([[1.0, 2.0], [2.0, 5.0]])
      assert cholesky_grad(t) == Nx.tensor([[1.5, -1.0], [0.0, 0.5]])
    end

    test "computes grad for composed {2,2}-tensor" do
      t = Nx.tensor([[1.0, 2.0], [2.0, 5.0]])

      assert cholesky_cos_grad(t) ==
               Nx.tensor([[-1.1943799, 0.84147096], [-0.06782645, -0.42073548]])

      assert exp_cholesky_grad(t) ==
               Nx.tensor([[-0.5299541, -0.88652998], [3.59515929, 6.550619]])
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[4.0, 2.0], [2.0, 5.0]],
          [[9.0, 3.0], [3.0, 10.0]]
        ])

      assert_equal(cholesky_grad(t), Nx.stack([cholesky_grad(t[0]), cholesky_grad(t[1])]))
    end
  end

  describe "qr" do
    defn qr_grad(t) do
      grad(t, fn tensor ->
        {q, r} = Nx.LinAlg.qr(tensor)

        q
        |> Nx.add(r)
        |> Nx.sum()
      end)
    end

    defn qr_megapower_grad(t) do
      grad(t, fn tensor ->
        {q, r} = Nx.LinAlg.qr(Nx.pow(tensor, 2))

        q
        |> Nx.cos()
        |> Nx.add(Nx.sin(r))
        |> Nx.sum()
      end)
    end

    test "computes grad for tensor" do
      assert_all_close(
        qr_grad(Nx.tensor([[1.0, 2.0], [1.0, -1.0]])),
        Nx.tensor([
          [0.70709, 1.4142],
          [0.70709, 0.0]
        ])
      )
    end

    test "computes qr_megapower_grad for tensor" do
      assert_all_close(
        qr_megapower_grad(Nx.tensor([[1.0, 2.0], [1.0, -1.0]])),
        Nx.tensor([
          [0.1112, -4.0914],
          [0.3298, 0.5660]
        ])
      )
    end

    test "computes qr_megapower_grad for complex tensor" do
      assert_all_close(
        qr_megapower_grad(~MAT[
          1 2i
          3 4i
        ]),
        ~MAT[
          1.94476 2.72264i
          4.98145 5.87086i
        ]
      )
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0], [1.0, -1.0]],
          [[3.0, 1.0], [2.0, 4.0]]
        ])

      assert_equal(qr_grad(t), Nx.stack([qr_grad(t[0]), qr_grad(t[1])]))
    end

    defn qr_q_only_grad(t) do
      grad(t, fn x ->
        {q, _r} = Nx.LinAlg.qr(x)
        Nx.sum(q)
      end)
    end

    defn qr_r_only_grad(t) do
      grad(t, fn x ->
        {_q, r} = Nx.LinAlg.qr(x)
        Nx.sum(r)
      end)
    end

    defn qr_both_grad(t) do
      grad(t, fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        Nx.sum(q) + Nx.sum(r)
      end)
    end

    test "computes the grad when only one output is consumed" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(Nx.add(qr_q_only_grad(t), qr_r_only_grad(t)), qr_both_grad(t))
    end

    defn qr_complete_grad(t) do
      grad(t, fn x ->
        {q, r} = Nx.LinAlg.qr(x, mode: :complete)
        Nx.sum(q) + Nx.sum(r)
      end)
    end

    defn qr_complete_q_only_grad(t) do
      grad(t, fn x ->
        {q, _r} = Nx.LinAlg.qr(x, mode: :complete)
        Nx.sum(q)
      end)
    end

    defn qr_complete_r_only_grad(t) do
      grad(t, fn x ->
        {_q, r} = Nx.LinAlg.qr(x, mode: :complete)
        Nx.sum(r)
      end)
    end

    test "computes grad for tall tensor" do
      t = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

      assert_all_close(qr_both_grad(t), central_diff_sum_qr(t, []), atol: 1.0e-2, rtol: 1.0e-2)
    end

    test "computes grad for wide tensor" do
      t = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

      assert_all_close(qr_both_grad(t), central_diff_sum_qr(t, []), atol: 1.0e-2, rtol: 1.0e-2)
      assert_all_close(Nx.add(qr_q_only_grad(t), qr_r_only_grad(t)), qr_both_grad(t))
    end

    test "computes grad for tall tensor with mode: :complete" do
      t = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

      assert_all_close(
        qr_complete_grad(t),
        central_diff_sum_qr(t, mode: :complete),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )

      assert_all_close(
        Nx.add(qr_complete_q_only_grad(t), qr_complete_r_only_grad(t)),
        qr_complete_grad(t)
      )
    end

    test "computes grad for batched wide tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
          [[3.0, 1.0, 2.0], [2.0, 4.0, 1.0]]
        ])

      assert_equal(qr_both_grad(t), Nx.stack([qr_both_grad(t[0]), qr_both_grad(t[1])]))
    end

    test "computes grad for batched complete tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
          [[3.0, 1.0], [2.0, 4.0], [1.0, 2.0]]
        ])

      assert_equal(
        qr_complete_grad(t),
        Nx.stack([qr_complete_grad(t[0]), qr_complete_grad(t[1])])
      )
    end

    defp central_diff_sum_qr(t, opts, eps \\ 1.0e-3) do
      loss = fn x ->
        {q, r} = Nx.LinAlg.qr(x, opts)
        Nx.add(Nx.sum(q), Nx.sum(r))
      end

      {m, n} = Nx.shape(t)

      Nx.tensor(
        for i <- 0..(m - 1) do
          for j <- 0..(n - 1) do
            idx = Nx.tensor([i, j])
            plus = loss.(Nx.indexed_add(t, idx, eps))
            minus = loss.(Nx.indexed_add(t, idx, -eps))
            Nx.to_number(Nx.subtract(plus, minus)) / (2 * eps)
          end
        end
      )
    end
  end

  describe "lu" do
    defn lu_grad(t) do
      grad(t, fn tensor ->
        {p, l, u} = Nx.LinAlg.lu(tensor)

        l
        |> Nx.add(u)
        |> Nx.add(p)
        |> Nx.sum()
      end)
    end

    defn lu_megapower_grad(t) do
      grad(t, fn tensor ->
        {p, l, u} = Nx.LinAlg.lu(Nx.pow(tensor, 2))

        l
        |> Nx.cos()
        |> Nx.add(Nx.sin(u))
        |> Nx.subtract(Nx.exp(p))
        |> Nx.sum()
      end)
    end

    test "computes grad for tensor" do
      assert_all_close(
        lu_grad(Nx.tensor([[1.0, 2.0], [1.0, -1.0]])),
        Nx.tensor([
          [2.0, 0.0],
          [-1.0, 1.0]
        ])
      )
    end

    test "computes lu_megapower_grad for tensor" do
      assert_all_close(
        lu_megapower_grad(Nx.tensor([[1.0, 2.0], [1.0, -1.0]])),
        Nx.tensor([
          [-5.1563935, 1.3453956],
          [6.236998, 1.979985]
        ])
      )
    end

    test "computes lu_megapower_grad for complex tensor" do
      assert_all_close(
        lu_megapower_grad(~MAT[
            1i 2
            1 4i
          ]),
        ~MAT[
          6.1484942i 0.76084137
          5.0678897 6.7508316i
        ]
      )
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0], [1.0, -1.0]],
          [[3.0, 1.0], [2.0, 4.0]]
        ])

      assert_equal(lu_grad(t), Nx.stack([lu_grad(t[0]), lu_grad(t[1])]))
    end

    defn lu_p_only_grad(t) do
      grad(t, fn x ->
        {p, _l, _u} = Nx.LinAlg.lu(x)
        Nx.sum(p)
      end)
    end

    defn lu_l_only_grad(t) do
      grad(t, fn x ->
        {_p, l, _u} = Nx.LinAlg.lu(x)
        Nx.sum(l)
      end)
    end

    defn lu_u_only_grad(t) do
      grad(t, fn x ->
        {_p, _l, u} = Nx.LinAlg.lu(x)
        Nx.sum(u)
      end)
    end

    defn lu_all_grad(t) do
      grad(t, fn x ->
        {p, l, u} = Nx.LinAlg.lu(x)
        Nx.sum(p) + Nx.sum(l) + Nx.sum(u)
      end)
    end

    test "matches finite differences when the permutation is not its own transpose" do
      # The pivot rows (first column 1, 4, 2) give a 3-cycle for P.
      a = Nx.tensor([[1.0, 0.3, 0.1], [4.0, 3.0, 0.4], [2.0, 0.5, 4.0]], type: :f64)

      {p, _l, _u} = Nx.LinAlg.lu(a)
      assert Nx.to_flat_list(p) != Nx.to_flat_list(Nx.transpose(p))

      fun = fn a ->
        {_p, l, u} = Nx.LinAlg.lu(a)
        Nx.concatenate([Nx.flatten(l), Nx.flatten(u)])
      end

      check_grads(fun, [a])
    end

    test "computes the grad when only one output is consumed" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(
        lu_p_only_grad(t) |> Nx.add(lu_l_only_grad(t)) |> Nx.add(lu_u_only_grad(t)),
        lu_all_grad(t)
      )
    end
  end

  describe "svd" do
    defn svd_grad(t) do
      grad(t, fn tensor ->
        {u, s, vt} = Nx.LinAlg.svd(tensor)

        s
        |> Nx.make_diagonal()
        |> Nx.add(u)
        |> Nx.add(vt)
        |> Nx.sum()
      end)
    end

    defn svd_composed_grad(t) do
      grad(t, fn tensor ->
        {u, s, vt} = Nx.LinAlg.svd(tensor)

        s
        |> Nx.make_diagonal()
        |> Nx.exp()
        |> Nx.sum()
        |> Nx.add(Nx.cos(u) |> Nx.sum())
        |> Nx.add(Nx.sin(vt) |> Nx.sum())
      end)
    end

    test "computes grad for tensor" do
      assert_all_close(
        svd_grad(Nx.tensor([[3, 0], [1, 2]])),
        Nx.tensor([
          [1.368404507637024, -0.5419228672981262],
          [-0.2197188436985016, 0.6067624092102051]
        ])
      )
    end

    test "computes the composed grad for tensor" do
      assert_all_close(
        svd_composed_grad(Nx.tensor([[3, 0], [1, 2]])),
        Nx.tensor([
          [22.86724090576172, 3.655829906463623],
          [10.035255432128906, 8.769235610961914]
        ])
      )
    end

    test "computes full-matrices grad for tall tensor" do
      t = Nx.tensor([[3.0, 0.0], [1.0, 2.0], [1.0, 1.0]])

      assert_all_close(
        svd_sum_grad(t),
        central_diff_sum_svd(t, []),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )
    end

    defn svd_sum_grad(t) do
      grad(t, fn tensor ->
        {u, s, vt} = Nx.LinAlg.svd(tensor)
        Nx.sum(u) + Nx.sum(s) + Nx.sum(vt)
      end)
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[3.0, 0.0], [1.0, 2.0]],
          [[4.0, 1.0], [2.0, 3.0]]
        ])

      assert_equal(svd_sum_grad(t), Nx.stack([svd_sum_grad(t[0]), svd_sum_grad(t[1])]))
    end

    defn svd_u_only_grad(t) do
      grad(t, fn x ->
        {u, _s, _vt} = Nx.LinAlg.svd(x)
        Nx.sum(u)
      end)
    end

    defn svd_s_only_grad(t) do
      grad(t, fn x ->
        {_u, s, _vt} = Nx.LinAlg.svd(x)
        Nx.sum(s)
      end)
    end

    defn svd_vt_only_grad(t) do
      grad(t, fn x ->
        {_u, _s, vt} = Nx.LinAlg.svd(x)
        Nx.sum(vt)
      end)
    end

    defn svd_all_outputs_grad(t) do
      grad(t, fn x ->
        {u, s, vt} = Nx.LinAlg.svd(x)
        Nx.sum(u) + Nx.sum(s) + Nx.sum(vt)
      end)
    end

    test "computes the grad when only one output is consumed" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(
        svd_u_only_grad(t) |> Nx.add(svd_s_only_grad(t)) |> Nx.add(svd_vt_only_grad(t)),
        svd_all_outputs_grad(t)
      )
    end

    test "grad of the singular value sum is u . vt" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
      {u, _s, vt} = Nx.LinAlg.svd(t)

      assert_all_close(svd_s_only_grad(t), Nx.dot(u, vt))
    end

    test "grad with only singular values consumed batches elementwise" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
      batched = Nx.stack([t, Nx.multiply(t, 1.5)])

      assert_equal(
        svd_s_only_grad(batched),
        Nx.stack([svd_s_only_grad(t), svd_s_only_grad(Nx.multiply(t, 1.5))])
      )
    end

    test "grad with only singular values consumed works over vectorized axes" do
      t = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
      stacked = Nx.stack([t, Nx.multiply(t, 1.5)])
      vectorized = Nx.vectorize(stacked, :batch)

      assert_equal(
        Nx.devectorize(svd_s_only_grad(vectorized), keep_names: false),
        Nx.stack([svd_s_only_grad(t), svd_s_only_grad(Nx.multiply(t, 1.5))])
      )
    end

    defn svd_composed_s_grad(t, opts \\ []) do
      grad(t, fn x ->
        {_u, s, _vt} = Nx.LinAlg.svd(Nx.multiply(x, 2), opts)
        Nx.sum(Nx.exp(s) + Nx.sin(s))
      end)
    end

    test "grad with only singular values consumed is finite when they are repeated" do
      assert_all_close(svd_s_only_grad(Nx.eye(2)), Nx.eye(2))

      # The gradient of a sum of f(s) is u . diag(f'(s)) . vt
      rotation = Nx.tensor([[0.6, -0.8], [0.8, 0.6]], type: :f64)
      expected = Nx.multiply(rotation, 2 * (:math.exp(2) + :math.cos(2)))
      assert_all_close(svd_composed_s_grad(rotation), expected)

      zeros = Nx.broadcast(Nx.tensor(0.0, type: :f64), {2, 1})
      tall = Nx.concatenate([rotation, Nx.transpose(zeros)])
      tall_expected = Nx.concatenate([expected, Nx.transpose(zeros)])

      for opts <- [[full_matrices?: true], [full_matrices?: false]] do
        assert_all_close(svd_composed_s_grad(tall, opts), tall_expected)

        assert_all_close(
          svd_composed_s_grad(Nx.transpose(tall), opts),
          Nx.transpose(tall_expected)
        )
      end
    end

    test "grad with only singular values consumed handles repeated values in a batch" do
      t = Nx.tensor([[[1.0, 0.0], [0.0, 1.0]], [[3.0, 0.0], [1.0, 2.0]]])
      expected = Nx.stack([svd_composed_s_grad(t[0]), svd_composed_s_grad(t[1])])

      assert_all_close(svd_composed_s_grad(t), expected)

      vectorized = svd_composed_s_grad(Nx.vectorize(t, :batch))
      assert_all_close(Nx.devectorize(vectorized, keep_names: false), expected)
    end

    test "grad of the nuclear norm is finite for repeated and zero singular values" do
      nuclear_grad = &Nx.Defn.grad(&1, fn t -> Nx.LinAlg.norm(t, ord: :nuclear) end)

      assert_all_close(nuclear_grad.(Nx.eye(3)), Nx.eye(3))
      assert_all_close(nuclear_grad.(Nx.broadcast(1.0, {2, 2})), Nx.broadcast(0.5, {2, 2}))
    end

    test "grad through singular vectors is not finite when singular values are repeated" do
      # The gradient of the sum of u . diag(s) . vt is a matrix of ones, which the
      # cotangents of u, s and vt do not determine at the identity.
      grad =
        Nx.Defn.grad(Nx.eye(2), fn t ->
          {u, s, vt} = Nx.LinAlg.svd(t)
          u |> Nx.multiply(s) |> Nx.dot(vt) |> Nx.sum()
        end)

      assert Nx.to_number(Nx.any(Nx.is_nan(grad) |> Nx.logical_or(Nx.is_infinity(grad)))) == 1
    end

    test "grad does not square the singular values" do
      nuclear = &Nx.LinAlg.norm(&1, ord: :nuclear)
      assert_equal(Nx.Defn.grad(Nx.tensor([[300.0]], type: :f16), nuclear), Nx.tensor([[1.0]]))

      # u . diag(s) . vt is the input, so the gradient of its sum is a matrix of ones
      product = fn t ->
        {u, s, vt} = Nx.LinAlg.svd(t)
        u |> Nx.multiply(s) |> Nx.dot(vt) |> Nx.sum()
      end

      # The squares overflow in the first and underflow in the second
      for t <- [
            Nx.tensor([[300.0, 0.0], [0.0, 10.0]], type: :f16),
            Nx.tensor([[3.0e-24, 0.0], [0.0, 1.0e-24]], type: :f32)
          ] do
        assert_all_close(Nx.Defn.grad(t, product), Nx.broadcast(1.0, {2, 2}), atol: 5.0e-3)
      end
    end

    test "grad is finite when the repeated singular values are not in use" do
      rotation = Nx.tensor([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], type: :f64)
      t = Nx.dot(rotation, Nx.multiply(Nx.tensor([3.0, 1.0, 1.0], type: :f64), Nx.eye(3)))

      fun = fn t ->
        {u, s, vt} = Nx.LinAlg.svd(t)
        # The product does not depend on the signs of the vectors
        Nx.outer(u[[.., 0]], vt[0]) |> Nx.multiply(s[0]) |> Nx.sin()
      end

      assert Nx.Testing.check_grads(fun, [t]) == :ok
    end

    defn svd_thin_sum_grad(t) do
      grad(t, fn x ->
        {u, s, vt} = Nx.LinAlg.svd(x, full_matrices?: false)
        Nx.sum(u) + Nx.sum(s) + Nx.sum(vt)
      end)
    end

    test "computes grad for wide tensor" do
      t = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

      assert_all_close(
        svd_thin_sum_grad(t),
        central_diff_sum_svd(t, full_matrices?: false),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )

      assert_all_close(
        svd_sum_grad(t),
        central_diff_sum_svd(t, []),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )

      {u, _s, vt} = Nx.LinAlg.svd(t, full_matrices?: false)
      assert_all_close(svd_s_only_grad(t), Nx.dot(u, vt), atol: 1.0e-3, rtol: 1.0e-3)

      assert_all_close(
        svd_u_only_grad(t) |> Nx.add(svd_s_only_grad(t)) |> Nx.add(svd_vt_only_grad(t)),
        svd_all_outputs_grad(t)
      )
    end

    test "computes grad for batched wide tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
          [[3.0, 1.0, 2.0], [2.0, 4.0, 1.0]]
        ])

      assert_equal(svd_sum_grad(t), Nx.stack([svd_sum_grad(t[0]), svd_sum_grad(t[1])]))
    end

    defp central_diff_sum_svd(t, opts, eps \\ 1.0e-3) do
      loss = fn x ->
        {u, s, vt} = Nx.LinAlg.svd(x, opts)
        Nx.add(Nx.sum(u), Nx.add(Nx.sum(s), Nx.sum(vt)))
      end

      {m, n} = Nx.shape(t)

      Nx.tensor(
        for i <- 0..(m - 1) do
          for j <- 0..(n - 1) do
            idx = Nx.tensor([i, j])
            plus = loss.(Nx.indexed_add(t, idx, eps))
            minus = loss.(Nx.indexed_add(t, idx, -eps))
            Nx.to_number(Nx.subtract(plus, minus)) / (2 * eps)
          end
        end
      )
    end
  end

  describe "invert" do
    defn invert_grad(t) do
      grad(t, fn tensor ->
        tensor
        |> Nx.LinAlg.invert()
        |> Nx.sum()
      end)
    end

    defn invert_abs_grad(t) do
      grad(t, fn tensor ->
        tensor
        |> Nx.LinAlg.invert()
        |> Nx.abs()
        |> Nx.sum()
      end)
    end

    defn composed_invert_grad(t) do
      grad(t, fn tensor ->
        tensor
        |> Nx.exp()
        |> Nx.sin()
        |> Nx.LinAlg.invert()
        |> Nx.cos()
        |> Nx.log()
        |> Nx.sum()
      end)
    end

    test "computes grad for tensor" do
      assert_all_close(
        invert_grad(Nx.tensor([[1.0, 2.0, 3.0], [0, 4, 5], [0, 0, -6]])),
        Nx.tensor([
          [-0.5833, -0.4583, 0.1667],
          [0.14583, 0.1146, -0.0417],
          [-0.0729, -0.0573, 0.0208]
        ])
      )
    end

    test "computes grad for complex tensor" do
      assert_all_close(
        invert_grad(~MAT[
          1i 1i
          0 1
        ]),
        ~MAT[
          1+i -1i
          0 0
        ]
      )
    end

    test "computes composed function grad for tensor" do
      assert_all_close(
        composed_invert_grad(Nx.tensor([[1.0, 2.0, 3.0], [0, 4, 5], [0, 0, -6]])),
        Nx.tensor([
          [-8.2713, -21.8449, 72.5134],
          [0.9508, 69.7985, -524.3346],
          [-1.2254, 3.1769, -0.0230]
        ])
      )
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, -6.0]],
          [[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]]
        ])

      assert_equal(invert_grad(t), Nx.stack([invert_grad(t[0]), invert_grad(t[1])]))
    end
  end

  describe "determinant" do
    defn determinant_grad(t) do
      grad(t, fn tensor ->
        tensor
        |> Nx.LinAlg.determinant()
        |> Nx.sum()
      end)
    end

    test "computes grad for batched tensor" do
      t =
        Nx.tensor([
          [
            [5.0, 1.0, 2.0, 3.0],
            [4.0, 10.0, 6.0, 7.0],
            [8.0, 9.0, 15.0, 11.0],
            [12.0, 13.0, 14.0, 20.0]
          ],
          [
            [2.0, 0.0, 1.0, 0.0],
            [1.0, 3.0, 0.0, 1.0],
            [0.0, 1.0, 4.0, 0.0],
            [1.0, 0.0, 0.0, 5.0]
          ]
        ])

      assert_equal(
        determinant_grad(t),
        Nx.stack([determinant_grad(t[0]), determinant_grad(t[1])])
      )
    end
  end

  describe "squeeze" do
    defn grad_sum_squeeze_broadcast(t),
      do: grad(t, &Nx.sum(Nx.squeeze(Nx.broadcast(&1, {3, 2, 2}))))

    test "computes gradient" do
      assert grad_sum_squeeze_broadcast(Nx.iota({3, 2, 2})) == Nx.broadcast(1.0, {3, 2, 2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1, 2, 2})) == Nx.broadcast(3.0, {1, 2, 2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1, 1, 2})) == Nx.broadcast(6.0, {1, 1, 2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1, 1, 1})) == Nx.broadcast(12.0, {1, 1, 1})

      assert grad_sum_squeeze_broadcast(Nx.iota({2, 2})) == Nx.broadcast(3.0, {2, 2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1, 2})) == Nx.broadcast(6.0, {1, 2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1, 1})) == Nx.broadcast(12.0, {1, 1})

      assert grad_sum_squeeze_broadcast(Nx.iota({2})) == Nx.broadcast(6.0, {2})
      assert grad_sum_squeeze_broadcast(Nx.iota({1})) == Nx.broadcast(12.0, {1})
      assert grad_sum_squeeze_broadcast(Nx.iota({})) == Nx.broadcast(12.0, {})
    end

    test "computes gradient for complex" do
      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({3, 2, 2}))) ==
               Nx.broadcast(Complex.new(1.0), {3, 2, 2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1, 2, 2}))) ==
               Nx.broadcast(Complex.new(3.0), {1, 2, 2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1, 1, 2}))) ==
               Nx.broadcast(Complex.new(6.0), {1, 1, 2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1, 1, 1}))) ==
               Nx.broadcast(Complex.new(12.0), {1, 1, 1})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({2, 2}))) ==
               Nx.broadcast(Complex.new(3.0), {2, 2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1, 2}))) ==
               Nx.broadcast(Complex.new(6.0), {1, 2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1, 1}))) ==
               Nx.broadcast(Complex.new(12.0), {1, 1})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({2}))) ==
               Nx.broadcast(Complex.new(6.0), {2})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({1}))) ==
               Nx.broadcast(Complex.new(12.0), {1})

      assert grad_sum_squeeze_broadcast(Nx.multiply(Nx.Constants.i(), Nx.iota({}))) ==
               Nx.broadcast(Complex.new(12.0), {})
    end
  end

  describe "pad" do
    defn grad_sum_pad(t), do: grad(t, &Nx.sum(Nx.pad(&1, 2.0, [{-1, 1, 0}, {1, 1, 0}])))
    defn grad_interior_pad(t), do: grad(t, &Nx.sum(Nx.pad(&1, 2.0, [{0, 0, 1}, {0, 0, 1}])))
    defn grad_lots_of_pad(t), do: grad(t, &Nx.sum(Nx.pad(&1, 2.0, [{-2, 1, 4}, {1, 3, 2}])))

    defn grad_pad_fun(t),
      do: grad(t, &Nx.mean(Nx.pad(&1, Nx.mean(Nx.cos(&1)), [{-2, 1, 4}, {1, 3, 2}])))

    test "computes gradient" do
      assert grad_sum_pad(Nx.tensor([[1.0, 2.0], [1.0, 2.0]])) ==
               Nx.tensor([[0.0, 0.0], [1.0, 1.0]])
    end

    test "computes gradient with interior pad" do
      assert grad_interior_pad(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    end

    test "computes gradient with diverse pad" do
      assert grad_lots_of_pad(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    end

    test "computes with pad value from tensor" do
      assert grad_pad_fun(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([
                 [-0.13259540498256683, -0.14328321814537048, -0.022237088531255722],
                 [0.13743554055690765, 0.16928502917289734, 0.062210917472839355]
               ])
    end

    test "works on complex" do
      lhs =
        [[1.0, 2.0], [1.0, 2.0]]
        |> Nx.tensor(type: {:c, 64})
        |> Nx.multiply(Nx.Constants.i())
        |> grad_sum_pad

      rhs = Nx.tensor([[0.0, 0.0], [1.0, 1.0]], type: {:c, 64})

      assert lhs == rhs
    end
  end

  describe "slice" do
    defn grad_mean_slice(t), do: grad(t, &Nx.mean(Nx.slice(&1, [0, 1], [1, 2], strides: [1, 2])))

    defn grad_mean_dynamic_slice(t),
      do: grad(t, &Nx.mean(Nx.slice(&1, [Nx.tensor(0), Nx.tensor(1)], [1, 2], strides: [1, 2])))

    defn grad_sum_slice(t), do: grad(t, &Nx.sum(Nx.slice(&1, [1, 0], [1, 2], strides: [1, 1])))

    defn grad_sum_dynamic_slice(t),
      do: grad(t, &Nx.sum(Nx.slice(&1, [Nx.tensor(1), Nx.tensor(0)], [1, 2], strides: [1, 1])))

    defn grad_sum_pad_slice(t) do
      grad(
        t,
        fn t ->
          Nx.slice(t, [1, 0], [1, 2], strides: [1, 1])
          |> Nx.pad(Nx.mean(Nx.sin(t)), [{2, 1, 2}, {-1, 2, 0}])
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_pad_dynamic_slice(t) do
      grad(
        t,
        fn t ->
          Nx.slice(t, [Nx.tensor(1), Nx.tensor(0)], [1, 2], strides: [1, 1])
          |> Nx.pad(Nx.mean(Nx.sin(t)), [{2, 1, 2}, {-1, 2, 0}])
          |> Nx.sum()
        end
      )
    end

    test "computes gradient" do
      assert grad_mean_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

      assert grad_mean_dynamic_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

      assert grad_sum_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])

      assert grad_sum_slice(
               Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
               |> Nx.multiply(Nx.Constants.i())
             ) ==
               Nx.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], type: {:c, 64})

      assert grad_sum_dynamic_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])

      lhs = grad_sum_pad_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

      rhs =
        Nx.tensor([
          [0.9905542274249228, -0.7629358670030943, -1.8149862437674833],
          [-1.1983466382499552, 1.520047340015915, 1.7603121921923377]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_sum_pad_dynamic_slice(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

      assert_all_close(lhs, rhs)
    end

    defn grad_of_index(t, index), do: grad(index, &Nx.mean(Nx.slice(t, [&1], [2])))

    test "computes gradient of index" do
      assert grad_of_index(
               Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
               Nx.reduce_max(Nx.tensor([-1, 0, 1]))
             ) == Nx.tensor(0.0)
    end
  end

  describe "put_slice" do
    defn grad_mean_put_slice_operand(t1, t2), do: grad(t1, &Nx.mean(Nx.put_slice(&1, [0, 1], t2)))
    defn grad_mean_put_slice_update(t1, t2), do: grad(t2, &Nx.mean(Nx.put_slice(t1, [0, 1], &1)))

    defn grad_sum_pad_put_slice_cos_operand(t1, t2) do
      grad(t1, fn t ->
        t
        |> Nx.cos()
        |> Nx.put_slice([1, 2], Nx.sin(t2))
        |> Nx.pad(Nx.mean(Nx.sin(t)), [{2, 1, 2}, {-1, 2, 0}])
        |> Nx.sum()
      end)
    end

    defn grad_sum_pad_put_slice_sin_update(t1, t2) do
      grad(t2, fn t ->
        t1
        |> Nx.cos()
        |> Nx.put_slice([1, 2], Nx.sin(t))
        |> Nx.pad(Nx.mean(Nx.sin(t1)), [{2, 1, 2}, {-1, 2, 0}])
        |> Nx.sum()
      end)
    end

    test "computes gradient of operand" do
      lhs =
        grad_mean_put_slice_operand(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          Nx.tensor([[10.0, 11.0]])
        )

      rhs = Nx.tensor([[0.16666667, 0.0, 0.0], [0.16666667, 0.16666667, 0.16666667]])

      assert_all_close(lhs, rhs)

      lhs =
        grad_sum_pad_put_slice_cos_operand(
          Nx.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 5.0, 6.0, 7.0], [7.0, 8.0, 9.0, 10.0]]),
          Nx.tensor([[10.0, 11.0], [12.0, 13.0]])
        )

      rhs =
        Nx.tensor([
          [1.84603288, -2.33113245, -3.52359437, -1.47647988],
          [-2.23328237, 1.92810341, 3.28058181, 2.5758327],
          [2.5758327, -1.48648336, -3.11302839, -2.86682772]
        ])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient of update" do
      lhs =
        grad_mean_put_slice_update(
          Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          Nx.tensor([[10.0, 11.0]])
        )

      rhs = Nx.tensor([[0.16666667, 0.16666667]])

      assert_all_close(lhs, rhs)

      lhs =
        grad_sum_pad_put_slice_sin_update(
          Nx.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 5.0, 6.0, 7.0], [7.0, 8.0, 9.0, 10.0]]),
          Nx.tensor([[10.0, 11.0], [12.0, 13.0]])
        )

      rhs = Nx.tensor([[-0.83907153, 0.0044257], [0.84385396, 0.90744678]])

      assert_all_close(lhs, rhs)
    end

    test "works on complex" do
      t1 =
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        |> Nx.tensor(type: {:c, 64})
        |> Nx.multiply(Nx.Constants.i())

      t2 =
        [[10.0, 11.0]]
        |> Nx.tensor(type: {:c, 64})
        |> Nx.multiply(Nx.Constants.i())

      lhs = grad_mean_put_slice_operand(t1, t2)
      rhs = Nx.tensor([[0.16666667, 0.0, 0.0], [0.16666667, 0.16666667, 0.16666667]])

      assert_all_close(lhs, rhs)

      lhs = grad_mean_put_slice_update(t1, t2)
      rhs = Nx.tensor([[0.16666667, 0.16666667]])

      assert_all_close(lhs, rhs)
    end
  end

  describe "reverse" do
    defn grad_sum_reverse_exp(t), do: grad(t, &Nx.sum(Nx.reverse(Nx.exp(&1))))
    defn grad_sum_exp_reverse(t), do: grad(t, &Nx.sum(Nx.exp(Nx.reverse(&1))))

    test "computes gradient" do
      assert grad_sum_exp_reverse(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([
                 [2.718281828459045, 7.38905609893065, 20.085536923187668],
                 [54.598150033144236, 148.4131591025766, 403.4287934927351]
               ])

      assert_all_close(grad_sum_exp_reverse(~VEC[1 -2i 3]), ~VEC[2.7182 -0.4161-0.9092i 20.0855])

      assert grad_sum_reverse_exp(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([
                 [2.718281828459045, 7.38905609893065, 20.085536923187668],
                 [54.598150033144236, 148.4131591025766, 403.4287934927351]
               ])
    end
  end

  describe "abs" do
    defn abs_scalar(t), do: Nx.abs(t)
    defn grad_abs_scalar(t), do: grad(t, &Nx.abs(&1))
    defn grad_abs_squared(t), do: grad(t, &(&1 |> Nx.abs() |> Nx.pow(2)))
    defn grad_abs(t), do: grad(t, &Nx.sum(Nx.abs(&1)))
    defn grad_cos_abs_sin(t), do: grad(t, &Nx.sum(Nx.cos(Nx.abs(Nx.sin(&1)))))

    test "computes gradient with scalars" do
      for _ <- @iters do
        check_grads!(
          &abs_scalar/1,
          &grad_abs_scalar/1,
          random_uniform(0.0, 1000.0, type: {:f, 64})
        )
      end
    end

    test "computes gradient with tensors" do
      assert grad_abs(Nx.tensor([[1.0, 2.0], [3.0, 4.0]])) == Nx.tensor([[1.0, 1.0], [1.0, 1.0]])

      assert grad_abs(Nx.tensor([[-1.0, 2.0], [-3.0, 4.0]])) ==
               Nx.tensor([[-1.0, 1.0], [-1.0, 1.0]])
    end

    test "works with complex" do
      assert_all_close(grad_abs(~VEC[0 1i 2]), ~VEC[0 -1i 1])

      # Ensure our definition is in accordance with the definition
      # for abs_squared at the JuliaDiff reference: grad(sum(abs(t))) = 2conj(t)
      assert_all_close(grad_abs_squared(~VEC[0 1 2]), ~VEC[0 2 4])
      assert_all_close(grad_abs_squared(~VEC[0 1i 2 -3i]), ~VEC[0 -2i 4 6i])

      t = ~VEC[0 1+i 2+2i 3+3i]

      assert_all_close(
        grad_abs(t),
        ~VEC[0 0.7071-0.7071i 0.7071-0.7071i 0.7071-0.7071i]
      )

      assert_all_close(
        grad_cos_abs_sin(t),
        ~VEC[0 -0.3120795+1.2447729i -0.05693477-2.053038i  -0.00780554-5.6348686i]
      )
    end
  end

  describe "max" do
    defn grad_max(t), do: grad(t, &Nx.sum(Nx.max(Nx.pow(&1, 2), Nx.pow(&1, 3))))

    test "computes gradient with tensors" do
      assert grad_max(Nx.tensor([[1.0], [2.0], [3.0]])) == Nx.tensor([[2.5], [12.0], [27.0]])

      assert grad_max(Nx.tensor([[1.25, 2.5, 2.75], [1.0, 4.0, 6.0], [2.0, 3.0, 2.0]])) ==
               Nx.tensor([[4.6875, 18.75, 22.6875], [2.5, 48.0, 108.0], [12.0, 27.0, 12.0]])
    end
  end

  describe "min" do
    defn grad_min(t), do: grad(t, &Nx.sum(Nx.min(Nx.pow(&1, 2), Nx.pow(&1, 3))))

    test "computes gradient with tensors" do
      assert grad_min(Nx.tensor([[1.0], [2.0], [3.0]])) == Nx.tensor([[2.5], [4.0], [6.0]])

      assert grad_min(Nx.tensor([[1.25, 2.5, 2.75], [1.0, 4.0, 6.0], [2.0, 3.0, 2.0]])) ==
               Nx.tensor([[2.5, 5.0, 5.5], [2.5, 8.0, 12.0], [4.0, 6.0, 4.0]])
    end
  end

  describe "select rule" do
    defn grad_sum_select(t),
      do: grad(t, &Nx.sum(Nx.select(Nx.greater(&1, 0.0), Nx.exp(&1), Nx.cos(&1))))

    defn grad_sum_select_2by2(t),
      do:
        grad(
          t,
          &Nx.sum(Nx.select(Nx.tensor([[1, 1], [1, 0]], type: {:u, 8}), Nx.exp(&1), Nx.cos(&1)))
        )

    defn grad_max_select(t),
      do: grad(t, &Nx.reduce_max(Nx.select(Nx.greater(&1, 0.0), Nx.exp(&1), Nx.cos(&1))))

    defn grad_sum_select_sum(t),
      do:
        grad(
          t,
          &Nx.sum(Nx.select(Nx.greater(Nx.sum(&1, axes: [0]), 0.0), Nx.sum(&1, axes: [0]), 0.0))
        )

    defn leaky_relu(t), do: Nx.select(t > 0, t, t * 0.1)
    defn grad_nested_select(t), do: grad(t, &Nx.sum(leaky_relu(leaky_relu(&1))))

    # pred is not part of grad
    defn grad_pred_select(t), do: grad(t, &Nx.sum(Nx.select(&1 * &1, 1.0, -1.0)))

    test "computes gradient with sum+select" do
      lhs = grad_sum_select(Nx.tensor([[-2.0, 1.0, 0.0, 3.0, -3.0], [1.0, 2.0, 0.0, 5.0, -1.0]]))

      rhs =
        Nx.tensor([
          [
            0.9092974268256817,
            2.718281828459045,
            0.0,
            20.085536923187668,
            0.1411200080598672
          ],
          [2.718281828459045, 7.38905609893065, 0.0, 148.4131591025766, 0.8414709848078965]
        ])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient with sum+select for complex tensor" do
      lhs = grad_sum_select_2by2(~MAT[
          1+i 2+i
          3+i -1-4i
        ])

      rhs = ~MAT[
        1.4686+2.2873i 3.9923+6.2176i
        10.8522+16.9013i 22.9790+14.7448i
      ]

      assert_all_close(lhs, rhs)
    end

    test "computes the gradient with max+select" do
      lhs = grad_max_select(Nx.tensor([[-2.0, 1.0, 0.0, 3.0, -3.0], [1.0, 2.0, 0.0, 5.0, -1.0]]))
      rhs = Nx.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 148.4131591025766, 0.0]])

      assert_all_close(lhs, rhs)
    end

    test "computes the gradient with sum+select+sum" do
      lhs =
        grad_sum_select_sum(Nx.tensor([[-2.0, 1.0, 0.0, 3.0, -3.0], [1.0, 2.0, 0.0, 5.0, -1.0]]))

      rhs = Nx.tensor([[0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0]])

      assert_all_close(lhs, rhs)
    end

    test "computes the gradient with sum+select+select" do
      lhs = grad_nested_select(Nx.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]))
      rhs = Nx.tensor([0.01, 0.01, 0.01, 1.0, 1.0])
      assert_all_close(lhs, rhs)
    end

    test "is zero when part of pred only" do
      assert grad_pred_select(Nx.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])) ==
               Nx.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
    end
  end

  describe "as_type/bitcast" do
    defn grad_as_type(t), do: grad(t, &Nx.sum(Nx.as_type(&1, {:f, 32})))
    defn grad_as_type_complex(t), do: grad(t, &Nx.sum(Nx.as_type(&1, {:c, 64})))
    defn grad_bitcast(t), do: grad(t, &Nx.sum(Nx.bitcast(&1, {:f, 32})))

    defn grad_as_type_downcast(t), do: grad(t, &Nx.sum(Nx.cos(Nx.as_type(&1, {:f, 32}))))

    test "as_type takes the real part when downcasting complex" do
      # Note that, due to the way the grad_as_type_downcast defn is defined,
      # the expected grad is the same as the grad for:
      # Nx.sum(Nx.cos(~VEC[1 2 3])), which is -sin(~VEC[1 2 3])
      t = ~VEC[1+i 2+i 3+i]
      grad = grad_as_type_downcast(t)

      assert grad == grad_as_type_downcast(~VEC[1 2 3])
      assert grad == Nx.negate(Nx.sin(Nx.real(t)))
    end

    test "as_type passes through for non-downcasting calls" do
      assert grad_as_type(Nx.tensor([1, 2, 3])) == Nx.tensor([1.0, 1.0, 1.0])
      assert grad_as_type_complex(~VEC[1+i 2+i 3+i]) == ~VEC[1 1 1]c64
    end

    test "bitcast passes through" do
      assert grad_bitcast(Nx.tensor([1, 2, 3], type: {:s, 32})) == Nx.tensor([1.0, 1.0, 1.0])
    end
  end

  describe "if" do
    defn conditional_vector_power(input) do
      if Nx.sum(input) > 0, do: input * input, else: input * input * input
    end

    defn conditional_vector_loss(input), do: Nx.sum(conditional_vector_power(input))

    defn scaled_conditional_vector_loss(input, scale) do
      Nx.sum(conditional_vector_power(input) * scale)
    end

    defn fourth_power_vector_loss(input), do: Nx.sum(input * input * input * input)

    test "conditional gradient keeps a tensor dimension equal to the batch size" do
      input = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:batch)
      gradient = grad(&conditional_vector_loss/1).(input)

      assert gradient.shape == input.shape
      assert gradient.vectorized_axes == input.vectorized_axes
      assert_equal(gradient, Nx.tensor([[2.0, 4.0], [3.0, 12.0]]) |> Nx.vectorize(:batch))
    end

    test "second-order conditional gradient keeps a tensor dimension equal to the batch size" do
      input = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:batch)

      second_derivative =
        grad(fn argument -> Nx.sum(grad(&conditional_vector_loss/1).(argument)) end)

      gradient = second_derivative.(input)
      assert gradient.shape == input.shape
      assert gradient.vectorized_axes == input.vectorized_axes
      assert_equal(gradient, Nx.tensor([[2.0, 2.0], [-6.0, -12.0]]) |> Nx.vectorize(:batch))
    end

    test "conditional gradients work when tensor and batch dimensions differ" do
      input = Nx.tensor([[1.0, 2.0], [-1.0, -2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
      first_derivative = grad(&conditional_vector_loss/1)
      second_derivative = grad(fn argument -> Nx.sum(first_derivative.(argument)) end)

      assert_equal(
        first_derivative.(input),
        Nx.tensor([[2.0, 4.0], [3.0, 12.0], [6.0, 8.0]]) |> Nx.vectorize(:batch)
      )

      assert_equal(
        second_derivative.(input),
        Nx.tensor([[2.0, 2.0], [-6.0, -12.0], [2.0, 2.0]]) |> Nx.vectorize(:batch)
      )
    end

    test "conditional gradients keep tensor dimensions matching multiple vectorized axes" do
      input =
        Nx.iota({2, 3, 2, 3}, type: :f32)
        |> Nx.add(1)
        |> Nx.multiply(Nx.reshape(Nx.tensor([1.0, -1.0]), {2, 1, 1, 1}))
        |> Nx.vectorize(group: 2, batch: 3)

      positive = Nx.greater(Nx.sum(input), 0)
      first_derivative = grad(&conditional_vector_loss/1)
      second_derivative = grad(fn argument -> Nx.sum(first_derivative.(argument)) end)

      assert_equal(
        first_derivative.(input),
        Nx.select(positive, Nx.multiply(2, input), Nx.multiply(3, Nx.pow(input, 2)))
      )

      assert_equal(second_derivative.(input), Nx.select(positive, 2, Nx.multiply(6, input)))
    end

    test "conditional gradients preserve tensor dimensions with mixed vectorized inputs" do
      input =
        Nx.iota({2, 2, 3}, type: :f32)
        |> Nx.add(1)
        |> Nx.multiply(Nx.reshape(Nx.tensor([1.0, -1.0]), {2, 1, 1}))
        |> Nx.vectorize(:batch)

      scale = Nx.tensor([2.0, 3.0, 4.0]) |> Nx.vectorize(:sample)

      {input_gradient, scale_gradient} =
        grad({input, scale}, fn {argument, factor} ->
          scaled_conditional_vector_loss(argument, factor)
        end)

      positive = Nx.greater(Nx.sum(input), 0)

      # Each gradient keeps its own vectorized axis and sums over the other one.
      scale_total = scale |> Nx.devectorize(keep_names: false) |> Nx.sum()

      expected_input =
        Nx.multiply(
          Nx.select(positive, Nx.multiply(2, input), Nx.multiply(3, Nx.pow(input, 2))),
          scale_total
        )

      expected_scale =
        Nx.select(positive, Nx.pow(input, 2), Nx.pow(input, 3))
        |> Nx.sum()
        |> Nx.devectorize(keep_names: false)
        |> Nx.sum()
        |> Nx.broadcast({3})
        |> Nx.vectorize(:sample)

      assert_equal(input_gradient, expected_input)
      assert_equal(scale_gradient, expected_scale)
    end

    test "conditional gradients work for vectorized scalar entries" do
      input = Nx.tensor([1.0, -2.0]) |> Nx.vectorize(:batch)
      first_derivative = grad(&conditional_vector_loss/1)
      second_derivative = grad(fn argument -> Nx.sum(first_derivative.(argument)) end)

      assert_equal(first_derivative.(input), Nx.tensor([2.0, 12.0]) |> Nx.vectorize(:batch))
      assert_equal(second_derivative.(input), Nx.tensor([2.0, -12.0]) |> Nx.vectorize(:batch))
    end

    test "nonconditional gradients keep tensor dimensions equal to the batch size" do
      input = Nx.tensor([[1.0, 2.0], [-1.0, -2.0]]) |> Nx.vectorize(:batch)
      first_derivative = grad(&fourth_power_vector_loss/1)
      second_derivative = grad(fn argument -> Nx.sum(first_derivative.(argument)) end)

      assert_equal(
        first_derivative.(input),
        Nx.tensor([[4.0, 32.0], [-4.0, -32.0]]) |> Nx.vectorize(:batch)
      )

      assert_equal(
        second_derivative.(input),
        Nx.tensor([[12.0, 48.0], [12.0, 48.0]]) |> Nx.vectorize(:batch)
      )
    end

    defn conditional_power(input) do
      if input > 0, do: input * input, else: input * input * input
    end

    defn squared_conditional(input) do
      value = conditional_power(input)
      value * value
    end

    defn squared_conditional_with_sibling(input) do
      squared_conditional(input) + input * input
    end

    defn sibling_conditionals(input) do
      first = conditional_power(input)
      second = if input > 0, do: input * input * input, else: input * input
      first + second
    end

    defn squared_conditional_of_square(input) do
      squared_conditional(input * input)
    end

    test "first-order gradient of a squared conditional" do
      assert_equal(grad(&squared_conditional/1).(Nx.tensor(2.0)), Nx.tensor(32.0))
      assert_equal(grad(&squared_conditional/1).(Nx.tensor(-2.0)), Nx.tensor(-192.0))
    end

    test "second-order gradient of a conditional without downstream nonlinear operations" do
      second_derivative = grad(grad(&conditional_power/1))
      assert_equal(second_derivative.(Nx.tensor(2.0)), Nx.tensor(2.0))
      assert_equal(second_derivative.(Nx.tensor(-2.0)), Nx.tensor(-12.0))
    end

    for {input, expected} <- [{2.0, 48.0}, {-2.0, 480.0}] do
      test "second-order gradient of a squared conditional at #{input}" do
        # The branches are x^4 and x^6, with second derivatives 12*x^2 and 30*x^4.
        second_derivative = grad(grad(&squared_conditional/1))
        assert_equal(second_derivative.(Nx.tensor(unquote(input))), Nx.tensor(unquote(expected)))
      end
    end

    test "second-order gradient includes the path outside the conditional once" do
      second_derivative = grad(grad(&squared_conditional_with_sibling/1))
      assert_equal(second_derivative.(Nx.tensor(2.0)), Nx.tensor(50.0))
      assert_equal(second_derivative.(Nx.tensor(-2.0)), Nx.tensor(482.0))
    end

    test "sibling conditionals accumulate independent gradient contributions" do
      first_derivative = grad(&sibling_conditionals/1)
      second_derivative = grad(first_derivative)

      assert_equal(first_derivative.(Nx.tensor(2.0)), Nx.tensor(16.0))
      assert_equal(first_derivative.(Nx.tensor(-2.0)), Nx.tensor(8.0))
      assert_equal(second_derivative.(Nx.tensor(2.0)), Nx.tensor(14.0))
      assert_equal(second_derivative.(Nx.tensor(-2.0)), Nx.tensor(-10.0))
    end

    test "second-order gradient through a nonlinear conditional input" do
      # Both inputs select x^8, whose second derivative is 56*x^6.
      second_derivative = grad(grad(&squared_conditional_of_square/1))
      assert_equal(second_derivative.(Nx.tensor(2.0)), Nx.tensor(3584.0))
      assert_equal(second_derivative.(Nx.tensor(-2.0)), Nx.tensor(3584.0))
    end

    defn nonlinear_conditional(input) do
      value =
        if input > 0 do
          Nx.sin(input) * Nx.sin(input)
        else
          Nx.cos(input) * Nx.cos(input) * Nx.cos(input)
        end

      Nx.sin(value)
    end

    defn sin_of_sin_squared(input), do: Nx.sin(Nx.sin(input) * Nx.sin(input))

    defn sin_of_cos_cubed(input) do
      Nx.sin(Nx.cos(input) * Nx.cos(input) * Nx.cos(input))
    end

    defn sign_flipping_conditional(input) do
      if input > 0, do: -(input * input * input), else: input * input
    end

    defn composed_sign_flipping_conditional(input) do
      Nx.sin(sign_flipping_conditional(sign_flipping_conditional(input)))
    end

    defn sin_of_sixth_power(input) do
      Nx.sin(input * input * input * input * input * input)
    end

    defn sin_of_negated_sixth_power(input) do
      Nx.sin(-(input * input * input * input * input * input))
    end

    defn two_input_nonlinear_conditional(selector, input) do
      value =
        if selector > 0 do
          Nx.sin(input) * Nx.cos(selector)
        else
          Nx.cos(input) * Nx.sin(selector)
        end

      Nx.sin(value) + selector * input
    end

    defn two_input_positive_branch(selector, input) do
      Nx.sin(Nx.sin(input) * Nx.cos(selector)) + selector * input
    end

    defn two_input_negative_branch(selector, input) do
      Nx.sin(Nx.cos(input) * Nx.sin(selector)) + selector * input
    end

    test "gradients through nonlinear operations inside and outside the conditional" do
      for {input, reference} <- [
            {Nx.tensor(2.0), &sin_of_sin_squared/1},
            {Nx.tensor(-2.0), &sin_of_cos_cubed/1}
          ] do
        assert_all_close(grad(&nonlinear_conditional/1).(input), grad(reference).(input))

        assert_all_close(
          grad(grad(&nonlinear_conditional/1)).(input),
          grad(grad(reference)).(input)
        )
      end
    end

    test "gradients through a composed conditional whose branches swap" do
      # The inner call maps positive inputs to negative values and negative inputs
      # to positive values, so the outer call always takes the other branch.
      for {input, reference} <- [
            {Nx.tensor(2.0), &sin_of_sixth_power/1},
            {Nx.tensor(-2.0), &sin_of_negated_sixth_power/1}
          ] do
        assert_all_close(
          grad(&composed_sign_flipping_conditional/1).(input),
          grad(reference).(input)
        )

        assert_all_close(
          grad(grad(&composed_sign_flipping_conditional/1)).(input),
          grad(grad(reference)).(input)
        )
      end
    end

    defn two_input_gradient_sum(selector, input, function) do
      {selector_grad, input_grad} = grad({selector, input}, fn {s, i} -> function.(s, i) end)
      selector_grad + input_grad
    end

    test "gradients with respect to both inputs of a nonlinear conditional" do
      for {selector, reference} <- [
            {Nx.tensor(0.5), &two_input_positive_branch/2},
            {Nx.tensor(-0.5), &two_input_negative_branch/2}
          ] do
        input = Nx.tensor(1.5)

        {selector_grad, input_grad} =
          grad({selector, input}, fn {s, i} -> two_input_nonlinear_conditional(s, i) end)

        {expected_selector_grad, expected_input_grad} =
          grad({selector, input}, fn {s, i} -> reference.(s, i) end)

        assert_all_close(selector_grad, expected_selector_grad)
        assert_all_close(input_grad, expected_input_grad)

        {selector_second, input_second} =
          grad({selector, input}, fn {s, i} ->
            two_input_gradient_sum(s, i, &two_input_nonlinear_conditional/2)
          end)

        {expected_selector_second, expected_input_second} =
          grad({selector, input}, fn {s, i} -> two_input_gradient_sum(s, i, reference) end)

        assert_all_close(selector_second, expected_selector_second)
        assert_all_close(input_second, expected_input_second)
      end
    end

    defn three_way_conditional(input) do
      value =
        cond do
          input > 1 -> Nx.sin(input) * Nx.sin(input)
          input > -1 -> -(input * input * input)
          true -> Nx.cos(input) * Nx.cos(input) * Nx.cos(input)
        end

      Nx.sin(value)
    end

    defn sin_of_negated_cube(input), do: Nx.sin(-(input * input * input))

    test "gradients through a conditional with three clauses" do
      for {input, reference} <- [
            {Nx.tensor(2.0), &sin_of_sin_squared/1},
            {Nx.tensor(0.5), &sin_of_negated_cube/1},
            {Nx.tensor(-2.0), &sin_of_cos_cubed/1}
          ] do
        assert_all_close(grad(&three_way_conditional/1).(input), grad(reference).(input))

        assert_all_close(
          grad(grad(&three_way_conditional/1)).(input),
          grad(grad(reference)).(input)
        )
      end
    end

    defn grad_if(t), do: grad(t, fn t -> if(t + 1, do: Nx.pow(t, 2), else: Nx.pow(t, 3)) end)

    defn grad_sum_if(t) do
      grad(t, fn t -> Nx.sum(if(Nx.all(t), do: Nx.pow(t, 2), else: Nx.pow(t, 3))) end)
    end

    defn grad_if_sum(t) do
      grad(t, fn t -> if(Nx.all(t), do: Nx.sum(Nx.pow(t, 2)), else: Nx.sum(Nx.pow(t, 3))) end)
    end

    defn grad_if_tuple(t) do
      grad(t, fn t ->
        {{a, b}, c} =
          if t > 0 do
            {{Nx.pow(t, 2), Nx.pow(t, 3)}, Nx.pow(t, 4)}
          else
            {{Nx.pow(t, 4), Nx.pow(t, 3)}, Nx.pow(t, 2)}
          end

        d = if t > 0, do: 123, else: 456

        a * b + c - d
      end)
    end

    test "computes gradient" do
      assert grad_if(Nx.tensor(1)) == Nx.tensor(2.0)
      assert grad_if(Nx.tensor(-1)) == Nx.tensor(3.0)
    end

    test "computes gradient with sum" do
      assert grad_sum_if(Nx.tensor([1, 2, 3])) == Nx.tensor([2.0, 4.0, 6.0])
      assert grad_sum_if(Nx.tensor([-1, 0, 1])) == Nx.tensor([3.0, 0.0, 3.0])

      assert grad_if_sum(Nx.tensor([1, 2, 3])) == Nx.tensor([2.0, 4.0, 6.0])
      assert grad_if_sum(Nx.tensor([-1, 0, 1])) == Nx.tensor([3.0, 0.0, 3.0])
    end

    test "computes gradient with tuple" do
      assert grad_if_tuple(Nx.tensor(1)) == Nx.tensor(9.0)
      assert grad_if_tuple(Nx.tensor(2)) == Nx.tensor(112.0)
      assert grad_if_tuple(Nx.tensor(-1)) == Nx.tensor(5.0)
      assert grad_if_tuple(Nx.tensor(-2)) == Nx.tensor(444.0)
    end

    defn if_tuple_pair(x) do
      r = {Nx.multiply(x, 2.0), Nx.multiply(x, 3.0)}

      pair =
        custom_grad(r, [x], fn {ga, gb} ->
          n = Nx.axis_size(ga, -2)
          [Nx.add(Nx.multiply(ga, n * 1.0), gb)]
        end)

      if Nx.sum(x) > 0 do
        pair
      else
        pair
      end
    end

    defn if_tuple_both(x) do
      grad(x, fn x ->
        {p, q} = if_tuple_pair(x)
        Nx.sum(p) + Nx.sum(q)
      end)
    end

    defn if_tuple_first(x) do
      grad(x, fn x ->
        {p, _} = if_tuple_pair(x)
        Nx.sum(p)
      end)
    end

    defn if_tuple_second(x) do
      grad(x, fn x ->
        {_, q} = if_tuple_pair(x)
        Nx.sum(q)
      end)
    end

    test "computes grad when only one tuple output is consumed" do
      a = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])

      assert_all_close(
        Nx.add(if_tuple_first(a), if_tuple_second(a)),
        if_tuple_both(a)
      )
    end

    defn if_repeated_output(x) do
      {a, b} =
        if x > 0 do
          square = x * x
          {square, square}
        else
          {x, -x}
        end

      a + 3 * b
    end

    test "adds both gradient contributions when a branch returns the same expression twice" do
      assert_equal(grad(&if_repeated_output/1).(Nx.tensor(2.0)), Nx.tensor(16.0))
    end
  end

  describe "while" do
    defn while_repeated_output(x) do
      {_, result, _} =
        while {i = 0, value = x, _unused = 0.0}, i < 1 do
          square = value * value
          {i + 1, square, square}
        end

      result
    end

    test "preserves the gradient when the second copy of a loop output is unused" do
      assert_equal(grad(&while_repeated_output/1).(Nx.tensor(2.0)), Nx.tensor(4.0))
    end

    defn grad_while_constant(t) do
      grad(t, fn t ->
        {_, t} =
          while {i = 0, t}, i < 3 do
            {i + 1, t}
          end

        Nx.sum(t)
      end)
    end

    test "computes gradient for constant loop" do
      tensor = Nx.tensor([-2.5, -1.0, 0.0, 1.0, 1.5])
      assert grad_while_constant(tensor) == Nx.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    end

    defn grad_while_doubling(t) do
      grad(t, fn t ->
        {_, t} =
          while {i = 0, t}, i < 3 do
            {i + 1, t * 2.0}
          end

        Nx.sum(t)
      end)
    end

    test "preserves the input type across the loop carry" do
      # Three doublings, so Σ(8t) and ∂/∂t = 8 everywhere.
      tensor = Nx.tensor([1.0, 2.0, 3.0], type: {:f, 64})
      result = grad_while_doubling(tensor)

      assert Nx.type(result) == {:f, 64}
      assert result == Nx.tensor([8.0, 8.0, 8.0], type: {:f, 64})
    end

    test "preserves complex types across the loop carry" do
      result = grad_while_doubling(~VEC[1+1i 2-2i 3])

      assert Nx.type(result) == {:c, 64}
      assert result == ~VEC[8 8 8]c64
    end

    defn grad_while_param(t, x) do
      value_and_grad(x, fn x ->
        {_, t} =
          while {x, t}, t < 100 do
            {x, x * t}
          end

        Nx.sum(t)
      end)
    end

    test "computes gradient for unrelated param loop" do
      # t0=1, x=2 runs 7 steps to 128; ∂/∂x (t0·x^n) = n·x^(n-1) = 448
      assert grad_while_param(1.0, 2.0) == {Nx.tensor(128.0), Nx.tensor(448.0)}
    end

    defn grad_while_single_var(t) do
      value_and_grad(t, fn t ->
        while t, t < 100 do
          t * t
        end
      end)
    end

    defn grad_while_single_var_unroll(t) do
      value_and_grad(t, fn v2 ->
        v4 = v2 * v2
        v16 = v4 * v4
        v16 * v16
      end)
    end

    test "computes gradient for single var loop" do
      assert grad_while_single_var(2.0) == grad_while_single_var_unroll(2.0)
    end

    defn grad_while_3x_sin(t) do
      value_and_grad(t, fn t ->
        {_, t} =
          while {i = 0, t = Nx.pow(t, 3)}, i < 3 do
            {i + 1, Nx.sin(t)}
          end

        Nx.sum(Nx.pow(t, 2))
      end)
    end

    defn grad_3x_sin(t) do
      value_and_grad(
        t,
        &(&1 |> Nx.pow(3) |> Nx.sin() |> Nx.sin() |> Nx.sin() |> Nx.pow(2) |> Nx.sum())
      )
    end

    test "computes gradient for while with additional var" do
      # Do not align values so we can find bugs in the number of loops
      tensor = Nx.tensor([-2.5, -1.0, 0.0, 1.0, 1.5])
      {value_while, grad_while} = grad_while_3x_sin(tensor)
      {value_unroll, grad_unroll} = grad_3x_sin(tensor)
      assert value_while == value_unroll
      assert_all_close(grad_while, grad_unroll)
    end

    # BUG-1747 — reverse-mode through while must apply body VJPs in reverse
    # iteration order when ∂body/∂acc depends on the differentiated variable.
    # Upstream: https://github.com/elixir-nx/nx/issues/1747

    defn square_via_while(x) do
      {acc, _, _} =
        while {acc = Nx.tensor(1.0, type: :f32), i = 0, x = x}, Nx.less(i, 2) do
          {acc * x, i + 1, x}
        end

      acc
    end

    defn grad_square_via_while(x), do: grad(x, &square_via_while/1)

    test "computes gradient when body Jacobian depends on x (x^2 via while)" do
      x = Nx.tensor(0.5, type: :f32)
      assert_all_close(square_via_while(x), Nx.tensor(0.25, type: :f32))
      assert_all_close(grad_square_via_while(x), Nx.tensor(1.0, type: :f32))
    end

    defn power_via_while(x) do
      {acc, _, _} =
        while {acc = Nx.tensor(1.0, type: :f32), i = 0, x = x}, Nx.less(i, 3) do
          {acc * x, i + 1, x}
        end

      acc
    end

    defn grad_power_via_while(x), do: grad(x, &power_via_while/1)

    test "computes gradient for x^n via while" do
      x = Nx.tensor(0.5, type: :f32)
      assert_all_close(grad_power_via_while(x), Nx.tensor(0.75, type: :f32))
    end

    defn product_shifted_via_while(x) do
      {acc, _, _} =
        while {acc = Nx.tensor(1.0, type: :f32), i = 0, x = x}, Nx.less(i, 2) do
          {acc * (x - 2), i + 1, x}
        end

      acc
    end

    defn grad_product_shifted_via_while(x), do: grad(x, &product_shifted_via_while/1)

    test "computes gradient with sign-flipping multiplicative body" do
      x = Nx.tensor(0.5, type: :f32)
      assert_all_close(grad_product_shifted_via_while(x), Nx.tensor(-3.0, type: :f32))
    end

    defn sum_via_while(x) do
      {acc, _, _} =
        while {acc = Nx.tensor(0.0, type: :f32), i = 0, x = x}, Nx.less(i, 3) do
          {Nx.add(acc, x), i + 1, x}
        end

      acc
    end

    defn grad_sum_via_while(x), do: grad(x, &sum_via_while/1)

    test "computes gradient for additive while body" do
      x = Nx.tensor(0.5, type: :f32)
      assert_all_close(grad_sum_via_while(x), Nx.tensor(3.0, type: :f32))
    end

    defn power_via_generator(x) do
      {acc, _} =
        while {acc = Nx.tensor(1.0, type: :f32), x = x}, _ <- 0..2 do
          {acc * x, x}
        end

      acc
    end

    defn power_via_generator_unroll(x) do
      x * x * x
    end

    defn grad_power_via_generator(x), do: grad(x, &power_via_generator/1)
    defn grad_power_via_generator_unroll(x), do: grad(x, &power_via_generator_unroll/1)

    test "computes gradient for multiplicative generator while" do
      x = Nx.tensor(0.5, type: :f32)
      assert_all_close(power_via_generator(x), power_via_generator_unroll(x))
      assert_all_close(grad_power_via_generator(x), grad_power_via_generator_unroll(x))
    end

    defn grad_while_accumulator(a) do
      grad(a, fn a ->
        {_i, _a, acc} =
          while {i = 0, a = a, acc = a}, i < 3 do
            {i + 1, a, acc + a}
          end

        acc
      end)
    end

    test "computes the gradient of a multi-element carry" do
      for type <- [f: 8, bf: 16, f: 16, f: 32, f: 64, c: 64, c: 128] do
        # acc = a + 3a, so the gradient is 4 and keeps the input's type.
        result = grad_while_accumulator(Nx.tensor(1.0, type: type))

        assert Nx.type(result) == type
        assert_equal(result, 4)
      end
    end

    defn grad_while_carried_series(a, s) do
      grad(a, fn a ->
        {_i, acc, _s} =
          while {i = 0, acc = a, s = s}, i < 3 do
            {i + 1, acc + Nx.sum(s), s}
          end

        acc
      end)
    end

    test "computes the gradient when a carry has a different type to the input" do
      for type <- [f: 8, bf: 16, f: 16, f: 32, f: 64, c: 64, c: 128] do
        # acc = a + 3 * sum(s), so the gradient is 1 whatever s holds. a's
        # type must absorb whatever the body computes, so widen it to
        # whatever merges with the series' type: f64 for reals, complex for
        # complex s (f64 alone doesn't absorb complex; merge always favors it).
        sink_type = Nx.Type.merge({:f, 64}, type)
        s = Nx.broadcast(Nx.tensor(2, type: type), {4})
        result = grad_while_carried_series(Nx.tensor(1, type: sink_type), s)

        assert Nx.type(result) == sink_type
        assert_equal(result, 1)

        result = grad_while_carried_series(Nx.tensor(1, type: type), Nx.broadcast(2, {4}))

        # a's gradient is floating point; for a float type that's a no-op, for
        # an integer type it's the same-size float (s64 becomes f64, not f32).
        assert Nx.type(result) == type
        assert_equal(result, 1)
      end
    end

    defn grad_fifth_power_via_while(x) do
      grad(x, fn x ->
        {acc, _, _} =
          while {acc = Nx.tensor(1.0), x, i = 0}, i < 5 do
            # The gradient of the product, reporting each time it runs.
            product =
              custom_grad(acc * x, [acc, x], fn g ->
                g = io_call(g, :gradient_step)
                [g * x, g * acc]
              end)

            {product, x, i + 1}
          end

        acc
      end)
    end

    test "runs the gradient of the body once per iteration" do
      parent = self()
      hooks = %{gradient_step: fn _ -> send(parent, :gradient_step) end}
      fun = Nx.Defn.jit(&grad_fifth_power_via_while/1, hooks: hooks)

      assert_all_close(fun.(Nx.tensor(1.5)), 5 * 1.5 ** 4)

      for _ <- 1..5, do: assert_received(:gradient_step)
      refute_received :gradient_step
    end
  end

  describe "axes" do
    defn grad_sum_full(t), do: grad(t, &Nx.sum/1)
    defn grad_mean_full(t), do: grad(t, &Nx.mean/1)

    test "computes gradient in full" do
      assert grad_sum_full(Nx.tensor([[1, 2], [3, 4]])) ==
               Nx.tensor([[1.0, 1.0], [1.0, 1.0]])

      assert grad_mean_full(Nx.tensor([[1, 2], [3, 4]])) ==
               Nx.tensor([[0.25, 0.25], [0.25, 0.25]])
    end

    defn grad_log_sum_0_sin_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.sum(axes: [0]) |> Nx.sin() |> Nx.sum()))

    defn grad_log_sum_1_sin_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.sum(axes: [1]) |> Nx.sin() |> Nx.sum()))

    test "computes log + sum(axis) + sin + sum" do
      lhs = grad_log_sum_0_sin_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]]))

      rhs =
        Nx.tensor([
          [0.18345697474330172, -0.33410075509515635, -0.3228698817445151],
          [0.04586424368582543, -0.13364030203806254, -0.16143494087225754]
        ])

      assert_all_close(lhs, rhs)

      lhs = grad_log_sum_1_sin_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]]))

      rhs =
        Nx.tensor([
          [-0.21916944995978982, -0.10958472497989491, -0.07305648331992994],
          [0.01875804509762369, 0.015006436078098952, 0.012505363398415794]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_log_sum_keep_sin_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.sum(axes: [1], keep_axes: true) |> Nx.sin() |> Nx.sum()))

    test "computes log + sum(keep_axes) + sin + sum" do
      lhs = grad_log_sum_keep_sin_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]]))

      rhs =
        Nx.tensor([
          [-0.21916944995978982, -0.10958472497989491, -0.07305648331992994],
          [0.01875804509762369, 0.015006436078098952, 0.012505363398415794]
        ])

      assert_all_close(lhs, rhs)
    end

    defn grad_sum_0_mean(t), do: grad(t, &(&1 |> Nx.sum(axes: [0]) |> Nx.mean()))
    defn grad_sum_1_mean(t), do: grad(t, &(&1 |> Nx.sum(axes: [1]) |> Nx.mean()))

    test "computes sum(axis) + mean" do
      assert grad_sum_0_mean(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([
                 [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
                 [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
               ])

      assert grad_sum_1_mean(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    end

    defn grad_mean_0_sum(t), do: grad(t, &(&1 |> Nx.mean(axes: [0]) |> Nx.sum()))
    defn grad_mean_1_sum(t), do: grad(t, &(&1 |> Nx.mean(axes: [1]) |> Nx.sum()))

    test "computes mean(axis) + sum" do
      assert grad_mean_0_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])

      assert grad_mean_1_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([
                 [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
                 [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
               ])
    end

    defn grad_reshape_mean_0_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.reshape({3, 2}) |> Nx.mean(axes: [0]) |> Nx.sum()))

    defn grad_reshape_mean_1_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.reshape({3, 2}) |> Nx.mean(axes: [1]) |> Nx.sum()))

    test "computes log + reshape + mean(axis) + sum" do
      assert grad_reshape_mean_0_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([
                 [0.3333333333333333, 0.16666666666666666, 0.1111111111111111],
                 [0.08333333333333333, 0.06666666666666667, 0.05555555555555555]
               ])

      assert_all_close(
        grad_reshape_mean_0_sum(~VEC[1 2i 3 1 -2i -1]),
        ~VEC[0.3333333 -0.166666i 0.111111 0.3333333 0.1666666i -0.333333]
      )

      assert grad_reshape_mean_0_sum(Nx.tensor([1, 2, 3, 4, 5, 6])) ==
               Nx.tensor([
                 0.3333333333333333,
                 0.16666666666666666,
                 0.1111111111111111,
                 0.08333333333333333,
                 0.06666666666666667,
                 0.05555555555555555
               ])

      assert grad_reshape_mean_1_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([[0.5, 0.25, 0.16666666666666666], [0.125, 0.1, 0.08333333333333333]])
    end

    defn grad_transpose_mean_0_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.transpose() |> Nx.mean(axes: [0]) |> Nx.sum()))

    defn grad_transpose_mean_1_sum(t),
      do: grad(t, &(&1 |> Nx.log() |> Nx.transpose() |> Nx.mean(axes: [1]) |> Nx.sum()))

    test "computes log + transpose + mean(axis) + sum" do
      assert grad_transpose_mean_0_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([
                 [0.3333333333333333, 0.16666666666666666, 0.1111111111111111],
                 [0.08333333333333333, 0.06666666666666667, 0.05555555555555555]
               ])

      assert_all_close(
        grad_transpose_mean_0_sum(~MAT[1 2i 3 1 -2i -1]),
        ~MAT[0.1666 -0.0833i 0.0555 0.1666 0.0833i -0.1666]
      )

      assert grad_transpose_mean_1_sum(Nx.tensor([[1, 2, 3], [4, 5, 6]])) ==
               Nx.tensor([[0.5, 0.25, 0.16666666666666666], [0.125, 0.1, 0.08333333333333333]])
    end
  end

  describe "clip" do
    defn grad_sum_clip(t), do: grad(t, &Nx.sum(Nx.clip(&1, Nx.tensor(1.0), Nx.tensor(4.0))))

    defn grad_sum_clip_wrt_to_lower_lim(t, lim), do: grad(lim, &Nx.sum(Nx.clip(t, &1, 10)))
    defn grad_sum_clip_wrt_to_upper_lim(t, lim), do: grad(lim, &Nx.sum(Nx.clip(t, -10, &1)))

    test "computes gradient with sum" do
      assert grad_sum_clip(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])) ==
               Nx.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    end

    test "at an exact boundary, the limit receives no gradient" do
      assert grad_sum_clip_wrt_to_lower_lim(Nx.tensor([0.0, 5.0, -3.0]), 0.0) ==
               Nx.tensor(1.0)
    end

    defn grad_clip_x_and_lower_lim(t, lim),
      do: grad({t, lim}, fn {t, lim} -> Nx.sum(Nx.clip(t, lim, 10)) end)

    test "partials sum to the directional derivative at a lower-limit tie" do
      # With x[0] == lim, moving both together (x[0] = lim = t) gives
      # f = t + 5, so the tied element's contributions must sum to exactly 1:
      # granting the gradient to both the operand and the limit would emit 2
      {dx, dlim} = grad_clip_x_and_lower_lim(Nx.tensor([0.0, 5.0]), Nx.tensor(0.0))
      assert Nx.add(dx[0], dlim) == Nx.tensor(1.0)
    end

    test "computes gradient wrt to lower lim" do
      assert grad_sum_clip_wrt_to_lower_lim(Nx.iota({5}), 2.5) == Nx.tensor(3.0)
    end

    test "computes gradient wrt to upper lim" do
      assert grad_sum_clip_wrt_to_upper_lim(Nx.iota({5}), 2.5) == Nx.tensor(2.0)
    end

    # The tests below differentiate through mean-based composite expressions,
    # where the gradient arriving at the clip node is not 1, so they catch
    # gradient-scaling bugs that sum-based tests cannot (any scaling of g is
    # invisible when g == 1).

    defn grad_mean_clip(t), do: grad(t, &Nx.mean(Nx.clip(&1, -60.0, 60.0)))

    defn grad_mean_clip_mult(t, u),
      do: grad(t, &Nx.mean(Nx.clip(&1, -60.0, 60.0) * u))

    defn grad_mean_max_clip(t), do: grad(t, &Nx.mean(Nx.max(Nx.clip(&1, -60.0, 60.0), 0)))

    defn grad_mean_softplus_neg_abs_clip(t) do
      grad(t, fn t ->
        c = Nx.clip(t, -60.0, 60.0)
        Nx.mean(Nx.log(1 + Nx.exp(-Nx.abs(c))))
      end)
    end

    # Stable-form binary cross-entropy: mean(max(x, 0) - x*t + log(1 + exp(-|x|)))
    defnp stable_binary_cross_entropy(x, t) do
      y = Nx.max(x, 0) - x * t + Nx.log(1 + Nx.exp(-Nx.abs(x)))
      Nx.mean(y)
    end

    defn grad_bce_clip(t, targets),
      do: grad(t, &stable_binary_cross_entropy(Nx.clip(&1, -60.0, 60.0), targets))

    defn grad_bce_min_max(t, targets),
      do: grad(t, &stable_binary_cross_entropy(Nx.min(Nx.max(&1, -60.0), 60.0), targets))

    # Mixed in-range and out-of-range points for the [-60, 60] clamp;
    # the mask marks the in-range ones (which should receive gradient)
    defp clip_logits, do: Nx.tensor([-2.0, 0.5, 3.0, -70.0, 65.0, 1.0, -1.0, 0.25])
    defp clip_inside_mask, do: Nx.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    defp clip_targets, do: Nx.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])

    test "computes gradient through mean" do
      n = Nx.size(clip_logits())
      expected = Nx.divide(clip_inside_mask(), n)
      assert_all_close(grad_mean_clip(clip_logits()), expected, atol: 1.0e-6)
    end

    test "computes gradient through mean of product" do
      n = Nx.size(clip_logits())
      t = clip_targets()
      expected = t |> Nx.multiply(clip_inside_mask()) |> Nx.divide(n)
      assert_all_close(grad_mean_clip_mult(clip_logits(), t), expected, atol: 1.0e-6)
    end

    test "computes gradient through mean of max with a constant" do
      n = Nx.size(clip_logits())
      step = Nx.clip(clip_logits(), -60.0, 60.0) |> Nx.greater(0) |> Nx.as_type(:f32)
      expected = step |> Nx.multiply(clip_inside_mask()) |> Nx.divide(n)
      assert_all_close(grad_mean_max_clip(clip_logits()), expected, atol: 1.0e-6)
    end

    test "computes gradient through mean of log1p(exp(-|clip(x)|))" do
      n = Nx.size(clip_logits())
      c = Nx.clip(clip_logits(), -60.0, 60.0)
      # d/dc log(1 + exp(-|c|)) = -sign(c) * exp(-|c|) / (1 + exp(-|c|))
      e = Nx.exp(Nx.negate(Nx.abs(c)))

      expected =
        Nx.negate(Nx.sign(c))
        |> Nx.multiply(Nx.divide(e, Nx.add(1.0, e)))
        |> Nx.multiply(clip_inside_mask())
        |> Nx.divide(n)

      assert_all_close(grad_mean_softplus_neg_abs_clip(clip_logits()), expected, atol: 1.0e-6)
    end

    # Analytic d/dx mean(stable_bce(clamp(x), t)) = (sigmoid(clamp(x)) - t)/n,
    # masked to zero outside the clamp
    defp expected_bce_clip_grad do
      n = Nx.size(clip_logits())
      c = Nx.clip(clip_logits(), -60.0, 60.0)
      sigmoid = Nx.divide(1.0, Nx.add(1.0, Nx.exp(Nx.negate(c))))

      sigmoid
      |> Nx.subtract(clip_targets())
      |> Nx.multiply(clip_inside_mask())
      |> Nx.divide(n)
    end

    test "computes gradient of clip inside stable-form BCE" do
      grad = grad_bce_clip(clip_logits(), clip_targets())
      assert_all_close(grad, expected_bce_clip_grad(), atol: 1.0e-5)
    end

    test "min∘max clamp inside stable-form BCE gives the same gradient" do
      grad = grad_bce_min_max(clip_logits(), clip_targets())
      assert_all_close(grad, expected_bce_clip_grad(), atol: 1.0e-5)
    end
  end

  describe "reduce_max rule" do
    defn grad_reduce_max(t), do: grad(t, &Nx.reduce_max(Nx.cos(Nx.exp(&1))))
    defn grad_sum_reduce_max(t), do: grad(t, &Nx.sum(Nx.reduce_max(&1, axes: [1])))
    defn grad_sum_reduce_max_cos(t), do: grad(t, &Nx.sum(Nx.reduce_max(Nx.cos(&1), axes: [1])))
    defn grad_reduce_max_sum(t), do: grad(t, &Nx.reduce_max(Nx.sum(&1, axes: [1])))
    defn grad_reduce_max_min(t), do: grad(t, &Nx.reduce_max(Nx.reduce_min(&1, axes: [0])))

    defn grad_reduce_max_min_sum(t),
      do: grad(t, &Nx.reduce_max(Nx.reduce_min(Nx.sum(&1, axes: [1]), axes: [0])))

    test "computes gradient" do
      lhs = grad_reduce_max(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))
      rhs = Nx.tensor([[0.0, -3.302372203078941, 0.0, 0.0], [-3.302372203078941, 0.0, 0.0, 0.0]])
      assert_all_close(lhs, rhs)
    end

    test "computes gradient with sum" do
      lhs = grad_sum_reduce_max(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))
      rhs = Nx.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
      assert_all_close(lhs, rhs)
    end

    test "computes gradient with sum+cos" do
      lhs = grad_sum_reduce_max_cos(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))

      rhs =
        Nx.tensor([
          [-0.8414709848078965, 0.0, 0.0, 0.0],
          [0.0, -0.42073549240394825, 0.0, -0.42073549240394825]
        ])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient with max+sum" do
      assert grad_reduce_max_sum(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]])) ==
               Nx.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    end

    test "computes gradient with max+min" do
      assert grad_reduce_max_min(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]])) ==
               Nx.tensor([[0.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.5, 0.0]])
    end

    test "computes the gradient with max+min+sum" do
      lhs =
        grad_reduce_max_min_sum(
          Nx.tensor([[[1.0, 0.0, 2.0], [3.0, 4.0, 2.0]], [[5.0, 2.0, 3.0], [4.0, 2.0, 1.0]]])
        )

      rhs =
        Nx.tensor([
          [[0.33333334, 0.16666667, 0.16666667], [0.33333334, 0.16666667, 0.16666667]],
          [[0.0, 0.16666667, 0.16666667], [0.0, 0.16666667, 0.16666667]]
        ])

      assert_all_close(lhs, rhs)
    end
  end

  describe "reduce_min rule" do
    defn grad_reduce_min(t), do: grad(t, &Nx.reduce_min(Nx.cos(Nx.exp(&1))))
    defn grad_sum_reduce_min(t), do: grad(t, &Nx.sum(Nx.reduce_min(&1, axes: [1])))
    defn grad_sum_reduce_min_cos(t), do: grad(t, &Nx.sum(Nx.reduce_min(Nx.cos(&1), axes: [1])))
    defn grad_reduce_min_sum(t), do: grad(t, &Nx.reduce_min(Nx.sum(&1, axes: [1])))
    defn grad_reduce_min_max(t), do: grad(t, &Nx.reduce_min(Nx.reduce_max(&1, axes: [0])))

    defn grad_reduce_min_max_sum(t),
      do: grad(t, &Nx.reduce_min(Nx.reduce_max(Nx.sum(&1, axes: [1]), axes: [0])))

    test "computes gradient" do
      lhs = grad_reduce_min(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))

      rhs =
        Nx.tensor([
          [-0.37220643914833773, 0.0, 0.0, 0.0],
          [0.0, -0.37220643914833773, 0.0, -0.37220643914833773]
        ])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient with sum" do
      lhs = grad_sum_reduce_min(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))
      rhs = Nx.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.5]])
      assert_all_close(lhs, rhs)
    end

    test "computes gradient with sum+cos" do
      lhs = grad_sum_reduce_min_cos(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]]))

      rhs =
        Nx.tensor([[0.0, 0.0, -0.1411200080598672, 0.0], [0.0, 0.0, -0.1411200080598672, 0.0]])

      assert_all_close(lhs, rhs)
    end

    test "computes gradient with min+sum" do
      assert grad_reduce_min_sum(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]])) ==
               Nx.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    end

    test "computes gradient with min+max" do
      assert grad_reduce_min_max(Nx.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, 1.0]])) ==
               Nx.tensor([[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
    end

    test "computes the gradient with min+max+sum" do
      assert grad_reduce_min_max_sum(
               Nx.tensor([[[1.0, 0.0, 2.0], [3.0, 4.0, 2.0]], [[5.0, 2.0, 3.0], [4.0, 2.0, 1.0]]])
             ) ==
               Nx.tensor([
                 [[0.0, 0.25, 0.25], [0.0, 0.25, 0.25]],
                 [[0.0, 0.25, 0.25], [0.0, 0.25, 0.25]]
               ])
    end
  end

  describe "product" do
    defn grad_product(t, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.product(opts)
        |> Nx.sum()
      end)
    end

    defn composed_grad_product(t, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.cos()
        |> Nx.product(opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    test "computes gradient" do
      assert_all_close(
        grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1]]]])),
        Nx.tensor([[[[-144, -72, -48, -36], [-72, -144, -48, 144]]]])
      )

      assert_all_close(
        grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1], [3, 2, 3, 0]]]])),
        Nx.tensor([[[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -2592]]]])
      )
    end

    test "computes gradient with axes option" do
      assert_all_close(
        grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1], [3, 2, 3, 0], [0, 2, 3, 0]]]]),
          axes: [3]
        ),
        Nx.tensor([[[[24, 12, 8, 6], [-3, -6, -2, 6], [0, 0, 0, 18], [0, 0, 0, 0]]]])
      )
    end

    test "computes gradient (keep_axes: true)" do
      assert_all_close(
        grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1]]]]), keep_axes: true),
        Nx.tensor([[[[-144, -72, -48, -36], [-72, -144, -48, 144]]]])
      )
    end

    test "computes gradient with axes option (keep_axes: true)" do
      assert_all_close(
        grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1]]]]), axes: [3], keep_axes: true),
        Nx.tensor([[[[24, 12, 8, 6], [-3, -6, -2, 6]]]])
      )
    end

    test "computes composed gradient" do
      assert_all_close(
        composed_grad_product(Nx.tensor([[[[1, 2, 3, 4], [2, 1, 3, -1]]]])),
        Nx.tensor([
          [
            [
              [0.0272486, -0.03822973, -0.00249401, 0.02025739],
              [-0.03822973, 0.0272486, -0.00249401, -0.0272486]
            ]
          ]
        ])
      )
    end
  end

  describe "sort" do
    defn grad_sum_sort(t) do
      grad(
        t,
        fn t ->
          t
          |> Nx.sort(direction: :desc)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_slice_sort(t) do
      grad(
        t,
        fn t ->
          t
          |> Nx.sort(direction: :desc)
          |> Nx.slice_along_axis(2, 3, axis: 0)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_slice_chain_sort(t) do
      grad(
        t,
        fn t ->
          t
          |> Nx.pow(2)
          |> Nx.sort(direction: :desc)
          |> Nx.slice_along_axis(2, 3, axis: 0)
          |> Nx.cos()
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_sort_power(t) do
      grad(
        t,
        fn t ->
          t
          |> Nx.pow(2)
          |> Nx.sort(direction: :desc)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_power_sort(t) do
      grad(
        t,
        fn t ->
          t
          |> Nx.sort(direction: :desc)
          |> Nx.pow(2)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_log_power_sort_cos(t, opts \\ []) do
      grad(
        t,
        fn t ->
          t
          |> Nx.cos()
          |> Nx.sort(opts)
          |> Nx.pow(2)
          |> Nx.log()
          |> Nx.sum()
        end
      )
    end

    test "computes gradient" do
      assert Nx.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) ==
               grad_sum_sort(Nx.tensor([4.0, 8.0, 15.0, 16.0, 23.0, 42.0]))

      assert Nx.tensor([2.0, 4.0, 6.0, 8.0]) == grad_sum_sort_power(Nx.tensor([1, 2, 3, 4]))

      assert Nx.tensor([2.0, 4.0, 6.0, 8.0]) == grad_sum_power_sort(Nx.tensor([1, 2, 3, 4]))

      assert Nx.tensor([-2.3156426, 0.2850931, 4.370079, -3.1148152]) ==
               grad_sum_log_power_sort_cos(Nx.tensor([4, 3, 2, 1]), [])
    end

    test "computes gradient with slicing" do
      t = Nx.tensor([4.0, 8.0, 15.0, 16.0, 23.0, 42.0])
      result = grad_sum_slice_sort(t)
      assert result == Nx.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    end

    test "computes gradient with slicing and chain rule" do
      t = Nx.tensor([4.0, 8.0, 15.0, 16.0, 23.0, 42.0])

      definition =
        t
        |> Nx.pow(2)
        |> Nx.sin()
        |> Nx.multiply(-2)
        |> Nx.multiply(t)

      mask = Nx.tensor([0, 1, 1, 1, 0, 0])
      expected = Nx.select(mask, definition, 0)
      assert expected == grad_sum_slice_chain_sort(t)
    end

    test "computes gradient along axis" do
      assert Nx.tensor([
               [
                 [-2.3156426, 0.2850931, 4.370079, -3.1148152],
                 [-3.1148152, 4.370079, 0.2850931, -2.3156426]
               ]
             ]) ==
               grad_sum_log_power_sort_cos(Nx.tensor([[[4, 3, 2, 1], [1, 2, 3, 4]]]), axis: 1)
    end
  end

  describe "take_along_axis" do
    defn grad_sum_take_along_axis(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.take_along_axis(i, axis: 1)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_take_along_axis_power(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.pow(2)
          |> Nx.take_along_axis(i, axis: 1)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_log_power_take_along_axis_cos(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.cos()
          |> Nx.take_along_axis(i, axis: 1)
          |> Nx.pow(2)
          |> Nx.log()
          |> Nx.sum()
        end
      )
    end

    test "computes gradient" do
      assert Nx.tensor([
               [3.0, 0.0],
               [1.0, 2.0],
               [1.0, 2.0]
             ]) ==
               grad_sum_take_along_axis(
                 Nx.tensor([
                   [0, 1],
                   [2, 3],
                   [4, 5]
                 ]),
                 Nx.tensor([
                   [0, 0, 0],
                   [1, 1, 0],
                   [0, 1, 1]
                 ])
               )

      assert Nx.tensor(
               [
                 [3.0, 0.0],
                 [1.0, 2.0],
                 [1.0, 2.0]
               ],
               type: {:c, 64}
             ) ==
               grad_sum_take_along_axis(
                 ~MAT[
                   0 1i
                   2i 3
                   4 5i
                 ],
                 Nx.tensor([
                   [0, 0, 0],
                   [1, 1, 0],
                   [0, 1, 1]
                 ])
               )

      assert Nx.tensor([
               [0.0, 0.0],
               [4.0, 12.0],
               [8.0, 20.0]
             ]) ==
               grad_sum_take_along_axis_power(
                 Nx.tensor([
                   [0, 1],
                   [2, 3],
                   [4, 5]
                 ]),
                 Nx.tensor([
                   [0, 0, 0],
                   [1, 1, 0],
                   [0, 1, 1]
                 ])
               )

      assert Nx.tensor([
               [-0.0, -0.0],
               [4.370079, 0.5701862],
               [-2.3156426, 13.522059]
             ]) ==
               grad_sum_log_power_take_along_axis_cos(
                 Nx.tensor([
                   [0, 1],
                   [2, 3],
                   [4, 5]
                 ]),
                 Nx.tensor([
                   [0, 0, 0],
                   [1, 1, 0],
                   [0, 1, 1]
                 ])
               )
    end
  end

  describe "take" do
    defn grad_sum_take(t, i, opts \\ [axis: 0]) do
      grad(
        t,
        fn t ->
          t
          |> Nx.take(i, opts)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_take_axis_1_power(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.pow(2)
          |> Nx.take(i, axis: 1)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_log_power_take_axis_1_cos(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.cos()
          |> Nx.take(i, axis: 1)
          |> Nx.pow(2)
          |> Nx.log()
          |> Nx.sum()
        end
      )
    end

    test "computes gradient" do
      assert Nx.tensor([
               [2.0, 2.0, 2.0, 2.0],
               [2.0, 2.0, 2.0, 2.0],
               [6.0, 6.0, 6.0, 6.0]
             ]) ==
               grad_sum_take(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [0, 1, 2, 2, 2],
                   [0, 1, 2, 2, 2]
                 ])
               )

      assert Nx.tensor([
               [0.0, 4.0, 24.0, 0.0],
               [16.0, 20.0, 72.0, 0.0],
               [32.0, 36.0, 120.0, 0.0]
             ]) ==
               grad_sum_take_axis_1_power(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [0, 1, 2, 2, 2],
                   [0, 1, 2, 2, 2]
                 ])
               )

      assert ~MAT[0 4i 24 -12i] ==
               grad_sum_take_axis_1_power(
                 ~MAT[0 1i 2 -3i],
                 Nx.tensor([[0, 1, 2, 2, 2, 3], [0, 1, 2, 2, 2, 3]])
               )

      assert Nx.tensor([
               [-0.0, -6.2296305, 26.220474, -0.0],
               [-4.631285, 13.522059, 3.4920743, -0.0],
               [27.198847, 1.8092626, -7.7803297, 0.0]
             ]) ==
               grad_sum_log_power_take_axis_1_cos(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [0, 1, 2, 2, 2],
                   [0, 1, 2, 2, 2]
                 ])
               )
    end

    test "works with more dimensions" do
      assert Nx.tensor([
               [3.0, 3.0, 3.0, 3.0],
               [3.0, 3.0, 3.0, 3.0],
               [3.0, 3.0, 3.0, 3.0]
             ]) ==
               grad_sum_take(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [
                     [[0], [1], [2]],
                     [[2], [1], [0]],
                     [[0], [1], [2]]
                   ]
                 ])
               )

      assert Nx.tensor([
               [1.0, 2.0, 1.0, 0.0],
               [1.0, 2.0, 1.0, 0.0],
               [1.0, 2.0, 1.0, 0.0]
             ]) ==
               grad_sum_take(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [
                     [[0], [1]],
                     [[2], [1]]
                   ]
                 ]),
                 axis: 1
               )
    end
  end

  describe "gather" do
    defn grad_sum_gather(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.gather(i)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_gather_power(t, i) do
      grad(
        t,
        fn t ->
          t
          |> Nx.pow(2)
          |> Nx.gather(i)
          |> Nx.sum()
        end
      )
    end

    defn grad_sum_log_power_gather_cos(t, i, opts \\ []) do
      grad(
        t,
        fn t ->
          t
          |> Nx.cos()
          |> Nx.gather(i, opts)
          |> Nx.pow(2)
          |> Nx.log()
          |> Nx.sum()
        end
      )
    end

    test "computes gradient" do
      assert Nx.tensor([
               [1.0, 3.0, 1.0, 0.0],
               [1.0, 1.0, 0.0, 0.0],
               [1.0, 0.0, 1.0, 3.0]
             ]) ==
               grad_sum_gather(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [
                     [[0, 0], [0, 1], [0, 2]],
                     [[2, 0], [1, 0], [0, 1]],
                     [[0, 1], [1, 1], [2, 2]],
                     [[2, 3], [2, 3], [2, 3]]
                   ]
                 ])
               )

      assert Nx.tensor([[0.0, 6.0, 4.0, 0.0], [8.0, 10.0, 0.0, 0.0], [16.0, 0.0, 20.0, 66.0]]) ==
               grad_sum_gather_power(
                 Nx.tensor([
                   [0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11]
                 ]),
                 Nx.tensor([
                   [
                     [[0, 0], [0, 1], [0, 2]],
                     [[2, 0], [1, 0], [0, 1]],
                     [[0, 1], [1, 1], [2, 2]],
                     [[2, 3], [2, 3], [2, 3]]
                   ]
                 ])
               )

      assert ~MAT[
        0 2i 0 0
        8i 0 0 0
        16 0 0 0
      ] ==
               grad_sum_gather_power(
                 ~MAT[
                   0 1i 2 -3i
                   4i 5 6i 7
                   8 9i 10 11i
                 ],
                 Nx.tensor([
                   [
                     [[0, 0], [0, 1]],
                     [[2, 0], [1, 0]]
                   ]
                 ])
               )

      t =
        Nx.tensor([
          [0, 1, 2, 3],
          [4, 5, 6, 7],
          [8, 9, 10, 11]
        ])

      i =
        Nx.tensor([
          [
            [[0, 0], [0, 1], [0, 2]],
            [[2, 0], [1, 0], [0, 1]],
            [[0, 1], [1, 1], [2, 2]],
            [[2, 3], [2, 3], [2, 3]]
          ]
        ])

      result =
        Nx.tensor([
          [-0.0, -9.34444522857666, 4.370079040527344, -0.0],
          [-2.3156425952911377, 6.7610297203063965, 0.0, -0.0],
          [13.5994234085083, -0.0, -1.2967215776443481, 1355.705078125]
        ])

      assert result == grad_sum_log_power_gather_cos(t, i)

      assert Nx.new_axis(result, 1) ==
               grad_sum_log_power_gather_cos(Nx.new_axis(t, 1), i, axes: [0, 2])
    end
  end

  describe "fft and ifft" do
    defn fft_grad(t, opts \\ []) do
      grad(t, fn t -> t |> Nx.fft(opts) |> Nx.sum() end)
    end

    defn ifft_grad(t, opts \\ []) do
      grad(t, fn t -> t |> Nx.ifft(opts) |> Nx.sum() end)
    end

    defn fft_composed_grad(t, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.cos()
        |> Nx.fft(opts)
        |> Nx.exp()
        |> Nx.sum()
      end)
    end

    defn ifft_composed_grad(t, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.cos()
        |> Nx.ifft(opts)
        |> Nx.exp()
        |> Nx.sum()
      end)
    end

    test "fft" do
      t =
        Nx.tensor([
          [5, 5, 0, 0],
          [2, 2, 2, 2],
          [0, Complex.new(0, 1), 0, 0]
        ])

      assert_all_close(
        Nx.tensor([
          [4, 0, 0, 0],
          [4, 0, 0, 0],
          [4, 0, 0, 0]
        ]),
        fft_grad(t)
      )

      assert_all_close(
        Nx.tensor([
          [8, 0, 0, 0],
          [8, 0, 0, 0],
          [8, 0, 0, 0]
        ]),
        fft_grad(t, length: 8)
      )

      assert_all_close(
        ~MAT[
          14.16124 12.1516 0 0 0 0
          -2.89999 0.737196 0.737196 0.737196 0 0
          0 -108.54785i 0 0 0 0
        ],
        fft_composed_grad(Nx.pad(t, 0, [{0, 0, 0}, {0, 2, 0}]), length: 4)
      )
    end

    test "ifft" do
      t =
        Nx.tensor([
          [5, 5, 0, 0],
          [2, 2, 2, 2],
          [0, Complex.new(0, 1), 0, 0]
        ])

      assert_all_close(
        Nx.tensor([
          [1, 0, 0, 0],
          [1, 0, 0, 0],
          [1, 0, 0, 0]
        ]),
        ifft_grad(t)
      )

      assert_all_close(
        Nx.tensor([
          [1, 0, 0, 0],
          [1, 0, 0, 0],
          [1, 0, 0, 0]
        ]),
        ifft_grad(t, length: 8)
      )

      assert_all_close(
        ~MAT[
          1.0896463 0.28715 0 0 0 0
          -0.8319124 0.077385 0.077385 0.077385 0 0
          0 -0.57873374i 0 0 0 0
        ],
        ifft_composed_grad(Nx.pad(t, 0, [{0, 0, 0}, {0, 2, 0}]), length: 4)
      )
    end
  end

  describe "indexed_put" do
    defn grad_indexed_put_target(t, i, u), do: grad(t, &Nx.sum(Nx.indexed_put(&1, i, u)))

    defn grad_indexed_put_target_composite(t, i, u, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.cos()
        |> Nx.indexed_put(i, u, opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_put_updates(t, i, u), do: grad(u, &Nx.sum(Nx.indexed_put(t, i, &1)))

    defn grad_indexed_put_updates_composite(t, i, u, opts \\ []) do
      grad(u, fn u ->
        t
        |> Nx.indexed_put(i, Nx.cos(u), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_put_indices(t, i, u), do: grad(i, &Nx.sum(Nx.indexed_put(t, &1, u)))

    defn grad_indexed_put_indices_composite(t, i, u, opts \\ []) do
      grad(i, fn i ->
        t
        |> Nx.indexed_put(Nx.multiply(i, 2), u, opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_put_simultaneous_composite(t, i, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.indexed_put(i, Nx.cos(t), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    test "grad wrt to target" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      assert_all_close(
        Nx.tensor([
          [0, 0, 1, 1],
          [0, 1, 1, 1],
          [1, 1, 0, 0]
        ]),
        grad_indexed_put_target(t, i, u)
      )

      assert_all_close(
        Nx.tensor([
          [0, 0, -0.8316, -0.0774],
          [0, 0.9206, 0.1602, -0.4789],
          [-0.9789, -0.2525, 0, 0]
        ]),
        grad_indexed_put_target_composite(t, i, u)
      )

      assert_all_close(
        Nx.tensor([
          [0, 0, -0.8316, -0.0774],
          [0, 0.9206, 0.1602, -0.4789],
          [-0.9789, -0.2525, 0, 0]
        ])
        |> Nx.new_axis(1),
        grad_indexed_put_target_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to source" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      assert_all_close(Nx.broadcast(1, u), grad_indexed_put_updates(t, i, u))

      # u entries pass through the composite function f(x) = sin(cos(x));
      # f'(x) = cos(cos(x)) * (-sin(x))
      expected = u |> Nx.cos() |> Nx.cos() |> Nx.multiply(Nx.sin(u)) |> Nx.negate()
      assert_all_close(expected, grad_indexed_put_updates_composite(t, i, u))

      assert_all_close(
        Nx.new_axis(expected, 1),
        grad_indexed_put_updates_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to indices" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      assert_all_close(Nx.broadcast(0, i), grad_indexed_put_indices(t, i, u))
      assert_all_close(Nx.broadcast(0, i), grad_indexed_put_indices_composite(t, i, u))

      assert_all_close(
        Nx.broadcast(0, i),
        grad_indexed_put_indices_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to both source and target simultaneously" do
      # This isn't really a practical case, but we need to ensure it works
      t = Nx.iota({2})
      i = Nx.tensor([[0], [1]])

      # u entries pass through the composite function f(x) = sin(cos(x))
      # therefore: f'(x) = cos(cos(x)) * (-sin(x))

      expected = t |> Nx.cos() |> Nx.cos() |> Nx.multiply(Nx.sin(t)) |> Nx.negate()

      assert_all_close(expected, grad_indexed_put_simultaneous_composite(t, i))

      assert_all_close(
        Nx.new_axis(expected, 1),
        grad_indexed_put_simultaneous_composite(Nx.new_axis(t, 1), i, axes: [0])
      )
    end
  end

  describe "indexed_add" do
    defn grad_indexed_add_target(t, i, u) do
      grad(t, fn t ->
        t
        |> Nx.indexed_add(i, u)
        |> Nx.indexed_add(i, u)
        |> Nx.sum()
      end)
    end

    defn grad_indexed_add_target_composite(t, i, u, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.cos()
        |> Nx.indexed_add(i, u, opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_add_updates(t, i, u) do
      grad(u, fn u ->
        t
        |> Nx.indexed_add(i, u)
        |> Nx.indexed_add(i, u)
        |> Nx.sum()
      end)
    end

    defn grad_indexed_add_updates_composite(t, i, u, opts \\ []) do
      grad(u, fn u ->
        t
        |> Nx.indexed_add(i, Nx.cos(u), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_add_indices(t, i, u), do: grad(i, &Nx.sum(Nx.indexed_add(t, &1, u)))

    defn grad_indexed_add_indices_composite(t, i, u, opts \\ []) do
      grad(i, fn i ->
        t
        |> Nx.indexed_add(Nx.multiply(i, 2), u, opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn grad_indexed_add_simultaneous_composite(t, i, opts \\ []) do
      grad(t, fn t ->
        t
        |> Nx.indexed_add(i, Nx.cos(t), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    test "grad wrt to target" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      # The entries aren't overwritten, so the grad isn't killed on update
      # and f(x, y) = x + y implies f'(x, y) = f'(x) + f'(y)

      assert_all_close(
        Nx.tensor([
          [1, 1, 1, 1],
          [1, 1, 1, 1],
          [1, 1, 1, 1]
        ]),
        grad_indexed_add_target(t, i, u)
      )

      assert_all_close(
        Nx.tensor([
          [0, -0.0932, -0.8316, -0.0774],
          [0.1684, 0.9206, 0.1602, -0.4789],
          [-0.9789, -0.2525, -0.1442, -0.9905]
        ]),
        grad_indexed_add_target_composite(t, i, u)
      )

      assert_all_close(
        Nx.tensor([
          [0, -0.0932, -0.8316, -0.0774],
          [0.1684, 0.9206, 0.1602, -0.4789],
          [-0.9789, -0.2525, -0.1442, -0.9905]
        ])
        |> Nx.new_axis(1),
        grad_indexed_add_target_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to source" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      assert_all_close(Nx.broadcast(2, u), grad_indexed_add_updates(t, i, u))

      # u entries pass through the composite function f(x) = sin(cos(x) + tn)
      # where tn is the entry in `t` corresponding to `x`; tn is constant w.r.t to x
      # therefore: f'(x) = cos(cos(x) + tn) * (-sin(x) + 0)

      cosx_tn = u |> Nx.cos() |> Nx.add(Nx.gather(t, i))
      expected = cosx_tn |> Nx.cos() |> Nx.multiply(Nx.sin(u)) |> Nx.negate()

      assert_all_close(expected, grad_indexed_add_updates_composite(t, i, u))

      assert_all_close(
        Nx.new_axis(expected, 1),
        grad_indexed_add_updates_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to indices" do
      t = Nx.iota({3, 4})
      i = Nx.tensor([[0, 0], [2, 2], [1, 0], [0, 1], [2, 3]])
      u = Nx.tensor([1, -1, 2, -2, 3])

      assert_all_close(Nx.broadcast(0, i), grad_indexed_add_indices(t, i, u))
      assert_all_close(Nx.broadcast(0, i), grad_indexed_add_indices_composite(t, i, u))

      assert_all_close(
        Nx.broadcast(0, i),
        grad_indexed_add_indices_composite(Nx.new_axis(t, 1), i, Nx.new_axis(u, 1), axes: [0, 2])
      )
    end

    test "grad wrt to both source and target simultaneously" do
      # This isn't really a practical case, but we need to ensure it works
      t = Nx.iota({2})
      i = Nx.tensor([[0], [1]])

      # u entries pass through the composite function f(x) = sin(cos(x) + x)
      # therefore: f'(x) = cos(cos(x) + x) * (-sin(x) + 1)

      cosx_tn = t |> Nx.cos() |> Nx.add(t)
      expected = cosx_tn |> Nx.cos() |> Nx.multiply(Nx.subtract(1, Nx.sin(t)))

      assert_all_close(expected, grad_indexed_add_simultaneous_composite(t, i))

      assert_all_close(
        Nx.new_axis(expected, 1),
        grad_indexed_add_simultaneous_composite(Nx.new_axis(t, 1), i, axes: [0])
      )
    end
  end

  describe "solve" do
    defn solve_grad_wrt_a(a, b) do
      grad(a, fn a ->
        a
        |> Nx.LinAlg.solve(b)
        |> Nx.sum()
      end)
    end

    test "computes the grad" do
      a =
        Nx.tensor([
          [1, 0, 1],
          [0, 1, 0],
          [-1, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        solve_grad_wrt_a(a, b),
        Nx.tensor([
          [-1.0, -3.0, -3.0],
          [-1.0, -3.0, -3.0],
          [0.0, 0.0, 0.0]
        ])
      )
    end

    defn solve_grad_wrt_add(w, a, b) do
      grad(a, fn a ->
        w
        |> Nx.add(a)
        |> Nx.LinAlg.solve(b)
        |> Nx.sum()
      end)
    end

    test "computes the grad with operations before solve" do
      w = Nx.tensor([0, 0, 0])

      a =
        Nx.tensor([
          [1, 0, 1],
          [0, 1, 0],
          [-1, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        solve_grad_wrt_add(w, a, b),
        Nx.tensor([
          [-1.0, -3.0, -3.0],
          [-1.0, -3.0, -3.0],
          [0.0, 0.0, 0.0]
        ])
      )
    end

    test "computes the grad when the right-hand side is a constant" do
      a = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
      b = Nx.tensor([4.0, 3.0, 2.0])

      assert_all_close(
        Nx.Defn.grad(a, fn a -> Nx.sum(Nx.LinAlg.solve(a, b)) end),
        solve_grad_wrt_a(a, b)
      )
    end

    test "computes grad for batched tensor with vector b" do
      a =
        Nx.tensor([
          [[4.0, 1.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
          [[9.0, 1.0, 0.0], [1.0, 10.0, 0.0], [0.0, 0.0, 11.0]]
        ])

      b = Nx.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

      assert_equal(
        solve_grad_wrt_a(a, b),
        Nx.stack([solve_grad_wrt_a(a[0], b[0]), solve_grad_wrt_a(a[1], b[1])])
      )
    end
  end

  describe "triangular_solve" do
    defn triangular_solve_grad_wrt_a(a, b, opts \\ []) do
      grad(a, fn a ->
        a
        |> Nx.LinAlg.triangular_solve(b, opts)
        |> Nx.sum()
      end)
    end

    defn triangular_solve_grad_wrt_b(a, b, opts \\ []) do
      grad(b, fn b ->
        a
        |> Nx.LinAlg.triangular_solve(b, opts)
        |> Nx.sum()
      end)
    end

    defn triangular_solve_composed_grad_wrt_a(a, b, opts \\ []) do
      grad(a, fn a ->
        a
        |> Nx.sin()
        |> Nx.LinAlg.triangular_solve(Nx.cos(b), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    defn triangular_solve_composed_grad_wrt_b(a, b, opts \\ []) do
      grad(b, fn b ->
        a
        |> Nx.sin()
        |> Nx.LinAlg.triangular_solve(Nx.cos(b), opts)
        |> Nx.sin()
        |> Nx.sum()
      end)
    end

    test "computes the simple grad for tensor wrt a" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        triangular_solve_grad_wrt_a(a, b, lower: false),
        Nx.tensor([[-1, -1, -2], [0, 0, 0], [0, 0, 0]])
      )
    end

    test "computes the simple grad for tensor wrt b" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        triangular_solve_grad_wrt_b(a, b, lower: false),
        Nx.tensor([1, 0, 0])
      )
    end

    test "computes the composed grad for tensor wrt a" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        triangular_solve_composed_grad_wrt_a(a, b, lower: false),
        Nx.tensor([
          [-0.23642, 0.40336, 0.29251],
          [0.0, -0.06342, -0.04599],
          [0.0, 0.0, 0.03297]
        ])
      )
    end

    test "computes the composed grad for tensor wrt a lower: true" do
      a =
        Nx.tensor([
          [1, 0, 0],
          [1, 1, 0],
          [1, 1, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_composed_grad_wrt_a(a, b, lower: true),
        Nx.tensor([
          [0.03297454, 0.0, 0.0],
          [-0.04599008, -0.06341801, 0.0],
          [0.29251346, 0.40336132, -0.23642266]
        ])
      )
    end

    test "computes the grad for tensor wrt a lower: true, transform_a: :transpose" do
      a =
        Nx.tensor([
          [1, 0, 0],
          [1, 1, 0],
          [1, 1, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_grad_wrt_a(a, b, transform_a: :transpose, lower: true),
        Nx.tensor([
          [1, 0, 0],
          [1, 0, 0],
          [-4, 0, 0]
        ])
      )
    end

    test "computes the composed grad for tensor wrt b" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        triangular_solve_composed_grad_wrt_b(a, b, lower: false),
        Nx.tensor([0.8284839, 0.02428892, -0.11221229])
      )
    end

    test "computes the composed grad for tensor wrt a left_side: false" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_composed_grad_wrt_a(a, b, left_side: false, lower: false),
        Nx.tensor([
          [0.03297454, -0.04599008, 0.29251346],
          [0.0, -0.06341801, 0.40336132],
          [0.0, 0.0, -0.23642266]
        ])
      )
    end

    test "computes the composed grad for tensor wrt b left_side: false" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_composed_grad_wrt_b(a, b, left_side: false, lower: false),
        Nx.tensor([-0.11221229, 0.02428893, 0.82848394])
      )
    end

    # For real tensors, :conjugate is a no-op, so grad should match :none
    test "triangular_solve grad with transform_a: :conjugate" do
      a =
        Nx.tensor([
          [1, 0, 0],
          [1, 1, 0],
          [1, 1, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_grad_wrt_a(a, b, transform_a: :conjugate, lower: true),
        triangular_solve_grad_wrt_a(a, b, transform_a: :none, lower: true)
      )
    end

    test "triangular_solve grad wrt b with transform_a: :conjugate" do
      a =
        Nx.tensor([
          [1, 0, 0],
          [1, 1, 0],
          [1, 1, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_grad_wrt_b(a, b, transform_a: :conjugate, lower: true),
        triangular_solve_grad_wrt_b(a, b, transform_a: :none, lower: true)
      )
    end

    test "triangular_solve grad with transform_a: :conjugate, upper triangular" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([4, 3, 2])

      assert_all_close(
        triangular_solve_grad_wrt_a(a, b, transform_a: :conjugate, lower: false),
        triangular_solve_grad_wrt_a(a, b, transform_a: :none, lower: false)
      )

      assert_all_close(
        triangular_solve_grad_wrt_b(a, b, transform_a: :conjugate, lower: false),
        triangular_solve_grad_wrt_b(a, b, transform_a: :none, lower: false)
      )
    end

    test "triangular_solve grad with transform_a: :conjugate, left_side: false" do
      a =
        Nx.tensor([
          [1, 1, 1],
          [0, 1, 1],
          [0, 0, 1]
        ])

      b = Nx.tensor([2, 3, 4])

      assert_all_close(
        triangular_solve_grad_wrt_a(a, b,
          transform_a: :conjugate,
          left_side: false,
          lower: false
        ),
        triangular_solve_grad_wrt_a(a, b, transform_a: :none, left_side: false, lower: false)
      )

      assert_all_close(
        triangular_solve_grad_wrt_b(a, b,
          transform_a: :conjugate,
          left_side: false,
          lower: false
        ),
        triangular_solve_grad_wrt_b(a, b, transform_a: :none, left_side: false, lower: false)
      )
    end

    test "computes grad for batched tensor with matrix b" do
      a =
        Nx.tensor([
          [[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
          [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 3.0]]
        ])

      b = Nx.tensor([[[4.0], [3.0], [2.0]], [[1.0], [2.0], [6.0]]])

      assert_equal(
        triangular_solve_grad_wrt_a(a, b, lower: false),
        Nx.stack([
          triangular_solve_grad_wrt_a(a[0], b[0], lower: false),
          triangular_solve_grad_wrt_a(a[1], b[1], lower: false)
        ])
      )

      assert_equal(
        triangular_solve_grad_wrt_b(a, b, lower: false),
        Nx.stack([
          triangular_solve_grad_wrt_b(a[0], b[0], lower: false),
          triangular_solve_grad_wrt_b(a[1], b[1], lower: false)
        ])
      )
    end

    test "computes grad for batched tensor with vector b" do
      a =
        Nx.tensor([
          [[4.0, 0.0], [2.0, 5.0]],
          [[9.0, 0.0], [3.0, 10.0]]
        ])

      b = Nx.tensor([[1.0, 1.0], [1.0, 1.0]])

      assert_equal(
        triangular_solve_grad_wrt_a(a, b),
        Nx.stack([
          triangular_solve_grad_wrt_a(a[0], b[0]),
          triangular_solve_grad_wrt_a(a[1], b[1])
        ])
      )

      assert_equal(
        triangular_solve_grad_wrt_b(a, b),
        Nx.stack([
          triangular_solve_grad_wrt_b(a[0], b[0]),
          triangular_solve_grad_wrt_b(a[1], b[1])
        ])
      )
    end

    test "computes grad for batched tensor with vector b, left_side: false" do
      a =
        Nx.tensor([
          [[2.0, 1.0], [0.0, 4.0]],
          [[3.0, 2.0], [0.0, 1.0]]
        ])

      b = Nx.tensor([[1.0, 2.0], [3.0, 1.0]])

      assert_equal(
        triangular_solve_grad_wrt_a(a, b, left_side: false, lower: false),
        Nx.stack([
          triangular_solve_grad_wrt_a(a[0], b[0], left_side: false, lower: false),
          triangular_solve_grad_wrt_a(a[1], b[1], left_side: false, lower: false)
        ])
      )

      assert_equal(
        triangular_solve_grad_wrt_b(a, b, left_side: false, lower: false),
        Nx.stack([
          triangular_solve_grad_wrt_b(a[0], b[0], left_side: false, lower: false),
          triangular_solve_grad_wrt_b(a[1], b[1], left_side: false, lower: false)
        ])
      )
    end

    test "computes grad for batched tensor with transform_a: :transpose" do
      a =
        Nx.tensor([
          [[4.0, 0.0], [2.0, 5.0]],
          [[9.0, 0.0], [3.0, 10.0]]
        ])

      b = Nx.tensor([[1.0, 1.0], [1.0, 1.0]])

      assert_equal(
        triangular_solve_grad_wrt_a(a, b, transform_a: :transpose),
        Nx.stack([
          triangular_solve_grad_wrt_a(a[0], b[0], transform_a: :transpose),
          triangular_solve_grad_wrt_a(a[1], b[1], transform_a: :transpose)
        ])
      )
    end
  end

  describe "not implemented" do
    defn grad_reduce(t), do: grad(t, &Nx.reduce(&1, 0, fn x, y -> x + y end))

    test "raises on reduce" do
      assert_raise ArgumentError, ~r"cannot compute gradient for Nx.reduce/4", fn ->
        grad_reduce(3)
      end
    end

    defn grad_quotient(t), do: grad(t, &Nx.quotient(&1, 2))

    test "raises on quotient" do
      assert_raise ArgumentError, ~r"cannot compute gradient for Nx.quotient/2", fn ->
        grad_quotient(2)
      end
    end

    defn grad_window_prod(t), do: grad(t, &Nx.window_product(&1, {}))

    test "raises on window_prod" do
      assert_raise ArgumentError, ~r"cannot compute gradient for Nx.window_product/3", fn ->
        grad_window_prod(2)
      end
    end
  end

  describe "window_scatter_min/max" do
    defn grad_window_scatter_max(t, source, init) do
      grad({t, source, init}, fn {t, source, init} ->
        Nx.window_scatter_max(t, source, init, {2, 3}, strides: [2, 3], padding: :valid)
      end)
    end

    defn grad_window_scatter_min(t, source, init) do
      grad({t, source, init}, fn {t, source, init} ->
        Nx.window_scatter_min(t, source, init, {2, 3}, strides: [2, 3], padding: :valid)
      end)
    end

    defn grad_composed_window_scatter_min(t, source, init) do
      grad({t, source, init}, fn {t, source, init} ->
        t
        |> Nx.pow(2)
        |> Nx.window_scatter_min(source, init, {2, 3}, strides: [2, 3], padding: :valid)
        |> Nx.exp()
        |> Nx.add(Nx.multiply(init, 2))
      end)
    end

    defn grad_composed_window_scatter_max(t, source, init) do
      grad({t, source, init}, fn {t, source, init} ->
        t
        |> Nx.pow(2)
        |> Nx.window_scatter_max(source, init, {2, 3}, strides: [2, 3], padding: :valid)
        |> Nx.exp()
        |> Nx.add(Nx.multiply(init, 2))
      end)
    end

    test "source gradient skips padding" do
      weights = Nx.tensor([10.0, 20.0, 30.0])

      grad_min = fn t, source, opts ->
        Nx.Defn.grad(source, fn source ->
          t
          |> Nx.window_scatter_min(source, 0.0, {2}, opts)
          |> Nx.multiply(weights)
          |> Nx.sum()
        end)
      end

      assert_equal(
        grad_min.(Nx.tensor([3.0, 2.0, 1.0]), Nx.tensor([1.0, 2.0]),
          padding: :same,
          strides: [2]
        ),
        Nx.tensor([20.0, 30.0])
      )

      # The value in bounds ties with the largest value of the type
      t = Nx.tensor([255, 255, 255], type: :u8)

      assert_equal(
        grad_min.(t, Nx.tensor([1.0, 2.0]), padding: [{1, 1}], strides: [3]),
        Nx.tensor([10.0, 30.0])
      )

      # Windows made only of padding have no gradient
      assert_equal(
        Nx.Defn.grad(Nx.tensor([1.0, 2.0, 3.0]), fn source ->
          Nx.tensor([1.0])
          |> Nx.window_scatter_max(source, 0.0, {1}, padding: [{1, 1}])
          |> Nx.sum()
        end),
        Nx.tensor([0.0, 1.0, 0.0])
      )
    end

    test "window_scatter_max" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      source = Nx.tensor([[2, 6], [3, 1]])
      init_value = 0

      assert {input_grad, source_grad, init_value_grad} =
               grad_window_scatter_max(t, source, init_value)

      assert input_grad == Nx.broadcast(0, t)
      assert source_grad == Nx.broadcast(1.0, source)
      assert init_value_grad == Nx.tensor(24.0)
    end

    test "window_scatter_min" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      source = Nx.tensor([[2, 6], [3, 1]])
      init_value = 0

      assert {input_grad, source_grad, init_value_grad} =
               grad_window_scatter_min(t, source, init_value)

      assert input_grad == Nx.broadcast(0, t)
      assert source_grad == Nx.broadcast(1.0, source)
      assert init_value_grad == Nx.tensor(24.0)
    end

    test "grad_composed_window_scatter_max" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      source = Nx.tensor([[2, 6], [3, 1]])
      init_value = 0

      expected_source_grad =
        Nx.Defn.grad(source, fn s ->
          Nx.exp(s)
        end)

      assert {input_grad, source_grad, init_value_grad} =
               grad_composed_window_scatter_max(t, source, init_value)

      assert input_grad == Nx.broadcast(0.0, t)
      assert source_grad == expected_source_grad

      # the acummulated grad is 2 * 24 + 20 1s for the scattered values + the source grad for the positions where source was added
      assert init_value_grad == Nx.tensor(2 * 24 + 20) |> Nx.add(Nx.sum(expected_source_grad))
    end

    test "grad_composed_window_scatter_min" do
      t =
        Nx.tensor([
          [7, 2, 5, 3, 10, 2],
          [3, 8, 9, 3, 4, 2],
          [1, 5, 7, 5, 6, 1],
          [0, 6, 2, 7, 2, 8]
        ])

      source = Nx.tensor([[2, 6], [3, 1]])
      init_value = 0

      expected_source_grad =
        Nx.Defn.grad(source, fn s ->
          Nx.exp(s)
        end)

      assert {input_grad, source_grad, init_value_grad} =
               grad_composed_window_scatter_min(t, source, init_value)

      assert input_grad == Nx.broadcast(0.0, t)
      assert source_grad == expected_source_grad

      # the acummulated grad is 2 * 24 + 20 1s for the scattered values + the source grad for the positions where source was added
      assert init_value_grad == Nx.tensor(2 * 24 + 20) |> Nx.add(Nx.sum(expected_source_grad))
    end
  end

  # Module-level defn functions for vectorization tests
  defn while_square_n(x) do
    {_i, result} =
      while {i = 0, x}, Nx.less(i, 3) do
        {i + 1, Nx.multiply(x, x)}
      end

    Nx.sum(result)
  end

  defn vectorized_abs_cond(x) do
    cond do
      Nx.greater(Nx.sum(x), 0.0) -> Nx.multiply(x, 2.0)
      true -> Nx.multiply(x, -2.0)
    end
  end

  defn vectorized_abs_select_unary(x) do
    Nx.sum(Nx.select(Nx.greater(x, 0.0), x, -x))
  end

  defn vectorized_data_cond(param, data) do
    scaled =
      if Nx.sum(data) > 2.0 do
        Nx.multiply(param, data)
      else
        Nx.multiply(Nx.multiply(param, param), data)
      end

    Nx.sum(scaled)
  end

  defn vectorized_data_while(param, data) do
    {_i, _param, result} =
      while {i = 0, param, acc = Nx.multiply(param, data)}, Nx.less(i, 2) do
        {i + 1, param, Nx.multiply(acc, param)}
      end

    Nx.sum(result)
  end

  describe "vectorization" do
    @vec_atol 1.0e-4

    # Gradients of an unvectorized parameter are summed over the vectorized
    # axes of the output. Compares them with the sum of the per-entry gradients
    # computed one entry of `data` at a time.
    defp check_summed_grad(param, data, fun) do
      entries = Nx.axis_size(data, 0)

      expected =
        0..(entries - 1)
        |> Enum.map(fn i -> Nx.Defn.grad(param, &fun.(&1, data[i])) end)
        |> Nx.stack()
        |> Nx.sum(axes: [0])

      actual = Nx.Defn.grad(param, &fun.(&1, Nx.vectorize(data, :example)))

      assert actual.vectorized_axes == []
      assert actual.shape == param.shape
      Nx.Testing.assert_all_close(actual, expected, atol: @vec_atol)
    end

    # Differentiates `op` for an unvectorized input where the cotangent is
    # vectorized with one entry per output element. The result must be the
    # sum of the gradients obtained with each cotangent entry on its own.
    defp check_summed_cotangent_grad(input, op) do
      output_shape = Nx.shape(op.(input))
      entries = Nx.size(output_shape)

      cotangents =
        entries
        |> Nx.eye(type: :f32)
        |> Nx.reshape(Tuple.insert_at(output_shape, 0, entries))

      expected =
        0..(entries - 1)
        |> Enum.map(fn i ->
          cotangent = cotangents[i]
          Nx.Defn.grad(input, fn x -> Nx.sum(Nx.multiply(op.(x), cotangent)) end)
        end)
        |> Nx.stack()
        |> Nx.sum(axes: [0])

      vectorized_cotangents = Nx.vectorize(cotangents, :entry)
      actual = Nx.Defn.grad(input, fn x -> Nx.sum(Nx.multiply(op.(x), vectorized_cotangents)) end)

      assert actual.vectorized_axes == []
      assert actual.shape == input.shape
      Nx.Testing.assert_all_close(actual, expected, atol: @vec_atol)
    end

    # Compares vectorized grad against the grads for each vector entry
    defp check_vectorized_grad(tensor, fun, opts \\ []) do
      vectorized_axes = tensor.vectorized_axes

      if vectorized_axes == [] do
        raise "tensor must be vectorized"
      end

      atol = opts[:atol] || @vec_atol

      input_shape = Nx.shape(tensor)

      flat_tensor =
        tensor
        |> Nx.revectorize([batch: :auto], target_shape: input_shape)
        |> Nx.devectorize(keep_names: false)

      range = 0..(Nx.axis_size(flat_tensor, 0) - 1)//1

      expected_grad =
        range
        |> Enum.map(fn i ->
          t_i = flat_tensor[i]
          Nx.Defn.grad(t_i, fun)
        end)
        |> Nx.stack(axis: 0)
        |> Nx.revectorize(vectorized_axes, target_shape: input_shape)

      vec_grad = Nx.Defn.grad(tensor, fun)

      Nx.Testing.assert_all_close(vec_grad, expected_grad, atol: atol)
    end

    test "supports combination of vectorized and non-vectorized tensors" do
      x = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:x)
      y = 1

      grad = Nx.Defn.grad(y, fn y -> Nx.add(x, y) end)

      assert_equal(grad, Nx.tensor(6.0))
    end

    test "supports combination of vectorized and non-vectorized tensors over composed function" do
      x = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y]) |> Nx.vectorize(:x)
      y = 1

      grad = Nx.Defn.grad(y, fn y -> Nx.add(y, Nx.sin(x)) end)
      assert_equal(grad, Nx.tensor(6.0))

      grad = Nx.Defn.grad(x, fn x -> Nx.add(y, Nx.sin(x)) end)
      assert grad == Nx.cos(x)
    end

    test "supports heterogenous vectorization combinations" do
      x_vec = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) |> Nx.vectorize(:x)
      y_vec = Nx.tensor([10.0, 20.0]) |> Nx.vectorize(:y)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {a, b} -> Nx.multiply(a, b) end)

      assert_equal(grad_x, Nx.broadcast(30.0, {2, 3}) |> Nx.vectorize(:x))
      assert_equal(grad_y, Nx.tensor([21.0, 21.0]) |> Nx.vectorize(:y))
    end

    test "supports same-axis vectorization combinations" do
      x = Nx.tensor([[1, 2, 3], [4, 5, 6]])
      y = Nx.tensor([10, 20])
      x_vec = Nx.vectorize(x, :x)
      y_vec = Nx.vectorize(y, :x)

      {grad_x_vec, grad_y_vec} =
        Nx.Defn.grad({x_vec, y_vec}, fn {a, b} -> Nx.multiply(a, b) end)

      assert grad_x_vec ==
               Nx.tensor([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
               |> Nx.vectorize(x_vec.vectorized_axes)

      assert grad_y_vec == Nx.tensor([6.0, 15.0]) |> Nx.vectorize(y_vec.vectorized_axes)
    end

    # ── Edge case tests ──────────────────────────────────────────────

    test "vectorize/devectorize inside grad function" do
      x = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: false)
          re_vec = Nx.vectorize(devec, :batch)
          Nx.sum(re_vec)
        end)

      assert grad.vectorized_axes == [batch: 2]
      expected = Nx.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]) |> Nx.vectorize(:batch)
      assert grad == expected
    end

    test "reshape then vectorize inside grad" do
      x = Nx.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          reshaped = Nx.reshape(t, {2, 2})
          Nx.sum(reshaped)
        end)

      assert grad.vectorized_axes == [batch: 2]
    end

    test "non-vectorized input, vectorized output" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
      y = Nx.tensor([1.0, 1.0])

      grad = Nx.Defn.grad(y, fn y -> Nx.sum(Nx.add(x_vec, y)) end)
      assert_equal(grad, Nx.tensor([2.0, 2.0]))
    end

    test "rename vectorized axes inside grad" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:a)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: false)
          Nx.vectorize(devec, :b) |> Nx.sum()
        end)

      assert grad.vectorized_axes == [a: 2]
    end

    test "devectorize then compute then return scalar" do
      x = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: false)
          Nx.sum(Nx.multiply(devec, devec))
        end)

      assert grad.vectorized_axes == [batch: 2]
    end

    test "chained devectorize/vectorize with computation" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: false)
          doubled = Nx.multiply(devec, 2)
          re_vec = Nx.vectorize(doubled, :batch)
          Nx.sum(re_vec)
        end)

      assert grad.vectorized_axes == [batch: 2]
      expected = Nx.tensor([[2.0, 2.0], [2.0, 2.0]]) |> Nx.vectorize(:batch)
      assert grad == expected
    end

    test "multiple vectorized axes input" do
      x =
        Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        |> Nx.vectorize(:a)
        |> Nx.vectorize(:b)

      grad = Nx.Defn.grad(x, fn t -> Nx.sum(Nx.multiply(t, t)) end)
      assert grad.vectorized_axes == [a: 2, b: 2]
    end

    test "second-order grad" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          inner = Nx.Defn.grad(t, fn u -> Nx.sum(Nx.pow(u, 3)) end)
          Nx.sum(inner)
        end)

      assert grad.vectorized_axes == [batch: 2]
    end

    test "constant-grad ops with vectorized inputs (all/any/argmax/argmin)" do
      x = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) |> Nx.vectorize(:batch)

      grad = Nx.Defn.grad(x, fn t -> Nx.sum(Nx.multiply(t, Nx.argmax(t))) end)
      assert grad.vectorized_axes == [batch: 2]

      grad = Nx.Defn.grad(x, fn t -> Nx.sum(Nx.multiply(t, Nx.argmin(t))) end)
      assert grad.vectorized_axes == [batch: 2]
    end

    test "window_scatter_max/min with vectorized inputs" do
      t_data =
        Nx.tensor([
          [[7.0, 2.0, 5.0, 3.0], [8.0, 9.0, 1.0, 5.0]],
          [[1.0, 5.0, 7.0, 0.0], [6.0, 2.0, 4.0, 3.0]]
        ])

      t = Nx.vectorize(t_data, :batch)
      source = Nx.tensor([[2.0, 6.0], [3.0, 1.0]])
      init = 0

      grad =
        Nx.Defn.grad(t, fn t ->
          Nx.window_scatter_max(t, source, init, {1, 2}, strides: [1, 2], padding: :valid)
        end)

      assert grad.vectorized_axes == [batch: 2]
    end

    test "value_and_grad with vectorized target" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)

      {value, grad} =
        Nx.Defn.value_and_grad(x, fn t -> Nx.sum(Nx.multiply(t, t)) end)

      assert value.vectorized_axes == [batch: 2]
      assert grad.vectorized_axes == [batch: 2]
    end

    test "grad of non-vectorized target with vectorized capture" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
      y = Nx.tensor(2.0)

      grad = Nx.Defn.grad(y, fn y -> Nx.sum(Nx.multiply(x_vec, y)) end)
      assert_equal(grad, Nx.tensor(10.0))
    end

    test "grad w.r.t. tuple of vectorized and non-vectorized" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
      y = Nx.tensor(2.0)

      {grad_x, grad_y} =
        Nx.Defn.grad({x, y}, fn {a, b} -> Nx.sum(Nx.multiply(a, b)) end)

      assert_equal(grad_x, Nx.tensor([[2.0, 2.0], [2.0, 2.0]]) |> Nx.vectorize(:batch))
      assert_equal(grad_y, Nx.tensor(10.0))
    end

    test "finite difference of a vectorized cosine" do
      x = Nx.tensor([[0.4, -0.7], [1.1, 0.2]], type: :f64) |> Nx.vectorize(:batch)
      check_grads!(fn x -> Nx.sum(Nx.cos(x)) end, x, step: 1.0e-7, atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "large vectorized batch" do
      x = Nx.iota({64, 4}, type: :f32) |> Nx.divide(256) |> Nx.add(0.1) |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.exp(x)) end)
    end

    test "mixed vectorized axes with add" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:x)
      y_vec = Nx.tensor([10.0, 20.0]) |> Nx.vectorize(:y)
      {grad_x, grad_y} = Nx.Defn.grad({x_vec, y_vec}, fn {a, b} -> Nx.add(a, b) end)
      assert_equal(grad_x, Nx.tensor([[2.0, 2.0], [2.0, 2.0]]) |> Nx.vectorize(:x))
      assert_equal(grad_y, Nx.tensor([4.0, 4.0]) |> Nx.vectorize(:y))
    end

    test "mixed vectorized axes with multiply" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:x)
      y_vec = Nx.tensor([10.0, 20.0]) |> Nx.vectorize(:y)
      {grad_x, grad_y} = Nx.Defn.grad({x_vec, y_vec}, fn {a, b} -> Nx.multiply(a, b) end)
      assert_equal(grad_x, Nx.tensor([[30.0, 30.0], [30.0, 30.0]]) |> Nx.vectorize(:x))
      assert_equal(grad_y, Nx.tensor([10.0, 10.0]) |> Nx.vectorize(:y))
    end

    test "heterogenous vec grad: multiply (sums over the other axis)" do
      x_vec = Nx.tensor([2.0, 5.0]) |> Nx.vectorize(:foo)
      y_vec = Nx.tensor([3.0, 4.0]) |> Nx.vectorize(:bar)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {x, y} ->
          Nx.sum(Nx.multiply(x, y))
        end)

      assert_equal(grad_x, Nx.tensor([7.0, 7.0]) |> Nx.vectorize(:foo))
      assert_equal(grad_y, Nx.tensor([7.0, 7.0]) |> Nx.vectorize(:bar))
    end

    test "heterogenous vec grad: add (sums over the other axis)" do
      x_vec = Nx.tensor([2.0, 5.0]) |> Nx.vectorize(:foo)
      y_vec = Nx.tensor([3.0, 4.0, 6.0]) |> Nx.vectorize(:bar)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {x, y} ->
          Nx.sum(Nx.add(x, y))
        end)

      assert_equal(grad_x, Nx.tensor([3.0, 3.0]) |> Nx.vectorize(:foo))
      assert_equal(grad_y, Nx.tensor([2.0, 2.0, 2.0]) |> Nx.vectorize(:bar))
    end

    test "heterogenous vec grad: sin(add) (sums over the other axis)" do
      x_vec = Nx.tensor([0.5, 1.0]) |> Nx.vectorize(:foo)
      y_vec = Nx.tensor([0.0, 0.3]) |> Nx.vectorize(:bar)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {x, y} ->
          Nx.sum(Nx.sin(Nx.add(x, y)))
        end)

      partials =
        Nx.tensor([
          [:math.cos(0.5), :math.cos(0.8)],
          [:math.cos(1.0), :math.cos(1.3)]
        ])

      assert grad_x.vectorized_axes == [foo: 2]
      assert grad_y.vectorized_axes == [bar: 2]

      assert_all_close(Nx.devectorize(grad_x), Nx.sum(partials, axes: [1]), atol: 1.0e-6)
      assert_all_close(Nx.devectorize(grad_y), Nx.sum(partials, axes: [0]), atol: 1.0e-6)
    end

    test "heterogenous vec grad: x^2 * y (asymmetric, sums over the other axis)" do
      x_vec = Nx.tensor([2.0, 5.0]) |> Nx.vectorize(:foo)
      y_vec = Nx.tensor([3.0, 4.0]) |> Nx.vectorize(:bar)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {x, y} ->
          Nx.sum(Nx.multiply(Nx.pow(x, 2), y))
        end)

      assert_equal(grad_x, Nx.tensor([28.0, 70.0]) |> Nx.vectorize(:foo))
      assert_equal(grad_y, Nx.tensor([29.0, 29.0]) |> Nx.vectorize(:bar))
    end

    test "hidden vec axes inside grad: rename to different names and lengths" do
      x = Nx.iota({4, 2, 3}, type: :f32) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          t
          |> Nx.devectorize(keep_names: false)
          |> Nx.vectorize(a: 4, b: 2)
          |> Nx.sum()
        end)

      devec = Nx.devectorize(grad, keep_names: false)
      assert grad.vectorized_axes == [batch: 4]
      assert devec == Nx.broadcast(1.0, devec)
    end

    test "hidden vec axes inside grad: same outer name with hidden intermediate axes" do
      x = Nx.iota({4, 2, 3}, type: :f32) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          t
          |> Nx.devectorize(keep_names: false)
          |> Nx.vectorize(a: 4, b: 2)
          |> Nx.sum()
          |> Nx.devectorize(keep_names: false)
          |> Nx.vectorize(batch: 4)
          |> Nx.sum()
        end)

      devec = Nx.devectorize(grad, keep_names: false)
      assert grad.vectorized_axes == [batch: 4]
      assert devec == Nx.broadcast(1.0, devec)
    end

    test "hidden vec axes inside grad: same length, different name" do
      x = Nx.iota({4, 2, 3}, type: :f32) |> Nx.vectorize(:batch)

      grad =
        Nx.Defn.grad(x, fn t ->
          t
          |> Nx.devectorize(keep_names: false)
          |> Nx.vectorize(other: 4)
          |> Nx.sum()
        end)

      assert grad ==
               Nx.broadcast(1.0, {4, 2, 3}) |> Nx.vectorize(batch: 4)
    end

    test "same vec axis name with different input and output sizes" do
      x = Nx.tensor([[1], [2], [3]]) |> Nx.vectorize(x: 3)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: true)
          new_axis = Nx.reshape(devec, {1, 3, 1}, names: [:x, nil, nil])
          Nx.vectorize(new_axis, x: 1)
        end)

      assert grad == Nx.tensor([[1.0], [1.0], [1.0]]) |> Nx.vectorize(x: 3)
    end

    test "same vec axis name with different sizes then add" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) |> Nx.vectorize(x: 3)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: true)
          new_axis = Nx.reshape(devec, {1, 3, 2}, names: [:x, nil, nil])
          vec = Nx.vectorize(new_axis, x: 1)
          Nx.sum(Nx.add(vec, Nx.tensor([1.0, 10.0])))
        end)

      assert grad == Nx.broadcast(1.0, {3, 2}) |> Nx.vectorize(x: 3)
    end

    test "output vec axis size 1 with a different name then add" do
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) |> Nx.vectorize(x: 3)

      grad =
        Nx.Defn.grad(x, fn t ->
          devec = Nx.devectorize(t, keep_names: false)
          new_axis = Nx.reshape(devec, {1, 3, 2})
          vec = Nx.vectorize(new_axis, y: 1)
          Nx.sum(Nx.add(vec, Nx.tensor([1.0, 10.0])))
        end)

      assert grad == Nx.broadcast(1.0, {3, 2}) |> Nx.vectorize(x: 3)
    end

    test "vectorized grad through Nx.LinAlg.qr (custom grad)" do
      x =
        Nx.tensor([
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
          [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn t ->
        {q, r} = Nx.LinAlg.qr(t)
        Nx.add(Nx.sum(q), Nx.sum(r))
      end)
    end

    test "vectorized grad through Nx.LinAlg.qr for wide and complete" do
      wide =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
          [[3.0, 1.0, 2.0], [2.0, 4.0, 1.0]]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(wide, fn t ->
        {q, r} = Nx.LinAlg.qr(t)
        Nx.add(Nx.sum(q), Nx.sum(r))
      end)

      tall =
        Nx.tensor([
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
          [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(tall, fn t ->
        {q, r} = Nx.LinAlg.qr(t, mode: :complete)
        Nx.add(Nx.sum(q), Nx.sum(r))
      end)
    end

    test "vectorized grad through Nx.LinAlg.eigh (custom grad)" do
      x =
        Nx.tensor([
          [[2.0, 1.0], [1.0, 3.0]],
          [[4.0, 0.5], [0.5, 5.0]]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn t ->
        {evals, evecs} = Nx.LinAlg.eigh(t)
        Nx.add(Nx.sum(evals), Nx.sum(evecs))
      end)
    end

    test "vectorized grad through Nx.LinAlg.cholesky" do
      x =
        Nx.tensor([
          [[4.0, 2.0], [2.0, 5.0]],
          [[9.0, 3.0], [3.0, 5.0]],
          [[16.0, 4.0], [4.0, 8.0]]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn t -> Nx.sum(Nx.LinAlg.cholesky(t)) end)
    end

    test "vectorized grad through Nx.LinAlg.triangular_solve with captured a" do
      a = Nx.tensor([[1.0, 0.0], [2.0, 3.0]])

      b =
        Nx.tensor([
          [4.0, 5.0],
          [2.0, 3.0],
          [1.0, 1.0]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(b, fn b -> Nx.sum(Nx.LinAlg.triangular_solve(a, b)) end)
    end

    test "vectorized grad through Nx.select (abs via greater)" do
      x =
        Nx.tensor([
          [2.0, 3.0],
          [-5.0, -6.0],
          [1.0, 1.0]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x ->
        Nx.sum(Nx.select(Nx.greater(x, 0.0), x, Nx.negate(x)))
      end)
    end

    test "vectorized grad through Nx.select (abs via greater, unary minus in defn)" do
      x =
        Nx.tensor([
          [2.0, 3.0],
          [-5.0, -6.0],
          [1.0, 1.0]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, &vectorized_abs_select_unary/1)
    end

    test "vectorized grad through Nx.cond" do
      x =
        Nx.tensor([
          [2.0, 3.0],
          [-5.0, -6.0],
          [1.0, 1.0]
        ])
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, &vectorized_abs_cond/1)
    end

    test "grad/2 raises on Kernel unary minus in anonymous functions" do
      x = Nx.tensor([1.0, 2.0]) |> Nx.vectorize(:batch)

      assert_raise ArgumentError, ~r/not tensor-aware/, fn ->
        Nx.Defn.grad(x, fn t -> Nx.sum(-t) end)
      end
    end

    test "three different vectorized axes" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:x)
      y_vec = Nx.tensor([10.0, 20.0]) |> Nx.vectorize(:y)
      z_vec = Nx.tensor([100.0]) |> Nx.vectorize(:z)

      {grad_x, grad_y, grad_z} =
        Nx.Defn.grad({x_vec, y_vec, z_vec}, fn {a, b, c} ->
          Nx.add(Nx.multiply(a, b), c)
        end)

      assert_equal(grad_x, Nx.tensor([[30.0, 30.0], [30.0, 30.0]]) |> Nx.vectorize(:x))
      assert_equal(grad_y, Nx.tensor([10.0, 10.0]) |> Nx.vectorize(:y))
      assert_equal(grad_z, Nx.tensor([8.0]) |> Nx.vectorize(:z))
    end

    test "two vectorized inputs through sin(add)" do
      x_vec = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:x)
      y_vec = Nx.tensor([0.5, 1.0]) |> Nx.vectorize(:y)

      {grad_x, grad_y} =
        Nx.Defn.grad({x_vec, y_vec}, fn {a, b} -> Nx.sin(Nx.add(a, b)) end)

      partials =
        Nx.add(
          Nx.reshape(Nx.devectorize(x_vec, keep_names: false), {2, 2, 1}),
          Nx.tensor([0.5, 1.0])
        )
        |> Nx.cos()

      assert grad_x.vectorized_axes == [x: 2]
      assert grad_y.vectorized_axes == [y: 2]

      assert_all_close(Nx.devectorize(grad_x, keep_names: false), Nx.sum(partials, axes: [2]),
        atol: 1.0e-6
      )

      assert_all_close(Nx.devectorize(grad_y, keep_names: false), Nx.sum(partials, axes: [0, 1]),
        atol: 1.0e-6
      )
    end

    # ── check_vectorized_grad tests (from vectorized_grad_test) ──────

    test "exp (basic vectorized grad)" do
      x =
        Nx.tensor([[0.5, 1.0, 1.5], [2.0, 0.3, 0.8], [1.2, 0.7, 0.1]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.exp(x)) end)
    end

    test "multiply then sum" do
      x =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.multiply(x, x)) end)
    end

    test "sum axis 0 on 2D inner (exercises reduce_g fix)" do
      x =
        Nx.tensor(
          [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
            [[9.0, 10.0], [11.0, 12.0]]
          ],
          type: :f32
        )
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.sum(x, axes: [0])) end)
    end

    test "reshape inside grad (exercises reshape boundary crossing)" do
      x =
        Nx.tensor(
          [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
            [[9.0, 10.0], [11.0, 12.0]]
          ],
          type: :f32
        )
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.transpose(Nx.reshape(x, {4}))) end)
    end

    test "concatenate (exercises concatenate grad axis offset)" do
      x =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x ->
        Nx.sum(Nx.concatenate([x, Nx.multiply(x, 2)], axis: 0))
      end)
    end

    test "window_sum (exercises window_scatter adjust)" do
      x =
        Nx.tensor(
          [
            [[1.0, 2.0, 3.0, 4.0]],
            [[5.0, 6.0, 7.0, 8.0]],
            [[-1.0, 0.0, 1.0, 2.0]]
          ],
          type: :f32
        )
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.window_sum(x, {1, 2})) end)
    end

    test "dot with captured matrix (exercises concrete tensor handling)" do
      w = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32)

      t =
        Nx.tensor(
          [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
            [[9.0, 10.0], [11.0, 12.0]]
          ],
          type: :f32
        )

      check_vectorized_grad(
        Nx.vectorize(t, :batch),
        fn x -> Nx.sum(Nx.dot(x, w)) end
      )
    end

    test "cumulative_sum (exercises axis name collision fix)" do
      x =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.cumulative_sum(x)) end)
    end

    test "conv with vectorized (exercises conv grad)" do
      k = Nx.tensor([[[1.0, 0.0, -1.0]]])

      x =
        Nx.tensor([[[[1.0, 2.0, 3.0, 4.0]]], [[[5.0, 6.0, 7.0, 8.0]]]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.conv(x, k)) end)
    end

    test "while loop: repeated squaring (exercises while boundary)" do
      x =
        Nx.tensor([[0.5, 0.8], [1.2, 0.3], [0.9, 0.4]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, &while_square_n/1)
    end

    test "mixed: vectorized x * non-vectorized y (exercises broadcast_vectors)" do
      y = Nx.tensor([10.0, 20.0, 30.0], type: :f32)

      x =
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32)
        |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x -> Nx.sum(Nx.multiply(x, y)) end)
    end

    test "two vectorized axes (exercises unbroadcast for multiple axes)" do
      x = Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], type: :f32)
      x_vec = Nx.vectorize(x, [:a, :b])

      check_vectorized_grad(x_vec, fn x -> Nx.sum(Nx.multiply(x, x)) end)
    end

    test "input that is transposed and broadcast over another vectorized axis" do
      a = Nx.iota({2, 2, 2}, type: :f32) |> Nx.vectorize([:x, :y, :z])
      b = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize([:y, :x])

      assert_equal(
        Nx.Defn.grad(b, fn b -> Nx.multiply(a, Nx.pow(b, 2)) end),
        Nx.tensor([[2.0, 36.0], [30.0, 104.0]]) |> Nx.vectorize([:y, :x])
      )
    end

    test "composed: sigmoid(x @ w + b) (exercises composed chain with captures)" do
      w = Nx.tensor([[0.5, -0.3], [0.2, 0.8]], type: :f32)
      b = Nx.tensor([0.1, -0.1], type: :f32)
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]], type: :f32) |> Nx.vectorize(:batch)

      check_vectorized_grad(x, fn x ->
        Nx.sum(Nx.sigmoid(Nx.add(Nx.dot(x, w), b)))
      end)
    end

    defp example_vector, do: Nx.tensor([0.3, 0.7, 1.1])

    defp example_matrix, do: Nx.tensor([[0.3, 0.7], [1.1, -0.2], [0.5, 0.4]])

    defp example_wide_matrix, do: Nx.tensor([[0.3, 0.7, 1.1], [0.2, -0.4, 0.9]])

    defp example_weights, do: Nx.tensor([[1.0, 2.0], [0.5, -1.0], [0.3, 0.8]])

    defp example_data do
      Nx.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0], [0.1, 0.2, 0.3], [2.0, 1.0, 0.0]])
    end

    test "unvectorized parameter, elementwise operations" do
      p = example_vector()
      c = example_data()
      check_summed_grad(p, c, fn p, c -> Nx.sum(Nx.multiply(p, c)) end)
      check_summed_grad(p, c, fn p, c -> Nx.sum(Nx.sin(Nx.multiply(p, c))) end)
      check_summed_grad(p, c, fn p, c -> Nx.sum(Nx.outer(p, c)) end)
    end

    test "unvectorized parameter, grad is the sum over the vectorized entries" do
      p = example_vector()
      c = example_data()
      grad = Nx.Defn.grad(p, fn p -> Nx.sum(Nx.multiply(p, Nx.vectorize(c, :example))) end)
      assert_equal(grad, Nx.sum(c, axes: [0]))
    end

    test "unvectorized parameter, scalar" do
      c = example_data()
      s = Nx.tensor(0.7)
      check_summed_grad(s, c, fn s, c -> Nx.sum(Nx.sin(Nx.multiply(s, c))) end)

      check_summed_grad(s, c, fn s, c ->
        Nx.sum(Nx.multiply(Nx.stack([s, Nx.multiply(s, 2.0), s]), c))
      end)
    end

    test "unvectorized parameter, dot with a vector" do
      p = example_vector()
      c = example_data()
      check_summed_grad(p, c, fn p, c -> Nx.dot(c, p) end)
      check_summed_grad(p, c, fn p, c -> Nx.pow(Nx.dot(c, p), 2) end)
    end

    test "unvectorized parameter, dot with a matrix" do
      matrix = example_matrix()
      c = example_data()
      check_summed_grad(matrix, c, fn m, c -> Nx.sum(Nx.pow(Nx.dot(c, m), 2)) end)
      check_summed_grad(matrix, c, fn m, c -> Nx.sum(Nx.tanh(Nx.dot(c, m))) end)

      check_summed_grad(matrix, c, fn m, c ->
        Nx.sum(Nx.dot(Nx.sin(Nx.dot(c, m)), Nx.tensor([1.0, -2.0])))
      end)
    end

    test "unvectorized parameter, stack" do
      p = example_vector()
      c = example_data()

      check_summed_grad(p, c, fn p, c ->
        Nx.sum(Nx.multiply(Nx.stack([p[0], p[1], p[2]]), c))
      end)
    end

    test "unvectorized parameter, concatenate, pad and put_slice" do
      p = example_vector()
      c = example_data()

      check_summed_grad(p, c, fn p, c ->
        padded = Nx.put_slice(Nx.broadcast(0.0, {5}), [1], p)
        joined = Nx.concatenate([Nx.pad(padded, 0.0, [{1, 1, 0}]), p])
        Nx.sum(Nx.multiply(Nx.slice(joined, [0], [3]), c))
      end)
    end

    test "unvectorized parameter, cumulative_sum" do
      p = example_vector()
      c = example_data()
      check_summed_grad(p, c, fn p, c -> Nx.sum(Nx.multiply(Nx.cumulative_sum(p), c)) end)
    end

    test "unvectorized parameter, sort, take and gather" do
      p = example_vector()
      c = example_data()
      check_summed_grad(p, c, fn p, c -> Nx.sum(Nx.multiply(Nx.sort(p), c)) end)

      check_summed_grad(p, c, fn p, c ->
        Nx.sum(Nx.multiply(Nx.take(Nx.sort(Nx.cumulative_sum(p)), Nx.tensor([2, 0, 0])), c))
      end)

      check_summed_grad(p, c, fn p, c ->
        Nx.sum(Nx.multiply(Nx.gather(p, Nx.tensor([[2], [0], [1]])), c))
      end)
    end

    test "unvectorized parameter, slicing" do
      matrix = example_matrix()
      c = example_data()
      check_summed_grad(matrix, c, fn m, c -> Nx.sum(Nx.multiply(m[0], c[0..1])) end)
      check_summed_grad(matrix, c, fn m, c -> Nx.sum(Nx.slice(Nx.dot(c, m), [0], [1])) end)
    end

    test "unvectorized parameter, reductions and windows" do
      p = example_vector()
      matrix = example_matrix()
      c = example_data()

      check_summed_grad(matrix, c, fn m, c ->
        Nx.sum(Nx.multiply(Nx.reduce_max(m, axes: [1]), c))
      end)

      check_summed_grad(p, c, fn p, c ->
        Nx.sum(Nx.multiply(Nx.window_sum(p, {2}), c[0..1]))
      end)
    end

    test "unvectorized parameter, a kernel shared by every input of a convolution" do
      kernel = Nx.tensor([[[0.5, -0.2, 0.1]]])
      inputs = Nx.iota({4, 1, 1, 6}, type: :f32) |> Nx.divide(10)

      check_summed_grad(kernel, inputs, fn kernel, input -> Nx.sum(Nx.conv(input, kernel)) end)
    end

    test "unvectorized parameter, linear algebra" do
      c = example_data()
      lower = Nx.tensor([[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.1, 0.2, 4.0]])
      rhs = Nx.iota({4, 3, 2}, type: :f32)
      scales = Nx.tensor([1.0, 2.0, 3.0, 0.5])
      identity = Nx.multiply(Nx.eye(3), 5.0)

      check_summed_grad(lower, rhs, fn a, b ->
        Nx.sum(Nx.LinAlg.triangular_solve(Nx.tril(a), b))
      end)

      check_summed_grad(Nx.tensor([1.0, 2.0, 0.5]), c, fn b, a ->
        Nx.sum(
          Nx.pow(Nx.LinAlg.triangular_solve(Nx.add(Nx.tril(Nx.outer(a, a)), Nx.eye(3)), b), 2)
        )
      end)

      check_summed_grad(lower, scales, fn a, scale ->
        Nx.sum(Nx.LinAlg.cholesky(Nx.add(Nx.multiply(a, scale), identity)))
      end)

      check_summed_grad(lower, scales, fn a, scale ->
        {q, r} = Nx.LinAlg.qr(Nx.add(Nx.multiply(a, scale), identity))
        Nx.add(Nx.sum(q), Nx.sum(r))
      end)
    end

    test "unvectorized parameter, solve" do
      matrix = Nx.tensor([[1.0, 0.5], [0.7, 2.0]])
      data = Nx.tensor([[[1.5, 0.6], [0.9, 1.2]], [[0.8, 1.1], [1.3, 0.7]]])

      check_summed_grad(matrix, data, fn a, b ->
        Nx.sum(Nx.LinAlg.solve(Nx.add(Nx.multiply(a, b), Nx.eye(2)), b))
      end)
    end

    test "unvectorized batch of matrices, triangular_solve scaled by vectorized data" do
      lower =
        Nx.tensor([
          [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, 1.0, 4.0]],
          [[1.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.5, 3.0]]
        ])

      rhs = Nx.iota({2, 3, 2}, type: :f32)
      scales = Nx.tensor([1.0, 2.0, 3.0, 0.5])

      check_summed_grad(lower, scales, fn a, scale ->
        Nx.multiply(Nx.sum(Nx.LinAlg.triangular_solve(a, rhs)), scale)
      end)
    end

    test "triangular_solve with fewer vectorized axes than the output" do
      lower_devec =
        Nx.tensor([
          [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, 1.0, 4.0]],
          [[1.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.5, 3.0]]
        ])

      lower = Nx.vectorize(lower_devec, :foo)
      scale = Nx.tensor([1.0, 2.0, 3.0, 4.0]) |> Nx.vectorize(:bar)
      rhs = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

      solve_sum = fn a -> Nx.sum(Nx.LinAlg.triangular_solve(a, rhs)) end

      {grad_lower, grad_scale} =
        Nx.Defn.grad({lower, scale}, fn {a, scale} -> Nx.multiply(solve_sum.(a), scale) end)

      # scale sums to 10 over :bar
      expected_lower =
        Nx.stack([
          Nx.Defn.grad(lower_devec[0], solve_sum),
          Nx.Defn.grad(lower_devec[1], solve_sum)
        ])
        |> Nx.multiply(10.0)

      expected_scale = Nx.add(solve_sum.(lower_devec[0]), solve_sum.(lower_devec[1]))

      assert grad_lower.vectorized_axes == [foo: 2]
      assert grad_scale.vectorized_axes == [bar: 4]

      Nx.Testing.assert_all_close(Nx.devectorize(grad_lower), expected_lower, atol: @vec_atol)

      Nx.Testing.assert_all_close(
        Nx.devectorize(grad_scale),
        Nx.broadcast(expected_scale, {4}),
        atol: @vec_atol
      )
    end

    test "unvectorized parameter, cond and while" do
      p = example_vector()
      c = example_data()
      check_summed_grad(p, c, &vectorized_data_cond/2)
      check_summed_grad(p, c, &vectorized_data_while/2)
    end

    test "unvectorized parameter, a vectorized output with more than one vectorized axis" do
      p = example_vector()
      data = Nx.iota({2, 3, 3}, type: :f32) |> Nx.divide(5)
      fun = fn p, c -> Nx.sum(Nx.sin(Nx.multiply(Nx.dot(c, p), p))) end

      expected =
        for i <- 0..1, j <- 0..2 do
          Nx.Defn.grad(p, &fun.(&1, data[i][j]))
        end
        |> Nx.stack()
        |> Nx.sum(axes: [0])

      grad = Nx.Defn.grad(p, &fun.(&1, Nx.vectorize(data, [:a, :b])))

      assert grad.vectorized_axes == []
      assert_all_close(grad, expected, atol: @vec_atol)
    end

    test "unvectorized parameter, a vectorized axis of size one" do
      p = example_vector()
      data = Nx.tensor([[1.0, 2.0, 3.0]]) |> Nx.vectorize(:example)

      assert_equal(Nx.Defn.grad(p, fn p -> Nx.dot(data, p) end), Nx.tensor([1.0, 2.0, 3.0]))
    end

    test "unvectorized parameter, value_and_grad keeps the value vectorized and sums the gradient" do
      p = example_vector()
      c = example_data()
      data = Nx.vectorize(c, :example)
      {value, grad} = Nx.Defn.value_and_grad(p, fn p -> Nx.dot(data, p) end)

      assert value.vectorized_axes == [example: 4]
      assert_equal(grad, Nx.sum(c, axes: [0]))
    end

    test "unvectorized parameter, tuple of unvectorized and vectorized inputs" do
      p = example_vector()
      c = example_data()
      data = Nx.vectorize(c, :example)

      {grad_param, grad_data} =
        Nx.Defn.grad({p, data}, fn {p, data} -> Nx.sum(Nx.sin(Nx.dot(data, p))) end)

      cosines = c |> Nx.dot(p) |> Nx.cos() |> Nx.new_axis(1)

      assert grad_param.vectorized_axes == []
      assert_all_close(grad_param, Nx.sum(Nx.multiply(cosines, c), axes: [0]), atol: @vec_atol)

      assert grad_data.vectorized_axes == [example: 4]

      assert_all_close(
        Nx.devectorize(grad_data, keep_names: false),
        Nx.multiply(cosines, p),
        atol: @vec_atol
      )
    end

    test "unvectorized parameter, second order gradient" do
      p = example_vector()
      c = example_data()
      data = Nx.vectorize(c, :example)

      fun = fn p, data ->
        Nx.sum(Nx.Defn.grad(p, fn q -> Nx.sum(Nx.pow(Nx.dot(data, q), 3)) end))
      end

      expected =
        0..3
        |> Enum.map(fn i -> Nx.Defn.grad(p, &fun.(&1, c[i])) end)
        |> Nx.stack()
        |> Nx.sum(axes: [0])

      grad = Nx.Defn.grad(p, &fun.(&1, data))

      assert grad.vectorized_axes == []
      assert_all_close(grad, expected, atol: @vec_atol)
    end

    test "unvectorized parameter, a vectorized axis created inside the function" do
      matrix = example_matrix()
      grad = Nx.Defn.grad(matrix, fn m -> Nx.sum(Nx.pow(Nx.vectorize(m, :row), 2)) end)

      assert grad.vectorized_axes == []
      assert_all_close(grad, Nx.multiply(matrix, 2), atol: @vec_atol)
    end

    test "cotangent through elementwise operations" do
      x = example_vector()
      check_summed_cotangent_grad(x, &Nx.sin/1)
      check_summed_cotangent_grad(x, &Nx.multiply(&1, Nx.tensor([1.0, 2.0, 3.0])))
      check_summed_cotangent_grad(x, &Nx.select(Nx.greater(&1, 0.5), &1, Nx.multiply(&1, 2)))
      check_summed_cotangent_grad(x, &Nx.clip(&1, 0.4, 1.0))
    end

    test "cotangent through shape operations" do
      x = example_vector()
      matrix = example_wide_matrix()
      check_summed_cotangent_grad(x, &Nx.reverse/1)
      check_summed_cotangent_grad(matrix, &Nx.reshape(&1, {3, 2}))
      check_summed_cotangent_grad(matrix, &Nx.transpose/1)
      check_summed_cotangent_grad(x, &Nx.stack([&1[0], &1[1], &1[2]]))
      check_summed_cotangent_grad(x, &Nx.concatenate([&1, &1]))
    end

    test "cotangent through slicing and padding" do
      x = example_vector()
      check_summed_cotangent_grad(x, &Nx.slice(&1, [0], [2]))
      check_summed_cotangent_grad(x, &Nx.pad(&1, 0.0, [{1, 1, 0}]))
      check_summed_cotangent_grad(x, &Nx.put_slice(Nx.broadcast(0.0, {4}), [1], &1))
    end

    test "cotangent through indexing and sorting" do
      x = example_vector()
      check_summed_cotangent_grad(x, &Nx.take(&1, Nx.tensor([2, 0, 0])))
      check_summed_cotangent_grad(x, &Nx.gather(&1, Nx.tensor([[2], [0]])))
      check_summed_cotangent_grad(x, &Nx.sort/1)
      check_summed_cotangent_grad(x, &Nx.cumulative_sum/1)
    end

    test "cotangent through dot and outer" do
      x = example_vector()
      matrix = example_wide_matrix()
      weights = example_weights()
      check_summed_cotangent_grad(x, &Nx.dot(&1, weights))
      check_summed_cotangent_grad(matrix, &Nx.dot(&1, weights))
      check_summed_cotangent_grad(x, &Nx.outer(&1, &1))
    end

    test "cotangent through reductions and windows" do
      x = example_vector()
      matrix = example_wide_matrix()
      check_summed_cotangent_grad(matrix, &Nx.reduce_max(&1, axes: [1]))
      check_summed_cotangent_grad(x, &Nx.reduce_max(&1, axes: [0], keep_axes: true))
      check_summed_cotangent_grad(x, &Nx.window_sum(&1, {2}))
    end

    test "broadcast_vectors gives one gradient per entry" do
      p = example_vector()
      c = example_data()
      data = Nx.vectorize(c, :example)
      [param, _data] = Nx.broadcast_vectors([p, data])

      assert_equal(Nx.Defn.grad(param, fn p -> Nx.dot(data, p) end), data)

      assert_equal(
        Nx.Defn.grad(param, fn p -> Nx.sum(Nx.multiply(Nx.stack([p[0], p[1], p[2]]), data)) end),
        data
      )
    end

    test "per-entry gradients add up to the unvectorized gradient" do
      p = example_vector()
      c = example_data()
      data = Nx.vectorize(c, :example)
      [param, _data] = Nx.broadcast_vectors([p, data])
      fun = fn p -> Nx.sum(Nx.tanh(Nx.dot(data, p))) end

      per_entry = Nx.Defn.grad(param, fun)
      summed = Nx.Defn.grad(p, fun)

      assert per_entry.vectorized_axes == [example: 4]
      assert summed.vectorized_axes == []

      assert_all_close(
        Nx.sum(Nx.devectorize(per_entry, keep_names: false), axes: [0]),
        summed,
        atol: @vec_atol
      )
    end
  end

  describe "closure backend error" do
    test "raises a helpful error when closure tensor is on a non-default backend" do
      closure_tensor =
        Nx.tensor([1.0, 2.0, 3.0])
        |> Nx.backend_transfer({ProcessBackend, key: :grad_closure_test})

      assert_raise ArgumentError,
                   ~r"Nx.Defn.grad/2 failed because a tensor captured as a closure",
                   fn ->
                     Nx.Defn.grad(Nx.tensor([1.0, 2.0, 3.0]), fn x ->
                       Nx.add(x, closure_tensor)
                       |> Nx.sum()
                     end)
                   end
    end
  end

  describe "multi-tensor ops with captured closure tensors" do
    test "put_slice grad wrt the update with a captured target" do
      t = Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

      grad = Nx.Defn.grad(Nx.tensor([10.0, 20.0]), fn p -> Nx.sum(Nx.put_slice(t, [1], p)) end)
      assert grad == Nx.tensor([1.0, 1.0])
    end

    test "clip grad wrt min and max with a captured target" do
      t = Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

      grad_min = Nx.Defn.grad(Nx.tensor(1.5), fn lo -> Nx.sum(Nx.clip(t, lo, Nx.tensor(4.5))) end)
      assert grad_min == Nx.tensor(1.0)

      grad_max = Nx.Defn.grad(Nx.tensor(4.5), fn hi -> Nx.sum(Nx.clip(t, Nx.tensor(1.5), hi)) end)
      assert grad_max == Nx.tensor(1.0)
    end

    test "reduce and window_reduce raise their documented no-grad error, not a dispatch crash" do
      t = Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

      assert_raise ArgumentError, ~r"cannot compute gradient for Nx.reduce/4", fn ->
        Nx.Defn.grad(Nx.tensor(0.0), fn a -> Nx.reduce(t, a, fn x, acc -> Nx.add(x, acc) end) end)
      end

      assert_raise ArgumentError, ~r"cannot compute gradient for Nx.window_reduce/5", fn ->
        Nx.Defn.grad(Nx.tensor(0.0), fn a ->
          Nx.sum(Nx.window_reduce(t, a, {2}, fn x, acc -> Nx.max(x, acc) end))
        end)
      end
    end
  end

  describe "finite differences" do
    test "broadcast" do
      x = Nx.tensor([0.5, -1.0, 1.5], type: :f64)
      y = Nx.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]], type: :f64)

      check_grads!(
        fn x ->
          x |> Nx.reshape({1, 3}) |> Nx.multiply(y) |> Nx.sum()
        end,
        x
      )
    end

    test "reductions" do
      x = Nx.tensor([[0.5, 1.5], [0.25, 0.75]], type: :f64)
      check_grads!(fn x -> Nx.sum(Nx.pow(x, 2)) end, x)
      check_grads!(fn x -> Nx.product(Nx.add(x, 1)) end, x)
    end

    test "composition" do
      x = Nx.tensor([0.2, -0.4, 0.6], type: :f64)

      check_grads!(
        fn x ->
          x |> Nx.multiply(0.25) |> Nx.exp() |> Nx.sin() |> Nx.sum()
        end,
        x
      )
    end

    test "matrix product" do
      x = Nx.tensor([[0.5, -0.2], [0.3, 0.8]], type: :f64)
      check_grads!(fn x -> Nx.sum(Nx.dot(x, Nx.transpose(x))) end, x)
    end
  end
end
