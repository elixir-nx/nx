defmodule Nx.DimTest do
  use ExUnit.Case, async: true

  import Nx.Defn
  import Nx.Testing

  defn linear_softmax(x, w, b) do
    logits = Nx.add(Nx.dot(x, [2], w, [0]), b)
    shifted = Nx.subtract(logits, Nx.reduce_max(logits, axes: [2], keep_axes: true))
    exps = Nx.exp(shifted)
    Nx.divide(exps, Nx.sum(exps, axes: [2], keep_axes: true))
  end

  defn cond_branch(x, flag) do
    if flag, do: Nx.add(x, 1), else: 0
  end

  test "debug_expr traces symbolic shapes and rejects unsound ops" do
    batch = Nx.dim(:batch)
    seq = Nx.dim(:seq, max: 4096)
    x = Nx.template({batch, seq, 8}, :f32)
    w = Nx.template({8, 4}, :f32)
    b = Nx.template({4}, :f32)

    expr = Nx.Defn.debug_expr(&linear_softmax/3).(x, w, b)
    assert expr.shape == {batch, seq, 4}
    assert inspect(expr) =~ "f32[<batch>][<seq>][4]"

    assert inspect(Nx.template({batch, 8}, :f32, names: [:batch, :feat])) =~
             "f32[batch: <batch>][feat: 8]"

    # Constant folding & commutative rewrites preserve symbolic shapes
    assert Nx.Defn.debug_expr(fn t -> Nx.add(t, 0) end).(x).shape == {batch, seq, 8}
    assert Nx.Defn.debug_expr(fn t -> Nx.multiply(t, 1) end).(x).shape == {batch, seq, 8}
    assert Nx.Defn.debug_expr(fn t -> Nx.add(Nx.add(t, 2), 3) end).(x).shape == {batch, seq, 8}

    assert_raise ArgumentError, ~r/cannot broadcast/, fn ->
      Nx.Defn.debug_expr(&Nx.add/2).(Nx.template({batch, 4}, :f32), Nx.template({seq, 4}, :f32))
    end

    assert_raise ArgumentError, ~r/does not equal/, fn ->
      Nx.Defn.debug_expr(&Nx.dot/2).(Nx.template({4, batch}, :f32), Nx.template({seq, 4}, :f32))
    end

    assert_raise ArgumentError, ~r/squeeze/, fn ->
      Nx.Defn.debug_expr(&Nx.squeeze/1).(Nx.template({batch, 4}, :f32))
    end

    assert_raise ArgumentError, ~r/put_slice/, fn ->
      Nx.Defn.debug_expr(fn t, u -> Nx.put_slice(t, [0], u) end).(
        Nx.template({Nx.dim(:n, max: 2)}, :f32),
        Nx.template({3}, :f32)
      )
    end

    assert_raise ArgumentError, ~r/top_k/, fn ->
      Nx.Shape.top_k({batch}, [nil], 2)
    end

    assert_raise ArgumentError, ~r/cannot reshape symbolic shape/, fn ->
      Nx.Shape.reshape({batch, 4}, {batch, 2, 2})
    end

    assert Nx.Shape.eigh({batch, batch}) == {{batch}, {batch, batch}}
  end

  test "Evaluator traces symbolic graph once and resolves shapes at eval time" do
    batch = Nx.dim(:batch)
    seq = Nx.dim(:seq, max: 16)
    w = Nx.iota({8, 4}, type: :f32) |> Nx.divide(32.0)
    b = Nx.iota({4}, type: :f32) |> Nx.divide(8.0)
    test_pid = self()

    traced_fn = fn x, w_in, b_in ->
      send(test_pid, :traced)
      linear_softmax(x, w_in, b_in)
    end

    compiled =
      Nx.Defn.compile(traced_fn, [
        Nx.template({batch, seq, 8}, :f32, names: [:batch, :seq, :feat]),
        Nx.template({8, 4}, :f32),
        Nx.template({4}, :f32)
      ])

    assert_received :traced

    for {b_sz, s_sz} <- [{1, 3}, {2, 5}, {3, 2}] do
      x = Nx.iota({b_sz, s_sz, 8}, type: :f32) |> Nx.divide(64.0)
      assert_all_close(compiled.(x, w, b), linear_softmax(x, w, b))
    end

    refute_received :traced

    # Nested containers and constant-folded ops reuse the single symbolic graph too
    container_fn = fn %{nested: {x, y}} ->
      send(test_pid, :traced_container)
      Nx.add(Nx.multiply(x, 1), y)
    end

    compiled_map =
      Nx.Defn.compile(container_fn, [
        %{nested: {Nx.template({batch, seq}, :f32), Nx.template({batch, seq}, :f32)}}
      ])

    assert_received :traced_container

    for {b_sz, s_sz} <- [{1, 2}, {3, 4}] do
      x = Nx.iota({b_sz, s_sz}, type: :f32)
      y = Nx.add(x, 2)
      assert_equal(compiled_map.(%{nested: {x, y}}), Nx.add(x, y))
    end

    refute_received :traced_container

    # Symbolic vectorized output axes and cond branches resolve cleanly
    vec_compiled = Nx.Defn.compile(&Nx.vectorize(&1, :b), [Nx.template({batch, 3}, :f32)])
    vec_out = vec_compiled.(Nx.iota({2, 3}, type: :f32))
    assert vec_out.vectorized_axes == [b: 2]
    assert Nx.devectorize(vec_out).shape == {2, 3}

    vec_in = Nx.Defn.compile(&Nx.add(&1, 1), [Nx.vectorize(Nx.template({2, batch}, :f32), :v)])
    v_arg = Nx.vectorize(Nx.iota({2, 4}, type: :f32), :v)
    assert_equal(vec_in.(v_arg), Nx.add(v_arg, 1))

    cond_compiled =
      Nx.Defn.compile(
        &cond_branch/2,
        [Nx.template({batch, 3}, :f32), Nx.template({}, :u8)]
      )

    for b_sz <- [1, 3] do
      x = Nx.iota({b_sz, 3}, type: :f32)
      assert_equal(cond_compiled.(x, Nx.tensor(1, type: :u8)), Nx.add(x, 1))
      assert_equal(cond_compiled.(x, Nx.tensor(0, type: :u8)), Nx.broadcast(0.0, {b_sz, 3}))
    end

    assert_raise ArgumentError, ~r/unbound symbolic dimension :missing/, fn ->
      bad_rt =
        Nx.Defn.compile(
          fn x ->
            Nx.runtime_call(Nx.template({Nx.dim(:missing), 3}, :f32), x, fn t, _ -> t end)
          end,
          [Nx.template({batch, 3}, :f32)]
        )

      bad_rt.(Nx.iota({2, 3}, type: :f32))
    end
  end

  test "compile enforces shared dim equality, bounds, and rejects invalid symbolic inputs" do
    batch = Nx.dim(:batch, min: 1, max: 4)
    seq = Nx.dim(:seq, min: 2, max: 8)
    tmpl = Nx.template({batch, seq, 4}, :f32)

    compiled = Nx.Defn.compile(&Nx.add/2, [tmpl, tmpl])

    for {b_sz, s_sz} <- [{1, 2}, {2, 5}, {4, 8}] do
      x = Nx.iota({b_sz, s_sz, 4}, type: :f32)
      assert_equal(compiled.(x, x), Nx.add(x, x))
    end

    assert_raise ArgumentError, ~r/expected 3/, fn ->
      compiled.(Nx.iota({2, 3, 4}, type: :f32), Nx.iota({2, 4, 4}, type: :f32))
    end

    assert_raise ArgumentError, ~r/outside 2\.\.8/, fn ->
      compiled.(Nx.iota({2, 1, 4}, type: :f32), Nx.iota({2, 1, 4}, type: :f32))
    end

    assert_raise ArgumentError, ~r/outside 2\.\.8/, fn ->
      compiled.(Nx.iota({2, 9, 4}, type: :f32), Nx.iota({2, 9, 4}, type: :f32))
    end

    assert_raise ArgumentError, ~r/got size #Nx\.Dim/, fn ->
      compiled.(tmpl, tmpl)
    end

    assert_raise ArgumentError, ~r/vectorized axes/, fn ->
      Nx.Defn.compile(&Nx.abs/1, [Nx.vectorize(Nx.template({batch}, :f32), :v)])
    end

    # Concrete arguments keep TemplateDiff errors alongside symbolic arguments
    mixed = Nx.Defn.compile(&Nx.dot/2, [Nx.template({batch, 4}, :f32), Nx.template({4, 2}, :f32)])

    assert_raise ArgumentError, ~r/is not compatible with compiled function template/, fn ->
      mixed.(Nx.iota({2, 4}, type: :f32), Nx.iota({4, 3}, type: :f32))
    end
  end
end
