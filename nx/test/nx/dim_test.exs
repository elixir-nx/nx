defmodule Nx.DimTest do
  use ExUnit.Case, async: true

  import Nx.Defn
  import Nx.Testing

  defmodule TestDynamicCompiler do
    @behaviour Nx.Defn.Compiler

    @impl true
    def __partitions_options__(opts), do: [opts]

    @impl true
    def __to_backend__(_opts), do: {Nx.BinaryBackend, []}

    @impl true
    def __jit__(key, vars, fun, args_list, opts),
      do: Nx.Defn.Evaluator.__jit__(key, vars, fun, args_list, opts)

    @impl true
    def __compile__(key, vars, fun, opts),
      do: Nx.Defn.Evaluator.__compile__(key, vars, fun, opts)

    @impl true
    def __compile_dynamic__(_key, vars, fun, dims, opts) do
      if pid = opts[:notify], do: send(pid, {:compiled, dims})
      symbolic_expr = fun.(vars)

      fn args_list, bindings ->
        if pid = opts[:notify], do: send(pid, {:invoked, bindings, symbolic_expr.shape})

        concrete_vars =
          Enum.map(vars, fn v ->
            Nx.Defn.Composite.traverse(v, fn %Nx.Tensor{shape: s} = t ->
              %{t | shape: Nx.Dim.resolve_shape(s, bindings)}
            end)
          end)

        Nx.Defn.Evaluator.__jit__(:dyn_test, concrete_vars, fun, args_list, [])
      end
    end
  end

  defmodule StaticOnlyCompiler do
    @behaviour Nx.Defn.Compiler

    @impl true
    def __partitions_options__(opts), do: [opts]

    @impl true
    def __to_backend__(_opts), do: {Nx.BinaryBackend, []}

    @impl true
    def __jit__(key, vars, fun, args_list, opts),
      do: Nx.Defn.Evaluator.__jit__(key, vars, fun, args_list, opts)

    @impl true
    def __compile__(key, vars, fun, opts),
      do: Nx.Defn.Evaluator.__compile__(key, vars, fun, opts)
  end

  defn linear_softmax(x, w, b) do
    logits = Nx.add(Nx.dot(x, [2], w, [0]), b)
    shifted = Nx.subtract(logits, Nx.reduce_max(logits, axes: [2], keep_axes: true))
    exps = Nx.exp(shifted)
    Nx.divide(exps, Nx.sum(exps, axes: [2], keep_axes: true))
  end

  test "debug_expr traces symbolic shapes and rejects unsound ops" do
    batch = Nx.dim(:batch)
    seq = Nx.dim(:seq, max: 4096)
    x = Nx.template({batch, seq, 8}, :f32)
    w = Nx.template({8, 4}, :f32)
    b = Nx.template({4}, :f32)

    expr = Nx.Defn.debug_expr(&linear_softmax/3).(x, w, b)
    assert expr.shape == {batch, seq, 4}
    assert inspect(expr) =~ "f32[batch][seq][4]"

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

    assert Nx.Shape.eigh({batch, batch}) == {{batch}, {batch, batch}}
  end

  test "Evaluator supports symbolic compile with names, containers, and reshape; static compilers raise" do
    batch = Nx.dim(:batch)
    seq = Nx.dim(:seq, max: 16)
    w = Nx.iota({8, 4}, type: :f32) |> Nx.divide(32.0)
    b = Nx.iota({4}, type: :f32) |> Nx.divide(8.0)

    compiled =
      Nx.Defn.compile(&linear_softmax/3, [
        Nx.template({batch, seq, 8}, :f32, names: [:batch, :seq, :feat]),
        Nx.template({8, 4}, :f32),
        Nx.template({4}, :f32)
      ])

    for {b_sz, s_sz} <- [{1, 3}, {2, 5}, {3, 2}] do
      x = Nx.iota({b_sz, s_sz, 8}, type: :f32) |> Nx.divide(64.0)
      assert_all_close(compiled.(x, w, b), linear_softmax(x, w, b))
    end

    # Static fallback also works for ops requiring concrete shapes (e.g. reshape :auto)
    flat =
      Nx.Defn.compile(fn %{x: x} -> Nx.reshape(x, {:auto, 1}) end, [
        %{x: Nx.template({batch, seq}, :f32)}
      ])

    assert_equal(flat.(%{x: Nx.iota({2, 3}, type: :f32)}), Nx.iota({6, 1}, type: :f32))

    assert_raise ArgumentError, ~r/vectorized axes/, fn ->
      Nx.Defn.compile(&Nx.abs/1, [Nx.vectorize(Nx.template({batch}, :f32), :v)])
    end

    assert_raise ArgumentError, ~r/does not support symbolic dimensions/, fn ->
      Nx.Defn.compile(&Nx.abs/1, [Nx.template({batch}, :f32)], compiler: StaticOnlyCompiler)
    end
  end

  test "dynamic compiler callback dispatches once and enforces runtime bindings" do
    batch = Nx.dim(:batch, min: 1, max: 4)
    seq = Nx.dim(:seq, min: 2, max: 8)
    tmpl = Nx.template({batch, seq, 4}, :f32)

    compiled =
      Nx.Defn.compile(&Nx.add/2, [tmpl, tmpl], compiler: TestDynamicCompiler, notify: self())

    assert_received {:compiled, %{batch: ^batch, seq: ^seq}}

    for {b_sz, s_sz} <- [{1, 2}, {2, 5}, {4, 8}] do
      x = Nx.iota({b_sz, s_sz, 4}, type: :f32)
      assert_equal(compiled.(x, x), Nx.add(x, x))
      assert_received {:invoked, %{batch: ^b_sz, seq: ^s_sz}, {^batch, ^seq, 4}}
    end

    refute_received {:compiled, _}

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
  end
end
