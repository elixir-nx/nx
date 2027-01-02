defmodule EXLA.Defn.DynamicShapesTest do
  use EXLA.Case, async: true

  import Nx.Defn

  defn binary_and_unary_dag(x, bias) do
    y = Nx.exp(Nx.negate(Nx.abs(x)))
    z = Nx.add(Nx.multiply(y, 2.0), bias)
    Nx.sin(z) |> Nx.add(Nx.cos(z)) |> Nx.divide(Nx.add(Nx.sqrt(Nx.add(y, 1.0)), 1.0))
  end

  defn nested_ops(%{x: x, pair: {a, b}}) do
    %{sum: Nx.add(x, a), scaled: Nx.multiply(Nx.sigmoid(b), Nx.max(x, a))}
  end

  def handle_telemetry(_event, _measurements, %{key: key}, {pid, key}),
    do: send(pid, {:exla_compiled, key})

  def handle_telemetry(_event, _measurements, _metadata, _config), do: :ok

  defp attach_compile_telemetry(target_key) do
    id = {__MODULE__, make_ref()}

    :telemetry.attach(
      id,
      [:exla, :compilation],
      &__MODULE__.handle_telemetry/4,
      {self(), target_key}
    )

    on_exit(fn -> :telemetry.detach(id) end)
  end

  test "binary and unary ops trace once, cache per concrete shape, and match Evaluator" do
    batch = Nx.dim(:batch, min: 1, max: 8)
    seq = Nx.dim(:seq, min: 1, max: 16)
    pid = self()

    traced_fn = fn x, bias ->
      send(pid, :traced)
      binary_and_unary_dag(x, bias)
    end

    attach_compile_telemetry(traced_fn)

    compiled =
      Nx.Defn.compile(traced_fn, [Nx.template({batch, seq, 4}, :f32), Nx.template({4}, :f32)],
        compiler: EXLA
      )

    assert_received :traced
    refute_received {:exla_compiled, _}

    bias = Nx.tensor([0.25, -0.5, 0.75, 1.0], type: :f32)

    for {b, s} <- [{1, 2}, {3, 5}, {2, 3}] do
      x = Nx.iota({b, s, 4}, type: :f32) |> Nx.subtract(4.0) |> Nx.divide(5.0)
      expected = Nx.Defn.jit(&binary_and_unary_dag/2, compiler: Nx.Defn.Evaluator).(x, bias)
      assert_all_close(compiled.(x, bias), expected)
      assert_received {:exla_compiled, ^traced_fn}
    end

    # Repeated shape hits the EXLA executable cache with zero tracing and zero recompilation.
    x_repeat = Nx.iota({3, 5, 4}, type: :f32) |> Nx.divide(10.0)
    expected = Nx.Defn.jit(&binary_and_unary_dag/2, compiler: Nx.Defn.Evaluator).(x_repeat, bias)
    assert_all_close(compiled.(x_repeat, bias), expected)

    refute_received :traced
    refute_received {:exla_compiled, _}
  end

  test "supports broadcasting, casts, comparisons, bitwise, nested containers, and vectorization" do
    batch = Nx.dim(:batch)
    cols = Nx.dim(:cols)

    bcast =
      Nx.Defn.compile(
        fn a, b -> Nx.add(Nx.as_type(a, :f32), Nx.pow(b, 2.0)) end,
        [Nx.template({batch, 1}, :s32), Nx.template({1, cols}, :f32)],
        compiler: EXLA
      )

    for {b, c} <- [{2, 3}, {4, 5}] do
      a = Nx.iota({b, 1}, type: :s32)
      bt = Nx.iota({1, c}, type: :f32)
      assert_all_close(bcast.(a, bt), Nx.add(Nx.as_type(a, :f32), Nx.pow(bt, 2.0)))
    end

    bitwise =
      Nx.Defn.compile(
        fn a, b -> {Nx.less(a, b), Nx.bitwise_and(Nx.bitwise_not(a), b)} end,
        [Nx.template({batch, 4}, :s32), Nx.template({batch, 4}, :s32)],
        compiler: EXLA
      )

    for b <- [1, 3] do
      a = Nx.iota({b, 4}, type: :s32)
      bt = Nx.add(a, 2)
      {mask, mixed} = bitwise.(a, bt)
      assert_equal(mask, Nx.less(a, bt))
      assert_equal(mixed, Nx.bitwise_and(Nx.bitwise_not(a), bt))
    end

    nested =
      Nx.Defn.compile(
        &nested_ops/1,
        [
          %{
            x: Nx.template({batch, 3}, :f32),
            pair: {Nx.template({3}, :f32), Nx.template({batch, 3}, :f32)}
          }
        ],
        compiler: EXLA
      )

    for b <- [1, 4] do
      inp = %{
        x: Nx.iota({b, 3}, type: :f32),
        pair: {Nx.tensor([1.0, 2.0, 3.0], type: :f32), Nx.iota({b, 3}, type: :f32)}
      }

      got = nested.(inp)
      exp = Nx.Defn.jit(&nested_ops/1, compiler: Nx.Defn.Evaluator).(inp)
      assert_all_close(got.sum, exp.sum)
      assert_all_close(got.scaled, exp.scaled)
    end

    vec =
      Nx.Defn.compile(&Nx.add(&1, 1.0), [Nx.vectorize(Nx.template({2, batch}, :f32), :v)],
        compiler: EXLA
      )

    for b <- [2, 5] do
      v_arg = Nx.vectorize(Nx.iota({2, b}, type: :f32), :v)
      assert_all_close(vec.(v_arg), Nx.add(v_arg, 1.0))
    end
  end

  test "supports donation, bounds, symbolic constants, cached?, linear DAGs, and unused lazy inputs" do
    batch = Nx.dim(:batch, min: 2, max: 4)
    pid = self()

    donated =
      Nx.Defn.compile(fn x -> Nx.add(x, 1.0) end, [Nx.donatable(Nx.template({batch, 3}, :f32))],
        compiler: EXLA
      )

    for b <- [2, 4] do
      x = Nx.iota({b, 3}, type: :f32) |> Nx.backend_transfer(EXLA.Backend)
      assert_all_close(donated.(Nx.donatable(x)), Nx.add(Nx.iota({b, 3}, type: :f32), 1.0))
    end

    assert_raise ArgumentError, ~r/outside 2\.\.4/, fn ->
      donated.(Nx.donatable(Nx.iota({5, 3}, type: :f32)))
    end

    assert_raise ArgumentError, ~r/module_compilation is not supported/, fn ->
      Nx.Defn.compile(&Nx.abs/1, [Nx.template({batch, 3}, :f32)],
        compiler: EXLA,
        module_compilation: :to_mlir
      )
    end

    assert_raise ArgumentError, ~r/disk cache is not supported/, fn ->
      Nx.Defn.compile(&Nx.abs/1, [Nx.template({batch, 3}, :f32)],
        compiler: EXLA,
        cache: "/tmp/exla_sym.bin"
      )
    end

    # Symbolic constants (Nx.imag on real tensor + broadcast of scalar constant)
    unbounded = Nx.dim(:b)

    consts =
      Nx.Defn.compile(
        fn x -> {Nx.imag(x), Nx.add(x, Nx.broadcast(7.0, x))} end,
        [Nx.template({unbounded, 3}, :f32)],
        compiler: EXLA
      )

    for b <- [1, 4] do
      x = Nx.iota({b, 3}, type: :f32)
      {im, shifted} = consts.(x)
      assert_equal(im, Nx.broadcast(0.0, {b, 3}))
      assert_all_close(shifted, Nx.add(x, 7.0))
    end

    # Second compile reuses cached frozen expr without retracing; EXLA.cached?/3 works on templates
    shared_fn = fn x ->
      send(pid, :shared_traced)
      Nx.add(Nx.exp(x), 1.0)
    end

    tmpl = Nx.template({unbounded, 2}, :f32)
    refute EXLA.cached?(shared_fn, [tmpl])
    c1 = Nx.Defn.compile(shared_fn, [tmpl], compiler: EXLA)
    assert_received :shared_traced
    assert EXLA.cached?(shared_fn, [tmpl])
    c2 = Nx.Defn.compile(shared_fn, [tmpl], compiler: EXLA)
    refute_received :shared_traced

    x1 = Nx.iota({2, 2}, type: :f32)
    x2 = Nx.iota({5, 2}, type: :f32)
    assert_all_close(c1.(x1), Nx.add(Nx.exp(x1), 1.0))
    assert_all_close(c2.(x2), Nx.add(Nx.exp(x2), 1.0))
    refute_received :shared_traced

    # Deep shared diamond DAG stays linear across process copies
    diamond =
      Nx.Defn.compile(
        fn x -> Enum.reduce(1..14, x, fn _, acc -> Nx.multiply(acc, acc) end) end,
        [Nx.template({unbounded, 2}, :f32)],
        compiler: EXLA
      )

    assert :erts_debug.flat_size(diamond) < 20_000

    assert_all_close(
      Task.await(Task.async(fn -> diamond.(Nx.broadcast(1.0, {3, 2})) end)),
      Nx.broadcast(1.0, {3, 2})
    )

    # Unused symbolic LazyContainer inputs are never evaluated and do not fragment executable cache
    used_only = fn %LazyWrapped{a: a, c: c} -> Nx.add(a, c) end
    attach_compile_telemetry(used_only)

    lazy_compiled =
      Nx.Defn.compile(
        used_only,
        [
          %LazyOnly{
            a: Nx.template({Nx.dim(:a_dim), 2}, :f32),
            b: Nx.template({Nx.dim(:b_dim), 2}, :f32),
            c: Nx.template({2}, :f32)
          }
        ],
        compiler: EXLA
      )

    a = Nx.iota({3, 2}, type: :f32)
    c = Nx.tensor([1.0, 2.0], type: :f32)

    assert_all_close(
      lazy_compiled.(%LazyOnly{a: a, b: Nx.template({2, 2}, :f32), c: c}),
      Nx.add(a, c)
    )

    assert_received {:exla_compiled, ^used_only}

    assert_all_close(
      lazy_compiled.(%LazyOnly{a: a, b: Nx.template({7, 2}, :f32), c: c}),
      Nx.add(a, c)
    )

    refute_received {:exla_compiled, ^used_only}
  end
end
