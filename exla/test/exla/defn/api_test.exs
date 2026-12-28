defmodule EXLA.Defn.APITest do
  use EXLA.Case, async: true

  import Nx.Defn
  import ExUnit.CaptureLog

  defn add_two(a, b), do: a + b

  describe "multi-client" do
    test "converts from host to separate client" do
      a = Nx.tensor(1, backend: {EXLA.Backend, client: :host})
      b = Nx.tensor(2, backend: {EXLA.Backend, client: :host})

      assert_equal(
        EXLA.jit(&add_two/2, client: :other_host).(a, b),
        Nx.tensor(3)
      )
    end

    test "converts from host to separate client through lazy transfers" do
      a = Nx.tensor(1, backend: {EXLA.Backend, client: :host})
      b = Nx.tensor(2, backend: {EXLA.Backend, client: :host})

      assert_equal(
        EXLA.jit(&add_two/2, client: :other_host, lazy_transfers: :always).(a, b),
        Nx.tensor(3)
      )
    end
  end

  describe "options" do
    test "logs when debugging" do
      logs =
        capture_log(fn ->
          EXLA.jit(&add_two/2, debug: true).(2, 3)
        end)

      assert logs =~ ~r"EXLA defn evaluation #Function<[^>]+> cache (hit|miss) in \d+\.\dms"
      assert logs =~ ~r"EXLA compilation #Function<[^>]+> cache (hit|miss) in \d+\.\dms"
      assert logs =~ ~r"EXLA device \d lock in \d+\.\dms"
      assert logs =~ ~r"EXLA execution on device \d in \d+\.\dms"

      logs =
        capture_log(fn ->
          EXLA.jit(&add_two/2, debug: true).(2, 3)
        end)

      assert logs =~ ~r"EXLA defn evaluation #Function<[^>]+> cache hit in \d+\.\dms"
      assert logs =~ ~r"EXLA compilation #Function<[^>]+> cache hit in \d+\.\dms"
      assert logs =~ ~r"EXLA device \d lock in \d+\.\d+ms"
      assert logs =~ ~r"EXLA execution on device \d in \d+\.\dms"
    end
  end

  describe "containers" do
    defn container_as_input(%Container{a: a, b: b}) do
      a * b
    end

    defn update_container(var, x) do
      %{var | b: x}
    end

    defn dot_container(container) do
      container.a * container.b
    end

    defn container_with_map_tuple(%Container{a: {x, y}, b: %{} = b}) do
      %{a: a, b: b} = b
      x * y * a * b
    end

    test "matched as input" do
      inp = %Container{a: Nx.tensor(5), b: Nx.tensor(3)}

      assert_equal(container_as_input(inp), Nx.tensor(15))
    end

    test "updated" do
      inp = %Container{a: Nx.tensor(1), b: 2, c: :reset, d: :keep}

      assert %Container{a: a, b: b, c: c, d: d} = update_container(inp, Nx.tensor(8))
      assert_equal(a, Nx.tensor(1))
      assert_equal(b, Nx.tensor(8))
      assert c == nil
      assert d == :keep
    end

    test "can be used with dot syntax" do
      inp = %Container{a: Nx.tensor(1), b: 2}
      assert_equal(dot_container(inp), Nx.tensor(2))
    end

    test "can be used with nested collections" do
      inp = %Container{a: {Nx.tensor(1), Nx.tensor(2)}, b: %{a: Nx.tensor(3), b: Nx.tensor(4)}}
      assert_equal(container_with_map_tuple(inp), Nx.tensor(24))
    end
  end

  describe "batch" do
    test "when padded" do
      input = Nx.tensor([[1, 2, 3]], backend: EXLA.Backend)
      batch = [input] |> Nx.Batch.concatenate() |> Nx.Batch.pad(1)
      predict = Nx.Defn.jit(fn input -> input end, compiler: EXLA)
      assert_equal(predict.(batch), Nx.tensor([[1, 2, 3], [0, 0, 0]]))
    end
  end

  describe "cache" do
    defn merge(init_map) do
      params = init()
      merge_transform(params, init_map)
    end

    deftransformp(merge_transform(params, init_map), do: Map.merge(params, init_map))

    defn init() do
      %{"x" => rand(), "y" => rand()}
    end

    deftransformp rand, do: :rand.uniform()

    test "considers map keys in cache keys" do
      assert_equal(merge(%{"x" => 10})["x"], Nx.tensor(10))
      assert_equal(merge(%{"y" => 10})["y"], Nx.tensor(10))
    end

    defn subtract_two(a, b), do: a - b

    @tag :multi_device
    test "a compilation on one host device is cached for every device" do
      device_count = EXLA.Client.fetch!(:host).device_count

      a = Nx.tensor(1, backend: {EXLA.Backend, client: :host})
      b = Nx.tensor(2, backend: {EXLA.Backend, client: :host})

      for device_id <- 0..(device_count - 1) do
        refute EXLA.cached?(&subtract_two/2, [a, b], client: :host, device_id: device_id)
      end

      EXLA.jit(&subtract_two/2, client: :host, device_id: 0).(a, b)

      for device_id <- 0..(device_count - 1) do
        assert EXLA.cached?(&subtract_two/2, [a, b], client: :host, device_id: device_id)
      end
    end
  end

  describe "disk cache" do
    @tag :tmp_dir
    test "reads and writes", %{tmp_dir: dir} do
      cache = Path.join(dir, "exla.cache")

      assert capture_log(fn ->
               assert_equal(
                 EXLA.jit(&Nx.multiply/2, cache: cache, debug: true).(2, 3),
                 Nx.tensor(6)
               )
             end) =~ "EXLA disk cache not found"

      assert capture_log(fn ->
               assert_equal(
                 EXLA.jit(&Nx.multiply/2, cache: cache, debug: true).(3, 4),
                 Nx.tensor(12)
               )
             end) =~ "EXLA disk cache found"

      assert capture_log(fn ->
               assert_equal(
                 EXLA.jit(&Nx.multiply/2, cache: cache, debug: true).(
                   Nx.tensor([3]),
                   Nx.tensor([4])
                 ),
                 Nx.tensor([12])
               )
             end) =~ "EXLA disk cache does not match configuration"

      assert capture_log(fn ->
               assert_equal(
                 EXLA.jit(&Nx.multiply/2, cache: cache, debug: true).(
                   Nx.tensor([3]),
                   Nx.tensor([4])
                 ),
                 Nx.tensor([12])
               )
             end) =~ "EXLA disk cache found"
    end
  end

  describe "io_calls" do
    defp send_to_self(tag) do
      parent = self()
      fn value -> send(parent, {tag, value}) end
    end

    defn hook_default(a, b) do
      io_call(a + b, :default, send_to_self(:default))
    end

    test "executes io_call with default" do
      assert hook_default(2, 3)
      assert_receive {:default, tensor}
      assert_equal(tensor, Nx.tensor(5))
    end

    test "executes io_call with callback" do
      assert_equal(
        EXLA.jit(&hook_default/2, hooks: %{default: send_to_self(:tag)}).(2, 3),
        Nx.tensor(5)
      )

      assert_receive {:tag, tensor}
      assert_equal(tensor, Nx.tensor(5))

      # Executing again with another tag works
      assert_equal(
        EXLA.jit(&hook_default/2, hooks: %{default: send_to_self(:another_tag)}).(2, 3),
        Nx.tensor(5)
      )

      assert_receive {:another_tag, tensor}
      assert_equal(tensor, Nx.tensor(5))
    end

    defn hook_optional(a, b) do
      io_call(a + b, :optional)
    end

    test "executes optional io_call" do
      assert_equal(hook_optional(2, 3), Nx.tensor(5))

      assert_equal(
        EXLA.jit(&hook_optional/2, hooks: %{optional: send_to_self(:tag)}).(2, 3),
        Nx.tensor(5)
      )

      assert_receive {:tag, tensor}
      assert_equal(tensor, Nx.tensor(5))
    end

    defn hook_factorial(x) do
      {factorial, _} =
        while {factorial = 1.0, x}, Nx.greater(x, 1) do
          io_call({factorial * x, x - 1}, :factorial)
        end

      factorial
    end

    test "executes io_call within while" do
      assert_equal(
        EXLA.jit(&hook_factorial/1, hooks: %{factorial: send_to_self(:tag)}).(5),
        Nx.tensor(120.0)
      )

      assert_received {:tag, tuple}
      assert tuple == {Nx.tensor(5.0), Nx.tensor(4)}
      assert_received {:tag, tuple}
      assert tuple == {Nx.tensor(20.0), Nx.tensor(3)}
      assert_received {:tag, tuple}
      assert tuple == {Nx.tensor(60.0), Nx.tensor(2)}
      assert_received {:tag, tuple}
      assert tuple == {Nx.tensor(120.0), Nx.tensor(1)}
    end

    defn hook_grad_fifth_power(x) do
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

    test "executes io_call in the gradient of a while once per iteration" do
      fun = EXLA.jit(&hook_grad_fifth_power/1, hooks: %{gradient_step: send_to_self(:tag)})
      assert_all_close(fun.(Nx.tensor(1.5)), 5 * 1.5 ** 4)

      for _ <- 1..5, do: assert_received({:tag, _})
      refute_received {:tag, _}
    end

    defn hook_cond(a, b) do
      cond do
        a == -1 -> io_call(b * 2, :cond)
        a == 1 -> io_call(b / 2, :cond)
        true -> io_call(Nx.pow(b, 2), :cond)
      end
    end

    test "executes io_call within cond" do
      assert_equal(
        EXLA.jit(&hook_cond/2, hooks: %{cond: send_to_self(:tag)}).(1, 4),
        Nx.tensor(2.0)
      )

      assert_received {:tag, tensor}
      assert_equal(tensor, Nx.tensor(2.0))

      assert_equal(
        EXLA.jit(&hook_cond/2, hooks: %{cond: send_to_self(:tag)}).(-1, 4),
        Nx.tensor(8.0)
      )

      assert_received {:tag, tensor}
      assert_equal(tensor, Nx.tensor(8))

      assert_equal(
        EXLA.jit(&hook_cond/2, hooks: %{cond: send_to_self(:tag)}).(0, 4),
        Nx.tensor(16.0)
      )

      assert_received {:tag, tensor}
      assert_equal(tensor, Nx.tensor(16))
    end

    defn hook_container(container) do
      io_call(container, :container)
    end

    test "executes io_call with container" do
      container = %Container{a: 1, b: 2, c: :reset, d: :elem}
      EXLA.jit(&hook_container/1, hooks: %{container: send_to_self(:tag)}).(container)

      assert_receive {:tag, %Container{a: a, b: b, c: nil, d: :elem}}
      assert_equal(a, Nx.tensor(1))
      assert_equal(b, Nx.tensor(2))
    end

    defn hook_raises(a, b) do
      io_call(a + b, :raises, fn _ -> raise "boom" end)
    end

    test "propagates the original exception when io_call raises" do
      assert_raise RuntimeError, "boom", fn ->
        EXLA.jit(&hook_raises/2).(2, 3)
      end
    end

    defn side_effect_hooks(a, b) do
      b = io_call(b, :b)
      a = io_call(a, :a)
      a + b
    end

    test "executes io_calls as side effects" do
      parent = self()
      send_value = fn value -> send(parent, Nx.to_number(value)) end

      assert_equal(
        EXLA.jit(&side_effect_hooks/2, hooks: %{a: send_value, b: send_value}).(1, 2),
        Nx.tensor(3)
      )

      assert_received 2
      assert_received 1
    end

    defn io_call_ordered(a, b) do
      b = io_call(b, :b)
      a = io_call(a, :a)
      a + b
    end

    test "executes io_calls in sequence" do
      parent = self()
      send_value = fn value -> send(parent, Nx.to_number(value)) end

      assert_equal(
        EXLA.jit(&io_call_ordered/2, hooks: %{a: send_value, b: send_value}).(1, 2),
        Nx.tensor(3)
      )

      assert_received 2
      assert_received 1
    end

    defn io_call_chain(a, b, c) do
      a = io_call(a, :a)
      b = io_call(b, :b)
      c = io_call(c, :c)
      a + c + b
    end

    test "executes independent io_calls in program order" do
      parent = self()
      counter = :counters.new(1, [])

      send_value =
        fn value ->
          current_counter = :counters.get(counter, 1)
          :counters.add(counter, 1, 1)
          send(parent, {:tag, Nx.to_number(value), current_counter})
        end

      # If definition ordering was not preserved, the delay and result usage ordering in the defn
      # would cause the assertions to fail.
      send_value_with_delay =
        fn value ->
          Process.sleep(500)
          send_value.(value)
        end

      assert_equal(
        EXLA.jit(&io_call_chain/3,
          hooks: %{a: send_value, b: send_value_with_delay, c: send_value}
        ).(
          1,
          2,
          3
        ),
        Nx.tensor(6)
      )

      # The returned counters ensure io_call ordering is preserved

      assert_received {:tag, 1, 0}
      assert_received {:tag, 2, 1}
      assert_received {:tag, 3, 2}
    end

    defn io_call_passthrough(a, b) do
      io_call(a + b, &Function.identity/1)
    end

    test "executes io_call with anonymous function callback" do
      assert_equal(EXLA.jit(&io_call_passthrough/2).(2, 3), Nx.tensor(5))
    end

    defmodule IOCallBlock do
      defstruct []
    end

    deftransform io_call_block(a, name) do
      Nx.block(%IOCallBlock{}, [a], nil, fn _struct, a -> Nx.io_call(Nx.multiply(a, 2), name) end)
    end

    deftransform runtime_call_block(a, callback) do
      Nx.block(%IOCallBlock{}, [a], nil, fn _struct, a ->
        Nx.runtime_call(a, Nx.multiply(a, 2), callback)
      end)
    end

    defn io_call_in_block(a), do: io_call_block(a, :block)

    defn io_call_around_block(a) do
      a |> io_call(:before) |> io_call_block(:block) |> io_call(:after)
    end

    defn io_call_in_two_blocks(a) do
      io_call_block(a, :first) + io_call_block(a + 1, :second)
    end

    defn io_call_in_block_in_while(a) do
      {a, _i} =
        while {a, i = 0}, i < 3 do
          {io_call_block(a, :block), i + 1}
        end

      a
    end

    defn io_call_in_block_in_cond(a) do
      if a > 0 do
        io_call_block(a, :taken)
      else
        io_call_block(a, :not_taken)
      end
    end

    test "executes io_call within a block" do
      assert_equal(
        EXLA.jit(&io_call_in_block/1, hooks: %{block: send_to_self(:block)}).(3),
        Nx.tensor(6)
      )

      assert_receive {:block, tensor}
      assert_equal(tensor, Nx.tensor(6))
      refute_received {:block, _}
    end

    test "executes io_calls before, within and after a block in program order" do
      hooks = %{
        before: send_to_self(:seen),
        block: send_to_self(:seen),
        after: send_to_self(:seen)
      }

      assert_equal(EXLA.jit(&io_call_around_block/1, hooks: hooks).(3), Nx.tensor(6))

      for expected <- [3, 6, 6] do
        assert_receive {:seen, tensor}
        assert_equal(tensor, Nx.tensor(expected))
      end

      refute_received {:seen, _}
    end

    test "executes the io_call of each of two blocks" do
      hooks = %{first: send_to_self(:first), second: send_to_self(:second)}
      assert_equal(EXLA.jit(&io_call_in_two_blocks/1, hooks: hooks).(3), Nx.tensor(14))

      assert_receive {:first, first}
      assert_receive {:second, second}
      assert_equal(first, Nx.tensor(6))
      assert_equal(second, Nx.tensor(8))
    end

    test "executes io_call within a block within while" do
      hooks = %{block: send_to_self(:block)}
      assert_equal(EXLA.jit(&io_call_in_block_in_while/1, hooks: hooks).(1), Nx.tensor(8))

      for expected <- [2, 4, 8] do
        assert_receive {:block, tensor}
        assert_equal(tensor, Nx.tensor(expected))
      end

      refute_received {:block, _}
    end

    test "executes io_call within a block within the taken branch of cond" do
      hooks = %{taken: send_to_self(:taken), not_taken: send_to_self(:not_taken)}
      assert_equal(EXLA.jit(&io_call_in_block_in_cond/1, hooks: hooks).(3), Nx.tensor(6))

      assert_receive {:taken, tensor}
      assert_equal(tensor, Nx.tensor(6))
      refute_received {:not_taken, _}
    end

    test "executes runtime_call within a block" do
      parent = self()

      callback = fn tensor, _opts ->
        send(parent, {:runtime_call, tensor})
        tensor
      end

      assert_equal(
        EXLA.jit(&runtime_call_block(&1, callback)).(Nx.tensor([1.0, 2.0])),
        Nx.tensor([2.0, 4.0])
      )

      assert_receive {:runtime_call, tensor}
      assert_equal(tensor, Nx.tensor([2.0, 4.0]))
    end
  end

  describe "runtime raise" do
    defn maybe_raise(value, predicate) do
      if predicate do
        runtime_raise("runtime check failed")
      else
        value
      end
    end

    defn halt_on_nth(x, n) do
      {x, i, _n} =
        while {x, i = 0, n}, i < 10 do
          i =
            if i == n do
              runtime_raise("Halting on selected iteration")
            else
              i
            end

          {x + 1, i + 1, n}
        end

      {x, i}
    end

    test "passes values through when the predicate is false" do
      assert_equal(EXLA.jit(&maybe_raise/2).(Nx.tensor([1, 2]), 0), Nx.tensor([1, 2]))
    end

    test "raises when the predicate is true" do
      assert_raise RuntimeError, "runtime check failed", fn ->
        EXLA.jit(&maybe_raise/2).(1, 1)
      end
    end

    test "halts a while loop on the selected iteration" do
      assert {x, i} = EXLA.jit(&halt_on_nth/2).(0, 11)
      assert_equal(x, Nx.tensor(10))
      assert_equal(i, Nx.tensor(10))

      assert_raise RuntimeError, "Halting on selected iteration", fn ->
        EXLA.jit(&halt_on_nth/2).(0, 5)
      end
    end

    defn halt_on_nth_with_value(x, n) do
      {x, i, _n} =
        while {x, i = 0, n}, i < 10 do
          i =
            if i == n do
              io_call(i, fn i ->
                raise "Halting on iteration #{Nx.to_number(i)}"
              end)
            else
              i
            end

          {x + 1, i + 1, n}
        end

      {x, i}
    end

    test "io_call can raise with the runtime iteration value" do
      assert_raise RuntimeError, "Halting on iteration 5", fn ->
        EXLA.jit(&halt_on_nth_with_value/2).(0, 5)
      end
    end

    defn callback_rescues(value) do
      io_call(value, fn t ->
        try do
          raise "internal boom"
        rescue
          _ -> t
        end
      end)
    end

    test "does not bubble a raise rescued inside the callback" do
      assert_equal(EXLA.jit(&callback_rescues/1).(Nx.tensor(4)), Nx.tensor(4))
    end
  end

  describe "cross-client io_calls" do
    defn hooked_add(a, b) do
      io_call(a + b, :add)
    end

    test "concurrent io_calls on different clients serialize on same device" do
      parent = self()
      io_call_fn = fn value -> send(parent, {:io_called, value}) end

      # Exercises the pattern that previously caused SIGABRT: multiple EXLA
      # clients running io_calls (outfeed) concurrently on the same device.
      # The device-level lock key ensures these serialize rather than
      # corrupting XLA's global per-device outfeed queue.
      #
      # Note: this test documents the unsafe pattern but cannot reliably
      # trigger the race on its own — the original crash required concurrent
      # outfeed from separate ExUnit async modules, not just concurrent tasks.
      tasks =
        for client <- [:host, :other_host], _ <- 1..4 do
          Task.async(fn ->
            EXLA.jit(&hooked_add/2, client: client, hooks: %{add: io_call_fn}).(2, 3)
          end)
        end

      results = Task.await_many(tasks, 30_000)
      assert Enum.all?(results, &(Nx.to_number(&1) == 5))
    end
  end

  describe "block ops via Evaluator with EXLA.Backend" do
    # Regression test: before the fix, eval_apply(:block, ...) wrapped block_apply_default
    # in a Nx.Defn.Compiler.fun and passed it to backend.block. EXLA.Backend.block JIT-traces
    # that fun through Nx.Defn.Expr.block, calling it with Expr params. block_apply_default
    # then hit composite_eval which raised on Expr tensors at the :parameter guard.
    #
    # The fix: pass the original callback directly so JIT-tracing works as intended.
    setup do
      Nx.default_backend({EXLA.Backend, client: :host})
      # Override the global EXLA compiler set in test_helper so Evaluator handles defn dispatch
      Nx.Defn.default_options(compiler: Nx.Defn.Evaluator)
      :ok
    end

    defn block_top_k(t), do: Nx.top_k(t, k: 2)
    defn block_cumulative_sum(t), do: Nx.cumulative_sum(t)
    defn block_logical_not(t), do: Nx.logical_not(t)

    test "top_k" do
      t = Nx.tensor([3.0, 1.0, 4.0, 1.0, 5.0], backend: {EXLA.Backend, client: :host})
      {values, indices} = block_top_k(t)
      assert_equal(values, Nx.tensor([5.0, 4.0]))
      assert_equal(indices, Nx.tensor([4, 2]))
    end

    test "cumulative_sum" do
      t = Nx.tensor([1.0, 2.0, 3.0, 4.0], backend: {EXLA.Backend, client: :host})
      assert_equal(block_cumulative_sum(t), Nx.tensor([1.0, 3.0, 6.0, 10.0]))
    end

    test "logical_not" do
      t = Nx.tensor([1, 0, 1, 0], backend: {EXLA.Backend, client: :host})
      assert_equal(block_logical_not(t), Nx.tensor([0, 1, 0, 1], type: :u8))
    end
  end

  describe "telemetry" do
    defn telemetry_add_two(a, b), do: a + b

    def telemetry_handler(_event_name, measurements, metadata, _config) do
      send(self(), {measurements, metadata})
    end

    test "executes event when function is compiled" do
      :ok =
        :telemetry.attach(__MODULE__, [:exla, :compilation], &__MODULE__.telemetry_handler/4, nil)

      on_exit(fn -> :telemetry.detach(__MODULE__) end)

      fun = &telemetry_add_two/2
      EXLA.jit(fun).(2, 3)
      assert_received {measurements, metadata}

      assert %{compile_time: compile_time, eval_time: eval_time, total_time: total_time} =
               measurements

      assert metadata == %{key: fun}

      assert is_integer(compile_time)
      assert eval_time > 0
      assert is_integer(eval_time)
      assert compile_time > 0
      assert total_time == compile_time + eval_time

      EXLA.jit(fun).(4, 5)
      refute_received _

      a = Nx.tensor([1, 2])
      b = Nx.tensor([3, 4])
      EXLA.jit(fun).(a, b)

      assert_received {measurements, metadata}

      assert %{compile_time: compile_time, eval_time: eval_time, total_time: total_time} =
               measurements

      assert metadata == %{key: fun}

      assert is_integer(compile_time)
      assert eval_time > 0
      assert is_integer(eval_time)
      assert compile_time > 0
      assert total_time == compile_time + eval_time
    end
  end
end
