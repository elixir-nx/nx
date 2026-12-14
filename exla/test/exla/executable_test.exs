defmodule EXLA.ExecutableTest do
  use ExUnit.Case, async: true

  alias EXLA.BinaryBuffer
  alias EXLA.DeviceBuffer
  alias EXLA.Executable
  alias EXLA.Typespec
  alias EXLA.MLIR.Value
  import EXLAHelpers

  describe "run" do
    test "with no inputs and default options" do
      assert [a = %DeviceBuffer{}] =
               run_one([], [], s32_typespec(), fn b ->
                 [Value.constant(b, [1], s32_typespec())]
               end)

      assert <<1::32-native>> == DeviceBuffer.read(a)
    end

    test "with 2 inputs and default options" do
      t1 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())
      t2 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())

      assert [a = %DeviceBuffer{}] =
               run_one([t1, t2], [], [t1.typespec], fn _b, x, y ->
                 [Value.add(x, y, s32_typespec())]
               end)

      assert <<2::32-native>> == DeviceBuffer.read(a)
    end

    test "when data is preloaded" do
      t1 =
        DeviceBuffer.place_on_device(
          <<1::32-native>>,
          s32_typespec(),
          client(),
          0
        )

      t2 =
        DeviceBuffer.place_on_device(
          <<1::32-native>>,
          s32_typespec(),
          client(),
          0
        )

      assert [%DeviceBuffer{}] =
               run_one([t1, t2], [], t1.typespec, fn _b, x, y ->
                 [Value.add(x, y, s32_typespec())]
               end)

      assert [%DeviceBuffer{}] =
               run_one([t1, t2], [], [t1.typespec], fn _b, x, y ->
                 [Value.add(x, y, s32_typespec())]
               end)

      assert DeviceBuffer.read(t1) == <<1::32-native>>
      assert DeviceBuffer.read(t2) == <<1::32-native>>
    end

    test "with data from a previous run" do
      t1 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())
      t2 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())

      exec =
        compile([t1.typespec, t2.typespec], [], [t1.typespec], fn _b, x, y ->
          [Value.add(x, y, s32_typespec())]
        end)

      assert {:ok, [[t3 = %DeviceBuffer{}]]} = Executable.run(exec, [[t1, t2]])
      assert {:ok, [[a = %DeviceBuffer{}]]} = Executable.run(exec, [[t3, t3]])

      assert <<4::32-native>> == DeviceBuffer.read(a)
    end

    test "with inputs that earlier runs still compute and that are deallocated after the run" do
      size = 1_000_000
      typespec = Typespec.tensor({:s, 32}, {size})

      exec =
        compile([typespec, typespec], [], [typespec], fn _b, x, y ->
          [Value.add(x, y, typespec)]
        end)

      ones = BinaryBuffer.from_binary(:binary.copy(<<1::32-native>>, size), typespec)
      zeros = :binary.copy(<<0::32-native>>, size)
      zeros = DeviceBuffer.place_on_device(zeros, typespec, client(), 0)

      result =
        Enum.reduce(1..50, zeros, fn _, previous ->
          assert {:ok, [[next = %DeviceBuffer{}]]} = Executable.run(exec, [[previous, ones]])
          DeviceBuffer.deallocate(previous)
          next
        end)

      assert DeviceBuffer.read(result) == :binary.copy(<<50::32-native>>, size)
    end

    # The fault breaks the CUDA context of the OS process, so the computation
    # runs in a separate node.
    @tag :cuda_required
    @tag :distributed
    test "whose computation fails on the device raises on the read" do
      {:ok, peer, node} = :peer.start(%{name: :peer.random_name(), host: ~c"127.0.0.1"})
      true = :erpc.call(node, :code, :set_path, [:code.get_path()])
      clients = [cuda: [platform: :cuda, preallocate: false]]
      :ok = :erpc.call(node, Application, :put_env, [:exla, :clients, clients])
      {:ok, _} = :erpc.call(node, :application, :ensure_all_started, [:exla])
      plugin = Path.join(:code.priv_dir(:exla), "test/exla_qr_alias.so")

      assert {:raised, %RuntimeError{message: message}} =
               :erpc.call(node, EXLA.Test.IllegalAddressBlock, :run_and_read, [plugin], 30_000)

      assert message =~ "CUDA_ERROR_ILLEGAL_ADDRESS"
      :peer.stop(peer)
    end

    test "with mixed data" do
      t1 =
        DeviceBuffer.place_on_device(
          <<1::32-native>>,
          s32_typespec(),
          client(),
          0
        )

      t2 = BinaryBuffer.from_binary(<<2::32-native>>, s32_typespec())

      assert [a = %DeviceBuffer{}] =
               run_one([t1, t2], [], [t1.typespec], fn _b, x, y ->
                 [Value.add(x, y, s32_typespec())]
               end)

      assert <<3::32-native>> == DeviceBuffer.read(a)
    end

    test "with tuple return" do
      t1 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())
      t2 = BinaryBuffer.from_binary(<<2::32-native>>, s32_typespec())

      assert [a = %DeviceBuffer{}, b = %DeviceBuffer{}] =
               run_one([t1, t2], [], [t1.typespec, t2.typespec], fn _b, x, y ->
                 [x, y]
               end)

      assert <<1::32-native>> == DeviceBuffer.read(a)
      assert <<2::32-native>> == DeviceBuffer.read(b)
    end

    @tag :multi_device
    test "runs on a specific device" do
      t1 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())
      t2 = BinaryBuffer.from_binary(<<2::32-native>>, s32_typespec())

      assert [a = %DeviceBuffer{}, b = %DeviceBuffer{}, c = %DeviceBuffer{}] =
               run_one(
                 [t1, t2],
                 [device_id: 1],
                 [t1.typespec, t2.typespec, t1.typespec],
                 fn _b, x, y ->
                   [x, y, Value.add(x, y, s32_typespec())]
                 end
               )

      assert <<1::32-native>> == DeviceBuffer.read(a)
      assert a.device_id == 1
      assert <<2::32-native>> == DeviceBuffer.read(b)
      assert b.device_id == 1
      assert <<3::32-native>> == DeviceBuffer.read(c)
      assert c.device_id == 1

      assert_raise RuntimeError, ~r"Expected buffer to be placed on device 0", fn ->
        run_one([a, b], [device_id: 0], t1.typespec, fn _b, x, y ->
          [Value.add(x, y, s32_typespec())]
        end)
      end
    end
  end

  describe "out of memory" do
    test "build reads the requested size and leaves the limit empty on the host" do
      error =
        EXLA.OutOfMemoryError.build(
          EXLA.Client.fetch!(:host),
          0,
          "Out of memory while trying to allocate 117964800 bytes."
        )

      assert error.requested_bytes == 117_964_800
      assert error.device_id == 0
      assert error.limit_bytes == nil
      assert error.platform == :host

      message = Exception.message(error)
      assert message =~ "117964800"
      assert message =~ "smaller batch"
      assert message =~ "Nx.backend_deallocate/1"
      assert message =~ "Out of memory while trying to allocate 117964800 bytes."
      refute message =~ "memory_fraction"
    end

    test "build keeps a message without a size" do
      error = EXLA.OutOfMemoryError.build(client(), 0, "Out of memory.")

      assert error.requested_bytes == nil
      assert Exception.message(error) =~ "Out of memory."
    end

    test "message formats a struct with no size, no statistics and a negative device id" do
      error = %EXLA.OutOfMemoryError{
        requested_bytes: nil,
        device_id: -1,
        allocated_bytes: nil,
        limit_bytes: nil,
        status_message: "Out of memory.",
        platform: :host
      }

      message = Exception.message(error)
      assert message =~ "Out of memory."
      refute message =~ "device -1"
    end

    test "message gives the allocator limit and the CUDA options" do
      error = %EXLA.OutOfMemoryError{
        requested_bytes: 1024,
        device_id: 0,
        allocated_bytes: 0,
        limit_bytes: 2048,
        status_message: "Out of memory.",
        platform: :cuda
      }

      message = Exception.message(error)
      assert message =~ "device 0"
      assert message =~ "0 bytes of a 2048 byte"
      assert message =~ ":memory_fraction"
      assert message =~ "preallocate: false"
    end
  end

  describe "introspection" do
    test "memory stats, optimized program and cost analysis" do
      executable =
        compile([s32_typespec(), s32_typespec()], [], [s32_typespec()], fn _, x, y ->
          [Value.add(x, y, s32_typespec())]
        end)

      stats = Executable.memory_stats(executable)
      assert stats.argument_size_in_bytes >= 8
      assert stats.output_size_in_bytes >= 4
      assert stats.temp_size_in_bytes >= 0

      assert Executable.optimized_hlo(executable) =~ "HloModule"
      assert Executable.optimized_hlo(executable) =~ "add"

      assert Executable.cost_analysis(executable)["flops"] == 1.0
    end
  end

  describe "serialization" do
    test "run" do
      t1 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())
      t2 = BinaryBuffer.from_binary(<<1::32-native>>, s32_typespec())

      exec =
        compile([s32_typespec(), s32_typespec()], [], [s32_typespec()], fn _, x, y ->
          [Value.add(x, y, s32_typespec())]
        end)

      dumped = Executable.dump(exec)
      exec = Executable.load(client(), dumped)

      assert {:ok, [[a = %DeviceBuffer{}]]} = EXLA.Executable.run(exec, [[t1, t2]], [])
      assert <<2::32-native>> == DeviceBuffer.read(a)
    end
  end

  defp s32_typespec(), do: Typespec.tensor({:s, 32}, {})
end

defmodule EXLA.ExecutableFeedTest do
  # infeed/outfeed are global resources, so they either
  # need to be locked or we cannot run them concurrently.
  use ExUnit.Case, async: false

  alias EXLA.BinaryBuffer
  alias EXLA.DeviceBuffer
  alias EXLA.Client
  alias EXLA.Typespec
  alias EXLA.MLIR.Function
  alias EXLA.MLIR.Value
  import EXLAHelpers

  describe "infeed/outfeed" do
    test "successfully sends to/from device asynchronously" do
      t = BinaryBuffer.from_binary(<<1::32-native>>, Typespec.tensor({:s, 32}, {}))

      assert res =
               Task.async(fn ->
                 run_one([], [], [t.typespec], fn b ->
                   token = Value.create_token(b)

                   {new_token, [val]} = Value.infeed(token, [t.typespec])

                   outfeed_val = Value.add(val, val, s32_typespec())
                   _outfeed_token = Value.outfeed(outfeed_val, new_token)
                   [Value.add(outfeed_val, val, s32_typespec())]
                 end)
               end)

      assert :ok = Client.to_infeed(client(), 0, [{t.data, t.typespec}])
      assert from_outfeed(client(), 0, Typespec.tensor({:s, 32}, {})) == <<2::32-native>>

      assert [a = %DeviceBuffer{}] = Task.await(res)
      assert DeviceBuffer.read(a) == <<3::32-native>>
    end

    test "successfully sends to/from device asynchronously in a loop" do
      t = BinaryBuffer.from_binary(<<1::32-native>>, Typespec.tensor({:s, 32}, {}))

      token_shape = Typespec.token()

      assert res =
               Task.async(fn ->
                 run_one([], [], [t.typespec], fn b ->
                   token = Value.create_token(b)

                   arg_shapes = [token_shape, t.typespec]

                   {condition_region, [_token, val]} = Function.push_region(b, arg_shapes)
                   zero = Value.constant(b, [0], s32_typespec())
                   Value.return(b, [Value.not_equal(val, zero, Typespec.tensor({:u, 8}, {}))])
                   Function.pop_region(b)

                   {body_region, [body_token, val]} = Function.push_region(b, arg_shapes)

                   body_token = Value.outfeed(Value.add(val, val, s32_typespec()), body_token)
                   {body_token, [input]} = Value.infeed(body_token, [t.typespec])

                   Value.return(b, [body_token, input])
                   Function.pop_region(b)

                   {token, [val]} = Value.infeed(token, [t.typespec])
                   [_token, result] = Value.while(b, condition_region, body_region, [token, val])

                   [result]
                 end)
               end)

      assert :ok = Client.to_infeed(client(), 0, [{<<1::32-native>>, t.typespec}])
      assert from_outfeed(client(), 0, Typespec.tensor({:s, 32}, {})) == <<2::32-native>>

      assert :ok = Client.to_infeed(client(), 0, [{<<2::32-native>>, t.typespec}])
      assert from_outfeed(client(), 0, Typespec.tensor({:s, 32}, {})) == <<4::32-native>>

      assert :ok = Client.to_infeed(client(), 0, [{<<0::32-native>>, t.typespec}])

      assert [a = %DeviceBuffer{}] = Task.await(res)
      assert DeviceBuffer.read(a) == <<0::32-native>>
    end
  end

  defp s32_typespec(), do: Typespec.tensor({:s, 32}, {})

  defp from_outfeed(client, device_id, typespec) do
    ref = make_ref()
    Client.from_outfeed(client, device_id, [typespec], self(), ref)

    receive do
      {^ref, msg} -> msg
    end
  end
end
