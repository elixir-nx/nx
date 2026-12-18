defmodule EXLA.OutOfMemoryTest do
  # On CUDA, the allocator retries an allocation that fails for 10 seconds, and
  # the other computations on the device wait for it. These tests are not async,
  # so they do not run at the same time as the async tests.
  use EXLA.Case, async: false

  alias EXLA.Executable
  alias EXLA.Typespec
  alias EXLA.MLIR.Value
  import EXLAHelpers

  test "run returns the status code and the message" do
    typespec = Typespec.tensor({:f, 32}, {100_000_000, 100_000_000})

    executable =
      compile([], [], [typespec], fn builder -> [Value.iota(builder, 0, typespec)] end)

    assert {:error, :resource_exhausted, message} = Executable.run(executable, [[]])
    assert message =~ "Out of memory"
  end

  test "raises EXLA.OutOfMemoryError when the run needs more memory than the device has" do
    error =
      assert_raise EXLA.OutOfMemoryError, fn ->
        EXLA.jit(fn -> Nx.iota({100_000_000, 100_000_000}, type: :f32) |> Nx.add(1) end,
          async: true
        ).()
      end

    assert error.device_id == 0
    assert error.status_message =~ "Out of memory"
  end
end
