# Test-only block that emits the custom call `exla_test_illegal_address`
# (registered on CUDA by `priv/test/exla_qr_alias.so`). Its kernel writes to
# address 0, so the computation fails on the device after the run returns.
defmodule EXLA.Test.IllegalAddressBlock do
  @moduledoc false
  defstruct []

  import Nx.Defn

  defn illegal_address(t) do
    Nx.block(%EXLA.Test.IllegalAddressBlock{}, [t], t, fn _, t -> t end)
  end

  def run_and_read(plugin_path) do
    :ok = EXLA.load_dylib(plugin_path)
    t = Nx.iota({4}, type: :f32, backend: {EXLA.Backend, client: :cuda})
    result = EXLA.jit(&illegal_address/1, client: :cuda).(t)

    try do
      Nx.to_binary(result)
    rescue
      error -> {:raised, error}
    end
  end
end

defimpl EXLA.CustomCall, for: EXLA.Test.IllegalAddressBlock do
  def call(_, _out, [_t], %{platform: :cuda}) do
    {:ok, %EXLA.CustomCall.Spec{call_target_name: "exla_test_illegal_address"}}
  end

  def call(_, _, _, _), do: :skip
end
