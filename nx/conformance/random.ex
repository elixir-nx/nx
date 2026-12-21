defmodule Nx.Conformance.Random do
  @moduledoc false

  # Property tests draw random inputs. The draws run on the host, so every
  # backend sees the same inputs for a seed and does not need unsigned 64-bit
  # keys. Tensors move to the default backend before the test uses them.

  import Nx.Conformance.Assertions, only: [on_host: 1]

  def key(seed), do: on_host(fn -> Nx.Random.key(seed) end)

  for fun <- [:uniform, :normal, :randint] do
    def unquote(fun)(key, arg), do: draw(unquote(fun), [key, arg])
    def unquote(fun)(key, arg1, arg2), do: draw(unquote(fun), [key, arg1, arg2])
    def unquote(fun)(key, arg1, arg2, arg3), do: draw(unquote(fun), [key, arg1, arg2, arg3])
  end

  defp draw(fun, args) do
    {tensor, key} = on_host(fn -> apply(Nx.Random, fun, args) end)
    {Nx.backend_transfer(tensor, Nx.default_backend()), key}
  end
end
