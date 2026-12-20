defmodule Nx.Conformance.Assertions do
  @moduledoc false

  import ExUnit.Assertions
  import Nx.Testing

  def on_host(fun) do
    Nx.with_default_backend(Nx.BinaryBackend, fn ->
      previous = Nx.Defn.default_options(compiler: Nx.Defn.Evaluator)

      try do
        fun.()
      after
        Nx.Defn.default_options(previous)
      end
    end)
  end

  def assert_conforms(fun, args, expected, opts \\ []) do
    target =
      if opts[:jit] do
        Nx.Defn.jit(fun, compiler: Keyword.fetch!(Nx.Defn.default_options(), :compiler))
      else
        fun
      end

    actual = apply(target, args)

    on_host(fn ->
      actual = to_host(actual)
      expected = to_host(expected)
      assert_metadata(actual, expected)

      if Nx.Type.integer?(expected.type) do
        assert_equal(actual, expected)
      else
        assert_all_close(actual, expected,
          input: args |> Enum.map(&to_host/1) |> List.to_tuple(),
          equal_nan: Nx.Conformance.Config.equal_nan?()
        )
      end

      actual
    end)
  end

  defp to_host(%Nx.Tensor{data: %Nx.BinaryBackend{}} = tensor), do: tensor
  defp to_host(tensor), do: Nx.backend_copy(tensor, Nx.BinaryBackend)

  def assert_metadata(actual, expected) do
    assert Nx.type(actual) == Nx.type(expected)
    assert Nx.shape(actual) == Nx.shape(expected)
    assert Nx.names(actual) == Nx.names(expected)
    assert actual.vectorized_axes == expected.vectorized_axes
  end
end
