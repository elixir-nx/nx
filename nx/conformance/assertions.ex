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
      input = args |> Enum.map(&to_host/1) |> List.to_tuple()
      actual = to_host(actual)
      expected = to_host(expected)

      assert Nx.Defn.Composite.compatible?(actual, expected, fn _, _ -> true end),
             "expected #{inspect(expected)}, got: #{inspect(actual)}"

      actual_leaves = Nx.Defn.Composite.flatten_list([actual])
      expected_leaves = Nx.Defn.Composite.flatten_list([expected])

      for {actual_leaf, expected_leaf} <- Enum.zip(actual_leaves, expected_leaves) do
        assert_leaf(actual_leaf, expected_leaf, input)
      end

      actual
    end)
  end

  defp assert_leaf(actual, expected, input) do
    assert_metadata(actual, expected)

    if Nx.Type.integer?(expected.type) do
      assert_equal(actual, expected)
    else
      assert_all_close(actual, expected,
        input: input,
        equal_nan: Nx.Conformance.Config.equal_nan?()
      )
    end
  end

  defp to_host(container) do
    Nx.Defn.Composite.traverse(container, fn
      %Nx.Tensor{data: %Nx.BinaryBackend{}} = tensor -> tensor
      leaf -> leaf |> Nx.to_tensor() |> Nx.backend_copy(Nx.BinaryBackend)
    end)
  end

  def assert_metadata(actual, expected) do
    assert Nx.type(actual) == Nx.type(expected)
    assert Nx.shape(actual) == Nx.shape(expected)
    assert Nx.names(actual) == Nx.names(expected)
    assert actual.vectorized_axes == expected.vectorized_axes
  end
end
