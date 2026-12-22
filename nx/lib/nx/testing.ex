defmodule Nx.Testing do
  @moduledoc """
  Testing functions for Nx tensor assertions.

  This module provides functions for asserting tensor equality and
  approximate equality within specified tolerances. Both helpers handle
  vectorized tensors and produce a numeric diagnostic (max absolute /
  relative difference) on failure so that bit-level disagreements
  hidden by truncated `inspect` output are still diagnosable.

  ## Conformance suite

  The `conformance` directory of Nx holds plain ExUnit tests that every
  backend and compiler runs. A project adds the directory after its own
  tests:

      test_paths: ["test", "../nx/conformance"]

  Its own `test/test_helper.exs` runs first, so it must start ExUnit and
  set the default backend, for all tests with `Nx.global_default_backend/1`
  or for the conformance tests only with the `:backend` option of
  `conformance/2`. Tests are tagged by what they need, such as `:f64` or
  `:vectorized`, and `ExUnit.start/1` can exclude them by tag. Use
  `conformance/2` and `conformance_exclude/1` to adjust or skip single tests.
  """

  import ExUnit.Assertions
  import Nx, only: [is_tensor: 1]

  alias Nx.Defn.Composite

  @doc """
  Asserts that two tensors are exactly equal.

  This handles NaN values correctly by considering NaN == NaN as true.
  Works with vectorized tensors — two tensors must share the same
  vectorized axes to be considered equal.
  """
  def assert_equal(left, right) when not is_tensor(left) or not is_tensor(right) do
    if not Nx.Defn.Composite.compatible?(left, right, &tensor_equal?/2) do
      flunk("""
      Tensor assertion failed.
      left: #{inspect(left)}
      right: #{inspect(right)}
      """)
    end
  end

  def assert_equal(left, right) do
    if not tensor_equal?(left, right) do
      flunk("""
      Tensor assertion failed.

      left:

      #{inspect(left)}

      right:

      #{inspect(right)}
      """)
    end
  end

  defp tensor_equal?(left, right) do
    left = to_tensor(left)
    right = to_tensor(right)

    if left.vectorized_axes != right.vectorized_axes do
      flunk_vectorized_axes_mismatch(left, right)
    end

    if shapes_incompatible?(left, right) do
      flunk_shapes_mismatch(left, right)
    end

    both_nan = Nx.is_nan(left) |> Nx.logical_and(Nx.is_nan(right))

    left
    |> Nx.equal(right)
    |> Nx.logical_or(both_nan)
    |> Nx.all()
    |> Nx.to_flat_list()
    |> Enum.all?(&(&1 == 1))
  end

  # Wrap raw scalars/lists in tensors so the struct-field accesses
  # (`.vectorized_axes`) and `Nx.shape/1` below don't crash. Tensors
  # pass through unchanged.
  defp to_tensor(%Nx.Tensor{} = t), do: t
  defp to_tensor(other), do: Nx.tensor(other)

  defp flunk_vectorized_axes_mismatch(left, right) do
    flunk("""
    Vectorized axes mismatch

    left axes:  #{inspect(left.vectorized_axes)}
    right axes: #{inspect(right.vectorized_axes)}
    """)
  end

  defp flunk_shapes_mismatch(left, right) do
    flunk("""
    Shape mismatch

    left shape:  #{inspect(Nx.shape(left))}
    right shape: #{inspect(Nx.shape(right))}
    """)
  end

  defp flunk_not_close(left, right, atol, rtol, input) do
    abs_diff = left |> Nx.subtract(right) |> Nx.abs()
    max_abs = abs_diff |> Nx.devectorize() |> Nx.reduce_max() |> Nx.to_number()

    right_abs = Nx.abs(right)

    max_rel =
      abs_diff
      |> Nx.divide(Nx.max(right_abs, Nx.tensor(1.0e-10)))
      |> Nx.devectorize()
      |> Nx.reduce_max()
      |> Nx.to_number()

    flunk("""
    Tensors differ by more than the tolerance

    atol: #{atol}, rtol: #{rtol}
    max absolute difference: #{max_abs}
    max relative difference: #{max_rel}

    left:

    #{inspect(left)}

    right:

    #{inspect(right)}
    #{input_section(input)}\
    """)
  end

  defp input_section(nil), do: ""

  defp input_section(input) do
    "\nfor input:\n\n#{inspect(input)}\n"
  end

  # Genuine shape mismatches are rejected, but we still allow a scalar
  # (shape `{}`) to compare against a tensor of any shape — that's the
  # intentional "assert every element equals this scalar" pattern, and
  # rejecting it would break a large number of existing tests that
  # relied on `Nx.equal`'s broadcasting.
  defp shapes_incompatible?(left, right) do
    ls = Nx.shape(left)
    rs = Nx.shape(right)
    ls != rs and ls != {} and rs != {}
  end

  @doc """
  Asserts that two tensors are approximately equal within the given tolerances.

  Works with vectorized tensors — the comparison is per vectorized
  instance, then aggregated. Two tensors must share the same vectorized
  axes to be comparable.

  See also:

  * `Nx.all_close/2` - The underlying function that performs the comparison.

  ## Options

    * `:atol` - The absolute tolerance. Defaults to 1.0e-4.
    * `:rtol` - The relative tolerance. Defaults to 1.0e-4.
    * `:ulps` - A non-negative integer. Sets both `:atol` and `:rtol` to
      `ulps * epsilon`, where epsilon is that of the real component type of
      `left`. It cannot be combined with `:atol` or `:rtol`, and it requires
      float or complex tensors.
    * `:equal_nan` - If `true`, NaN values are considered equal.
      Defaults to `false`.
    * `:input` - An optional value printed in the failure message,
      such as the input that produced `left` and `right`.

  When none of `:atol`, `:rtol` and `:ulps` is given, the tolerances come
  from the `{Nx.Testing, :default_tolerance}` key of the process dictionary
  if it is set, for example `Process.put({Nx.Testing, :default_tolerance}, ulps: 4)`.
  Without it, both tolerances are `1.0e-4`.
  """
  def assert_all_close(left, right, opts \\ []) do
    opts = Keyword.validate!(opts, [:atol, :rtol, :ulps, equal_nan: false, input: nil])
    equal_nan = opts[:equal_nan]
    input = opts[:input]

    left_t = to_tensor(left)
    right_t = to_tensor(right)
    {atol, rtol} = tolerances(left_t.type, right_t.type, opts)

    if left_t.vectorized_axes != right_t.vectorized_axes do
      flunk_vectorized_axes_mismatch(left_t, right_t)
    end

    if shapes_incompatible?(left_t, right_t) do
      flunk_shapes_mismatch(left_t, right_t)
    end

    equals =
      left_t
      |> Nx.all_close(right_t, atol: atol, rtol: rtol, equal_nan: equal_nan)
      |> Nx.backend_transfer(Nx.BinaryBackend)
      |> Nx.to_flat_list()
      |> Enum.all?(&(&1 == 1))

    if not equals do
      flunk_not_close(left_t, right_t, atol, rtol, input)
    end
  end

  defp tolerances(left_type, right_type, opts) do
    tolerance =
      case Keyword.take(opts, [:atol, :rtol, :ulps]) do
        [] -> Process.get({__MODULE__, :default_tolerance}, [])
        explicit -> explicit
      end

    case Keyword.fetch(tolerance, :ulps) do
      :error ->
        {Keyword.get(tolerance, :atol, 1.0e-4), Keyword.get(tolerance, :rtol, 1.0e-4)}

      {:ok, ulps} ->
        unless is_integer(ulps) and ulps >= 0 do
          raise ArgumentError,
                "expected :ulps to be a non-negative integer, got: #{inspect(ulps)}"
        end

        if Keyword.has_key?(tolerance, :atol) or Keyword.has_key?(tolerance, :rtol) do
          raise ArgumentError, ":ulps cannot be combined with :atol or :rtol"
        end

        unless Nx.Type.float?(left_type) and Nx.Type.float?(right_type) do
          raise ArgumentError, ":ulps requires floating point or complex tensors"
        end

        type = Nx.Type.to_real(left_type)
        epsilon = Nx.Constants.epsilon(type, backend: Nx.BinaryBackend) |> Nx.to_number()
        {ulps * epsilon, ulps * epsilon}
    end
  end

  @check_grads_max_rows 10

  @doc """
  Checks the reverse-mode gradients of `fun` against central finite differences.

  Use it to find wrong gradients from a custom gradient, a backend, or a
  compiler. `fun` and its gradient run with the compiler in `:jit_opts`.

  `args` is a list of arguments for `fun`. Each argument is a tensor or a
  container of tensors. `fun` must return a tensor.

  The check compares every entry of the Jacobian of `fun` for each input. It
  uses no random numbers. Row `i` comes from one reverse-mode evaluation with a
  cotangent that is `1` for output element `i` and `0` elsewhere. Column `j`
  comes from one central difference that moves element `j` of the input. For
  `m` output elements and `n` input elements, this costs `m` gradient
  evaluations and `2 * n` evaluations of `fun`.

  It returns `:ok`. On failure, it raises `ExUnit.AssertionError` that names
  each failing argument and lists the #{@check_grads_max_rows} entries with the
  largest difference.

  ## Vectorized inputs

  The check compares each entry of the vectorized axes of an argument. If `fun`
  returns vectorized axes that the argument lacks, the gradient of the argument
  is the sum over those axes. The check sums the finite differences over the
  same axes. To compare each entry, vectorize the argument over those axes.

  ## Options

    * `:eps` - The step of the central difference. Defaults to `1.0e-6`.

    * `:atol` - The absolute tolerance. Defaults to `1.0e-6`.

    * `:rtol` - The relative tolerance. Defaults to `1.0e-5`.

    * `:jit_opts` - Options for `Nx.Defn.jit/2`, such as the compiler.
      Defaults to `[]`.

  The defaults are for `f64` inputs. For other float types, give `:eps`,
  `:atol`, and `:rtol`. Integer and complex inputs raise `ArgumentError`.

  ## Examples

      iex> x = Nx.tensor([0.1, 0.5, 1.2], type: :f64)
      iex> Nx.Testing.check_grads(&Nx.sin/1, [x])
      :ok

  The check moves each input element separately, so a moved matrix is not
  symmetric or positive definite. Build such a matrix inside `fun`:

      iex> a = Nx.tensor([[0.2, 0.1], [0.4, 0.3]], type: :f64)
      iex> fun = fn matrix ->
      ...>   symmetric = Nx.add(matrix, Nx.transpose(matrix))
      ...>   positive_definite = Nx.add(symmetric, Nx.multiply(4, Nx.eye(2, type: :f64)))
      ...>   Nx.LinAlg.cholesky(positive_definite)
      ...> end
      iex> Nx.Testing.check_grads(fun, [a])
      :ok
  """
  def check_grads(fun, args, opts \\ []) when is_list(args) and is_function(fun, length(args)) do
    opts = Keyword.validate!(opts, eps: nil, atol: nil, rtol: nil, jit_opts: [])

    args = args |> List.to_tuple() |> Composite.traverse(&Nx.to_tensor/1)
    leaves = Composite.flatten_list([args])

    names =
      args
      |> Tuple.to_list()
      |> Enum.with_index(fn arg, index -> leaf_names(arg, "arg#{index}") end)
      |> List.flatten()

    settings = check_grads_settings(opts, leaves, names)

    call = fn arguments -> apply(fun, Tuple.to_list(arguments)) end
    forward = Nx.Defn.jit(call, settings.jit_opts)
    output = args |> forward.() |> check_grads_output!()
    output_size = Nx.size(output)

    vjp =
      Nx.Defn.jit(
        fn arguments, index -> onehot_grad(call, arguments, index) end,
        settings.jit_opts
      )

    gradient_rows =
      for index <- 0..(output_size - 1)//1 do
        args |> vjp.(Nx.tensor(index)) |> then(&Composite.flatten_list([&1]))
      end

    setup = %{
      forward: forward,
      args: args,
      leaves: leaves,
      output_shape: Nx.shape(output),
      output_size: output_size,
      eps: settings.eps,
      atol: settings.atol,
      rtol: settings.rtol
    }

    results =
      names
      |> Enum.zip(Enum.zip_with(gradient_rows, & &1))
      |> Enum.with_index(fn {name, rows}, index ->
        check_grads_leaf(setup, index, name, rows)
      end)

    failures = for {:error, message} <- results, do: message

    if failures != [] do
      flunk(Enum.join(failures, "\n"))
    end

    :ok
  end

  defp check_grads_settings(opts, leaves, names) do
    types = Enum.zip_with(names, leaves, &{&1, Nx.type(&2)})

    for {name, type} <- types, not Nx.Type.float?(type) do
      raise ArgumentError,
            "check_grads/3 supports only floating point inputs, " <>
              "but #{name} has type #{inspect(type)}"
    end

    not_f64 = for {name, type} <- types, type != {:f, 64}, do: {name, type}
    missing = for key <- [:eps, :atol, :rtol], is_nil(opts[key]), do: key

    if not_f64 != [] and missing != [] do
      {name, type} = hd(not_f64)

      raise ArgumentError,
            "#{name} has type #{inspect(type)}, but the default :eps, :atol and :rtol " <>
              "only suit f64. Give :eps, :atol and :rtol explicitly (missing: " <>
              "#{Enum.map_join(missing, ", ", &inspect/1)})"
    end

    %{
      eps: opts[:eps] || 1.0e-6,
      atol: opts[:atol] || 1.0e-6,
      rtol: opts[:rtol] || 1.0e-5,
      jit_opts: opts[:jit_opts]
    }
  end

  defp check_grads_output!(%Nx.Tensor{} = output) do
    if not Nx.Type.float?(Nx.type(output)) do
      raise ArgumentError,
            "check_grads/3 needs a function with a floating point output, " <>
              "got type #{inspect(Nx.type(output))}"
    end

    output
  end

  defp check_grads_output!(other) do
    kind = if is_tuple(other), do: "a tuple", else: "a container"

    raise ArgumentError,
          "check_grads/3 needs a function that returns a tensor, got #{kind}. " <>
            "To check a function with a container output, wrap it in a function " <>
            "that returns one tensor"
  end

  defp leaf_names(%Nx.Tensor{}, prefix), do: [prefix]

  defp leaf_names(tuple, prefix) when is_tuple(tuple) do
    tuple
    |> Tuple.to_list()
    |> Enum.with_index(&leaf_names(&1, "#{prefix}.elem(#{&2})"))
    |> List.flatten()
  end

  defp leaf_names(map, prefix) when is_map(map) and not is_struct(map) do
    map
    |> Enum.sort()
    |> Enum.flat_map(fn {key, value} -> leaf_names(value, "#{prefix}.key(#{inspect(key)})") end)
  end

  defp leaf_names(container, prefix) do
    count = length(Composite.flatten_list([container]))
    for index <- 0..(count - 1)//1, do: "#{prefix}.leaf(#{index})"
  end

  defp onehot(output, index) do
    Nx.iota({Nx.size(output)})
    |> Nx.equal(index)
    |> Nx.as_type(Nx.type(output))
    |> Nx.reshape(Nx.shape(output))
  end

  defp onehot_grad(call, args, index) do
    Nx.Defn.grad(args, fn arguments ->
      output = call.(arguments)
      Nx.sum(Nx.multiply(output, onehot(output, index)))
    end)
  end

  defp check_grads_leaf(setup, index, name, gradient_rows) do
    leaf = Enum.at(setup.leaves, index)
    keep = Keyword.keys(leaf.vectorized_axes)
    leaf_size = Nx.size(leaf)

    autodiff = gradient_rows |> Enum.map(&Nx.reshape(&1, {leaf_size})) |> Nx.stack()

    finite_difference =
      for position <- 0..(leaf_size - 1)//1 do
        direction =
          Nx.iota({leaf_size})
          |> Nx.equal(position)
          |> Nx.as_type(Nx.type(leaf))
          |> Nx.reshape(Nx.shape(leaf))

        setup
        |> central_difference(index, direction)
        |> Nx.reshape({setup.output_size})
      end
      |> Nx.stack()

    summed = Keyword.keys(finite_difference.vectorized_axes) -- keep
    finite_difference = finite_difference |> sum_other_axes(keep) |> Nx.transpose()

    [autodiff, finite_difference] = Nx.broadcast_vectors([autodiff, finite_difference])
    axis_names = Keyword.keys(autodiff.vectorized_axes)
    [autodiff, finite_difference] = Enum.map([autodiff, finite_difference], &Nx.devectorize/1)

    close? =
      autodiff
      |> Nx.all_close(finite_difference, atol: setup.atol, rtol: setup.rtol)
      |> Nx.to_number()
      |> Kernel.==(1)

    if close? do
      :ok
    else
      entries = {Nx.to_flat_list(autodiff), Nx.to_flat_list(finite_difference)}
      shape = Nx.shape(autodiff)
      {:error, failure_message(setup, name, leaf, axis_names, summed, shape, entries)}
    end
  end

  defp central_difference(setup, index, direction) do
    shifted = fn sign ->
      setup.leaves
      |> Enum.with_index(fn
        leaf, ^index -> Nx.add(leaf, Nx.multiply(sign * setup.eps, direction))
        leaf, _ -> leaf
      end)
      |> rebuild(setup.args)
    end

    plus = setup.forward.(shifted.(1))
    minus = setup.forward.(shifted.(-1))
    Nx.divide(Nx.subtract(plus, minus), 2 * setup.eps)
  end

  defp sum_other_axes(tensor, keep) do
    axes = tensor.vectorized_axes
    other = for {{name, _size}, index} <- Enum.with_index(axes), name not in keep, do: index

    case Enum.filter(axes, fn {name, _size} -> name in keep end) do
      _ when other == [] -> tensor
      [] -> tensor |> Nx.devectorize() |> Nx.sum(axes: other)
      kept -> tensor |> Nx.devectorize() |> Nx.sum(axes: other) |> Nx.vectorize(kept)
    end
  end

  defp rebuild(leaves, template) do
    {rebuilt, []} = Composite.traverse(template, leaves, fn _, [leaf | rest] -> {leaf, rest} end)
    rebuilt
  end

  defp failure_message(setup, name, leaf, axis_names, summed, shape, {autodiff, finite}) do
    dims = Tuple.to_list(shape)
    input_shape = Nx.shape(leaf) |> Tuple.to_list()
    output_shape = Tuple.to_list(setup.output_shape)

    differing =
      [autodiff, finite]
      |> Enum.zip_with(& &1)
      |> Enum.with_index(fn [a, b], position -> {difference(a, b), position, a, b} end)
      |> Enum.reject(fn {_difference, _position, a, b} -> close_values?(a, b, setup) end)
      |> Enum.sort_by(&elem(&1, 0), :desc)

    largest = differing |> Enum.map(&elem(&1, 0)) |> List.first(0.0)

    header =
      "check_grads failed for #{name} (#{inspect(Nx.type(leaf))}): the reverse-mode " <>
        "gradient and the finite differences differ at #{length(differing)} of " <>
        "#{length(autodiff)} entries of the Jacobian (largest difference " <>
        "#{format_number(largest)})"

    rows =
      for {difference, position, a, b} <- Enum.take(differing, @check_grads_max_rows) do
        {entry, [output_position, input_position]} =
          position |> unravel(dims) |> Enum.split(length(axis_names))

        label = axis_names |> Enum.zip_with(entry, &"#{&1}=#{&2}") |> Enum.join(" ")
        output_index = unravel(output_position, output_shape)
        input_index = unravel(input_position, input_shape)

        [label, inspect_index(output_index), inspect_index(input_index)] ++
          Enum.map([a, b, difference], &format_number/1)
      end

    titles = ["entry", "output", "input", "autodiff", "finite differences", "difference"]
    more = length(differing) - length(rows)

    [
      header,
      "  compared for each entry of: #{format_axes(axis_names)}",
      summed_line(name, summed),
      render_table(titles, rows, axis_names != []),
      if(more > 0, do: "    ... and #{more} more")
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n")
  end

  defp summed_line(_name, []), do: nil

  defp summed_line(name, summed) do
    "  finite differences summed over: #{format_axes(summed)}, because the gradient of " <>
      "#{name} has no such axis. To check one gradient per entry, vectorize " <>
      "#{name} over those axes first, for example with Nx.broadcast_vectors/2."
  end

  defp close_values?(autodiff, finite, setup) when is_number(autodiff) and is_number(finite),
    do: abs(autodiff - finite) <= setup.atol + setup.rtol * abs(finite)

  defp close_values?(value, value, _setup), do: value != :nan
  defp close_values?(_autodiff, _finite, _setup), do: false

  defp difference(autodiff, finite) when is_number(autodiff) and is_number(finite),
    do: abs(autodiff - finite)

  defp difference(_autodiff, _finite), do: :nan

  defp inspect_index(index), do: inspect(index, charlists: :as_lists)

  defp unravel(position, dims) do
    dims
    |> Enum.reverse()
    |> Enum.map_reduce(position, fn dim, rest -> {rem(rest, dim), div(rest, dim)} end)
    |> elem(0)
    |> Enum.reverse()
  end

  defp render_table(titles, rows, vectorized?) do
    [titles | rows]
    |> Enum.map(fn row -> if vectorized?, do: row, else: tl(row) end)
    |> then(fn table ->
      widths =
        Enum.zip_with(table, fn cells -> cells |> Enum.map(&String.length/1) |> Enum.max() end)

      Enum.map_join(table, "\n", fn row ->
        line = row |> Enum.zip_with(widths, &String.pad_trailing/2) |> Enum.join("  ")
        "    " <> String.trim_trailing(line)
      end)
    end)
  end

  defp format_axes([]), do: "none (not vectorized)"
  defp format_axes(names), do: Enum.map_join(names, ", ", &inspect/1)

  defp format_number(value) when is_number(value),
    do: :erlang.float_to_binary(value * 1.0, scientific: 4)

  defp format_number(value), do: inspect(value)

  @doc """
  Sets the options that conformance tests give to `assert_all_close/3`.

  It takes `{describe, test_name, opts}` triplets, where `opts` is a keyword
  list such as `[ulps: 4]`. Tests without a triplet get `[]`. Each call
  replaces the earlier configuration. Call it from `test/test_helper.exs`.

      Nx.Testing.conformance([
        {"Nx.acosh/1", "near one", ulps: 8}
      ])

  A test reads its options with `setup :__conformance__`, which puts them
  in the test context as `:conformance`. Without a triplet, floats compare
  with `ulps: 0`.

  ## Options

    * `:backend` - the default backend of the conformance tests, a module
      or a `{module, options}` tuple. Each conformance test sets it in its
      own process, so other tests keep their default backend. Use it when
      a backend cannot be the global default of all tests of its project,
      which is what `Nx.global_default_backend/1` would do.

  """
  def conformance(triplets, opts \\ []) when is_list(triplets) do
    opts = Keyword.validate!(opts, [:backend])

    config =
      Enum.reduce(triplets, %{}, fn entry, config ->
        {describe, test, assert_opts} = conformance_entry!(entry)
        Map.update(config, describe, %{test => assert_opts}, &Map.put(&1, test, assert_opts))
      end)

    :persistent_term.put({__MODULE__, :conformance}, config)
    :persistent_term.put({__MODULE__, :conformance_backend}, opts[:backend])
  end

  defp conformance_entry!({describe, test, opts} = entry)
       when is_binary(describe) and is_binary(test) and is_list(opts) do
    entry
  end

  defp conformance_entry!(entry) do
    raise ArgumentError,
          "expected {describe, test_name, opts} with strings and a keyword list, " <>
            "got: #{inspect(entry)}"
  end

  @doc false
  def __conformance__(%{describe: describe, test: test}) do
    name = String.replace_prefix(Atom.to_string(test), "test #{describe} ", "")
    config = :persistent_term.get({__MODULE__, :conformance}, %{})

    case :persistent_term.get({__MODULE__, :conformance_backend}, nil) do
      nil -> :ok
      backend -> Nx.default_backend(backend)
    end

    Process.put({__MODULE__, :default_tolerance}, ulps: 0)
    [conformance: config |> Map.get(describe, %{}) |> Map.get(name, [])]
  end

  @doc """
  Builds the `:exclude` filters of `ExUnit.start/1` for conformance tests.

  An entry is a `describe` string, which excludes every test in it, or a
  `{describe, test_name}` pair, which excludes one test.

      iex> Nx.Testing.conformance_exclude([
      ...>   "Nx.acosh/1",
      ...>   {"Nx.erf_inv/1", "f16 values"}
      ...> ])
      [describe: "Nx.acosh/1", test: "test Nx.erf_inv/1 f16 values"]

  ExUnit does not print why a test is excluded, so write the reason as a
  comment next to the entry.
  """
  def conformance_exclude(entries) when is_list(entries) do
    Enum.map(entries, fn
      describe when is_binary(describe) ->
        {:describe, describe}

      {describe, test} when is_binary(describe) and is_binary(test) ->
        {:test, "test #{describe} #{test}"}
    end)
  end
end
