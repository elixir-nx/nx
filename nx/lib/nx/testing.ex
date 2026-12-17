defmodule Nx.Testing do
  @moduledoc """
  Testing functions for Nx tensor assertions.

  This module provides functions for asserting tensor equality and
  approximate equality within specified tolerances. Both helpers handle
  vectorized tensors and produce a numeric diagnostic (max absolute /
  relative difference) on failure so that bit-level disagreements
  hidden by truncated `inspect` output are still diagnosable.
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
    * `:equal_nan` - If `true`, NaN values are considered equal.
      Defaults to `false`.
    * `:input` - An optional value printed in the failure message,
      such as the input that produced `left` and `right`.
  """
  def assert_all_close(left, right, opts \\ []) do
    opts = Keyword.validate!(opts, atol: 1.0e-4, rtol: 1.0e-4, equal_nan: false, input: nil)
    atol = opts[:atol]
    rtol = opts[:rtol]
    equal_nan = opts[:equal_nan]
    input = opts[:input]

    left_t = to_tensor(left)
    right_t = to_tensor(right)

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

  # -------------------------------------------------------------------------
  # Tolerant doctests
  # -------------------------------------------------------------------------

  @doc """
  Parses the printed `inspect` output of an `Nx.Tensor` into a tensor on
  `Nx.BinaryBackend`.

  Accepts the full range of formats that `Nx.Tensor` inspect produces:
  scalars, N-dimensional tensors, vectorized tensors, every numeric type
  (including bf16, f8, complex), and the special float values `:nan`,
  `:infinity`, and `:neg_infinity`.

  Lines added by backend implementations (such as `EXLA.Backend<host:0,
  ...>`) and the `[donatable]` marker on the type line are silently ignored,
  so the function works on strings produced by any backend.

  ## Examples

      iex> Nx.Testing.parse_inspected!("#Nx.Tensor<\\n  s32\\n  7\\n>")
      #Nx.Tensor<
        s32
        7
      >

      iex> text = "#Nx.Tensor<\\n  f32[x: 3]\\n  [1.0, 2.0, 3.0]\\n>"
      iex> Nx.Testing.parse_inspected!(text)
      #Nx.Tensor<
        f32[x: 3]
        [1.0, 2.0, 3.0]
      >

  """
  def parse_inspected!(text) do
    unless String.starts_with?(text, "#Nx.Tensor<") do
      raise ArgumentError,
            "expected a string starting with \"#Nx.Tensor<\", got: #{inspect(text)}"
    end

    inner =
      text
      |> String.trim_leading("#Nx.Tensor<")
      |> String.trim_leading("\n")
      |> String.trim_trailing(">")
      |> String.trim_trailing("\n")

    lines =
      inner
      |> String.split("\n")
      |> Enum.map(&strip_tensor_indent/1)
      |> Enum.reject(&(&1 == ""))

    {vectorized_axes, lines} = take_vectorized_line(lines)
    {type, _shape, names, lines} = take_type_shape_line(lines)

    data_lines = Enum.reject(lines, &backend_sig_line?/1)
    data = eval_tensor_data(Enum.join(data_lines, "\n"))

    tensor = Nx.tensor(data, type: type, backend: Nx.BinaryBackend)

    if vectorized_axes == [] do
      Nx.rename(tensor, names)
    else
      tensor
      |> Nx.vectorize(vectorized_axes)
      |> Nx.rename(names)
    end
  end

  @doc """
  Generates one ExUnit test per doctest example group in `module`'s docs,
  comparing tensor-valued results with ULP-scale floating-point tolerance.

  For each `iex>` example with an `#Nx.Tensor<...>` expected output:

    * The vectorized axes, type, shape, and axis names must match exactly.
    * Floating-point values are compared within `ulps: 4` machine-epsilon
      tolerance per the type (a few ULPs covers transcendental rounding
      differences across backends and platforms).
    * Integer and u8 predicate values are compared exactly.
    * Complex values are compared component-wise at the float tolerance.

  All other expected outputs (exceptions, non-tensor terms, other
  `#Name<...>` structs) are compared exactly, as `doctest/2` does.

  The actual tensor is copied to `Nx.BinaryBackend` with `Nx.backend_copy/2`
  before comparison, so the original buffer is not consumed and later
  expressions in the same example block can still use it.

  ## Options

    * `:only` — (required) the functions to run. Each entry may be a
      `{fun, arity}` pair (uses the macro-level `:ulps`) or a
      `{fun, arity, options}` triple (overrides `:ulps` for that function,
      e.g. `{:logsumexp, 2, ulps: 16}`). There is no default; `:only` must be
      given explicitly so callers are always clear about which functions run.
    * `:ulps` — tolerance as a multiple of the type's machine epsilon.
      Defaults to `4`.

  > #### No `:except` option {: .warning}
  >
  > `numeric_doctest/2` does not accept `:except`. Use `:only` to list the
  > functions you want. Passing `:except` raises `ArgumentError` at compile time.

  ## Example

      @rounding [asin: 1, atan: 1, {:logsumexp, 2, ulps: 16}]
      doctest Nx, except: [:moduledoc] ++ @rounding
      numeric_doctest Nx, only: @rounding

  """
  defmacro numeric_doctest(module, opts \\ []) do
    caller = __CALLER__
    module = Macro.expand(module, caller)
    env_file = caller.file
    env_line = caller.line

    if Keyword.has_key?(opts, :except) do
      raise ArgumentError,
            "numeric_doctest does not support :except; list functions to run with :only instead"
    end

    unless Keyword.has_key?(opts, :only) do
      raise ArgumentError,
            "numeric_doctest requires :only to explicitly list which functions to run"
    end

    only_ast = opts[:only]
    ulps_ast = Keyword.get(opts, :ulps, 4)

    # `bind_quoted:` causes Elixir to evaluate each bound value at the CALL
    # SITE at compile time. This means module attributes like `@rounding` in
    # `only: @rounding` are resolved to their actual values before the for
    # loop runs. The for loop itself runs at compile time (at the call site),
    # so each call to `register_test` and `def` happens before ExUnit.Case's
    # @before_compile reads @ex_unit_tests.
    quote bind_quoted: [
            module: module,
            only: only_ast,
            ulps: ulps_ast,
            env_file: env_file,
            env_line: env_line
          ] do
      resolved_opts = [only: only, ulps: ulps]

      for {test_name, test_body} <- Nx.Testing.__extract_numeric_doctests__(module, resolved_opts) do
        @file env_file
        doc = ExUnit.Case.register_test(__MODULE__, env_file, env_line, :doctest, test_name, [])
        def unquote(doc)(_), do: unquote(test_body)
      end
    end
  end

  @doc false
  def __extract_numeric_doctests__(module, opts) do
    only = Keyword.get(opts, :only, :all)
    ulps = Keyword.get(opts, :ulps, 4)

    case Code.fetch_docs(module) do
      {:docs_v1, _, :elixir, _, _, _, docs} ->
        Enum.flat_map(docs, fn
          {{:function, fun_name, arity}, _ann, _sig, %{"en" => doc_text}, _meta} ->
            key = {fun_name, arity}

            if numeric_dt_include?(key, only) do
              fun_opts = entry_opts_for(key, only)
              fun_ulps = Keyword.get(fun_opts, :ulps, ulps)
              groups = extract_example_groups(doc_text)
              build_numeric_tests(module, fun_name, arity, groups, fun_ulps)
            else
              []
            end

          _ ->
            []
        end)

      _ ->
        []
    end
  end

  @doc false
  def __numeric_check__(actual, expected_text, opts) do
    ulps = opts[:ulps] || 4

    cond do
      String.starts_with?(expected_text, "#Nx.Tensor<") ->
        check_tensor_result(actual, expected_text, ulps)
        :ok

      String.starts_with?(expected_text, "#") ->
        actual_str = inspect(actual, limit: :infinity)

        if actual_str != expected_text do
          flunk("""
          Inspect output mismatch.

          expected:

          #{expected_text}

          got:

          #{actual_str}
          """)
        end

        :ok

      true ->
        {expected_val, _} = Code.eval_string(expected_text, [])

        if actual !== expected_val do
          flunk("""
          Value mismatch.

          expected: #{inspect(expected_val)}
          got:      #{inspect(actual)}
          """)
        end

        :ok
    end
  end

  # --- parse_inspected! private helpers ---

  defp strip_tensor_indent(<<"  ", rest::binary>>), do: rest
  defp strip_tensor_indent(line), do: line

  defp take_vectorized_line([line | rest]) when is_binary(line) do
    if String.starts_with?(line, "vectorized[") do
      {sizes, names} = parse_shape_names(String.trim_leading(line, "vectorized"))
      axes = Enum.zip(names, sizes)
      {axes, rest}
    else
      {[], [line | rest]}
    end
  end

  defp take_vectorized_line([]), do: {[], []}

  defp take_type_shape_line([line | rest]) do
    line = String.replace(line, " [donatable]", "")

    {type, shape, names} =
      case String.split(line, "[", parts: 2) do
        [type_str] ->
          {parse_type_string(type_str), {}, []}

        [type_str, shape_rest] ->
          {sizes, names} = parse_shape_names("[" <> shape_rest)
          {parse_type_string(type_str), List.to_tuple(sizes), names}
      end

    {type, shape, names, rest}
  end

  defp backend_sig_line?(line), do: String.contains?(line, "Backend<")

  defp parse_shape_names(shape_str) do
    Regex.scan(~r/\[([^\]]+)\]/, shape_str, capture: :all_but_first)
    |> List.flatten()
    |> Enum.map(fn part ->
      case String.split(part, ":", parts: 2) do
        [name, size_str] ->
          {String.to_atom(String.trim(name)), String.trim(size_str) |> String.to_integer()}

        [size_str] ->
          {nil, String.to_integer(String.trim(size_str))}
      end
    end)
    |> Enum.unzip()
    |> then(fn {names_or_nils, sizes} -> {sizes, names_or_nils} end)
  end

  defp parse_type_string(str), do: Nx.Type.normalize!(String.to_atom(str))

  defp eval_tensor_data(data_str) do
    processed =
      data_str
      |> replace_complex_literals()
      |> String.replace("-Inf", ":neg_infinity")
      |> String.replace("Inf", ":infinity")
      |> String.replace("NaN", ":nan")

    {result, _} = Code.eval_string(processed, [])
    result
  rescue
    error ->
      raise ArgumentError,
            "failed to parse tensor data #{inspect(data_str)}: #{inspect(error)}"
  end

  defp replace_complex_literals(str) do
    # Matches RE[+-]IMi where RE is a signed float/special and IM is non-negative
    Regex.replace(
      ~r/(-?(?:NaN|Inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))([-+])(NaN|Inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)i/,
      str,
      fn _, re_str, sign, im_str ->
        im = if sign == "+", do: im_str, else: "-#{im_str}"
        "Complex.new(#{re_str}, #{im})"
      end
    )
  end

  # --- __numeric_check__ private helpers ---

  defp check_tensor_result(actual, expected_text, ulps) do
    {expected_va, expected_type, expected_shape, expected_names, _data_lines} =
      parse_tensor_parts(expected_text)

    if actual.vectorized_axes != expected_va or actual.type != expected_type or
         actual.shape != expected_shape or actual.names != expected_names do
      flunk("""
      Tensor structure mismatch.

      expected:

      #{expected_text}

      got:

      #{inspect(actual, limit: :infinity)}
      """)
    end

    expected_tensor = parse_inspected!(expected_text)
    actual_copy = Nx.backend_copy(actual, Nx.BinaryBackend)

    if Nx.Type.integer?(actual.type) do
      equal =
        actual_copy
        |> Nx.equal(expected_tensor)
        |> Nx.devectorize()
        |> Nx.all()
        |> Nx.to_number()

      if equal != 1 do
        flunk("""
        Integer tensor values differ.

        expected:

        #{expected_text}

        got:

        #{inspect(actual_copy, limit: :infinity)}
        """)
      end
    else
      tol = ulp_tolerance(actual.type, ulps)

      close =
        actual_copy
        |> Nx.all_close(expected_tensor, atol: tol, rtol: tol, equal_nan: true)
        |> Nx.devectorize()
        |> Nx.all()
        |> Nx.to_number()

      if close != 1 do
        abs_diff = actual_copy |> Nx.subtract(expected_tensor) |> Nx.abs()
        max_abs = abs_diff |> Nx.devectorize() |> Nx.reduce_max() |> Nx.to_number()

        flunk("""
        Tensor values differ by more than #{ulps} ULPs (tolerance #{tol}).

        max absolute difference: #{max_abs}

        expected:

        #{expected_text}

        got:

        #{inspect(actual_copy, limit: :infinity)}
        """)
      end
    end
  end

  # Returns {vectorized_axes, type, shape, names, data_lines} without building
  # the tensor — used for the structural check before parse_inspected!.
  defp parse_tensor_parts(text) do
    inner =
      text
      |> String.trim_leading("#Nx.Tensor<")
      |> String.trim_leading("\n")
      |> String.trim_trailing(">")
      |> String.trim_trailing("\n")

    lines =
      inner
      |> String.split("\n")
      |> Enum.map(&strip_tensor_indent/1)
      |> Enum.reject(&(&1 == ""))

    {vectorized_axes, lines} = take_vectorized_line(lines)
    {type, shape, names, lines} = take_type_shape_line(lines)
    data_lines = Enum.reject(lines, &backend_sig_line?/1)

    {vectorized_axes, type, shape, names, data_lines}
  end

  # Machine epsilon per float type; ULP = ulps × eps
  defp ulp_tolerance({:f, 64}, ulps), do: ulps * 2.220446049250313e-16
  defp ulp_tolerance({:f, 32}, ulps), do: ulps * 1.1920928955078125e-7
  defp ulp_tolerance({:f, 16}, ulps), do: ulps * 9.765625e-4
  defp ulp_tolerance({:bf, 16}, ulps), do: ulps * 7.8125e-3
  defp ulp_tolerance({:f, 8}, ulps), do: ulps * 7.8125e-3
  defp ulp_tolerance({:f8_e4m3fn, 8}, ulps), do: ulps * 1.0 / 448.0
  defp ulp_tolerance({:c, 128}, ulps), do: ulps * 2.220446049250313e-16
  defp ulp_tolerance({:c, 64}, ulps), do: ulps * 1.1920928955078125e-7
  defp ulp_tolerance(_other, ulps), do: ulps * 1.0e-6

  # --- Doctest extraction helpers ---

  # Strips per-entry options from an only: entry, returning the bare {fun, arity}.
  defp entry_key({fun, arity, _opts}), do: {fun, arity}
  defp entry_key(entry), do: entry

  # Returns the per-entry opts for `key` in the only: list, or [] if none.
  defp entry_opts_for(_key, :all), do: []

  defp entry_opts_for(key, only) do
    case Enum.find(only, fn entry -> entry_key(entry) == key end) do
      {_fun, _arity, opts} -> opts
      _ -> []
    end
  end

  defp numeric_dt_include?(_key, :all), do: true

  defp numeric_dt_include?(key, only) do
    Enum.any?(only, fn entry -> entry_key(entry) == key end)
  end

  defp build_numeric_tests(module, fun_name, arity, groups, ulps) do
    groups
    |> Enum.with_index(1)
    |> Enum.map(fn {group, idx} ->
      test_name = "numeric_doctest #{inspect(module)}.#{fun_name}/#{arity} (#{idx})"
      {test_name, generate_numeric_test_body(group, ulps)}
    end)
  end

  # Returns the test body AST (not a full `test/2` call) so the caller can
  # define a function via ExUnit.Case.register_test + def.
  defp generate_numeric_test_body(group, ulps) do
    {body_stmts, _counter} =
      Enum.map_reduce(group, 1, fn {code_str, expected}, counter ->
        stmts = generate_expr_stmts(code_str, expected, counter, ulps)
        {stmts, counter + 1}
      end)

    stmts = List.flatten(body_stmts)
    {:__block__, [], stmts}
  end

  defp generate_expr_stmts(code_str, nil, _counter, _ulps) do
    [Code.string_to_quoted!(code_str)]
  end

  defp generate_expr_stmts(code_str, expected_str, _counter, ulps) do
    case parse_exception_expected(expected_str) do
      {:exception, exc_mod, message} ->
        expr_ast = Code.string_to_quoted!(code_str)

        [
          quote do
            assert_raise(unquote(exc_mod), unquote(message), fn ->
              unquote(expr_ast)
            end)
          end
        ]

      :not_exception ->
        result_var = Macro.unique_var(:nx_dt, nil)
        expr_ast = Code.string_to_quoted!(code_str)

        [
          {:=, [], [result_var, expr_ast]},
          quote do
            Nx.Testing.__numeric_check__(
              unquote(result_var),
              unquote(expected_str),
              ulps: unquote(ulps)
            )
          end
        ]
    end
  end

  defp parse_exception_expected(<<"** (", rest::binary>>) do
    case Regex.run(~r/^([^\)]+)\) (.*)$/s, rest) do
      [_, type_name, message] ->
        exc_mod = type_name |> String.split(".") |> Module.concat()
        {:exception, exc_mod, message}

      nil ->
        :not_exception
    end
  end

  defp parse_exception_expected(_str), do: :not_exception

  # State-machine doctest parser.  Returns a list of groups; each group is a
  # list of {code_string, expected_string | nil} pairs.  Variables carry over
  # within a group.
  defp extract_example_groups(doc_text) do
    initial = %{
      mode: :idle,
      indent: 0,
      expr_lines: [],
      expected_lines: [],
      group: [],
      groups: []
    }

    state =
      doc_text
      |> String.split("\n")
      |> Enum.reduce(initial, &parse_doctest_line/2)
      |> finalize_doctest_state()

    state.groups
  end

  defp parse_doctest_line(line, state) do
    case match_prompt_type(line) do
      {:iex, code, indent} -> handle_iex_line(code, indent, state)
      {:continuation, code} -> handle_continuation_line(code, state)
      :blank when state.mode != :idle -> handle_blank_line(state)
      :blank -> state
      :other -> handle_expected_line(line, state)
    end
  end

  defp match_prompt_type(line) do
    case Regex.run(~r/^(\s+)iex(?:\(\d+\))?> (.*)$/, line) do
      [_, spaces, code] ->
        {:iex, code, String.length(spaces)}

      nil ->
        case Regex.run(~r/^\s+\.\.\.(?:\(\d+\))?> (.*)$/, line) do
          [_, code] -> {:continuation, code}
          nil -> if String.trim(line) == "", do: :blank, else: :other
        end
    end
  end

  defp handle_iex_line(code, indent, %{mode: :idle} = state) do
    %{state | mode: :in_prompt, indent: indent, expr_lines: [code], expected_lines: [], group: []}
  end

  defp handle_iex_line(code, _indent, %{mode: :in_prompt} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    new_group = state.group ++ [{prev_code, nil}]
    %{state | expr_lines: [code], expected_lines: [], group: new_group}
  end

  defp handle_iex_line(code, _indent, %{mode: :in_expected} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    prev_expected = Enum.join(state.expected_lines, "\n")
    new_group = state.group ++ [{prev_code, prev_expected}]
    %{state | mode: :in_prompt, expr_lines: [code], expected_lines: [], group: new_group}
  end

  defp handle_continuation_line(code, %{mode: :in_prompt} = state) do
    %{state | expr_lines: state.expr_lines ++ [code]}
  end

  defp handle_continuation_line(_code, state), do: state

  defp handle_blank_line(%{mode: :in_prompt} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    group = state.group ++ [{prev_code, nil}]

    %{
      state
      | mode: :idle,
        groups: state.groups ++ [group],
        group: [],
        expr_lines: [],
        expected_lines: []
    }
  end

  defp handle_blank_line(%{mode: :in_expected} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    prev_expected = Enum.join(state.expected_lines, "\n")
    group = state.group ++ [{prev_code, prev_expected}]

    %{
      state
      | mode: :idle,
        groups: state.groups ++ [group],
        group: [],
        expr_lines: [],
        expected_lines: []
    }
  end

  defp handle_expected_line(line, %{mode: :in_prompt} = state) do
    stripped = strip_expected_indent(line, state.indent)
    %{state | mode: :in_expected, expected_lines: [stripped]}
  end

  defp handle_expected_line(line, %{mode: :in_expected} = state) do
    stripped = strip_expected_indent(line, state.indent)
    %{state | expected_lines: state.expected_lines ++ [stripped]}
  end

  defp handle_expected_line(_line, state), do: state

  defp finalize_doctest_state(%{mode: :idle} = state), do: state

  defp finalize_doctest_state(%{mode: :in_prompt} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    group = state.group ++ [{prev_code, nil}]
    %{state | groups: state.groups ++ [group]}
  end

  defp finalize_doctest_state(%{mode: :in_expected} = state) do
    prev_code = Enum.join(state.expr_lines, "\n")
    prev_expected = Enum.join(state.expected_lines, "\n")
    group = state.group ++ [{prev_code, prev_expected}]
    %{state | groups: state.groups ++ [group]}
  end

  defp strip_expected_indent(line, indent) do
    if byte_size(line) >= indent do
      binary_part(line, indent, byte_size(line) - indent)
    else
      line
    end
  end
end
