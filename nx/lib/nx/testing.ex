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

  @check_grads_max_elements 32

  @doc """
  Checks the reverse-mode gradients of `fun` against central finite differences.

  A custom gradient, a backend or a compiler can return wrong gradients while
  the forward result is right. This function evaluates `fun` and its gradient
  with the compiler given in `:jit_opts`, then compares the gradient with
  numerical differentiation.

  Comparing a full Jacobian costs one evaluation per input element. Instead,
  the check draws a random tangent for each input and a random cotangent for
  the output, then compares two numbers per input. With `grad` the reverse-mode
  gradient (the cotangent pulled back to the input) and `finite_difference` the
  central difference of `fun` along the tangent, it checks that:

      sum(tangent * grad) == sum(finite_difference * cotangent)

  Each input is checked on its own, so a failure names the argument. Every
  check costs two evaluations of `fun` per input and one gradient evaluation.
  The tangents and the cotangent come from a seeded random key, so a run
  always draws the same ones.

  `args` is a list, and `fun` is applied to it. Each argument is a tensor or a
  container of tensors, such as a tuple or a map. `fun` must return a tensor.
  To check a function with a container output, wrap it in a function that
  returns one tensor.

  On success this function returns `:ok`. On failure it raises
  `ExUnit.AssertionError` with, for each failing argument, the error, the
  projected values, the tolerances and the step. If the argument has at most
  #{@check_grads_max_elements} elements, the message also lists the gradient of each
  element from autodiff and from finite differences. For larger arguments it
  says that this comparison was skipped.

  ## Vectorized inputs

  For a vectorized argument, the comparison is made for each entry of its
  vectorized axes. If `fun` returns a result with vectorized axes that the
  argument lacks (for example, a parameter that is not vectorized, used with
  vectorized data), the finite differences are summed over those axes before
  the comparison, because the gradient of such an argument is summed over
  them. The failure message names the summed axes. To check one gradient per
  entry, vectorize the argument over those axes first.

  ## Options

    * `:order` - A positive integer. With `order: 1` (the default), the
      function checks the gradient of `fun`. With `order: 2`, it checks the
      gradient of a scalar made from the first gradient (the gradient with the
      cotangent held fixed, projected on random weights), which tests second
      derivatives. Higher orders repeat this step.

    * `:eps` - The step of the central difference. Defaults to `1.0e-6`.

    * `:atol` - The absolute tolerance. Defaults to `1.0e-6`.

    * `:rtol` - The relative tolerance. Defaults to `1.0e-5`.

    * `:seed` - An integer to seed the random tangents and cotangent.
      Defaults to `0`.

    * `:jit_opts` - Options passed to `Nx.Defn.jit/2` when `fun` and its
      gradient are evaluated, such as the compiler. Defaults to `[]`, which
      uses `Nx.Defn.default_options/0`.

  The defaults suit inputs of type `f64`. If any input has another float
  type, `:eps`, `:atol` and `:rtol` must all be given, because the step and the
  tolerances must change together with the precision. Inputs of integer or
  complex type raise `ArgumentError`.

  ## Examples

      iex> x = Nx.tensor([0.1, 0.5, 1.2], type: :f64)
      iex> Nx.Testing.check_grads(&Nx.sin/1, [x])
      :ok

  A function of two arguments takes a list of two tensors:

      iex> a = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f64)
      iex> b = Nx.tensor([0.5, -1.5], type: :f64)
      iex> Nx.Testing.check_grads(&Nx.dot/2, [a, b])
      :ok

  Use `order: 2` to check second derivatives:

      iex> x = Nx.tensor([0.5, -1.5], type: :f64)
      iex> Nx.Testing.check_grads(&Nx.tanh/1, [x], order: 2)
      :ok

  An argument can be a container of tensors:

      iex> x = Nx.tensor([0.3, 0.7], type: :f64)
      iex> y = Nx.tensor([1.1, -0.4], type: :f64)
      iex> Nx.Testing.check_grads(fn {a, b} -> Nx.multiply(a, Nx.exp(b)) end, [{x, y}])
      :ok

  ## Functions whose input needs structure

  The function does not constrain its inputs, so a random perturbation of a
  matrix has no reason to stay symmetric or positive definite. For a function
  such as `Nx.LinAlg.cholesky/1`, give `fun` an unstructured matrix and build
  the structured one inside `fun`:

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
    opts =
      Keyword.validate!(opts, order: 1, eps: nil, atol: nil, rtol: nil, seed: 0, jit_opts: [])

    order = opts[:order]

    if not (is_integer(order) and order >= 1) do
      raise ArgumentError, "expected :order to be a positive integer, got: #{inspect(order)}"
    end

    args = args |> List.to_tuple() |> Composite.traverse(&Nx.to_tensor/1)
    leaves = Composite.flatten_list([args])

    names =
      args
      |> Tuple.to_list()
      |> Enum.with_index()
      |> Enum.flat_map(fn {arg, index} -> leaf_names(arg, "arg#{index}") end)

    settings = check_grads_settings(opts, leaves, names)
    jit_opts = settings.jit_opts

    call = fn arguments -> apply(fun, Tuple.to_list(arguments)) end
    seed = opts[:seed]
    key = Nx.Defn.jit(fn -> Nx.Random.key(seed) end, compiler: Nx.Defn.Evaluator).()

    {call, key} =
      Enum.reduce(2..order//1, {call, key}, fn _, {call, key} ->
        derive_scalar(call, args, leaves, key, jit_opts)
      end)

    forward = Nx.Defn.jit(call, jit_opts)
    output = args |> forward.() |> check_grads_output!()

    {tangents, key} = random_like(leaves, key)
    {[cotangent], _key} = random_like([output], key)

    vjp =
      Nx.Defn.jit(
        fn arguments, cotangent -> projected_grad(call, arguments, cotangent) end,
        jit_opts
      )

    grads = args |> vjp.(cotangent) |> then(&Composite.flatten_list([&1]))

    setup = %{
      forward: forward,
      args: args,
      leaves: leaves,
      cotangent: cotangent,
      eps: settings.eps,
      atol: settings.atol,
      rtol: settings.rtol,
      order: order
    }

    failures =
      [names, tangents, grads]
      |> Enum.zip()
      |> Enum.with_index()
      |> Enum.flat_map(fn {{name, tangent, grad}, index} ->
        case check_grads_leaf(setup, index, name, tangent, grad) do
          :ok -> []
          {:error, message} -> [message]
        end
      end)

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

  # Names for the leaves of one argument, in the order of `Composite.flatten_list/1`.
  defp leaf_names(%Nx.Tensor{}, prefix), do: [prefix]

  defp leaf_names(tuple, prefix) when is_tuple(tuple) do
    tuple
    |> Tuple.to_list()
    |> Enum.with_index()
    |> Enum.flat_map(fn {element, index} -> leaf_names(element, "#{prefix}.elem(#{index})") end)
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

  # The gradient of `sum(call.(args) * cotangent)`: the reverse-mode product of
  # `cotangent` with the Jacobian of `call`.
  defp projected_grad(call, args, cotangent) do
    Nx.Defn.grad(args, fn arguments -> Nx.sum(Nx.multiply(call.(arguments), cotangent)) end)
  end

  # Builds the function used for order `n + 1` from the one used for order `n`:
  # the first gradient with a fixed random cotangent, summed after a product with
  # random weights into one (possibly vectorized) scalar.
  defp derive_scalar(call, args, leaves, key, jit_opts) do
    output = call |> Nx.Defn.jit(jit_opts) |> then(& &1.(args)) |> check_grads_output!()
    {[cotangent | weights], key} = random_like([output | leaves], key)

    derived = fn arguments ->
      arguments
      |> then(&projected_grad(call, &1, cotangent))
      |> then(&Composite.flatten_list([&1]))
      |> Enum.zip_with(weights, &Nx.sum(Nx.multiply(&1, &2)))
      |> Enum.reduce(&Nx.add/2)
    end

    {derived, key}
  end

  defp check_grads_leaf(setup, index, name, tangent, grad) do
    leaf = Enum.at(setup.leaves, index)
    keep = Keyword.keys(leaf.vectorized_axes)
    finite_difference = central_difference(setup, %{index => tangent})

    [autodiff, finite] =
      [
        reduce_to(Nx.multiply(tangent, grad), keep),
        reduce_to(Nx.multiply(finite_difference, setup.cotangent), keep)
      ]
      |> Nx.broadcast_vectors()
      |> Enum.map(&Nx.devectorize/1)

    close? =
      autodiff
      |> Nx.all_close(finite, atol: setup.atol, rtol: setup.rtol)
      |> Nx.to_number()
      |> Kernel.==(1)

    if close? do
      :ok
    else
      summed = Keyword.keys(finite_difference.vectorized_axes) -- keep
      {:error, failure_message(setup, index, name, grad, autodiff, finite, summed)}
    end
  end

  # `(f(x + eps * direction) - f(x - eps * direction)) / (2 * eps)`, where
  # `changes` maps leaf indices to the directions to move them along.
  defp central_difference(setup, changes) do
    shifted = fn sign ->
      setup.leaves
      |> Enum.with_index()
      |> Enum.map(fn {leaf, index} ->
        case changes do
          %{^index => direction} -> Nx.add(leaf, Nx.multiply(sign * setup.eps, direction))
          %{} -> leaf
        end
      end)
      |> rebuild(setup.args)
    end

    plus = setup.forward.(shifted.(1))
    minus = setup.forward.(shifted.(-1))
    Nx.divide(Nx.subtract(plus, minus), 2 * setup.eps)
  end

  # Sums the non-vectorized dimensions and the vectorized axes not named in `keep`.
  # The axes in `keep` stay vectorized.
  defp reduce_to(tensor, keep) do
    axes = tensor.vectorized_axes
    devectorized = Nx.devectorize(tensor)
    extra = for {{name, _size}, index} <- Enum.with_index(axes), name not in keep, do: index
    dimensions = Enum.to_list(length(axes)..(Nx.rank(devectorized) - 1)//1)

    reduced =
      case extra ++ dimensions do
        [] -> devectorized
        sum_axes -> Nx.sum(devectorized, axes: sum_axes)
      end

    case for({name, size} <- axes, name in keep, do: {name, size}) do
      [] -> reduced
      kept -> Nx.vectorize(reduced, kept)
    end
  end

  defp rebuild(leaves, template) do
    {rebuilt, []} = Composite.traverse(template, leaves, fn _, [leaf | rest] -> {leaf, rest} end)
    rebuilt
  end

  # The key and the samples are made with the Evaluator so that they live on the
  # default backend, whatever the default compiler is. A sample on another
  # backend cannot be captured by the function given to `Nx.Defn.grad/2`.
  defp random_like(tensors, key) do
    Enum.map_reduce(tensors, key, fn tensor, key ->
      shape = Nx.shape(Nx.devectorize(tensor))
      type = Nx.type(tensor)

      draw =
        Nx.Defn.jit(&Nx.Random.normal(&1, shape: shape, type: type), compiler: Nx.Defn.Evaluator)

      {sample, key} = draw.(key)

      sample =
        if tensor.vectorized_axes == [],
          do: sample,
          else: Nx.vectorize(sample, tensor.vectorized_axes)

      {sample, key}
    end)
  end

  defp failure_message(setup, index, name, grad, autodiff, finite, summed) do
    leaf = Enum.at(setup.leaves, index)
    error = autodiff |> Nx.subtract(finite) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    order = if setup.order > 1, do: ", order #{setup.order}", else: ""

    [
      "check_grads failed for #{name} (#{inspect(Nx.type(leaf))}#{order}): the reverse-mode " <>
        "gradient and the finite differences differ by up to #{format_number(error)}",
      "  compared for each entry of: #{format_axes(Keyword.keys(grad.vectorized_axes))}",
      "  autodiff:           #{format_list(Nx.to_flat_list(autodiff))}",
      "  finite differences: #{format_list(Nx.to_flat_list(finite))}",
      "  tolerance: atol #{format_number(setup.atol)}, rtol #{format_number(setup.rtol)}; " <>
        "step eps #{format_number(setup.eps)}",
      summed_line(name, summed),
      element_table(setup, index, name, grad)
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

  # Compares each element of a failing leaf by moving it along one unit vector at
  # a time. A vectorized leaf moves all its entries together, since entries do not
  # influence each other.
  defp element_table(setup, index, name, grad) do
    leaf = Enum.at(setup.leaves, index)
    total = leaf |> Nx.devectorize() |> Nx.size()

    if total > @check_grads_max_elements do
      "  per-element comparison skipped: #{name} has #{total} elements, " <>
        "the limit is #{@check_grads_max_elements}"
    else
      keep = Keyword.keys(leaf.vectorized_axes)
      shape = Nx.shape(leaf)
      per_entry = Tuple.product(shape)

      finite_by_element =
        for position <- 0..(per_entry - 1)//1 do
          direction =
            Nx.iota({per_entry})
            |> Nx.equal(position)
            |> Nx.as_type(Nx.type(leaf))
            |> Nx.reshape(shape)
            |> Nx.broadcast(Nx.shape(Nx.devectorize(leaf)))
            |> then(
              &if leaf.vectorized_axes == [], do: &1, else: Nx.vectorize(&1, leaf.vectorized_axes)
            )

          setup
          |> central_difference(%{index => direction})
          |> Nx.multiply(setup.cotangent)
          |> reduce_to(keep)
        end

      [finite, autodiff] =
        finite_by_element
        |> Nx.stack()
        |> Nx.reshape(shape)
        |> then(&Nx.broadcast_vectors([&1, grad]))

      axis_names = Keyword.keys(finite.vectorized_axes)
      finite = Nx.devectorize(finite)
      autodiff = Nx.devectorize(autodiff)

      rows =
        Enum.zip_with(
          [
            Nx.to_flat_list(autodiff),
            Nx.to_flat_list(finite),
            element_labels(finite, axis_names)
          ],
          fn [autodiff_value, finite_value, label] ->
            differs? = not close_values?(autodiff_value, finite_value, setup)
            {label, autodiff_value, finite_value, differs?}
          end
        )

      wrong = Enum.count(rows, fn {_, _, _, differs?} -> differs? end)

      "  #{wrong} of #{length(rows)} elements differ\n" <> render_rows(rows)
    end
  end

  defp close_values?(autodiff, finite, setup) when is_number(autodiff) and is_number(finite),
    do: abs(autodiff - finite) <= setup.atol + setup.rtol * abs(finite)

  defp close_values?(_autodiff, _finite, _setup), do: false

  defp element_labels(tensor, axis_names) do
    dims = Tuple.to_list(Nx.shape(tensor))

    for position <- 0..(Nx.size(tensor) - 1)//1 do
      {vectorized, rest} = position |> unravel(dims) |> Enum.split(length(axis_names))

      prefix =
        axis_names
        |> Enum.zip(vectorized)
        |> Enum.map_join(" ", fn {axis, entry} -> "#{axis}=#{entry}" end)

      suffix = inspect(rest, charlists: :as_lists)
      if prefix == "", do: suffix, else: prefix <> " " <> suffix
    end
  end

  defp unravel(position, dims) do
    dims
    |> Enum.reverse()
    |> Enum.map_reduce(position, fn dim, rest -> {rem(rest, dim), div(rest, dim)} end)
    |> elem(0)
    |> Enum.reverse()
  end

  defp render_rows(rows) do
    header =
      "    " <>
        String.pad_trailing("element", 14) <>
        String.pad_trailing("autodiff", 16) <>
        String.pad_trailing("finite differences", 22) <> "difference"

    lines =
      for {label, autodiff, finite, differs?} <- rows do
        difference =
          if is_number(autodiff) and is_number(finite),
            do: format_number(abs(autodiff - finite)),
            else: "n/a"

        "    " <>
          String.pad_trailing(label, 14) <>
          String.pad_trailing(format_table_value(autodiff), 16) <>
          String.pad_trailing(format_table_value(finite), 22) <>
          difference <> if(differs?, do: "   <-- differs", else: "")
      end

    Enum.join([header | lines], "\n")
  end

  defp format_table_value(value)
       when is_number(value) and abs(value) >= 1.0e-3 and abs(value) < 1.0e5,
       do: :erlang.float_to_binary(value * 1.0, decimals: 6)

  defp format_table_value(value), do: format_number(value)

  defp format_axes([]), do: "none (not vectorized)"
  defp format_axes(names), do: Enum.map_join(names, ", ", &inspect/1)

  defp format_list(values), do: "[" <> Enum.map_join(values, ", ", &format_number/1) <> "]"

  defp format_number(value) when is_number(value),
    do: :erlang.float_to_binary(value * 1.0, scientific: 4)

  defp format_number(value), do: inspect(value)
end
