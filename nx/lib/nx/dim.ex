defmodule Nx.Dim do
  @moduledoc """
  Symbolic dimension placeholder for `Nx.template/3`.
  """

  @type t :: %__MODULE__{name: atom(), min: non_neg_integer(), max: non_neg_integer() | nil}

  @enforce_keys [:name]
  defstruct [:name, min: 1, max: nil]

  @doc false
  def new(name, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, min: 1, max: nil)
    validate!(%__MODULE__{name: name, min: opts[:min], max: opts[:max]})
  end

  @doc false
  def validate!(%__MODULE__{name: name, min: min, max: max} = dim) do
    unless is_atom(name) and name not in [nil, true, false] do
      raise ArgumentError, "dimension name must be an atom, got: #{inspect(name)}"
    end

    unless is_integer(min) and min >= 0 do
      raise ArgumentError, "min bound for #{inspect(name)} must be >= 0, got: #{inspect(min)}"
    end

    unless is_nil(max) or (is_integer(max) and max >= min) do
      raise ArgumentError,
            "max bound for #{inspect(name)} must be nil or >= min (#{min}), got: #{inspect(max)}"
    end

    dim
  end

  @doc false
  def symbolic_shape?(shape) when is_tuple(shape) do
    shape |> Tuple.to_list() |> Enum.any?(&is_struct(&1, __MODULE__))
  end

  @doc false
  def collect_dims!(templates) do
    Enum.reduce(templates, %{}, fn %Nx.Tensor{shape: shape, vectorized_axes: vec}, acc ->
      if Enum.any?(vec, &is_struct(elem(&1, 1), __MODULE__)) do
        raise ArgumentError, "symbolic dimensions are not supported in vectorized axes"
      end

      collect_shape_dims!(shape, acc)
    end)
  end

  @doc false
  def collect_shape_dims!(shape, acc \\ %{}) when is_tuple(shape) do
    shape
    |> Tuple.to_list()
    |> Enum.reduce(acc, fn
      %__MODULE__{name: name} = dim, acc ->
        validate!(dim)

        case acc do
          %{^name => ^dim} ->
            acc

          %{^name => prev} ->
            raise ArgumentError,
                  "conflicting bounds for #{inspect(name)}: #{inspect(prev)} and #{inspect(dim)}"

          %{} ->
            Map.put(acc, name, dim)
        end

      _, acc ->
        acc
    end)
  end

  @doc false
  def resolve_dim!(name, bindings) do
    case bindings do
      %{^name => size} -> size
      %{} -> raise ArgumentError, "unbound symbolic dimension #{inspect(name)}"
    end
  end

  @doc false
  def resolve_shape(shape, bindings) do
    shape
    |> Tuple.to_list()
    |> Enum.map(fn
      %__MODULE__{name: name} -> resolve_dim!(name, bindings)
      dim -> dim
    end)
    |> List.to_tuple()
  end

  @doc false
  def bind_shape!(arg_shape, tmpl_shape, _bindings, pos)
      when tuple_size(arg_shape) != tuple_size(tmpl_shape) do
    raise ArgumentError,
          "argument at position #{pos} has rank #{tuple_size(arg_shape)}, expected #{tuple_size(tmpl_shape)}"
  end

  def bind_shape!(arg_shape, tmpl_shape, bindings, pos) do
    Enum.zip_reduce(
      [Tuple.to_list(arg_shape), Tuple.to_list(tmpl_shape), 0..(tuple_size(arg_shape) - 1)//1],
      bindings,
      fn
        [size, %__MODULE__{name: name, min: min, max: max}, axis], acc when is_integer(size) ->
          if size < min or (max != nil and size > max) do
            raise ArgumentError,
                  "dimension #{inspect(name)} at position #{pos} axis #{axis} got #{size}, outside #{min}..#{max || "infinity"}"
          end

          case acc do
            %{^name => ^size} ->
              acc

            %{^name => prev} ->
              raise ArgumentError,
                    "dimension #{inspect(name)} at position #{pos} axis #{axis} got #{size}, expected #{prev}"

            %{} ->
              Map.put(acc, name, size)
          end

        [size, size, _axis], acc when is_integer(size) ->
          acc

        [got, expected, axis], _acc ->
          raise ArgumentError,
                "argument at position #{pos} axis #{axis} got size #{inspect(got)}, expected #{inspect(expected)}"
      end
    )
  end

  @doc false
  def symbolic_params(vars) do
    vars
    |> Nx.Defn.Composite.flatten_list()
    |> Enum.flat_map(fn
      %Nx.Tensor{data: %Nx.Defn.Expr{op: :parameter, args: [i]}, shape: shape} ->
        if symbolic_shape?(shape), do: [{i, shape}], else: []

      _ ->
        []
    end)
  end

  @doc false
  def bind_params(params, symbolic_params) do
    params_tuple = List.to_tuple(params)

    {params_tuple, bindings} =
      Enum.reduce(symbolic_params, {params_tuple, %{}}, fn {i, shape}, {tuple, bindings} ->
        tensor = elem(tuple, i).()
        bindings = bind_shape!(tensor.shape, shape, bindings, i + 1)
        {put_elem(tuple, i, fn -> tensor end), bindings}
      end)

    {Tuple.to_list(params_tuple), bindings}
  end

  @doc false
  def resolve_tensor(tensor, nil), do: tensor

  def resolve_tensor(
        %Nx.Tensor{shape: shape, vectorized_axes: vectorized_axes} = tensor,
        bindings
      ) do
    vectorized_axes =
      Enum.map(vectorized_axes, fn
        {name, %__MODULE__{name: dim}} -> {name, resolve_dim!(dim, bindings)}
        axis -> axis
      end)

    %{tensor | shape: resolve_shape(shape, bindings), vectorized_axes: vectorized_axes}
  end

  @doc false
  def freeze_expr(expr) do
    Nx.Defn.Composite.traverse(expr, %{}, &freeze_node(&1, &2))
  end

  defp freeze_node(%Nx.Tensor{data: %Nx.Defn.Expr{id: id}} = t, nodes) do
    ref = %Nx.Tensor{
      data: %Nx.Defn.Expr{id: id, op: :__dim_ref__, args: [], context: nil},
      type: t.type,
      shape: {},
      names: []
    }

    case nodes do
      %{^id => _} ->
        {ref, nodes}

      %{} ->
        {frozen, nodes} = freeze_op(t, nodes)
        {ref, Map.put(nodes, id, frozen)}
    end
  end

  defp freeze_op(%Nx.Tensor{data: %Nx.Defn.Expr{op: op}} = t, nodes)
       when op in [:constant, :parameter] do
    {t, nodes}
  end

  defp freeze_op(
         %Nx.Tensor{data: %Nx.Defn.Expr{op: :broadcast, args: [tensor, shape, axes]} = expr} = t,
         nodes
       ) do
    {tensor_ref, nodes} = freeze_node(tensor, nodes)
    {%{t | data: %{expr | args: [tensor_ref, shape, axes]}}, nodes}
  end

  defp freeze_op(%Nx.Tensor{data: %Nx.Defn.Expr{op: op} = expr} = t, nodes) do
    {args, nodes} = Nx.Defn.Tree.apply_args(t, :all, nodes, &freeze_node(&1, &2))

    if Enum.any?(args, &contains_dim?/1) do
      raise ArgumentError,
            "symbolic dimensions are not yet supported in op #{inspect(op)}"
    end

    {%{t | data: %{expr | args: args}}, nodes}
  end

  @doc false
  def resolve_frozen_expr({roots, nodes}, bindings) do
    {resolved, _cache} =
      Nx.Defn.Composite.traverse(roots, %{}, fn %Nx.Tensor{data: %Nx.Defn.Expr{id: id}}, cache ->
        thaw_node(id, nodes, bindings, cache)
      end)

    resolved
  end

  defp thaw_node(id, nodes, bindings, cache) do
    case cache do
      %{^id => resolved} ->
        {resolved, cache}

      %{} ->
        {resolved, cache} = thaw_op(Map.fetch!(nodes, id), nodes, bindings, cache)
        {resolved, Map.put(cache, id, resolved)}
    end
  end

  defp thaw_op(%Nx.Tensor{data: %Nx.Defn.Expr{op: op}} = t, _nodes, bindings, cache)
       when op in [:constant, :parameter] do
    {resolve_tensor(t, bindings), cache}
  end

  defp thaw_op(
         %Nx.Tensor{
           data:
             %Nx.Defn.Expr{
               op: :broadcast,
               args: [%Nx.Tensor{data: %Nx.Defn.Expr{id: cid}}, shape, axes]
             } = expr
         } = t,
         nodes,
         bindings,
         cache
       ) do
    {tensor, cache} = thaw_node(cid, nodes, bindings, cache)
    resolved_shape = resolve_shape(shape, bindings)
    {%{resolve_tensor(t, bindings) | data: %{expr | args: [tensor, resolved_shape, axes]}}, cache}
  end

  defp thaw_op(%Nx.Tensor{data: %Nx.Defn.Expr{} = expr} = t, nodes, bindings, cache) do
    {args, cache} =
      Nx.Defn.Tree.apply_args(t, :all, cache, fn %Nx.Tensor{data: %Nx.Defn.Expr{id: cid}}, c ->
        thaw_node(cid, nodes, bindings, c)
      end)

    {%{resolve_tensor(t, bindings) | data: %{expr | args: args}}, cache}
  end

  @doc false
  def select_binding_params(symbolic_params, used_inputs, {_roots, nodes}, outputs) do
    needed =
      nodes
      |> Map.values()
      |> Enum.reduce(MapSet.new(), &collect_dim_names/2)
      |> then(&Nx.Defn.Composite.reduce(outputs, &1, fn t, acc -> collect_dim_names(t, acc) end))

    {selected, _covered} =
      symbolic_params
      |> Enum.sort_by(fn {i, _shape} -> not Map.has_key?(used_inputs, i) end)
      |> Enum.reduce({[], MapSet.new()}, fn {_i, shape} = entry, {sel, cov} ->
        names = collect_dim_names(shape, MapSet.new())

        if Enum.any?(names, &(MapSet.member?(needed, &1) and not MapSet.member?(cov, &1))) do
          {[entry | sel], MapSet.union(cov, names)}
        else
          {sel, cov}
        end
      end)

    {Enum.reverse(selected), MapSet.to_list(needed)}
  end

  defp collect_dim_names(%__MODULE__{name: name}, acc), do: MapSet.put(acc, name)

  defp collect_dim_names(
         %Nx.Tensor{
           shape: shape,
           vectorized_axes: vec,
           data: %Nx.Defn.Expr{op: :broadcast, args: [_t, bshape, _axes]}
         },
         acc
       ) do
    acc
    |> then(&collect_dim_names(shape, &1))
    |> then(&collect_dim_names(bshape, &1))
    |> then(&Enum.reduce(vec, &1, fn {_k, v}, a -> collect_dim_names(v, a) end))
  end

  defp collect_dim_names(%Nx.Tensor{shape: shape, vectorized_axes: vec}, acc) do
    acc = collect_dim_names(shape, acc)
    Enum.reduce(vec, acc, fn {_k, v}, a -> collect_dim_names(v, a) end)
  end

  defp collect_dim_names(tuple, acc) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.reduce(acc, &collect_dim_names/2)
  end

  defp collect_dim_names(_, acc), do: acc

  defp contains_dim?(%__MODULE__{}), do: true

  defp contains_dim?(%Nx.Tensor{shape: shape, vectorized_axes: vec}) do
    symbolic_shape?(shape) or Enum.any?(vec, &contains_dim?(elem(&1, 1)))
  end

  defp contains_dim?(list) when is_list(list), do: Enum.any?(list, &contains_dim?/1)
  defp contains_dim?(tuple) when is_tuple(tuple), do: tuple |> Tuple.to_list() |> contains_dim?()
  defp contains_dim?(map) when is_map(map), do: map |> Map.values() |> contains_dim?()
  defp contains_dim?(_), do: false

  defimpl String.Chars do
    def to_string(%Nx.Dim{name: name}), do: "<#{name}>"
  end

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Nx.Dim{name: name, min: min, max: max}, opts) do
      parts =
        [to_doc(name, opts)] ++
          if(min != 1, do: [", min: ", to_doc(min, opts)], else: []) ++
          if(max != nil, do: [", max: ", to_doc(max, opts)], else: [])

      concat([color("#Nx.Dim<", :map, opts), concat(parts), color(">", :map, opts)])
    end
  end
end
