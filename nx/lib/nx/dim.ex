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
