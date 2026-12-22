defmodule EXLA.Lib do
  @moduledoc false
  # High-level operations built on top of `EXLA.MLIR.Value`.

  alias EXLA.Typespec
  alias EXLA.MLIR.Function
  alias EXLA.MLIR.Value

  @doc """
  Builds iota along axis.
  """
  def iota(%EXLA.MLIR.Function{} = function, nil, typespec) do
    total_elems = Nx.size(typespec.shape)

    Value.reshape(
      Value.iota(function, 0, Typespec.to_shape(typespec, {total_elems})),
      typespec
    )
  end

  def iota(%EXLA.MLIR.Function{} = function, axis, typespec) do
    Value.iota(function, axis, typespec)
  end

  @doc """
  Computes the argmax of the given operation.

  ## Options

    * `:axis` - the axis to reduce on
    * `:keep_axis` - whether or not to keep reduced axis
    * `:tie_break` - how to break ties
  """
  def argmax(builder, op, type, opts \\ [])

  def argmax(%Function{} = builder, %Value{} = op, type, opts) do
    argmin_or_max(builder, op, :max, type, opts)
  end

  @doc """
  Computes the argmin of the given operation.

  ## Options

    * `:axis` - the axis to reduce on
    * `:keep_axis` - whether or not to keep reduced axis
    * `:tie_break` - how to break ties
  """
  def argmin(builder, op, type, opts \\ [])

  def argmin(%Function{} = builder, %Value{} = op, type, opts) do
    argmin_or_max(builder, op, :min, type, opts)
  end

  @doc """
  Adds each element of `source` to the position of the maximum (or minimum)
  of the matching window of `operand`, in a tensor filled with `init_value`.

  Unlike `EXLA.MLIR.Value.select_and_scatter/8`, the type of `operand`, used to
  select, may differ from the type of `source` and `init_value`.
  """
  def window_scatter(
        %Function{} = builder,
        %Value{} = operand,
        %Value{} = source,
        %Value{} = init_value,
        variant,
        window_dimensions,
        window_strides,
        padding,
        typespec
      )
      when variant in [:max, :min] do
    operand_typespec = Value.get_typespec(operand)
    source_shape = Value.get_typespec(source).shape
    # Flat indices of very large tensors do not fit in 32 bits
    index_type = if Nx.size(operand_typespec.shape) > 2 ** 31, do: {:s, 64}, else: {:s, 32}

    # Index -1 marks the initial value and the padding, which are never selected,
    # so the value paired with it does not matter
    index_init = Value.constant(builder, [-1], Typespec.tensor(index_type, {}))
    value_init = Value.convert(index_init, Typespec.tensor(operand_typespec.type, {}))
    indices = iota(builder, nil, Typespec.to_type(operand_typespec, index_type))
    reduction = create_select_computation(builder, operand_typespec.type, index_type, variant)

    ones = List.duplicate(1, length(window_dimensions))

    [_, selected] =
      Value.window_reduce(
        reduction,
        [value_init, index_init],
        [operand, indices],
        window_dimensions,
        window_strides,
        ones,
        ones,
        padding,
        [
          Typespec.tensor(operand_typespec.type, source_shape),
          Typespec.tensor(index_type, source_shape)
        ]
      )

    size = Nx.size(typespec.shape)
    window_count = Nx.size(source_shape)
    flat_typespec = Typespec.to_shape(typespec, {size})

    # A window made only of padding keeps index -1, which scatter drops
    Value.scatter(
      Value.broadcast_in_dim(init_value, [], flat_typespec),
      Value.reshape(selected, Typespec.tensor(index_type, {window_count, 1})),
      Value.reshape(source, Typespec.to_shape(typespec, {window_count})),
      :add,
      1,
      [],
      [0],
      [0],
      flat_typespec
    )
    |> Value.reshape(typespec)
  end

  # Like the select function of select_and_scatter, keeps the left element only
  # if it is strictly better. The indices make ties go to the last element.
  defp create_select_computation(%Function{} = function, type, index_type, variant) do
    value_typespec = Typespec.tensor(type, {})
    index_typespec = Typespec.tensor(index_type, {})
    pred_typespec = Typespec.tensor({:pred, 8}, {})

    {region, [lhs_value, lhs_index, rhs_value, rhs_index]} =
      Function.push_region(function, [
        value_typespec,
        index_typespec,
        value_typespec,
        index_typespec
      ])

    comparator =
      case variant do
        :max -> &Value.greater/3
        :min -> &Value.less/3
      end

    zero = Value.constant(function, [0], index_typespec)
    lhs_valid = Value.greater_equal(lhs_index, zero, pred_typespec)
    rhs_padding = Value.less(rhs_index, zero, pred_typespec)

    lhs_wins_tie =
      Value.bitwise_and(
        Value.equal(lhs_value, rhs_value, pred_typespec),
        Value.greater(lhs_index, rhs_index, pred_typespec),
        pred_typespec
      )

    lhs_better =
      Value.bitwise_or(
        comparator.(lhs_value, rhs_value, pred_typespec),
        lhs_wins_tie,
        pred_typespec
      )

    pick_lhs =
      Value.bitwise_and(
        lhs_valid,
        Value.bitwise_or(rhs_padding, lhs_better, pred_typespec),
        pred_typespec
      )

    Value.return(function, [
      Value.select(pick_lhs, lhs_value, rhs_value, value_typespec),
      Value.select(pick_lhs, lhs_index, rhs_index, index_typespec)
    ])

    Function.pop_region(function)
    region
  end

  defp argmin_or_max(builder, %Value{} = op, variant, type, opts) do
    tie_break = opts[:tie_break] || :low
    keep_axis = opts[:keep_axis] || false
    axis = opts[:axis]

    op_typespec = Value.get_typespec(op)

    {op, op_typespec} =
      if axis == nil and Nx.rank(op_typespec.shape) != 1 do
        # When no axis is given, we flatten the tensor and reduce over
        # the first axis
        typespec = Typespec.to_shape(op_typespec, {Nx.size(op_typespec.shape)})
        {Value.reshape(op, typespec), typespec}
      else
        {op, op_typespec}
      end

    axis = axis || 0

    init_value =
      case variant do
        :min -> max_number(builder, op_typespec.type)
        :max -> min_number(builder, op_typespec.type)
      end

    index_init_value = Value.constant(builder, [0], Typespec.tensor(type, {}))
    iota = iota(builder, axis, Typespec.to_type(op_typespec, type))
    reduction = create_min_max_computation(builder, op_typespec.type, type, variant, tie_break)

    shape = Tuple.delete_at(op_typespec.shape, axis)
    typespecs = [Typespec.tensor(op_typespec.type, shape), Typespec.tensor(type, shape)]

    [_, result] =
      Value.reduce(reduction, [init_value, index_init_value], [op, iota], [axis], typespecs)

    if keep_axis do
      Value.reshape(result, Typespec.tensor(type, put_elem(op_typespec.shape, axis, 1)))
    else
      result
    end
  end

  defp create_min_max_computation(%Function{} = function, type, index_type, variant, tie_break) do
    arg_typespecs = [
      Typespec.tensor(type, {}),
      Typespec.tensor(index_type, {}),
      Typespec.tensor(type, {}),
      Typespec.tensor(index_type, {})
    ]

    {region, args} = Function.push_region(function, arg_typespecs)
    [lhs_value, lhs_index, rhs_value, rhs_index] = args

    pred_typespec = Typespec.tensor({:pred, 8}, {})
    value_typespec = Typespec.tensor(type, {})
    idx_typespec = Typespec.tensor(index_type, {})

    comparator =
      case variant do
        :min -> &Value.less/3
        :max -> &Value.greater/3
      end

    # Pick lhs if strictly before or if it is NaN
    pick_lhs_value =
      Value.bitwise_or(
        comparator.(lhs_value, rhs_value, pred_typespec),
        Value.is_nan(lhs_value, pred_typespec),
        pred_typespec
      )

    max = Value.select(pick_lhs_value, lhs_value, rhs_value, value_typespec)

    idx_comparator =
      case tie_break do
        :low -> &Value.less/3
        :high -> &Value.greater/3
      end

    # If lhs and rhs are equal (and not NaN), then pick index based on tie_break
    pick_lhs_idx =
      Value.bitwise_or(
        pick_lhs_value,
        Value.bitwise_and(
          Value.equal(lhs_value, rhs_value, pred_typespec),
          idx_comparator.(lhs_index, rhs_index, pred_typespec),
          pred_typespec
        ),
        pred_typespec
      )

    arg_max = Value.select(pick_lhs_idx, lhs_index, rhs_index, idx_typespec)

    Value.return(function, [max, arg_max])
    Function.pop_region(function)
    region
  end

  @doc """
  Returns a minimum value scalar operator for the given type.

  It will be negative infinity for floating point types.
  """
  def min_number(%Function{} = builder, type) do
    number =
      case type do
        {:pred, 8} ->
          0

        type ->
          type
          |> Nx.Constants.min(backend: Nx.BinaryBackend)
          |> Nx.to_number()
      end

    Value.constant(builder, [number], Typespec.tensor(type, {}))
  end

  @doc """
  Returns a maximum value scalar operator for the given type.

  Maximum values are defined in `Nx.Type.max_finite_binary/1`.
  """
  def max_number(builder, type) do
    number =
      case type do
        {:pred, 8} ->
          1

        type ->
          type
          |> Nx.Constants.max(backend: Nx.BinaryBackend)
          |> Nx.to_number()
      end

    Value.constant(builder, [number], Typespec.tensor(type, {}))
  end

  @doc """
  Sorts a tensor and returns the corresponding indices in the new positions.
  """
  def argsort(builder, %Value{} = operand, dimension, stable, comparator, iota_type) do
    typespec = Value.get_typespec(operand)
    iota_typespec = Typespec.to_type(typespec, iota_type)
    iota = iota(builder, dimension, iota_typespec)

    typespecs = [typespec, iota_typespec]
    [_, result] = Value.sort([operand, iota], comparator, dimension, stable, typespecs)

    result
  end
end
