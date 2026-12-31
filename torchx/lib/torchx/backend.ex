defmodule Torchx.Backend do
  @moduledoc """
  An opaque backend Nx backend with bindings to libtorch/Pytorch.

  Torchx behaviour that is different from BinaryBackend:

    1. Torchx emulates the u16/u32/u64 unsigned integers using signed integers.
       In practice this means u64 actually overflows at u32. When accessing the
       underlying tensor, you will get signed integers back.

        iex> t = Nx.Constants.max_finite({:u, 32})
        #Nx.Tensor<
          u32
          4294967295
        >
        iex> t |> Torchx.from_nx() |> Torchx.to_nx()
        #Nx.Tensor<
          s64
          4294967295
        >

    2. Torchx rounds half-to-even, while Elixir rounds half-away-from-zero.
       So in Elixir `round(0.5) == 1.0` while in Torchx `round(0.5) == 0.0`.

    3. `Nx.as_type/2` converts non-finite values such as infinity becomes the
       maximum value for a type, negative infinity becomes the minimum value,
       and nan becomes zero. `Torchx` behaviour is type dependent with no clear
       rule across types.

  Backend-specific behaviour, options, and limitations are documented in the
  [Backend documentation](backend_documentation.html) guides — see the
  [backend documentation convention](https://hexdocs.pm/nx/backend_documentation-convention.html)
  in the Nx package.

  ## Options

    * `:device` - Defaults to `Torchx.default_device/0`. An atom representing the
      device for the allocation of a given tensor. Valid values can be seen at the
      main `Torchx` docs.
  """

  @behaviour Nx.Backend
  defstruct [:ref]

  require Application
  alias Nx.Tensor, as: T
  alias Torchx.Backend, as: TB

  @impl true
  def init(opts) do
    Keyword.validate!(opts, [:device])
  end

  ## Block (native paths + MPS fallbacks)

  @impl true
  def block(%block_name{} = struct, output, args, fun) do
    # For MPS device, some linear algebra operations are not supported.
    # Delegate to default implementation which will fall back to elementary Nx operations.
    mps_unsupported = [
      Nx.Block.LinAlg.LU,
      Nx.Block.LinAlg.Eigh,
      Nx.Block.LinAlg.Solve,
      Nx.Block.LinAlg.Determinant,
      Nx.Block.LinAlg.Cholesky
    ]

    device =
      case args do
        [%T{data: %TB{ref: {device, _}}} | _] -> device
        _ -> :cpu
      end

    if device == :mps and block_name in mps_unsupported do
      apply(fun, [struct | args])
    else
      case {block_name, args} do
        {Nx.Block.LinAlg.QR, [t]} ->
          qr_impl(t, mode: struct.mode, eps: struct.eps)

        {Nx.Block.LinAlg.LU, [t]} ->
          lu_impl(t)

        {Nx.Block.LinAlg.Eigh, [t]} ->
          eigh_impl(t, max_iter: struct.max_iter, eps: struct.eps)

        {Nx.Block.LinAlg.Solve, [a, b]} ->
          solve_impl(a, b)

        {Nx.Block.LinAlg.Cholesky, [t]} ->
          cholesky_impl(t)

        {Nx.Block.LinAlg.SVD, [t]} ->
          svd_impl(t, max_iter: struct.max_iter, full_matrices?: struct.full_matrices?)

        {Nx.Block.LinAlg.Determinant, [t]} ->
          determinant_impl(t)

        {Nx.Block.TakeAlongAxis, [tensor, indices]} ->
          take_along_axis_gather(output, tensor, indices, axis: struct.axis)

        {Nx.Block.RFFT, [t]} ->
          rfft_torchx(output, t, struct.length, struct.axis)

        {Nx.Block.IRFFT, [t]} ->
          irfft_torchx(output, t, struct.length, struct.axis)

        {Nx.Block.FFT2, [t]} ->
          fft2_torchx(output, t, struct.lengths, struct.axes)

        {Nx.Block.IFFT2, [t]} ->
          ifft2_torchx(output, t, struct.lengths, struct.axes)

        {Nx.Block.LogicalNot, [t]} ->
          logical_not_impl(output, t)

        {Nx.Block.TopK, [t]} ->
          top_k_impl(output, t, struct.k)

        {Nx.Block.AllClose, [a, b]} ->
          if Nx.Type.integer?(a.type) and Nx.Type.integer?(b.type) do
            integer_all_close_impl(a, b, struct, fun)
          else
            all_close_impl(output, a, b, struct)
          end

        {Nx.Block.CumulativeSum, [t]} ->
          cumulative_block_impl(output, t, struct, &Torchx.cumulative_sum/2)

        {Nx.Block.CumulativeProduct, [t]} ->
          cumulative_block_impl(output, t, struct, &Torchx.cumulative_product/2)

        {Nx.Block.CumulativeMin, [t]} ->
          cumulative_block_impl(output, t, struct, &Torchx.cumulative_min/2)

        {Nx.Block.CumulativeMax, [t]} ->
          cumulative_block_impl(output, t, struct, &Torchx.cumulative_max/2)

        _ ->
          apply(fun, [struct | args])
      end
    end
  end

  ## Creation

  def constant(
        %T{shape: shape, names: names, type: type},
        scalar,
        backend_options
      )
      when scalar in [:infinity, :neg_infinity, :nan] do
    t = apply(Nx.Constants, scalar, [type, [backend: {TB, backend_options}]])

    Nx.broadcast(t, shape, names: names)
  end

  @impl true
  def constant(%T{shape: {}, type: type} = out, scalar, backend_options) do
    device = device_option(backend_options)

    scalar
    |> constant_serialize_scalar()
    |> Torchx.scalar_tensor(to_torch_type(type, device), device)
    |> to_nx(out)
  end

  def constant(%T{shape: shape, type: type} = out, scalar, backend_options) do
    device = device_option(backend_options)

    shape
    |> Torchx.full(
      constant_serialize_scalar(scalar),
      to_torch_type(type, device),
      device
    )
    |> to_nx(out)
  end

  defp constant_serialize_scalar(%Complex{re: real, im: imag}), do: {real, imag}
  defp constant_serialize_scalar(scalar), do: scalar

  @impl true
  def eye(%T{shape: shape, type: type} = out, backend_options) do
    rank = tuple_size(shape)
    m = elem(shape, rank - 2)
    n = elem(shape, rank - 1)
    device = device_option(backend_options)

    m
    |> Torchx.eye(n, to_torch_type(type, device), device)
    |> Torchx.broadcast_to(shape, false)
    |> to_nx(out)
  end

  @impl true
  def iota(%T{shape: {}, type: type} = out, nil, backend_options) do
    device = device_option(backend_options)

    Torchx.scalar_tensor(0.0, to_torch_type(type, device), device)
    |> to_nx(out)
  end

  def iota(%T{shape: shape, type: type} = out, nil, backend_options) do
    device = device_option(backend_options)

    Torchx.arange(
      0,
      Nx.size(shape),
      1,
      to_torch_type(type, device),
      device,
      shape
    )
    |> to_nx(out)
  end

  @impl true
  def iota(%T{shape: {n}, type: type} = out, 0, backend_options) do
    device = device_option(backend_options)
    Torchx.arange(0, n, 1, to_torch_type(type, device), device) |> to_nx(out)
  end

  def iota(%T{shape: shape, type: type} = out, axis, backend_options) do
    # gets the size of iota
    dim = elem(shape, axis)
    device = device_option(backend_options)

    # build the iota in one dimension
    aten = Torchx.arange(0, dim, 1, to_torch_type(type, device), device)

    # reshape the tensor above to be have shape where everything is 1, except for dim
    reshape = Tuple.duplicate(1, Nx.rank(shape)) |> put_elem(axis, dim)
    aten = Torchx.reshape(aten, reshape)

    # Now broadcast the tensor using the original shape
    Torchx.broadcast_to(aten, shape, false) |> to_nx(out)
  end

  ## Transfer

  @impl true
  def to_batched(%T{shape: shape} = out, %T{} = t, opts) do
    leftover = opts[:leftover]

    batch_size = elem(shape, 0)
    t_axis_0 = elem(t.shape, 0)

    remainder = rem(t_axis_0, batch_size)
    num_full_batches = div(t_axis_0, batch_size)

    num_batches =
      if leftover == :repeat and remainder != 0 do
        num_full_batches + 1
      else
        num_full_batches
      end

    to_batch =
      if remainder != 0 and leftover == :repeat do
        t_torchx = from_nx(t)

        slice = torchx_slice(t_torchx, t.shape, [0], [remainder], [1])

        Torchx.concatenate([t_torchx, slice], 0)
      else
        from_nx(t)
      end

    # torch::split returns a chunk with smaller size if the
    # tensor is not fully divisible by the batch_size.
    # We need to drop the last chunk in this case
    case Torchx.split(to_batch, batch_size) do
      batches when remainder != 0 ->
        batches |> Enum.take(num_batches) |> Stream.map(&to_nx(&1, out))

      batches ->
        Stream.map(batches, &to_nx(&1, out))
    end
  end

  @impl true
  def to_binary(tensor, limit) do
    {device, _} = from_nx(tensor)
    blob = Torchx.to_blob(from_nx(tensor), limit)

    case {tensor.type, device} do
      {{:u, 16}, _} ->
        for <<x::32-native <- blob>>, do: <<x::16-native>>, into: <<>>

      {{:u, 32}, _} ->
        for <<x::64-native <- blob>>, do: <<x::32-native>>, into: <<>>

      _ ->
        blob
    end
  end

  @impl true
  def backend_deallocate(%T{} = t) do
    Torchx.delete_tensor(from_nx(t))
  rescue
    ArgumentError -> :already_deallocated
  end

  @impl true
  def backend_transfer(tensor, backend, opts) do
    backend_copy(tensor, backend, opts)
  after
    backend_deallocate(tensor)
  end

  @impl true
  def backend_copy(tensor, Torchx.Backend, opts) do
    Torchx.to_device(from_nx(tensor), device_option(opts)) |> to_nx(tensor)
  end

  def backend_copy(%T{} = tensor, backend, opts) do
    blob = Torchx.to_blob(from_nx(tensor))
    backend.from_binary(tensor, blob, opts)
  end

  @impl true
  def from_binary(%T{type: type, shape: shape} = out, binary, backend_options) do
    device = device_option(backend_options)
    torch_type = to_torch_type(type, device)

    binary
    |> maybe_pad_binary(type)
    |> Torchx.from_blob(
      shape,
      torch_type,
      device
    )
    |> to_nx(out)
  end

  @impl true
  def to_pointer(%T{data: %TB{ref: {device, _} = ref}}, opts \\ []) do
    opts = Keyword.validate!(opts, mode: :local, permissions: 0o400)
    permissions = opts[:permissions]

    unless is_integer(permissions) and permissions >= 0 and permissions <= 0o7777 do
      raise ArgumentError,
            ":permissions must be an integer in the range 0..0o7777 " <>
              "(typically an octal literal like 0o400), got: #{inspect(permissions)}"
    end

    mode =
      case {opts[:mode], device_kind(device)} do
        {:local, :cpu} ->
          :local

        {:local, :cuda} ->
          :local

        {:local, :mps} ->
          :local

        {:ipc, :cpu} ->
          :host_ipc

        {:ipc, :cuda} ->
          :cuda_ipc

        {mode, name} when mode in [:local, :ipc] ->
          raise ArgumentError, "Nx.to_pointer/2 is not supported for the #{name} device yet."

        {mode, _} ->
          raise ArgumentError, "expected one of :local, :ipc, got: #{inspect(mode)}"
      end

    case Torchx.to_pointer(ref, mode, permissions) do
      {:local, address, data_size} ->
        %Nx.Pointer{kind: :local, address: address, data_size: data_size}

      {:host_ipc, handle, data_size} ->
        %Nx.Pointer{kind: :ipc, handle: handle, data_size: data_size}

      {:cuda_ipc, handle, data_size} ->
        %Nx.Pointer{
          kind: :ipc,
          handle: handle,
          address: cuda_device_index(device),
          data_size: data_size
        }
    end
  end

  @impl true
  def from_pointer(%Nx.Pointer{} = pointer, type, dims, backend_opts, opts) do
    backend_opts = Keyword.validate!(backend_opts, [:device])
    opts = Keyword.validate!(opts, [:names])

    template = Nx.template(dims, type, names: opts[:names])
    device = device_option(backend_opts)
    torch_type = to_torch_type(type, device)
    expected_size = torch_byte_size(torch_type, dims)

    {mode, handle} =
      case {pointer, device_kind(device)} do
        {%Nx.Pointer{data_size: size}, _} when size != expected_size ->
          raise ArgumentError,
                "invalid pointer data_size for shape, expected: #{expected_size}, got: #{size}"

        {%Nx.Pointer{kind: :local, address: address}, kind}
        when kind in [:cpu, :cuda, :mps] and is_integer(address) and address > 0 ->
          {:local, address}

        {%Nx.Pointer{kind: :local}, kind} when kind in [:cpu, :cuda, :mps] ->
          raise ArgumentError, "local Nx.Pointer requires a positive :address"

        {%Nx.Pointer{kind: :ipc, handle: handle}, :cpu} when is_binary(handle) ->
          {:host_ipc, handle}

        {%Nx.Pointer{kind: :ipc, handle: handle}, :cuda} when is_binary(handle) ->
          {:cuda_ipc, handle}

        {%Nx.Pointer{kind: kind}, name} when kind in [:local, :ipc] ->
          raise ArgumentError, "Nx.from_pointer/5 is not supported for the #{name} device yet."
      end

    Torchx.from_pointer(mode, handle, dims, torch_type, device)
    |> to_nx(template)
  end

  defp maybe_pad_binary(bin, {:u, size}) when size in [16, 32] do
    double_size = size * 2
    for <<x::native-size(^size) <- bin>>, into: <<>>, do: <<x::native-size(double_size)>>
  end

  defp maybe_pad_binary(bin, {:u, size}) when size in [2, 4] do
    for <<x::native-size(^size) <- bin>>, into: <<>>, do: <<x::native-8>>
  end

  defp maybe_pad_binary(bin, {:s, size}) when size in [2, 4] do
    for <<x::native-signed-size(^size) <- bin>>, into: <<>>, do: <<x::native-signed-8>>
  end

  defp maybe_pad_binary(bin, _), do: bin

  ## Shape

  @impl true
  def reshape(%T{shape: shape} = out, %T{} = t),
    do: Torchx.reshape(from_nx(t), shape, t.donatable?) |> to_nx(out)

  @impl true
  def as_type(%T{type: type} = out, %T{} = t) do
    t_tx = from_nx(t)
    device = device_from_ref(t_tx)
    target_torch_type = to_torch_type(type, device)

    t_tx
    |> Torchx.to_type(target_torch_type, t.donatable?)
    |> bitmask(type)
    |> to_nx(out)
  end

  @impl true
  def squeeze(out, %T{} = t, axes) do
    # sort the axes desc so we don't have to decrease the axis numbers after each squeeze
    # Only the first squeeze reads the input. The rest read the previous result.
    {result, _donate} =
      for axis <- Enum.sort(axes, :desc), reduce: {from_nx(t), t.donatable?} do
        {t_tx, donate} ->
          {Torchx.squeeze(t_tx, axis, donate), true}
      end

    to_nx(result, out)
  end

  @impl true
  def broadcast(out, %T{} = t, shape, axes) do
    t
    |> maybe_reshape(shape, axes)
    |> from_nx()
    |> Torchx.broadcast_to(shape, nil, t.donatable?)
    |> to_nx(out)
  end

  defp maybe_reshape(%T{shape: {}} = t, target_shape, _axes) do
    shape = 1 |> List.duplicate(tuple_size(target_shape)) |> List.to_tuple()
    Nx.reshape(t, shape)
  end

  defp maybe_reshape(%T{shape: shape} = t, target_shape, axes) do
    base_broadcast_shape = 1 |> List.duplicate(tuple_size(target_shape)) |> List.to_tuple()

    new_shape =
      shape
      |> Tuple.to_list()
      |> Enum.zip(axes)
      |> Enum.reduce(base_broadcast_shape, fn {dim_size, target_axis}, shape_acc ->
        shape_acc
        |> Tuple.delete_at(target_axis)
        |> Tuple.insert_at(target_axis, dim_size)
      end)

    Nx.reshape(t, new_shape)
  end

  @impl true
  def transpose(out, %T{} = t, axes) do
    Torchx.permute(from_nx(t), axes, t.donatable?) |> to_nx(out)
  end

  @impl true
  def slice(
        out,
        %T{shape: input_shape} = t,
        start_indices,
        lengths,
        strides
      ) do
    t
    |> from_nx()
    |> torchx_slice(input_shape, start_indices, lengths, strides, t.donatable?)
    |> to_nx(out)
  end

  defp torchx_slice(t, input_shape, start_indices, lengths, strides, donate \\ false) do
    starts =
      start_indices
      |> Enum.zip(lengths)
      |> Enum.with_index(fn {start, len}, axis ->
        min(max(to_number(start), 0), elem(input_shape, axis) - len)
      end)

    Torchx.slice(t, starts, lengths, strides, donate)
  end

  @impl true
  def put_slice(out, input, start_indices_unbounded, slice) do
    input_tx = from_nx(input)

    slice_shape_list = Tuple.to_list(slice.shape)

    zip_indices_input = [Tuple.to_list(input.shape), start_indices_unbounded, slice_shape_list]

    start_indices =
      Enum.zip_with(zip_indices_input, fn [dim_size, idx, len] ->
        idx = Nx.to_number(idx)
        min(max(idx, 0), dim_size - len)
      end)

    input_tx_typed =
      input_tx
      |> Torchx.to_type(to_torch_type(out.type, device_from_ref(input_tx)), input.donatable?)

    slice_tx =
      slice
      |> from_nx()
      |> Torchx.to_type(to_torch_type(out.type, device_from_ref(input_tx)), slice.donatable?)

    # A cast to another type is a new tensor that nothing else reads.
    donate? = input.donatable? or input.type != out.type

    input_tx_typed
    |> Torchx.put(start_indices, slice_tx, donate?)
    |> to_nx(out)
  end

  @impl true
  def concatenate(out, tensors, axis) do
    tensors
    |> Enum.map(&from_nx/1)
    |> Torchx.concatenate(axis)
    |> to_nx(out)
  end

  @impl true
  def stack(out, tensors, axis) do
    reshape = put_elem(out.shape, axis, 1)

    tensors
    |> Enum.map(&(&1 |> from_nx() |> Torchx.reshape(reshape)))
    |> Torchx.concatenate(axis)
    |> to_nx(out)
  end

  @impl true
  def gather(out, tensor, indices, opts) do
    tensor_axes = Nx.axes(tensor)
    axes = opts[:axes]

    tensor =
      if is_nil(axes) or List.starts_with?(tensor_axes, axes) do
        tensor
      else
        Nx.transpose(tensor, axes: axes ++ (tensor_axes -- axes))
      end

    {tensor_tx, indices_tx} = indices_from_nx(tensor, indices)

    tensor_tx
    |> Torchx.index(indices_tx)
    |> Torchx.reshape(out.shape)
    |> to_nx(out)
  end

  defp indices_from_nx(tensor, indices) do
    {device, _} = tensor_tx = from_nx(tensor)
    shape = tensor.shape

    indices_rank = tuple_size(indices.shape)
    transpose_axes = [indices_rank - 1 | Enum.to_list(0..(indices_rank - 2)//1)]
    indices = Nx.transpose(indices, axes: transpose_axes)

    n = elem(indices.shape, 0)
    zero = Torchx.scalar_tensor(0, :long, device)

    indices_tx =
      Enum.map(0..(n - 1), fn i ->
        limit = Torchx.scalar_tensor(elem(shape, i) - 1, :long, device)
        indices[i] |> from_nx() |> Torchx.clip(zero, limit)
      end)

    {tensor_tx, indices_tx}
  end

  @impl true
  def indexed_add(out, tensor, indices, updates, opts) do
    indexed(out, tensor, indices, updates, opts, true)
  end

  @impl true
  def indexed_put(out, tensor, indices, updates, opts) do
    indexed(out, tensor, indices, updates, opts, false)
  end

  defp indexed(out, tensor, indices, updates, [axes: axes], accumulate?) do
    tensor_axes = Nx.axes(tensor)

    {permutation_fn, inverse_permutation_fn} =
      if axes != tensor_axes do
        permutation = axes ++ (tensor_axes -- axes)

        inverse_permutation =
          permutation
          |> Enum.with_index()
          |> Enum.sort_by(fn {x, _} -> x end)
          |> Enum.map(fn {_, i} -> i end)

        {
          &Nx.transpose(&1, axes: permutation),
          &Torchx.permute(&1, inverse_permutation, true)
        }
      else
        {& &1, & &1}
      end

    tensor_transposed = permutation_fn.(tensor)

    {tensor_tx, indices_tx} = indices_from_nx(tensor_transposed, indices)

    updates_tx =
      updates
      |> from_nx()
      |> then(fn result_tx ->
        Torchx.to_type(
          result_tx,
          to_torch_type(out.type, device_from_ref(result_tx)),
          updates.donatable?
        )
      end)

    # The tensor is permuted as a view of the input, so a donated input stays
    # donated. A cast to another type is a new tensor that nothing else reads.
    donate? = tensor.donatable? or tensor.type != out.type

    tensor_tx
    |> then(fn result_tx ->
      Torchx.to_type(
        result_tx,
        to_torch_type(out.type, device_from_ref(result_tx)),
        tensor.donatable?
      )
    end)
    |> Torchx.index_put(indices_tx, updates_tx, accumulate?, donate?)
    |> then(inverse_permutation_fn)
    |> to_nx(out)
  end

  defp take_along_axis_gather(out, tensor, idx, opts) do
    idx_tx = idx |> from_nx() |> Torchx.to_type(:long)

    tensor
    |> from_nx()
    |> Torchx.gather(idx_tx, opts[:axis])
    |> to_nx(out)
  end

  @impl true
  def argsort(out, tensor, opts), do: argsort_impl(out, tensor, opts)

  defp argsort_impl(out, tensor, opts) do
    axis = opts[:axis]
    is_descending = opts[:direction] == :desc
    stable = opts[:stable] == true

    tensor
    |> from_nx()
    |> Torchx.argsort(stable, axis, is_descending)
    |> then(fn result_tx ->
      Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
    end)
    |> to_nx(out)
  end

  defp top_k_impl({out_values, out_indices}, tensor, k) do
    {values, indices} =
      tensor
      |> from_nx()
      |> Torchx.top_k(k)

    {device, _} = indices

    indices = Torchx.to_type(indices, to_torch_type(out_indices.type, device))

    {to_nx(values, out_values), to_nx(indices, out_indices)}
  end

  @impl true
  def reverse(out, tensor, axes), do: reverse_impl(out, tensor, axes)

  defp reverse_impl(out, tensor, axes) do
    tensor
    |> from_nx()
    |> Torchx.flip(axes)
    |> to_nx(out)
  end

  ## Aggregators

  @impl true
  def sum(%T{} = out, %T{} = t, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    t
    |> from_nx()
    |> Torchx.sum(axes, keep_axes)
    |> then(fn result_tx ->
      Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
    end)
    |> to_nx(out)
  end

  @impl true
  def product(%T{} = out, %T{} = t, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    result =
      if axes == [] do
        aggregate_whole_tensor(t, &Torchx.product/1)
      else
        aggregate_over_axes(t, axes, keep_axes, &Torchx.product/3)
      end

    result
    |> then(fn result_tx ->
      Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
    end)
    |> to_nx(out)
  end

  @impl true
  def any(%T{} = out, %T{} = t, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    result =
      if axes == [] do
        aggregate_whole_tensor(t, &Torchx.any/1)
      else
        aggregate_over_axes(t, axes, keep_axes, &Torchx.any/3)
      end

    to_nx(result, out)
  end

  @impl true
  def all(%T{} = out, %T{} = t, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    result =
      if axes == [] do
        aggregate_whole_tensor(t, &Torchx.all/1)
      else
        aggregate_over_axes(t, axes, keep_axes, &Torchx.all/3)
      end

    to_nx(result, out)
  end

  defp all_close_impl(%T{} = out, %T{} = a, %T{} = b, %Nx.Block.AllClose{} = struct) do
    equal_nan = struct.equal_nan
    rtol = struct.rtol
    atol = struct.atol

    # Torch raises a cryptic error if the types are different,
    # so we need to upcast the tensors to the merged type
    {device, _} = a_tx = from_nx(a)

    type = a.type |> Nx.Type.merge(b.type) |> to_torch_type(device)
    a_tx = Torchx.to_type(a_tx, type)
    b_tx = b |> from_nx() |> Torchx.to_type(type)

    a_tx
    |> Torchx.all_close(b_tx, rtol, atol, !!equal_nan)
    |> to_nx(out)
  end

  # torch::allclose compares integers in f32, so run the default function, which uses f64.
  defp integer_all_close_impl(a, b, struct, fun) do
    {device, _} = from_nx(a)

    if device == :mps do
      # MPS does not support f64.
      a = backend_copy(a, __MODULE__, device: :cpu)
      b = backend_copy(b, __MODULE__, device: :cpu)
      result = integer_all_close_impl(a, b, struct, fun)
      backend_copy(result, __MODULE__, device: :mps)
    else
      # Number literals in the default function are created on the default backend.
      Nx.with_default_backend({__MODULE__, device: device}, fn -> fun.(struct, a, b) end)
    end
  end

  defp aggregate_whole_tensor(t, fun) when is_function(fun, 1) do
    t
    |> from_nx()
    |> then(fun)
  end

  defp aggregate_over_axes(t, axes, keep_axes, fun) when is_function(fun, 3) do
    t_tx =
      case t do
        {_, _} -> t
        _ -> from_nx(t)
      end

    {_, result_tx} =
      for _ <- 1..length(axes), reduce: {axes, t_tx} do
        {[], t_tx} ->
          {[], t_tx}

        {[axis | axes], t_tx} ->
          # We need to offset all subsequent axes if keep_axes == false.
          # If keep_axes == true, we can use the same axis numbers as the
          # incoming tensor.
          axes =
            if keep_axes do
              axes
            else
              for x <- axes do
                if x > axis, do: x - 1, else: x
              end
            end

          {axes, fun.(t_tx, axis, keep_axes)}
      end

    result_tx
  end

  defp determinant_impl(tensor) do
    tensor =
      if Nx.Type.integer?(tensor.type) do
        Nx.as_type(tensor, {:f, 32})
      else
        tensor
      end

    tensor
    |> from_nx()
    |> Torchx.determinant()
    |> create_tensor()
  end

  @impl true
  def argmax(%T{} = out, %T{} = t, opts) do
    argminmax(:argmax, out, t, opts)
  end

  @impl true
  def argmin(out, t, opts) do
    argminmax(:argmin, out, t, opts)
  end

  defp argminmax(fun, %T{} = out, %T{} = t, opts) do
    tie_break = opts[:tie_break] || :low
    axis = opts[:axis]
    keep_axis = opts[:keep_axis] || false

    t_tx = from_nx(t)

    if tie_break == :low do
      apply(Torchx, fun, [t_tx, axis || -1, keep_axis])
      |> then(fn result_tx ->
        Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
      end)
      |> to_nx(out)
    else
      {t_tx, axis, axis_size, keep_axis} =
        if is_nil(axis) do
          size = Nx.size(t)
          {Torchx.reshape(t_tx, {size}), 0, size, false}
        else
          {t_tx, axis, elem(t.shape, axis), keep_axis}
        end

      device = device_from_ref(t_tx)

      scalar =
        Torchx.scalar_tensor(axis_size - 1, to_torch_type(out.type, device), device)

      flipped = Torchx.flip(t_tx, [axis])

      result = apply(Torchx, fun, [flipped, axis, keep_axis])

      scalar
      |> Torchx.subtract(result)
      |> then(fn result_tx ->
        Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
      end)
      |> to_nx(out)
    end
  end

  defp cumulative_block_impl(%T{} = out, %T{} = t, struct, torch_fun)
       when is_function(torch_fun, 2) do
    cumulative_op(out, t, [axis: struct.axis, reverse: struct.reverse], torch_fun)
  end

  defp cumulative_op(out, t, opts, fun) when is_function(fun, 2) do
    axis = opts[:axis]
    reverse = opts[:reverse]

    t_tx =
      if reverse do
        t
        |> from_nx()
        |> Torchx.flip([axis])
      else
        from_nx(t)
      end

    result = apply(fun, [t_tx, axis])

    if reverse do
      result
      |> Torchx.flip([axis])
      |> then(fn result_tx ->
        Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
      end)
      |> to_nx(out)
    else
      result
      |> then(fn result_tx ->
        Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
      end)
      |> to_nx(out)
    end
  end

  ## Ops

  @impl true
  def atan2(%{type: {:c, _}}, _l, _r) do
    raise ArithmeticError, "Torchx does not support complex values for atan2"
  end

  # The first operand holds the result of a binary op that reuses a buffer, so
  # commutative ops swap their operands when only the second one is donatable.
  @commutative_ops [:add, :multiply, :min, :max]

  defp donated_operand(op, left_tx, right_tx, %T{donatable?: false}, %T{donatable?: true})
       when op in @commutative_ops,
       do: {right_tx, left_tx, true}

  defp donated_operand(_op, left_tx, right_tx, left, _right),
    do: {left_tx, right_tx, left.donatable?}

  ops = [:add, :subtract, :multiply, :pow, :left_shift]

  for op <- ops do
    @impl true
    def unquote(op)(out, l, r) do
      {left, right} = maybe_upcast(l, r)
      {left_tx, right_tx} = maybe_broadcast_bin_args(out.shape, left, right)
      {left_tx, right_tx, donate} = donated_operand(unquote(op), left_tx, right_tx, left, right)
      result = Torchx.unquote(op)(left_tx, right_tx, donate)

      result
      |> bitmask(out.type)
      |> then(fn result_tx ->
        Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)), true)
      end)
      |> to_nx(out)
    end
  end

  defp bitmask({device, _} = tensor, {:u, 16}),
    do: Torchx.bitwise_and(tensor, Torchx.scalar_tensor(0xFFFF, :int, device), true)

  defp bitmask({device, _} = tensor, {:u, 32}),
    do: Torchx.bitwise_and(tensor, Torchx.scalar_tensor(0xFFFF_FFFF, :long, device), true)

  defp bitmask(tensor, {_, _}),
    do: tensor

  # Only ops whose result has the type of their input can reuse its buffer.
  for op <- [:min, :max, :divide, :quotient, :atan2, :right_shift] do
    defp torchx_binary(unquote(op), left_tx, right_tx, donate),
      do: Torchx.unquote(op)(left_tx, right_tx, donate)
  end

  for op <-
        [:logical_and, :logical_or, :logical_xor] ++
          [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal] do
    defp torchx_binary(unquote(op), left_tx, right_tx, _donate),
      do: Torchx.unquote(op)(left_tx, right_tx)
  end

  ops =
    [:min, :max, :divide, :quotient, :atan2] ++
      [:right_shift, :logical_and, :logical_or, :logical_xor] ++
      [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal]

  for op <- ops do
    @impl true
    def unquote(op)(out, l, r) do
      {left, right} = maybe_upcast(l, r)
      {left_tx, right_tx} = maybe_broadcast_bin_args(out.shape, left, right)

      {left_tx, right_tx, donate} = donated_operand(unquote(op), left_tx, right_tx, left, right)
      result_tx = torchx_binary(unquote(op), left_tx, right_tx, donate)
      device = device_from_ref(result_tx)

      result_tx
      |> Torchx.to_type(to_torch_type(out.type, device), true)
      |> to_nx(out)
    end
  end

  @impl true
  def remainder(out, l, r) do
    {left, right} = maybe_upcast(l, r)
    {left_tx, right_tx} = maybe_broadcast_bin_args(out.shape, left, right)

    {device, _} = left_tx

    result =
      case {l.type, r.type, out.type} do
        {_, _, {:u, 64}} ->
          unsigned_remainder(left_tx, right_tx, device)

        {{:u, 64}, {:s, _}, _} ->
          unsigned_remainder(left_tx, magnitude(right_tx, device), device)

        _ ->
          Torchx.fmod(left_tx, right_tx)
      end

    result
    |> Torchx.to_type(to_torch_type(out.type, device))
    |> to_nx(out)
  end

  # The minimum s64 already encodes its unsigned magnitude and cannot be
  # negated safely.
  defp magnitude(tensor, device) do
    zero = Torchx.scalar_tensor(0, :long, device)
    min = Torchx.scalar_tensor(-0x8000_0000_0000_0000, :long, device)
    is_min = Torchx.equal(tensor, min)
    safe = Torchx.where(is_min, zero, tensor)

    # Torchx.abs rounds large s64 values on MPS with LibTorch 2.8.
    safe
    |> Torchx.less(zero)
    |> Torchx.where(Torchx.subtract(zero, safe), tensor)
  end

  defp unsigned_remainder(dividend, divisor, device) do
    zero = Torchx.scalar_tensor(0, :long, device)
    one = Torchx.scalar_tensor(1, :long, device)
    mask = Torchx.scalar_tensor(0x7FFF_FFFF_FFFF_FFFF, :long, device)

    # A divisor with the high bit set fits at most once. Compare the low
    # bits when both operands have the high bit set.
    large = Torchx.less(divisor, zero)
    low = Torchx.bitwise_and(dividend, mask)
    difference = Torchx.subtract(low, Torchx.bitwise_and(divisor, mask))
    fits = Torchx.logical_and(Torchx.less(dividend, zero), Torchx.greater_equal(difference, zero))
    large_result = Torchx.where(fits, difference, dividend)

    # Reduce half the unsigned dividend, then restore the last bit.
    # Subtract the divisor before doubling the remainder to stay in s64.
    divisor = Torchx.where(large, one, divisor)
    half = Torchx.bitwise_and(Torchx.right_shift(dividend, one), mask)
    rest = Torchx.fmod(half, divisor)
    delta = Torchx.subtract(rest, Torchx.subtract(divisor, rest))
    delta = Torchx.add(delta, Torchx.bitwise_and(dividend, one))
    small_result = Torchx.add(delta, Torchx.where(Torchx.less(delta, zero), divisor, zero))

    Torchx.where(large, large_result, small_result)
  end

  defp maybe_upcast(%T{type: t} = left, %T{type: t} = right),
    do: {left, right}

  defp maybe_upcast(left, right) do
    type = Nx.Type.merge(left.type, right.type)
    {Nx.as_type(left, type), Nx.as_type(right, type)}
  end

  # false keeps a view of the input. The op allocates its own result.
  defp maybe_broadcast_bin_args(out_shape, l, r) do
    {broadcast_bin_arg(out_shape, l), broadcast_bin_arg(out_shape, r)}
  end

  defp broadcast_bin_arg(out_shape, %T{shape: out_shape} = t), do: from_nx(t)

  defp broadcast_bin_arg(out_shape, %T{} = t),
    do: t |> from_nx() |> Torchx.broadcast_to(out_shape, false, t.donatable?)

  for op <- [:bitwise_and, :bitwise_or, :bitwise_xor] do
    @impl true
    def unquote(op)(out, l, r) do
      {left, right} = maybe_upcast(l, r)

      %T{type: {_, size_left}} = left
      %T{type: {_, size_right}} = right

      if size_left >= size_right do
        Torchx.unquote(op)(from_nx(left), from_nx(right), left.donatable?)
      else
        Torchx.unquote(op)(from_nx(right), from_nx(left), right.donatable?)
      end
      |> to_nx(out)
    end
  end

  @impl true
  def expm1(%{type: {:c, _}}, _t) do
    raise ArithmeticError, "Torchx does not support complex values for expm1"
  end

  @impl true
  def log1p(%{type: {:c, _}}, _t) do
    raise ArithmeticError, "Torchx does not support complex values for log1p"
  end

  @impl true
  def erf_inv(out, %{type: {:f, 16}} = tensor) do
    tensor
    |> from_nx()
    |> Torchx.to_type(:float)
    |> Torchx.erf_inv()
    |> Torchx.to_type(:half)
    |> to_nx(out)
  end

  unary_ops =
    [:exp, :expm1, :log, :log1p, :sigmoid, :cos, :sin, :tan, :cosh, :sinh] ++
      [:tanh, :acos, :asin, :atan, :acosh, :asinh, :atanh, :sqrt, :rsqrt] ++
      [:erf, :erfc, :erf_inv, :abs, :bitwise_not, :ceil, :floor, :negate, :round, :sign] ++
      [:cbrt, :is_nan, :is_infinity]

  for op <- unary_ops do
    @impl true
    if op in [:cbrt, :is_nan, :is_infinity] do
      def unquote(op)(out, tensor) do
        Torchx.unquote(op)(from_nx(tensor)) |> to_nx(out)
      end
    else
      def unquote(op)(out, tensor) do
        Torchx.unquote(op)(from_nx(tensor), tensor.donatable?) |> to_nx(out)
      end
    end
  end

  defp logical_not_impl(out, tensor) do
    Torchx.logical_not(from_nx(tensor)) |> to_nx(out)
  end

  @impl true
  def conjugate(out, tensor) do
    tensor
    |> from_nx()
    |> then(fn result_tx ->
      Torchx.to_type(
        result_tx,
        to_torch_type(out.type, device_from_ref(result_tx)),
        tensor.donatable?
      )
    end)
    |> Torchx.conjugate(true)
    |> to_nx(out)
  end

  @impl true
  def real(out, tensor) do
    get_complex_component(out, tensor, :real)
  end

  @impl true
  def imag(out, tensor) do
    get_complex_component(out, tensor, :imag)
  end

  defp get_complex_component(out, tensor, component) do
    tensor
    |> from_nx()
    |> get_complex_component_tx(tensor.shape, component, tensor.donatable?)
    |> to_nx(out)
  end

  defp get_complex_component_tx(tensor_tx, shape, component, donate \\ false)
       when component in [:real, :imag] do
    as_real = Torchx.view_as_real(tensor_tx, donate)

    as_real_shape = Torchx.shape(as_real)

    starts =
      if component == :real do
        List.duplicate(0, tuple_size(as_real_shape))
      else
        0
        |> List.duplicate(tuple_size(as_real_shape))
        |> List.replace_at(-1, 1)
      end

    lengths = as_real_shape |> Tuple.to_list() |> List.replace_at(-1, 1)
    strides = List.duplicate(1, tuple_size(as_real_shape))

    as_real
    |> torchx_slice(as_real_shape, starts, lengths, strides, true)
    |> Torchx.reshape(shape, true)
  end

  @impl true
  def fft(out, tensor, opts) do
    length = opts[:length]
    axis = opts[:axis]

    tensor
    |> from_nx()
    |> Torchx.fft(length, axis)
    |> to_nx(out)
  end

  @impl true
  def ifft(out, tensor, opts) do
    length = opts[:length]
    axis = opts[:axis]

    tensor
    |> from_nx()
    |> Torchx.ifft(length, axis)
    |> to_nx(out)
  end

  defp rfft_torchx(out, tensor, length, axis) do
    tensor
    |> from_nx()
    |> Torchx.rfft(length, axis)
    |> to_nx(out)
  end

  defp irfft_torchx(out, tensor, length, axis) do
    tensor
    |> from_nx()
    |> Torchx.irfft(length, axis)
    |> to_nx(out)
  end

  defp fft2_torchx(out, tensor, lengths, axes) do
    tensor
    |> from_nx()
    |> Torchx.fft2(lengths, axes)
    |> to_nx(out)
  end

  defp ifft2_torchx(out, tensor, lengths, axes) do
    tensor
    |> from_nx()
    |> Torchx.ifft2(lengths, axes)
    |> to_nx(out)
  end

  @impl true
  def dot(
        %T{type: out_type} = out,
        %T{type: left_type} = left,
        left_axes,
        left_batched_axes,
        %T{type: right_type} = right,
        right_axes,
        right_batched_axes
      ) do
    # since these lists aren't that big, we're probably fine
    # doing this but optimization is welcome
    left_axes = translate_to_inner_axes(left_axes, left_batched_axes)
    right_axes = translate_to_inner_axes(right_axes, right_batched_axes)

    left_tx = from_nx(left)
    right_tx = from_nx(right)

    Torchx.tensordot(
      to_typed_ref(left_tx, left_type, out_type),
      to_typed_ref(right_tx, right_type, out_type),
      left_axes,
      left_batched_axes,
      right_axes,
      right_batched_axes
    )
    |> to_nx(out)
  end

  defp translate_to_inner_axes(axes, []), do: axes
  # sort the batched_axes so we don't need to keep translating them as well
  defp translate_to_inner_axes(axes, batched_axes),
    do: do_translate_to_inner_axes(axes, Enum.sort(batched_axes, :desc))

  defp do_translate_to_inner_axes(axes, []), do: axes

  defp do_translate_to_inner_axes(axes, [batch_axis | batch_axes]) do
    axes
    |> Enum.map(fn axis -> if axis > batch_axis, do: axis - 1, else: axis end)
    |> translate_to_inner_axes(batch_axes)
  end

  defp cholesky_impl(t) do
    t
    |> from_nx()
    |> Torchx.cholesky()
    |> create_tensor()
  end

  defp eigh_impl(tensor, _opts) do
    tensor =
      if Nx.Type.integer?(tensor.type) do
        Nx.as_type(tensor, {:f, 32})
      else
        tensor
      end

    {q, r} =
      tensor
      |> from_nx()
      |> Torchx.eigh()

    {create_tensor(q), create_tensor(r)}
  end

  defp qr_impl(tensor, opts) do
    {device, _} = from_nx(tensor)

    if device == :mps do
      cpu_tensor = backend_copy(tensor, __MODULE__, device: :cpu)
      {q_cpu, r_cpu} = qr_impl(cpu_tensor, opts)

      {
        backend_copy(q_cpu, __MODULE__, device: :mps),
        backend_copy(r_cpu, __MODULE__, device: :mps)
      }
    else
      {q_tx, r_tx} =
        tensor
        |> from_nx()
        |> Torchx.qr(opts[:mode] == :reduced)

      {create_tensor(q_tx), create_tensor(r_tx)}
    end
  end

  defp create_tensor({_, _} = ref) do
    shape = Torchx.shape(ref)
    type = Torchx.scalar_type(ref) |> from_torch_type()

    %T{
      data: %TB{ref: ref},
      shape: shape,
      type: type,
      names: List.duplicate(nil, tuple_size(shape))
    }
  end

  defp svd_impl(tensor, opts) do
    tensor =
      if Nx.Type.integer?(tensor.type) do
        Nx.as_type(tensor, {:f, 32})
      else
        tensor
      end

    {device, _} = from_nx(tensor)

    if device == :mps do
      cpu_tensor = backend_copy(tensor, __MODULE__, device: :cpu)
      {u_cpu, s_cpu, vt_cpu} = svd_impl(cpu_tensor, opts)

      {
        backend_copy(u_cpu, __MODULE__, device: :mps),
        backend_copy(s_cpu, __MODULE__, device: :mps),
        backend_copy(vt_cpu, __MODULE__, device: :mps)
      }
    else
      {u_tx, s_tx, vt_tx} =
        tensor
        |> from_nx()
        |> Torchx.svd(opts[:full_matrices?] == true)

      {create_tensor(u_tx), create_tensor(s_tx), create_tensor(vt_tx)}
    end
  end

  defp lu_impl(tensor) do
    tensor =
      if Nx.Type.integer?(tensor.type) do
        Nx.as_type(tensor, {:f, 32})
      else
        tensor
      end

    {p_tx, l_tx, u_tx} =
      tensor
      |> from_nx()
      |> Torchx.lu()

    {create_tensor(p_tx), create_tensor(l_tx), create_tensor(u_tx)}
  end

  @impl true
  def pad(out, tensor, constant, input_config) do
    tensor_tx = tensor |> from_nx() |> to_typed_ref(tensor.type, out.type)
    constant_tx = constant |> from_nx() |> to_typed_ref(constant.type, out.type)

    # Handle empty padding config (no-op)
    if input_config == [] do
      to_nx(tensor_tx, out)
    else
      config =
        input_config
        |> Enum.map(fn {a, b, c} ->
          if c < 0 do
            raise ArgumentError, "{#{a}, #{b}, #{c}} padding is not supported"
          end

          [max(a, 0), max(b, 0)]
        end)
        |> Enum.reverse()
        |> List.flatten()

      tensor_tx
      |> pad_internal(input_config, constant_tx)
      |> slice_negative_padding(input_config)
      |> Torchx.pad(constant_tx, config)
      |> to_nx(out)
    end
  end

  defp pad_internal(t_tx, input_config, constant_tx \\ nil) do
    pad_sizes = Enum.map(input_config, &elem(&1, 2))

    if Enum.all?(pad_sizes, &(&1 == 0)) do
      t_tx
    else
      pads = Enum.reduce(pad_sizes, [], fn size, acc -> [0, size, 0, 0 | acc] end)

      shape = Torchx.shape(t_tx)
      rank = tuple_size(shape)
      shape_list = Tuple.to_list(shape)
      expanded_shape = shape_list |> Enum.flat_map(&[&1, 1]) |> List.to_tuple()

      shape_after_pad =
        shape_list
        |> Enum.zip_with(pad_sizes, fn size, pad -> size + pad * size end)
        |> List.to_tuple()

      final_sizes =
        Enum.zip_with(shape_list, pad_sizes, fn size, pad -> size + pad * (size - 1) end)

      t_tx
      |> Torchx.reshape(expanded_shape)
      |> pad_with_value(pads, constant_tx)
      |> Torchx.reshape(shape_after_pad)
      |> torchx_slice(
        shape_after_pad,
        List.duplicate(0, rank),
        final_sizes,
        List.duplicate(1, rank)
      )
    end
  end

  defp pad_with_value(t_tx, pads, nil), do: pad_zero(t_tx, pads)
  defp pad_with_value(t_tx, pads, constant_tx), do: Torchx.pad(t_tx, constant_tx, pads)

  defp pad_zero({device, _} = t_tx, pads) do
    pad_value = Torchx.scalar_tensor(0, Torchx.scalar_type(t_tx), device)
    Torchx.pad(t_tx, pad_value, pads)
  end

  defp slice_negative_padding(t_tx, input_config) do
    if Enum.any?(input_config, fn {pre, post, _} -> pre < 0 or post < 0 end) do
      shape = Torchx.shape(t_tx)

      {starts, lengths} =
        input_config
        |> Enum.with_index(fn {pre, post, _inner}, axis ->
          start =
            if pre < 0 do
              -pre
            else
              0
            end

          axis_size = elem(shape, axis)

          len =
            if post < 0 do
              axis_size + post - start
            else
              axis_size - start
            end

          {start, len}
        end)
        |> Enum.unzip()

      strides = List.duplicate(1, tuple_size(shape))
      torchx_slice(t_tx, shape, starts, lengths, strides)
    else
      t_tx
    end
  end

  @impl true
  def triangular_solve(out, a, b, opts) do
    {device, _} = from_nx(a)

    if device == :mps do
      a_cpu = backend_copy(a, Torchx.Backend, device: :cpu)
      b_cpu = backend_copy(b, Torchx.Backend, device: :cpu)
      res_cpu = triangular_solve_impl(out, a_cpu, b_cpu, opts)
      backend_transfer(res_cpu, Torchx.Backend, device: :mps)
    else
      triangular_solve_impl(out, a, b, opts)
    end
  end

  defp triangular_solve_impl(%T{} = out, %T{} = a, %T{} = b, opts) do
    transform = opts[:transform_a]
    upper = !opts[:lower]
    left_side = opts[:left_side]

    # We can support this eventually, but we'd need to
    # apply the same permutations BinaryBackend applies,
    # because this is not natively supported by libtorch
    unless left_side do
      raise ArgumentError, "left_side: false option not supported in Torchx"
    end

    batched_a_shape =
      case a.shape do
        {m, m} -> {1, m, m}
        shape -> shape
      end

    batched_b_shape =
      case b.shape do
        {n} -> {1, n, 1}
        {m, n} -> {1, m, n}
        shape -> shape
      end

    {device, _} = from_nx(a)
    out_type = to_torch_type(out.type, device)

    a_tx = a |> from_nx() |> Torchx.to_type(out_type) |> Torchx.reshape(batched_a_shape)
    b_tx = b |> from_nx() |> Torchx.reshape(batched_b_shape) |> Torchx.to_type(out_type)

    eps = singular_epsilon(out_type)

    a_tx
    |> Torchx.triangular_solve(b_tx, transform == :transpose, upper, eps)
    |> Torchx.reshape(out.shape)
    |> to_nx(out)
  end

  defp solve_impl(a, b) do
    {device, _} = from_nx(a)

    # Compute output type
    output_type =
      a.type
      |> Nx.Type.merge(b.type)
      |> Nx.Type.to_floating()

    # Compute output shape
    output_shape = Nx.Shape.solve(a.shape, b.shape)
    out = Nx.template(output_shape, output_type)

    a_tx = a |> from_nx |> Torchx.to_type(to_torch_type(output_type, device))
    b_tx = b |> from_nx |> Torchx.to_type(to_torch_type(output_type, device))

    check_singular_matrix(a_tx)

    a_tx
    |> Torchx.solve(b_tx)
    |> to_nx(out)
  end

  # Use appropriate epsilon for the precision level
  # f32 has ~7 decimal digits of precision, f64 has ~15
  # Use a more lenient epsilon to account for rounding in conversions
  # default to f32 precision for other types
  defp singular_epsilon(type) when type in [:double, :complex_double], do: 1.0e-14
  defp singular_epsilon(_torch_type), do: 1.0e-6

  defp check_singular_matrix(tensor) do
    {device, _} = tensor

    torch_type =
      tensor
      |> Torchx.scalar_type()
      |> from_torch_type()
      |> Nx.Type.to_real()
      |> to_torch_type(device)

    eps = Torchx.scalar_tensor(singular_epsilon(torch_type), torch_type, device)

    # We need to manually validate if the A tensor is singular
    # (i.e. the tensor has its determinant equal to 0)
    # Otherwise, an exception will be thrown by libtorch.
    #
    # a non-zero eps value is chosen so we can account for possible rounding errors
    # in the determinant calculation

    det = Torchx.determinant(tensor)
    abs_det = Torchx.abs(det)

    is_singular =
      abs_det
      |> Torchx.less_equal(eps)
      |> Torchx.all()
      |> Torchx.to_nx()
      |> Nx.to_number()
      |> Kernel.==(1)

    if is_singular do
      raise ArgumentError, "can't solve for singular matrix"
    end
  end

  @impl true
  def sort(%T{} = out, %T{} = t, opts) do
    axis = opts[:axis]
    descending = opts[:direction] == :desc
    stable = opts[:stable] == true

    t
    |> from_nx()
    |> Torchx.sort(stable, axis, descending)
    |> to_nx(out)
  end

  @impl true
  def select(out, pred, on_true, on_false) do
    on_true = Nx.as_type(on_true, Nx.type(out))
    on_false = Nx.as_type(on_false, Nx.type(out))
    on_true_torch = from_nx(on_true)
    on_false_torch = from_nx(on_false)

    # Use logical_not to convert any tensor to a boolean tensor
    # because of that, we have to swap true/false tensor
    pred
    |> from_nx()
    |> Torchx.logical_not()
    |> Torchx.where(on_false_torch, on_true_torch)
    |> to_nx(out)
  end

  @impl true
  def clip(%T{} = out, %T{} = t, %T{} = min, %T{} = max) do
    t
    |> Nx.as_type(out.type)
    |> from_nx()
    |> Torchx.clip(from_nx(min), from_nx(max))
    |> to_nx(out)
  end

  @impl true
  def reduce_max(out, tensor, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    tensor
    |> from_nx()
    |> Torchx.amax(axes, keep_axes)
    |> to_nx(out)
  end

  @impl true
  def reduce_min(out, tensor, opts) do
    axes = opts[:axes] || []
    keep_axes = opts[:keep_axes] || false

    tensor
    |> from_nx()
    |> Torchx.amin(axes, keep_axes)
    |> to_nx(out)
  end

  @impl true
  def conv(%T{type: type} = out, t, k, opts) do
    unsupported_option!(opts, :batch_group_size, 1)

    input_dilation = opts[:input_dilation]

    input_inner_pads = [{0, 0, 0}, {0, 0, 0}] ++ Enum.map(input_dilation, &{0, 0, &1 - 1})

    padding = opts[:padding]
    strides = opts[:strides]
    kernel_dilation = opts[:kernel_dilation]
    feature_groups = opts[:feature_group_size]

    permute = fn tensor, permutation ->
      if permutation != nil do
        Torchx.permute(tensor, permutation)
      else
        tensor
      end
    end

    input_permutation = opts[:input_permutation]
    kernel_permutation = opts[:kernel_permutation]

    output_permutation =
      case opts[:output_permutation] do
        nil ->
          nil

        l ->
          # The permutation that Nx.Shape expects is actually the reverse permutation
          # for the given input
          l |> Enum.with_index() |> Enum.sort() |> Enum.map(&elem(&1, 1))
      end

    pad_config = flatten_padding(padding)

    {device, _} = k_tx = from_nx(k)

    k_tx =
      k_tx
      |> Torchx.to_type(to_torch_type(type, device))
      |> permute.(kernel_permutation)

    t
    |> from_nx()
    |> permute.(input_permutation)
    |> pad_internal(input_inner_pads)
    |> pad_zero(pad_config)
    |> Torchx.to_type(to_torch_type(type, device))
    |> do_conv(k_tx, strides, kernel_dilation, feature_groups, type)
    |> permute.(output_permutation)
    |> to_nx(out)
  end

  defp do_conv(t_tx, k_tx, strides, kernel_dilation, feature_groups, {:c, _} = type) do
    # Torch doesn't support complex inputs,
    # so we rely on the fact that a convolution is basically
    # a sliding dot product. We can then decompose the dot product
    # of a complex-valued pair of tensors into dot products involving
    # their real and imaginary components.

    # For example, given a tensor v = [a1+b1i c1+d1i] and a
    # kernel k = [a2+b2i c2+d2i], we can expand the dot product into
    # (a1+b1i)(a2+b2i) + (c1+d1i)(c2+d2i)
    # = (a1a2 - b1b2) + (a1b2+a2b1)i + (c1c2 - d1d2) + (c1d2+c2d1)i
    # = (a1a2 + c1c2) - (b1b2 + d1d2) + i[(a1b2 + c1d2) + (a2b1  + c2d1)]
    # = ([a1 c1].[a2 c2] - [b1 d1].[b2 d2]) + i([a1 c1].[b2 d2] + [a2 c2].[b1 d1])
    # = (real(v).real(k) - imag(v).imag(k)) + i(real(v).imag(k) + imag(v).real(k))

    # With the result above, we can turn z = conv(t, k) where either t or k are complex
    # into:
    # real_part = conv(real(t), real(k)) - conv(imag(t), imag(k))
    # imag_part = conv(real(t), imag(k)) + conv(imag(t), real(k))
    # z = complex(real_part, imag_part)

    t_shape = Torchx.shape(t_tx)
    k_shape = Torchx.shape(k_tx)

    real_t = get_complex_component_tx(t_tx, t_shape, :real)
    imag_t = get_complex_component_tx(t_tx, t_shape, :imag)
    real_k = get_complex_component_tx(k_tx, k_shape, :real)
    imag_k = get_complex_component_tx(k_tx, k_shape, :imag)

    {device, _} = k_tx
    real_type = type |> Nx.Type.to_real() |> to_torch_type(device)

    real_part =
      Torchx.subtract(
        do_conv(real_t, real_k, strides, kernel_dilation, feature_groups, real_type),
        do_conv(imag_t, imag_k, strides, kernel_dilation, feature_groups, real_type)
      )

    {device, _} =
      imag_part =
      Torchx.add(
        do_conv(real_t, imag_k, strides, kernel_dilation, feature_groups, real_type),
        do_conv(imag_t, real_k, strides, kernel_dilation, feature_groups, real_type)
      )

    i = Torchx.scalar_tensor({0.0, 1.0}, :complex, device)

    imag_part
    |> Torchx.multiply(i)
    |> Torchx.add(real_part)
  end

  defp do_conv(t_tx, k_tx, strides, kernel_dilation, feature_groups, _type) do
    Torchx.conv(t_tx, k_tx, strides, [0], kernel_dilation, false, feature_groups)
  end

  @impl true
  def window_max(out, tensor, window_dims_tuple, opts) do
    {device, _} = from_nx(tensor)

    pad_constant =
      Nx.Constants.min(tensor.type, backend: {Torchx.Backend, device: device}) |> from_nx()

    window_op(
      out,
      tensor,
      window_dims_tuple,
      opts,
      pad_constant,
      &Torchx.amax(&1, &2, false)
    )
  end

  @impl true
  def window_min(out, tensor, window_dims_tuple, opts) do
    {device, _} = from_nx(tensor)

    pad_constant =
      Nx.Constants.max(tensor.type, backend: {Torchx.Backend, device: device}) |> from_nx()

    window_op(
      out,
      tensor,
      window_dims_tuple,
      opts,
      pad_constant,
      &Torchx.amin(&1, &2, false)
    )
  end

  @impl true
  def window_sum(out, tensor, window_dims_tuple, opts) do
    window_op(out, tensor, window_dims_tuple, opts, 0, &Torchx.sum(&1, &2, false))
  end

  @impl true
  def window_product(out, tensor, window_dims_tuple, opts) do
    window_op(out, tensor, window_dims_tuple, opts, 1, fn tensor, axes ->
      aggregate_over_axes(tensor, axes, false, &Torchx.product/3)
    end)
  end

  @impl true
  def window_scatter_min(out, tensor, source, init_value, window_dims_tuple, opts) do
    {device, _} = from_nx(tensor)

    # LibTorch stores u64 as signed, where the u64 maximum reads as -1
    worst_type = if tensor.type == {:u, 64}, do: {:s, 64}, else: tensor.type
    worst_value = Nx.Constants.max(worst_type, backend: {Torchx.Backend, device: device})

    window_scatter_function(
      &Nx.argmin(&1, axis: -1, tie_break: :high),
      worst_value,
      out,
      tensor,
      source,
      init_value,
      window_dims_tuple,
      opts
    )
  end

  @impl true
  def window_scatter_max(out, tensor, source, init_value, window_dims_tuple, opts) do
    {device, _} = from_nx(tensor)

    worst_value = Nx.Constants.min(tensor.type, backend: {Torchx.Backend, device: device})

    window_scatter_function(
      &Nx.argmax(&1, axis: -1, tie_break: :high),
      worst_value,
      out,
      tensor,
      source,
      init_value,
      window_dims_tuple,
      opts
    )
  end

  defp window_scatter_function(
         function,
         worst_value,
         out,
         tensor,
         source,
         init_value,
         window_dims_tuple,
         opts
       ) do
    unfold_flat = fn tensor, pad_constant, type ->
      {device, _} = t_tx = from_nx(tensor)
      window_dilations = List.duplicate(1, tuple_size(window_dims_tuple))

      unfolded =
        t_tx
        |> unfold_windows(
          opts[:padding],
          pad_constant,
          window_dims_tuple,
          opts[:strides],
          window_dilations,
          to_torch_type(type, device)
        )
        |> Torchx.to_nx()

      {to_keep, to_flatten} =
        unfolded
        |> Map.get(:shape)
        |> Tuple.to_list()
        |> Enum.split(-tuple_size(window_dims_tuple))

      flat_shape =
        to_keep
        |> List.to_tuple()
        |> then(&Tuple.insert_at(&1, tuple_size(&1), Enum.product(to_flatten)))

      Nx.reshape(unfolded, flat_shape)
    end

    {device, _} = from_nx(tensor)
    index_zero = Torchx.scalar_tensor(0, to_torch_type({:s, 64}, device), device)
    mask_zero = Torchx.scalar_tensor(0, to_torch_type({:u, 8}, device), device)

    in_bounds =
      1
      |> Nx.tensor(type: :u8, backend: {Torchx.Backend, device: device})
      |> Nx.broadcast(tensor.shape)
      |> unfold_flat.(mask_zero, {:u, 8})

    # Replace the padding after unfolding, because padding with a 64-bit extreme
    # loses the value on MPS
    value_zero = Torchx.scalar_tensor(0, to_torch_type(tensor.type, device), device)
    values = unfold_flat.(tensor, value_zero, tensor.type)
    arg_idx = in_bounds |> Nx.select(values, worst_value) |> then(function)

    # The padding can only win when it ties with every element in bounds.
    # Pick the last of those instead.
    selected_in_bounds =
      in_bounds
      |> Nx.take_along_axis(Nx.new_axis(arg_idx, -1), axis: -1)
      |> Nx.squeeze(axes: [-1])

    last_in_bounds = Nx.argmax(in_bounds, axis: -1, tie_break: :high)
    arg_idx = Nx.select(selected_in_bounds, arg_idx, last_in_bounds)

    # A window made only of padding scatters nothing
    has_elements = Nx.reduce_max(in_bounds, axes: [-1])

    indices_to_flatten =
      tensor
      |> Nx.axes()
      |> Enum.map(fn axis ->
        tensor
        |> Nx.shape()
        |> Nx.iota(axis: axis, backend: {Torchx.Backend, device: device})
        |> unfold_flat.(index_zero, {:s, 64})
        |> Nx.take_along_axis(Nx.new_axis(arg_idx, -1), axis: -1)
      end)
      |> Nx.concatenate(axis: -1)

    num_axes = tuple_size(out.shape)
    num_rows = div(Nx.size(indices_to_flatten), num_axes)
    indices = Nx.reshape(indices_to_flatten, {num_rows, num_axes})

    flat_source = has_elements |> Nx.select(source, 0) |> Nx.flatten()

    init_value
    |> Nx.backend_copy({Torchx.Backend, device: device})
    |> Nx.as_type(out.type)
    |> Nx.broadcast(out.shape)
    |> Nx.indexed_add(indices, flat_source)
    |> Nx.as_type(out.type)
  end

  defp window_op(out, tensor, window_dims_tuple, opts, pad_constant, reduce_fun)
       when is_function(reduce_fun, 2) do
    {device, _} = t_tx = from_nx(tensor)

    pad_constant =
      if is_number(pad_constant) do
        Torchx.scalar_tensor(pad_constant, Torchx.scalar_type(t_tx), device)
      else
        pad_constant
      end

    t_tx =
      unfold_windows(
        t_tx,
        opts[:padding],
        pad_constant,
        window_dims_tuple,
        opts[:strides],
        opts[:window_dilations],
        to_torch_type(out.type, device)
      )

    axes =
      Enum.map(tuple_size(window_dims_tuple)..1//-1, fn axis ->
        tuple_size(Torchx.shape(t_tx)) - axis
      end)

    reduce_fun
    |> apply([t_tx, axes])
    |> Torchx.reshape(out.shape)
    |> then(fn result_tx ->
      Torchx.to_type(result_tx, to_torch_type(out.type, device_from_ref(result_tx)))
    end)
    |> to_nx(out)
  end

  defp unfold_windows(
         {device, _} = tensor,
         padding,
         pad_constant,
         window_dims_tuple,
         strides,
         window_dilations,
         output_type
       ) do
    padding = flatten_padding(padding)
    padded = Torchx.pad(tensor, pad_constant, padding)
    window_pad_config = Enum.map(window_dilations, &{0, 0, &1 - 1})

    window =
      1
      |> Torchx.scalar_tensor(:bool, device)
      |> Torchx.broadcast_to(window_dims_tuple)
      |> pad_internal(window_pad_config)

    window_shape = Torchx.shape(window)

    {t_tx, _} =
      for {window_dim, stride} <- Enum.zip(Tuple.to_list(window_shape), strides),
          reduce: {padded, 0} do
        {t_tx, dim} ->
          {Torchx.unfold(t_tx, dim, window_dim, stride), dim + 1}
      end

    Torchx.where(
      window,
      Torchx.to_type(t_tx, output_type),
      pad_constant
    )
  end

  defp flatten_padding(padding) do
    Enum.reduce(padding, [], fn {a, b}, acc -> [a, b | acc] end)
  end

  @impl true
  # u64 is emulated with s64
  # The result is a view, so it does not share a buffer handle with the input.
  def bitcast(%{type: {:s, 64}} = out, %T{type: {:u, 64}} = tensor) do
    tensor |> from_nx() |> Torchx.reshape(out.shape) |> to_nx(out)
  end

  def bitcast(%{type: {:u, 64}} = out, %T{type: {:s, 64}} = tensor) do
    tensor |> from_nx() |> Torchx.reshape(out.shape) |> to_nx(out)
  end

  # u16/u32 are double the size of s16/u32
  def bitcast(%{type: {:u, bit}} = out, %T{type: {:s, bit}, data: %TB{ref: {device, _}}} = tensor)
      when bit in [16, 32] do
    output_size = 2 * bit

    blob =
      for <<x::size(^bit)-signed-native <- to_binary(tensor, Nx.size(tensor))>>,
        into: <<>>,
        do: <<x::size(output_size)-signed-native>>

    blob
    |> Torchx.from_blob(out.shape, to_torch_type(out.type, device), device)
    |> to_nx(out)
  end

  # s16/s32 are half the size of s16/u32 but that's handled in to_binary
  def bitcast(out, %T{data: %TB{ref: {device, _}}} = tensor) do
    tensor
    |> to_binary(Nx.size(tensor))
    |> Torchx.from_blob(out.shape, to_torch_type(out.type, device), device)
    |> to_nx(out)
  end

  @impl true
  def inspect(%T{} = tensor, inspect_opts) do
    limit = if inspect_opts.limit == :infinity, do: :infinity, else: inspect_opts.limit + 1

    tensor
    |> to_binary(min(limit, Nx.size(tensor)))
    |> then(&Nx.Backend.inspect(tensor, &1, inspect_opts))
    |> maybe_add_signature(tensor)
  end

  if Application.compile_env(:torchx, :add_backend_on_inspect, true) do
    defp maybe_add_signature(result, %T{data: %TB{ref: {device, _}}}) do
      Inspect.Algebra.concat([
        "Torchx.Backend(#{device})",
        Inspect.Algebra.line(),
        result
      ])
    end
  else
    defp maybe_add_signature(result, _tensor) do
      result
    end
  end

  ## Conversions

  @doc false
  def from_nx(%T{data: %TB{ref: device_ref}}), do: device_ref
  def from_nx(%T{} = tensor), do: Nx.backend_transfer(tensor, TB) |> from_nx()

  @doc false
  def to_nx({device, ref} = device_ref, %T{type: type, shape: shape} = t)
      when is_atom(device) and is_reference(ref) do
    cast_to_byte = type == {:u, 8} and Torchx.scalar_type(device_ref) == :bool

    # This cast is added because if the u8 type is bool, we get
    # boolean algebra instead of common arithmetic rules when
    # operating on a seemingly normal u8 tensor
    t_tx =
      if cast_to_byte do
        Torchx.to_type(device_ref, :byte)
      else
        device_ref
      end

    # Backend results are new tensors, so they do not inherit the donatable
    # mark of the input the output template was copied from.
    %{
      t
      | data: %__MODULE__{ref: check_shape_and_type!(t_tx, shape, type)},
        donatable?: false
    }
  end

  @doc false
  def from_torch_type(:char), do: {:s, 8}
  def from_torch_type(:byte), do: {:u, 8}
  def from_torch_type(:bool), do: {:u, 8}
  def from_torch_type(:short), do: {:s, 16}
  def from_torch_type(:int), do: {:s, 32}
  def from_torch_type(:long), do: {:s, 64}
  def from_torch_type(:brain), do: {:bf, 16}
  def from_torch_type(:float8_e5m2), do: {:f, 8}
  def from_torch_type(:float8_e4m3fn), do: {:f8_e4m3fn, 8}
  def from_torch_type(:half), do: {:f, 16}
  def from_torch_type(:float), do: {:f, 32}
  def from_torch_type(:double), do: {:f, 64}
  def from_torch_type(:complex), do: {:c, 64}
  def from_torch_type(:complex_double), do: {:c, 128}

  # Helper to extract device from a torchx tensor reference
  defp device_from_ref({device, _ref}), do: device

  defp device_kind(:cpu), do: :cpu
  defp device_kind(:mps), do: :mps
  defp device_kind({:cuda, _index}), do: :cuda
  defp device_kind({device, _index}) when is_atom(device), do: device
  defp device_kind(device) when is_atom(device), do: device

  defp cuda_device_index({:cuda, index}) when is_integer(index) and index >= 0, do: index
  defp cuda_device_index(_), do: 0

  defp torch_byte_size(torch_type, shape) do
    element_size =
      case torch_type do
        t when t in [:byte, :char, :bool, :float8_e5m2, :float8_e4m3fn] -> 1
        t when t in [:short, :half, :brain] -> 2
        t when t in [:int, :float] -> 4
        t when t in [:long, :double, :complex] -> 8
        :complex_double -> 16
      end

    Tuple.product(shape) * element_size
  end

  defp to_torch_type({:f, 64}, :mps), do: raise(ArgumentError, "MPS does not support f64")
  defp to_torch_type({:c, 128}, :mps), do: raise(ArgumentError, "MPS does not support c128")

  defp to_torch_type({:u, 2}, _), do: :byte
  defp to_torch_type({:u, 4}, _), do: :byte
  defp to_torch_type({:u, 8}, _), do: :byte
  defp to_torch_type({:u, 16}, _), do: :int
  defp to_torch_type({:u, 32}, _), do: :long
  defp to_torch_type({:u, 64}, _), do: :long
  defp to_torch_type({:s, 2}, _), do: :char
  defp to_torch_type({:s, 4}, _), do: :char
  defp to_torch_type({:s, 8}, _), do: :char
  defp to_torch_type({:s, 16}, _), do: :short
  defp to_torch_type({:s, 32}, _), do: :int
  defp to_torch_type({:s, 64}, _), do: :long
  defp to_torch_type({:bf, 16}, _), do: :brain
  defp to_torch_type({:f, 8}, _), do: :float8_e5m2
  defp to_torch_type({:f8_e4m3fn, 8}, _), do: :float8_e4m3fn
  defp to_torch_type({:f, 16}, _), do: :half
  defp to_torch_type({:f, 32}, _), do: :float
  defp to_torch_type({:f, 64}, _), do: :double
  defp to_torch_type({:c, 64}, _), do: :complex
  defp to_torch_type({:c, 128}, _), do: :complex_double

  if Application.compile_env(:torchx, :check_shape_and_type, false) do
    defp check_shape_and_type!({device, _} = device_ref, shape, type) do
      current_type = Torchx.scalar_type(device_ref) |> from_torch_type()

      case {current_type, type, device} do
        {{:s, 8}, {:s, qint}, _} when qint in [2, 4] ->
          :ok

        {{:u, 8}, {:u, qint}, _} when qint in [2, 4] ->
          :ok

        {{:s, 32}, {:u, 16}, _} ->
          :ok

        {{:s, 64}, {:u, 32}, _} ->
          :ok

        {{:s, 64}, {:u, 64}, _} ->
          :ok

        {ct, t, _} when ct != t ->
          raise "type mismatch in Torchx: expected #{inspect(t)}, got: #{inspect(ct)}. " <>
                  "Please report this bug"

        _ ->
          :ok
      end

      current_shape = Torchx.shape(device_ref)

      if current_shape != shape do
        raise "shape mismatch in Torchx: expected #{inspect(shape)}, got: #{inspect(current_shape)}. " <>
                "Please report this bug"
      end

      device_ref
    end
  else
    defp check_shape_and_type!(device_ref, _, _), do: device_ref
  end

  ## Helpers

  defp to_number(n) when is_number(n), do: n
  defp to_number(%T{} = t), do: t |> from_nx() |> Torchx.item()

  defp to_typed_ref(tensor, expected_type, expected_type),
    do: tensor

  defp to_typed_ref({device, _} = tensor, _ref_type, expected_type),
    do: Torchx.to_type(tensor, to_torch_type(expected_type, device))

  defp device_option(nil), do: Torchx.default_device()
  defp device_option(backend_opts), do: backend_opts[:device] || Torchx.default_device()

  defp unsupported_option!(opts, key, acceptable_default) do
    if opts[key] != nil and opts[key] != acceptable_default do
      raise "#{inspect(key)} option with #{inspect(opts[key])} is not supported in #{caller()}"
    end
  end

  defp caller(depth \\ 3) do
    {module, func, arity, [file: _file, line: _line]} =
      Process.info(self(), :current_stacktrace) |> elem(1) |> Enum.fetch!(depth)

    "#{inspect(module)}.#{func}/#{arity - 1}"
  end

  ## Functionality we can't provide

  not_possible =
    [count_leading_zeros: 2, population_count: 2] ++
      [reduce: 5, window_reduce: 6]

  for {fun, arity} <- not_possible do
    args = Macro.generate_arguments(arity, __MODULE__)

    @impl true
    def unquote(fun)(unquote_splicing(args)) do
      raise "operation #{unquote(fun)} is not supported on Torchx.Backend"
    end
  end
end
