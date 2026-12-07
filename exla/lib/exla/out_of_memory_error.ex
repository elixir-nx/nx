defmodule EXLA.OutOfMemoryError do
  @moduledoc """
  Raised when the runtime runs out of memory while executing a compiled program.

  It has these fields:

    * `:requested_bytes` - the size of the failed allocation, or `nil` if the
      runtime message does not state one

    * `:device_id` - the device that ran out of memory. It is `-1` for an
      executable that spans several devices

    * `:allocated_bytes` - the bytes held by EXLA buffers, or `nil` if the
      client could not report them

    * `:limit_bytes` - the bytes the allocator of the device can use, or `nil`
      if the allocator reports no limit. The host client reports none

    * `:status_message` - the text the runtime gave

    * `:platform` - the platform of the client, such as `:host` or `:cuda`

  Only the execution of a program raises this error. Compiling a program and
  moving data to a device raise `RuntimeError` when they run out of memory.
  """

  defexception [
    :requested_bytes,
    :device_id,
    :allocated_bytes,
    :limit_bytes,
    :status_message,
    :platform
  ]

  @type t :: %__MODULE__{
          requested_bytes: non_neg_integer() | nil,
          device_id: integer(),
          allocated_bytes: non_neg_integer() | nil,
          limit_bytes: non_neg_integer() | nil,
          status_message: binary(),
          platform: atom()
        }

  @doc """
  Builds the error for a failed run on `device_id` of `client`.

  The memory statistics of the client are read once. If that fails, the byte
  fields stay `nil`.
  """
  @spec build(EXLA.Client.t(), integer(), binary()) :: t()
  def build(%EXLA.Client{} = client, device_id, status_message)
      when is_integer(device_id) and is_binary(status_message) do
    {allocated_bytes, limit_bytes} = memory_bytes(client, device_id)

    %__MODULE__{
      requested_bytes: requested_bytes(status_message),
      device_id: device_id,
      allocated_bytes: allocated_bytes,
      limit_bytes: limit_bytes,
      status_message: status_message,
      platform: client.platform
    }
  end

  @impl true
  def message(error) do
    [
      headline(error),
      memory_sentence(error),
      advice(error),
      "XLA said: " <> error.status_message
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n")
  end

  defp requested_bytes(status_message) do
    case Regex.run(~r/allocat\w*\s+(\d+)\s+bytes/, status_message, capture: :all_but_first) do
      [bytes] -> String.to_integer(bytes)
      nil -> nil
    end
  end

  defp memory_bytes(client, device_id) do
    stats = EXLA.Client.get_memory_statistics(client)

    allocated =
      case Map.fetch(stats.per_device, device_id) do
        {:ok, bytes} when device_id >= 0 -> bytes
        _ -> stats.allocated
      end

    {integer_or_nil(allocated), integer_or_nil(Map.get(stats.limit, device_id))}
  rescue
    _ -> {nil, nil}
  end

  defp integer_or_nil(value) when is_integer(value), do: value
  defp integer_or_nil(_value), do: nil

  defp headline(%{device_id: device_id, requested_bytes: requested_bytes}) do
    device = if device_id >= 0, do: "device #{device_id}", else: "the device"
    size = if requested_bytes, do: " allocating #{requested_bytes} bytes", else: ""

    "#{device} ran out of memory#{size}."
  end

  defp memory_sentence(%{limit_bytes: limit, allocated_bytes: allocated}) do
    cond do
      limit && allocated ->
        "EXLA buffers in use: #{allocated} bytes of a #{limit} byte allocator limit."

      limit ->
        "The allocator limit is #{limit} bytes."

      allocated && allocated > 0 ->
        "EXLA buffers in use: #{allocated} bytes."

      true ->
        nil
    end
  end

  defp advice(%{platform: :cuda}) do
    "Things to try: a smaller batch, :memory_fraction or preallocate: false in the " <>
      "client options, Nx.backend_deallocate/1 for tensors you no longer need."
  end

  defp advice(_error) do
    "Things to try: a smaller batch, Nx.backend_deallocate/1 for tensors you no longer need."
  end
end
