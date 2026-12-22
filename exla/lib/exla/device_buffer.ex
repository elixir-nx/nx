defmodule EXLA.DeviceBuffer do
  @moduledoc """
  An EXLA DeviceBuffer for data allocated in the device.
  """

  alias __MODULE__
  alias EXLA.Client

  @enforce_keys [:ref, :client_name, :device_id, :typespec]
  defstruct [:ref, :client_name, :device_id, :typespec]

  @doc false
  def from_ref(ref, %Client{name: name}, device_id, typespec) when is_reference(ref) do
    %DeviceBuffer{ref: ref, client_name: name, device_id: device_id, typespec: typespec}
  end

  @doc """
  Places the given binary `data` on the given `device` using `client`.
  """
  def place_on_device(data, %EXLA.Typespec{} = typespec, client = %Client{}, device_id)
      when is_integer(device_id) and is_bitstring(data) do
    data = unpack(data, typespec.type)

    ref = EXLA.NIF.binary_to_device_mem(client.ref, data, typespec, device_id)

    %DeviceBuffer{ref: ref, client_name: client.name, device_id: device_id, typespec: typespec}
  end

  # XLA does not support packed buffers for host data,
  # so we unpack subbyte elements into their own bytes
  @doc false
  def unpack(data, {:u, size}) when size in [2, 4] do
    for <<x::native-size(^size) <- data>>, into: <<>>, do: <<x::native-8>>
  end

  def unpack(data, {:s, size}) when size in [2, 4] do
    for <<x::native-signed-size(^size) <- data>>, into: <<>>, do: <<x::native-signed-8>>
  end

  def unpack(data, _type), do: data

  @doc """
  Copies buffer to device with given device ID.
  """
  def copy_to_device(
        %DeviceBuffer{ref: buffer, typespec: typespec},
        %Client{} = client,
        device_id
      )
      when is_integer(device_id) do
    ref = EXLA.NIF.copy_buffer_to_device(client.ref, buffer, device_id)
    %DeviceBuffer{ref: ref, client_name: client.name, device_id: device_id, typespec: typespec}
  end

  @doc """
  Reads `size` from the underlying buffer ref.

  This copies the underlying device memory into a binary
  without destroying it. If `size` is negative, then it
  reads the whole buffer.
  """
  def read(%DeviceBuffer{ref: ref, typespec: typespec}, size \\ -1) do
    data = EXLA.NIF.read_device_mem(ref, size)

    # At the moment XLA does not support reading a packed buffer,
    # so we pack the elements ourselves
    case typespec.type do
      {:u, size} when size in [2, 4] ->
        for <<x::native-8 <- data>>, into: <<>>, do: <<x::native-size(size)>>

      {:s, size} when size in [2, 4] ->
        for <<x::native-signed-8 <- data>>, into: <<>>, do: <<x::native-signed-size(size)>>

      _ ->
        data
    end
  end

  @doc """
  Deallocates the underlying buffer.

  Returns `:ok` | `:already_deallocated`.
  """
  def deallocate(%DeviceBuffer{ref: ref}) do
    case EXLA.NIF.deallocate_device_mem(ref) do
      :ok -> :ok
      {:error, :already_deallocated} -> :already_deallocated
    end
  end

  @doc """
  Returns true if the underlying PjRt buffer has been deleted or donated.
  """
  def deleted?(%DeviceBuffer{ref: ref}) do
    EXLA.NIF.is_device_buffer_deleted(ref)
  end
end
