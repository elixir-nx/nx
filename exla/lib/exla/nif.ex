defmodule EXLA.NIF do
  @moduledoc false
  @on_load :__on_load__

  def __on_load__ do
    path = :filename.join(:code.priv_dir(:exla), ~c"libexla")

    case :erlang.load_nif(path, 0) do
      :ok ->
        :ok

      {:error, {reason, text}} ->
        raise load_error(path, reason, text)
    end
  end

  def load_error(path, reason, text) do
    target = System.get_env("XLA_TARGET") || "unset"

    """
    Failed to load NIF library.
    Follow the steps in the :exla README Troubleshooting section for more information.

    path: #{path}
    architecture: #{:erlang.system_info(:system_architecture)}
    XLA_TARGET: #{target}

    #{inspect(reason)}
    #{text}
    """
  end

  def mlir_new_thread_pool(_concurrency), do: err!()
  def mlir_new_context(_thread_pool_ref), do: err!()
  def mlir_new_module(_context), do: err!()
  def mlir_create_function(_module, _name, _arg_types, _ret_type, _is_public), do: err!()
  def mlir_get_function_arguments(_function), do: err!()
  def mlir_op(_function, _op_name, _operands, _result_type, _attributes, _blocks), do: err!()
  def mlir_push_region(_function, _arg_types), do: err!()
  def mlir_pop_region(_function), do: err!()
  def mlir_add_mesh(_module, _mesh_name, _axes), do: err!()

  def mlir_set_function_argument_attribute(
        _function,
        _arg_index,
        _attribute_name,
        _mesh_name,
        _dim_shardings
      ),
      do: err!()

  def mlir_set_function_argument_aliasing(_function, _arg_index, _output_index), do: err!()

  def mlir_build(_function, _root), do: err!()

  def mlir_compile(
        _client,
        _computation,
        _argument_layouts,
        _num_replicas,
        _num_partitions,
        _use_spmd,
        _device_id
      ),
      do: err!()

  def mlir_get_typespec(_tensor), do: err!()
  def mlir_module_to_string(_builder), do: err!()

  def get_buffer_device_pointer(_client, _buffer, _pointer_kind, _shm_permissions),
    do: err!()

  def create_buffer_from_device_pointer(
        _client,
        _pointer_kind,
        _pointer_data,
        _typespec,
        _device_id
      ),
      do: err!()

  def binary_to_device_mem(_client, _binary, _typespec, _device_ordinal), do: err!()
  def read_device_mem(_buffer, _size), do: err!()
  def get_buffer_typespec(_buffer), do: err!()
  def deallocate_device_mem(_buffer), do: err!()
  def is_device_buffer_deleted(_buffer), do: err!()
  def transfer_to_infeed(_client, _device, _buffers, _typespecs), do: err!()
  def transfer_from_outfeed(_client, _device, _typespecs, _pid, _ref), do: err!()
  def copy_buffer_to_device(_client, _buffer, _device), do: err!()
  def get_host_client(), do: err!()
  def get_gpu_client(_memory_fraction, _preallocate), do: err!()
  def get_tpu_client(), do: err!()
  def get_c_api_client(_device_type), do: err!()
  def load_pjrt_plugin(_device_type, _library_path), do: err!()
  def load_dylib(_path), do: err!()
  def get_device_count(_client), do: err!()
  def get_supported_platforms, do: err!()
  def run_cpu(_executable, _arguments, _device_id, _callback_server_pid, _async), do: err!()
  def run_io(_executable, _arguments, _device_id, _callback_server_pid, _async), do: err!()
  def serialize_executable(_executable), do: err!()
  def deserialize_executable(_client, _string), do: err!()
  def get_compiled_memory_stats(_executable), do: err!()
  def get_optimized_hlo(_executable), do: err!()
  def get_cost_analysis(_executable), do: err!()
  def start_log_sink(_sink_pid), do: err!()
  def get_allocated_memory(_client), do: err!()
  def get_peak_memory(_client), do: err!()
  def reset_peak_memory(_client), do: err!()
  def get_per_device_memory(_client), do: err!()
  def get_memory_limits(_client), do: err!()

  # Elixir callback bridge
  def runtime_callback_reply(_reply_tag, _status, _result), do: err!()
  def callback_server_pid_size(), do: err!()
  def encode_local_pid(_pid), do: err!()
  def decode_local_pid(_pid_bin), do: err!()

  # Writes `data` into the memory at `address + offset`.
  # In production builds, this only returns an error and doesn't touch memory.
  def write_to_pointer(_address, _data, _offset), do: err!()

  # Returns true when the computation that writes the buffer completed.
  # In production builds, this only returns an error.
  def buffer_ready(_buffer), do: err!()

  defp err!(), do: :erlang.nif_error(:undef)
end
