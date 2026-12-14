#include "exla_client.h"

#include "exla_nif_util.h"
#include "xla/layout_util.h"
#include "xla/pjrt/cpu/cpu_client.h"
#include "xla/pjrt/gpu/gpu_helpers.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/tfrt_cpu_pjrt_client.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include <erl_nif.h>
#include <algorithm>
#include <fine.hpp>
#include <memory>

namespace exla {

ExlaBuffer::ExlaBuffer(std::unique_ptr<xla::PjRtBuffer> buffer)
    : buffer_(std::move(buffer)) {}

ExlaBuffer::~ExlaBuffer() {
  // PjRt frees the device memory once the computations that use the buffer
  // finish, so this does not wait for them.
  TrackDeallocation();
}

tsl::StatusOr<std::uintptr_t>
ExlaBuffer::GetDevicePointer(ExlaClient *client) {
  auto status = buffer_->GetReadyFuture().Await();
  if (!status.ok()) {
    return status;
  }
  client->AwaitPendingRuns(device_id());
  SetShared();
  return client->client()->UnsafeBufferPointer(buffer_.get());
}

void ExlaBuffer::TrackAllocation() {
  if (!client_ || tracked_ || !buffer_ || buffer_->IsDeleted()) {
    return;
  }
  auto size_or = GetOnDeviceSizeInBytes();
  if (size_or.ok()) {
    tracked_size_ = size_or.value();
    tracked_device_id_ = device_id();
    client_->TrackBufferAllocated(tracked_device_id_, tracked_size_);
    tracked_ = true;
  }
}

void ExlaBuffer::TrackDeallocation() {
  if (!client_ || !tracked_) {
    return;
  }
  client_->TrackBufferDeallocated(tracked_device_id_, tracked_size_);
  tracked_ = false;
}

void CopyLiteralToBinary(xla::Literal *literal, ErlNifBinary *binary,
                         exla::int64 size) {
  exla::int64 actual_size = literal->size_bytes();
  if (size < 0 or size > actual_size)
    size = actual_size;
  enif_alloc_binary(size, binary);
  std::memcpy(binary->data, literal->untyped_data(), size);
}

tsl::StatusOr<ERL_NIF_TERM> ExlaBuffer::ToBinary(ErlNifEnv *env,
                                                 exla::int64 size) {
  EXLA_ASSIGN_OR_RETURN(std::shared_ptr<xla::Literal> literal,
                        buffer_->ToLiteralSync());

  exla::int64 actual_size = literal->size_bytes();
  if (size < 0 or size > actual_size)
    size = actual_size;

  ERL_NIF_TERM binary_term;
  auto data = enif_make_new_binary(env, size, &binary_term);
  memcpy(data, literal->untyped_data(), size);

  return binary_term;
}

void ExlaBuffer::ReplaceBuffer(std::unique_ptr<xla::PjRtBuffer> new_buffer) {
  if (buffer_) {
    TrackDeallocation();
    if (!buffer_->IsDeleted()) {
      buffer_->Delete();
    }
  }
  buffer_ = std::move(new_buffer);
  TrackAllocation();
}

tsl::Status ExlaBuffer::Deallocate() {
  bool already_deleted = buffer_->IsDeleted();
  // Untrack even when XLA already deleted the buffer (donation).
  TrackDeallocation();
  if (already_deleted) {
    return xla::FailedPrecondition(
        "Attempt to deallocate already deallocated buffer.");
  }
  buffer_->Delete();
  return tsl::OkStatus();
}

tsl::StatusOr<fine::ResourcePtr<ExlaBuffer>>
ExlaBuffer::CopyToDevice(xla::PjRtDevice *dst_device) {
  EXLA_ASSIGN_OR_RETURN(auto memory_space, dst_device->default_memory_space());
  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> buf,
                        buffer_->CopyToMemorySpace(memory_space));
  auto new_buffer = fine::make_resource<ExlaBuffer>(std::move(buf));

  new_buffer->SetClient(client_);
  new_buffer->TrackAllocation();

  return new_buffer;
}

ExlaExecutable::ExlaExecutable(
    std::unique_ptr<xla::PjRtLoadedExecutable> executable,
    absl::optional<std::string> fingerprint, ExlaClient *client)
    : executable_(std::move(executable)), fingerprint_(std::move(fingerprint)),
      client_(client) {}

ExlaExecutable::~ExlaExecutable() {}

tsl::StatusOr<std::unique_ptr<xla::PjRtBuffer>>
PjRtBufferFromBinary(xla::PjRtClient *client, ERL_NIF_TERM source_term,
                     const xla::Shape &shape, int device_id) {
  // We copy the binary term into a new env and point the buffer to
  // the binary content. Since larger binaries are shared and refcounted
  // this should be zero-copy.

  ErlNifEnv *copy_env = enif_alloc_env();
  ERL_NIF_TERM dest_term = enif_make_copy(copy_env, source_term);

  auto binary = fine::decode<ErlNifBinary>(copy_env, dest_term);

  xla::PjRtClient::HostBufferSemantics semantics =
      xla::PjRtClient::HostBufferSemantics::kImmutableZeroCopy;
  std::function<void()> on_done_with_host_buffer = [copy_env]() {
    enif_free_env(copy_env);
  };

  EXLA_ASSIGN_OR_RETURN(
      xla::PjRtDevice * device,
      client->LookupDevice(xla::GlobalDeviceId(device_id)));
  EXLA_ASSIGN_OR_RETURN(auto memory_space, device->default_memory_space());
  // Passing std::nullopt should work, but it fails for subbyte types,
  // so we build the default strides. See
  // https://github.com/openxla/xla/issues/16795
  auto byte_strides = xla::ShapeUtil::ByteStrides(shape);
  EXLA_ASSIGN_OR_RETURN(
      auto buffer, client->BufferFromHostBuffer(
                       binary.data, shape.element_type(), shape.dimensions(),
                       byte_strides, semantics, on_done_with_host_buffer,
                       memory_space, /*device_layout=*/nullptr));

  return std::move(buffer);
}

tsl::StatusOr<std::vector<std::vector<xla::PjRtBuffer *>>> UnpackRunArguments(
    ErlNifEnv *env, ExlaExecutable::RunArguments arguments,
    std::vector<std::unique_ptr<xla::PjRtBuffer>> &transient_buffers,
    ExlaClient *client, xla::DeviceAssignment device_assignment, int device_id,
    int num_partitions) {
  std::vector<std::vector<xla::PjRtBuffer *>> arg_buffers;
  arg_buffers.reserve(arguments.size());

  int index = 0;

  for (const auto &replica_arguments : arguments) {
    // For automatic SPMD: each input list goes to a different partition device
    // device_assignment is (replica, partition) -> device
    // With num_partitions > 1, we iterate through partitions (replica=0,
    // partition=0..N-1) For replication, we iterate through replicas
    // (replica=0..N-1, partition=0)
    int replica = (num_partitions > 1) ? 0 : index;
    int partition = (num_partitions > 1) ? index : 0;

    auto device =
        device_id >= 0 ? device_id : device_assignment(replica, partition);

    auto replica_buffers = std::vector<xla::PjRtBuffer *>();
    replica_buffers.reserve(replica_arguments.size());

    // For a single replica, the argument is a flat list of buffers where
    // each buffer can either be an erlang binary or a reference to another
    // EXLA buffer, it is not possible for any of the arguments to be nested
    // tuples because we handle normalization/flattening of tuples on the
    // Elixir side
    for (const auto &argument : replica_arguments) {
      if (auto value =
              std::get_if<std::tuple<fine::Term, xla::Shape>>(&argument)) {
        auto [term, shape] = *value;
        // We convert the binary into a buffer and transfer it to the
        // correct device, this buffer is not managed by the erlang vm
        // so it must be deallocated explicitly after use by the execution
        EXLA_ASSIGN_OR_RETURN(
            std::unique_ptr<xla::PjRtBuffer> buf,
            PjRtBufferFromBinary(client->client(), term, shape, device));
        replica_buffers.push_back(buf.get());
        // Keep track of the buffer pointer, for automatic deallocation later
        transient_buffers.push_back(std::move(buf));
      } else if (auto value =
                     std::get_if<fine::ResourcePtr<ExlaBuffer>>(&argument)) {
        auto buffer = *value;
        // if the buffer is not a tuple it must be a reference to an exla buffer
        // which means the resource is already managed by the vm, and should
        // already be on the correct device, if it is not, we will not do any
        // implicit transfers and instead raise an error
        if (buffer->device_id() != device) {
          return xla::InvalidArgument(
              "Expected buffer to be placed on device %d", device);
        }
        replica_buffers.push_back(buffer->buffer());
      }
    }

    arg_buffers.push_back(std::move(replica_buffers));

    index++;
  }

  return arg_buffers;
}

tsl::StatusOr<ExlaExecutable::RunResult>
UnpackResult(ErlNifEnv *env,
             std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> result,
             xla::DeviceAssignment device_assignment, int device_id,
             ExlaClient *client, bool wait) {
  auto per_replica_results = std::vector<
      std::tuple<std::vector<fine::ResourcePtr<ExlaBuffer>>, int64_t>>();

  for (int i = 0; i < result.size(); i++) {
    auto replica_results = std::vector<fine::ResourcePtr<ExlaBuffer>>();

    int64_t device;
    if (device_id >= 0) {
      device = device_id;
    } else if (device_assignment.computation_count() > 1) {
      // SPMD: results correspond to partitions (replica 0, partition i)
      device = device_assignment(0, i);
    } else {
      // Replication: results correspond to replicas (replica i, partition 0)
      device = device_assignment(i, 0);
    }

    // Unless the run waits, the results are returned while the computation
    // may still run on the device. Reading a result waits for it, and a later
    // computation that takes a result as input is ordered after this one by
    // PjRt. An error that is already known, such as an output that the device
    // could not allocate, is returned now.
    for (auto &pjrt_buf : result.at(i)) {
      auto ready = pjrt_buf->GetReadyFuture();
      if (wait || ready.IsReady()) {
        auto status = ready.Await();
        if (!status.ok()) {
          return status;
        }
      }

      auto result = fine::make_resource<ExlaBuffer>(std::move(pjrt_buf));

      result->SetClient(client);
      result->TrackAllocation();

      replica_results.push_back(result);
    }

    per_replica_results.push_back(
        std::make_tuple(std::move(replica_results), device));
  }

  return per_replica_results;
}

tsl::StatusOr<ExlaExecutable::RunResult>
ExlaExecutable::Run(ErlNifEnv *env, ExlaExecutable::RunArguments arguments,
                    int device_id, bool async) {
  xla::ExecuteOptions options;
  // we do not handle multi-device launches at this time, so this must always
  // be set to 0
  options.launch_id = 0;
  // disable strict shape checking which ensures shapes of buffers match exact
  // shape (with layout) expected be compiled executable, we have mismatches
  // on gpu
  options.strict_shape_checking = false;
  // execution mode determines whether or not to launch the executable in the
  // calling thread or in a separate thread, default mode is either-or. PjRt
  // applies it only on the CPU, where the computation then runs in the
  // calling thread
  options.execution_mode = xla::ExecuteOptions::ExecutionMode::kSynchronous;

  // the number of replicas will equal the number of devices involved in
  // a pmap, but in all other cases it will be equal to 1
  int num_replicas = executable_->num_replicas();

  // the number of partitions is used for SPMD partitioning
  int num_partitions = executable_->num_partitions();

  // input buffers are a list of lists, where each list maps to the args
  // to pass to one of the replicas in a computation, e.g. [replica_args1,
  // replica_args2, ...]
  std::vector<std::vector<xla::PjRtBuffer *>> input_buffers;

  // the device assignment is a 2d array which maps coordinates (replica,
  // partition) to a device
  xla::DeviceAssignment device_assignment;
  if (client_->client()->platform_name() == "METAL") {
    device_assignment = xla::DeviceAssignment(1, 1);
  } else {
    EXLA_ASSIGN_OR_RETURN(device_assignment,
                          client_->client()->GetDefaultDeviceAssignment(
                              num_replicas, num_partitions));
  }

  // Buffers allocated from binaries for this specific run need to be
  // freed at the end. We store the corresponding pointers in this
  // vector, so they are all freed automatically when this function
  // finishes
  auto transient_buffers = std::vector<std::unique_ptr<xla::PjRtBuffer>>();

  if (device_id >= 0 && num_replicas > 1) {
    // if the device id is greater than or equal to 1, that means we've
    // specified a portable executable which cannot be pmapped, this code path
    // should never be reached as it should be controlled from Elixir
    return xla::InvalidArgument(
        "Cannot specify a device for replicated executable.");
  } else {
    // else we handle unpacking/validating the run arguments to the correct
    // devices according to the device id and the device assignment
    EXLA_ASSIGN_OR_RETURN(input_buffers,
                          UnpackRunArguments(env, arguments, transient_buffers,
                                             client_, device_assignment,
                                             device_id, num_partitions));
  }

  // at this point input buffers is a vector of arguments per device
  // For automatic SPMD: one input list per partition (num_partitions lists)
  // For standard replication: one input list per replica (num_replicas lists)
  // Each input list contains full unreplicated tensors; XLA slices based on
  // sharding
  int expected_lists = num_partitions > 1 ? num_partitions : num_replicas;
  if (input_buffers.size() != expected_lists) {
    return xla::InvalidArgument("Got %d argument lists, expected %d "
                                "(num_replicas=%d, num_partitions=%d)",
                                input_buffers.size(), expected_lists,
                                num_replicas, num_partitions);
  }

  // An async run returns before its computation completes. A run that reads a
  // shared buffer waits for its computation, because other code cannot know
  // when the computation stops using the memory.
  bool wait = !async || !client_->async_runs();
  for (const auto &replica_arguments : arguments) {
    for (const auto &argument : replica_arguments) {
      if (auto value =
              std::get_if<fine::ResourcePtr<ExlaBuffer>>(&argument)) {
        wait = wait || (*value)->shared();
      }
    }
  }

  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
      per_replica_results;

  if (device_id >= 0) {
    // if we specified a device id, then we need to execute the executable as a
    // portable executable, meaning we need to find the device corresponding to
    // the specific device id and execute on that device, we've already
    // guaranteed this executable only has 1 replica
    EXLA_ASSIGN_OR_RETURN(
        xla::PjRtDevice * device,
        client_->client()->LookupDevice(xla::GlobalDeviceId(device_id)));
    // because this is a portable executable, it only has 1 replica and so we
    // only need to get the arguments at the first position of the input buffers
    std::vector<xla::PjRtBuffer *> portable_args = input_buffers.at(0);
    std::optional<tsl::Future<>> run;
    EXLA_ASSIGN_OR_RETURN(auto portable_result,
                          executable_->ExecutePortable(portable_args, device,
                                                       options, run, true));
    client_->AddPendingRun(device->id(), std::move(*run));
    // the logic for handling unpacking of results is shared between portable
    // code path and the replicated code-path, so we take ownership of the
    // result buffers to unpack
    per_replica_results.push_back(std::move(portable_result));
  } else {
    // no device ID is present, so it may be a replicated or SPMD executable
    // For SPMD with num_partitions > 1, Execute handles partitioned execution
    // using sharding annotations
    std::optional<std::vector<tsl::Future<>>> runs(std::in_place);
    EXLA_ASSIGN_OR_RETURN(per_replica_results,
                          executable_->Execute(input_buffers, options, runs));
    auto devices = executable_->addressable_devices();
    for (int i = 0; i < runs->size(); i++) {
      client_->AddPendingRun(devices.at(i)->id(), std::move(runs->at(i)));
    }
  }

  // EXLA_ASSIGN_OR_RETURN(per_replica_results,
  // executable_->Execute(input_buffers, options));

  // sanity check - for SPMD we get results per partition, for replication per
  // replica
  int expected_results = num_partitions > 1 ? num_partitions : num_replicas;
  if (per_replica_results.size() != expected_results) {
    return xla::FailedPrecondition(
        "Invalid execution: got %d results, expected %d (num_replicas=%d, "
        "num_partitions=%d)",
        per_replica_results.size(), expected_results, num_replicas,
        num_partitions);
  }

  // Donation: PjRt deletes donated input buffers during Execute. Untrack them
  // now so memory stats drop before the Elixir-side resource is GC'd.
  for (const auto &replica_arguments : arguments) {
    for (const auto &argument : replica_arguments) {
      if (auto value =
              std::get_if<fine::ResourcePtr<ExlaBuffer>>(&argument)) {
        auto &buffer = *value;
        if (buffer->buffer()->IsDeleted()) {
          buffer->TrackDeallocation();
        }
      }
    }
  }

  // we need to unpack the results into Erlang terms, the result is a vector
  // of vectors of unique ptrs to pjrt buffers, where the size of the output
  // equals the number of replicas and each individual replica is a vector of
  // buffers, the inner buffer represents a flattened output because we told
  // PjRt we would always return a tuple from the computation
  return UnpackResult(env, std::move(per_replica_results), device_assignment,
                      device_id, client_, wait);
}

ExlaClient::ExlaClient(std::shared_ptr<xla::PjRtClient> client,
                       bool async_runs)
    : client_(std::move(client)), async_runs_(async_runs) {}

tsl::StatusOr<fine::ResourcePtr<ExlaBuffer>>
ExlaClient::BufferFromBinary(ERL_NIF_TERM source_term, xla::Shape &shape,
                             int device_id) {
  EXLA_ASSIGN_OR_RETURN(auto buffer, PjRtBufferFromBinary(client(), source_term,
                                                          shape, device_id));
  auto exla_buffer = fine::make_resource<ExlaBuffer>(std::move(buffer));

  exla_buffer->SetClient(this);
  exla_buffer->TrackAllocation();

  return exla_buffer;
}

tsl::StatusOr<std::optional<std::string>>
ExecutableFingerprint(std::unique_ptr<xla::PjRtLoadedExecutable> &executable) {
  auto fingerprint = executable->FingerprintExecutable();

  if (fingerprint.ok()) {
    return {fingerprint.value()};
  } else if (fingerprint.status().code() == absl::StatusCode::kUnimplemented) {
    // Return nullopt in case of unimplemented error.
    return std::nullopt;
  } else {
    return fingerprint.status();
  }
}

tsl::StatusOr<fine::ResourcePtr<ExlaExecutable>>
ExlaClient::DeserializeExecutable(std::string deserialized_executable) {
  EXLA_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      client_->LoadSerializedExecutable(deserialized_executable, std::nullopt,
                                        xla::LoadOptions()));

  EXLA_ASSIGN_OR_RETURN(absl::optional<std::string> fingerprint,
                        ExecutableFingerprint(executable));

  return fine::make_resource<ExlaExecutable>(
      std::move(executable), std::move(fingerprint), this);
}

// The stack size of the thread that compiles, see ExlaClient::Compile.
constexpr size_t kCompileStackSize = 64 * 1024 * 1024;

tsl::StatusOr<fine::ResourcePtr<ExlaExecutable>> ExlaClient::Compile(
    mlir::ModuleOp module, std::vector<xla::Shape> argument_layouts,
    xla::ExecutableBuildOptions &options, bool compile_portable_executable) {
  std::vector<xla::Shape> layouts;
  layouts.reserve(argument_layouts.size());
  for (auto shape : argument_layouts) {
    xla::Shape cpy_shape =
        xla::ShapeUtil::MakeShape(shape.element_type(), shape.dimensions());
    xla::LayoutUtil::ClearLayout(&cpy_shape);
    layouts.push_back(cpy_shape);
  }

  xla::CompileOptions compile_opts;
  compile_opts.argument_layouts = layouts;
  compile_opts.parameter_is_tupled_arguments = false;
  compile_opts.executable_build_options = options;
  compile_opts.compile_portable_executable = compile_portable_executable;

  // XLA compiles on the calling thread. A NIF runs on a dirty scheduler of the BEAM, which
  // has a small stack (40 kilowords by default), and the cuDNN compiler pass of XLA needs
  // more. So the compile runs on a thread with a large stack, and this thread waits for it.
  absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> compiled;
  {
    tsl::ThreadOptions thread_options;
    thread_options.stack_size = kCompileStackSize;
    std::unique_ptr<tsl::Thread> thread(tsl::Env::Default()->StartThread(
        thread_options, "exla_compile", [&] {
          compiled = client_->CompileAndLoad(xla::MaybeOwningMlirModule(module),
                                             std::move(compile_opts));
        }));
  }
  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtLoadedExecutable> executable,
                        std::move(compiled));
  EXLA_ASSIGN_OR_RETURN(absl::optional<std::string> fingerprint,
                        ExecutableFingerprint(executable));

  return fine::make_resource<ExlaExecutable>(
      std::move(executable), std::move(fingerprint), this);
}

tsl::Status ExlaClient::TransferToInfeed(ErlNifEnv *env,
                                         std::vector<ErlNifBinary> buffer_bins,
                                         std::vector<xla::Shape> shapes,
                                         int device_id) {
  std::vector<const char *> buf_ptrs;
  buf_ptrs.reserve(buffer_bins.size());

  for (const auto &buffer_bin : buffer_bins) {
    const char *data_ptr =
        const_cast<char *>(reinterpret_cast<char *>(buffer_bin.data));
    buf_ptrs.push_back(data_ptr);
  }

  auto shape = xla::ShapeUtil::MakeTupleShape(shapes);

  // Instead of pushing each buffer separately, we create a flat tuple
  // literal and push the whole group of buffers.
  //
  // On the CPU, XLA infeed reads buffers from a queue one at a time [1][2]
  // (or rather, the infeed operation is lowered to multiple queue reads),
  // hence pushing one at a time works fine. Pushing a flat tuple works
  // effectively the same, since it basically adds each element to the
  // queue [3].
  //
  // On the GPU, XLA infeed reads only a single "literal" from a queue [4]
  // and expects it to carry all buffers for the given infeed operation.
  // Consequently, we need to push all buffers as a single literal.
  //
  // Given that a flat tuple works in both cases, we just do that.
  //
  // [1]:
  // https://github.com/openxla/xla/blob/fd58925adee147d38c25a085354e15427a12d00a/xla/service/cpu/ir_emitter.cc#L449-L450
  // [2]:
  // https://github.com/openxla/xla/blob/fd58925adee147d38c25a085354e15427a12d00a/xla/service/cpu/cpu_runtime.cc#L222
  // [3]:
  // https://github.com/openxla/xla/blob/fd58925adee147d38c25a085354e15427a12d00a/xla/service/cpu/cpu_xfeed.cc#L178
  // [4]:
  // https://github.com/openxla/xla/blob/fd58925adee147d38c25a085354e15427a12d00a/xla/service/gpu/runtime/infeed_thunk.cc#L40-L41
  xla::BorrowingLiteral literal(buf_ptrs, shape);

  EXLA_ASSIGN_OR_RETURN(
      xla::PjRtDevice * device,
      client_->LookupDevice(xla::GlobalDeviceId(device_id)));

  tsl::Status status = device->TransferToInfeed(literal);

  return status;
}

tsl::StatusOr<ERL_NIF_TERM> ExlaClient::TransferFromOutfeed(ErlNifEnv *env,
                                                            int device_id,
                                                            xla::Shape &shape) {
  EXLA_ASSIGN_OR_RETURN(
      xla::PjRtDevice * device,
      client_->LookupDevice(xla::GlobalDeviceId(device_id)));

  auto literal = std::make_shared<xla::Literal>(shape);

  auto transfer_status = device->TransferFromOutfeed(literal.get());

  if (!transfer_status.ok()) {
    return transfer_status;
  }

  auto size = literal->size_bytes();

  ERL_NIF_TERM binary_term;
  auto data = enif_make_new_binary(env, size, &binary_term);
  memcpy(data, literal->untyped_data(), size);

  return binary_term;
}

tsl::StatusOr<fine::ResourcePtr<ExlaClient>> GetHostClient() {
  xla::CpuClientOptions options;
  options.asynchronous = false;
  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtClient> client,
                        xla::GetXlaPjrtCpuClient(options));

  return fine::make_resource<ExlaClient>(std::move(client));
}

tsl::StatusOr<fine::ResourcePtr<ExlaClient>>
GetGpuClient(double memory_fraction, bool preallocate,
             xla::GpuAllocatorConfig::Kind kind) {
  xla::GpuAllocatorConfig allocator_config = {.kind = kind,
                                              .memory_fraction =
                                                  memory_fraction,
                                              .preallocate = preallocate};

  xla::GpuClientOptions client_options = {.allocator_config = allocator_config};
  // The run NIF stops the callback server and returns the errors of the launch
  // after Execute returns, so the launch must run in the calling thread.
  client_options.use_async_dispatch = false;

  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtClient> client,
                        xla::GetStreamExecutorGpuClient(client_options));

  return fine::make_resource<ExlaClient>(std::move(client),
                                         /*async_runs=*/true);
}

tsl::StatusOr<fine::ResourcePtr<ExlaClient>> GetTpuClient() {
  auto statusor = pjrt::LoadPjrtPlugin("tpu", "libtpu.so");
  if (!statusor.ok()) {
    return statusor.status();
  }

  tsl::Status status = pjrt::InitializePjrtPlugin("tpu");

  if (!status.ok()) {
    return status;
  }

  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtClient> client,
                        xla::GetCApiClient("TPU"));

  return fine::make_resource<ExlaClient>(std::move(client));
}

tsl::StatusOr<fine::ResourcePtr<ExlaClient>>
GetCApiClient(std::string device_type) {
  EXLA_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtClient> client,
                        xla::GetCApiClient(device_type));

  return fine::make_resource<ExlaClient>(std::move(client));
}

// Memory tracking implementations
void ExlaClient::TrackBufferAllocated(int device_id, size_t size) {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  device_memory_[device_id] += size;
  total_memory_ += size;
  if (total_memory_ > peak_memory_) {
    peak_memory_ = total_memory_;
  }
}

void ExlaClient::TrackBufferDeallocated(int device_id, size_t size) {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  device_memory_[device_id] -= size;
  total_memory_ -= size;
}

size_t ExlaClient::GetAllocatedMemory() const {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  return total_memory_;
}

size_t ExlaClient::GetPeakMemory() const {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  return peak_memory_;
}

void ExlaClient::ResetPeakMemory() {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  peak_memory_ = total_memory_;
}

std::map<int, size_t> ExlaClient::GetPerDeviceMemory() const {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  return device_memory_;
}

void ExlaClient::AddPendingRun(int device_id, tsl::Future<> run) {
  std::lock_guard<std::mutex> lock(pending_runs_mutex_);
  auto &runs = pending_runs_[device_id];
  runs.erase(std::remove_if(runs.begin(), runs.end(),
                            [](const tsl::Future<> &f) { return f.IsReady(); }),
             runs.end());
  runs.push_back(std::move(run));
}

void ExlaClient::AwaitPendingRuns(int device_id) {
  std::vector<tsl::Future<>> runs;
  {
    std::lock_guard<std::mutex> lock(pending_runs_mutex_);
    runs = pending_runs_[device_id];
  }
  // The error of a run is returned when its results are read.
  for (auto &run : runs) {
    (void)run.Await();
  }
}
} // namespace exla
