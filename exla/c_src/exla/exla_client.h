#ifndef EXLA_CLIENT_H_
#define EXLA_CLIENT_H_

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "exla_types.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/pjrt/gpu/gpu_helpers.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include <erl_nif.h>
#include <fine.hpp>

// The implementations in this module are designed after implementations
// in the XLA runtime, PjRt. Deviations are made where it makes sense
// to work better with the VM.

namespace exla {

class ExlaClient;

class ExlaBuffer {
public:
  ExlaBuffer(std::unique_ptr<xla::PjRtBuffer> buffer);

  int device_id() { return buffer_->device()->id(); }
  xla::PjRtBuffer *buffer() { return buffer_.get(); }
  tsl::StatusOr<fine::ResourcePtr<ExlaBuffer>>
  CopyToDevice(xla::PjRtDevice *dst_device);
  tsl::StatusOr<ERL_NIF_TERM> ToBinary(ErlNifEnv *env, exla::int64 size);
  tsl::Status Deallocate();

  // Other code can read and write the memory behind the pointer, so this
  // waits for the computation that writes the buffer and for all the
  // computations that may still read it.
  tsl::StatusOr<std::uintptr_t> GetDevicePointer(ExlaClient *client);

  // Other code can read or write the memory of a shared buffer, through a
  // pointer that EXLA gave out or that EXLA got from other code.
  void SetShared() { shared_ = true; }
  bool shared() { return shared_; }

  tsl::StatusOr<size_t> GetOnDeviceSizeInBytes() {
    return buffer_.get()->GetOnDeviceSizeInBytes();
  }

  void SetClient(ExlaClient *client) { client_ = client; }

  // Begin/end memory accounting for this buffer. TrackDeallocation is
  // idempotent and uses a size cached at allocation time, so it still works
  // after XLA deletes the buffer via donation.
  void TrackAllocation();
  void TrackDeallocation();

  // Replace the underlying PjRt buffer with a new one (e.g. an shm-backed
  // view).  The old buffer is deallocated first so XLA can free its memory.
  void ReplaceBuffer(std::unique_ptr<xla::PjRtBuffer> new_buffer);

  ~ExlaBuffer();

private:
  std::unique_ptr<xla::PjRtBuffer> buffer_;
  ExlaClient *client_ = nullptr;
  bool tracked_ = false;
  size_t tracked_size_ = 0;
  int tracked_device_id_ = 0;
  std::atomic<bool> shared_{false};
};

class ExlaExecutable {
public:
  using ReplicaArgument = std::variant<fine::ResourcePtr<ExlaBuffer>,
                                       std::tuple<fine::Term, xla::Shape>>;
  using RunArguments = std::vector<std::vector<ReplicaArgument>>;

  using RunReplicaResult =
      std::tuple<std::vector<fine::ResourcePtr<ExlaBuffer>>, int64_t>;
  using RunResult = std::vector<RunReplicaResult>;

  ExlaExecutable(std::unique_ptr<xla::PjRtLoadedExecutable> executable,
                 absl::optional<std::string> fingerprint, ExlaClient *client);

  ~ExlaExecutable();

  xla::PjRtLoadedExecutable *executable() { return executable_.get(); }

  tsl::StatusOr<RunResult> Run(ErlNifEnv *env, RunArguments arguments,
                               int device_id, bool async);

  tsl::StatusOr<std::string> SerializeExecutable() {
    return executable_->SerializeExecutable();
  }

private:
  std::unique_ptr<xla::PjRtLoadedExecutable> executable_;
  absl::optional<std::string> fingerprint_;
  ExlaClient *client_;
};

class ExlaClient {
public:
  explicit ExlaClient(std::shared_ptr<xla::PjRtClient> client,
                      bool async_runs = false);

  virtual ~ExlaClient() = default;

  xla::PjRtClient *client() { return client_.get(); }

  // True when a run can return before its computation completes. This needs a
  // client that launches in the calling thread and reports the errors of the
  // launch before Execute returns.
  bool async_runs() { return async_runs_; }

  // Compiles the given computation with the given compile options

  tsl::StatusOr<fine::ResourcePtr<ExlaExecutable>>
  Compile(mlir::ModuleOp computation, std::vector<xla::Shape> argument_layouts,
          xla::ExecutableBuildOptions &options,
          bool compile_portable_executable);

  tsl::StatusOr<fine::ResourcePtr<ExlaBuffer>>
  BufferFromBinary(ERL_NIF_TERM binary_term, xla::Shape &shape, int device_id);

  tsl::StatusOr<fine::ResourcePtr<ExlaExecutable>>
  DeserializeExecutable(std::string serialized_executable);

  // TODO(seanmor5): This is device logic and should be refactored
  tsl::Status TransferToInfeed(ErlNifEnv *env,
                               std::vector<ErlNifBinary> buffer_bins,
                               std::vector<xla::Shape> shapes, int device_id);

  tsl::StatusOr<ERL_NIF_TERM> TransferFromOutfeed(ErlNifEnv *env, int device_id,
                                                  xla::Shape &shape);

  // Memory tracking methods
  void TrackBufferAllocated(int device_id, size_t size);
  void TrackBufferDeallocated(int device_id, size_t size);
  size_t GetAllocatedMemory() const;
  size_t GetPeakMemory() const;
  void ResetPeakMemory();
  std::map<int, size_t> GetPerDeviceMemory() const;

  // These keep the computations that may still run on each device, so that
  // code that gives device memory to other code can wait for them.
  void AddPendingRun(int device_id, tsl::Future<> run);
  void AwaitPendingRuns(int device_id);

private:
  std::shared_ptr<xla::PjRtClient> client_;
  bool async_runs_;

  std::mutex pending_runs_mutex_;
  std::map<int, std::vector<tsl::Future<>>> pending_runs_;

  // Memory tracking state
  mutable std::mutex memory_mutex_;
  std::map<int, size_t> device_memory_;
  size_t total_memory_ = 0;
  size_t peak_memory_ = 0;
};

tsl::StatusOr<fine::ResourcePtr<ExlaClient>> GetHostClient();

tsl::StatusOr<fine::ResourcePtr<ExlaClient>>
GetGpuClient(double memory_fraction, bool preallocate,
             xla::GpuAllocatorConfig::Kind kind);

tsl::StatusOr<fine::ResourcePtr<ExlaClient>> GetTpuClient();

tsl::StatusOr<fine::ResourcePtr<ExlaClient>>
GetCApiClient(std::string device_type);
} // namespace exla

#endif
