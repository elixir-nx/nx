# Changelog

## Unreleased

### Enhancements

  * Add `EXLA.OutOfMemoryError`, raised when a program runs out of memory while it executes. It carries the requested size, the device, the memory EXLA holds and the original message

### Backwards incompatible changes

  * Running a program that runs out of memory raises `EXLA.OutOfMemoryError` instead of `RuntimeError`
  * `EXLA.Executable.run/3` returns `{:error, code, message}` instead of `{:error, message}`, where `code` is the lowercase name of the status, such as `:resource_exhausted`

### Bug fixes

  * Keep NaN in `max`, `min`, `clip`, `reduce_max` and `reduce_min` on CPU. These operations may run slower, `XLA_FLAGS` can no longer turn `xla_cpu_enable_fast_min_max` back on, and functions compiled with `cache: path` keep the old behaviour until you delete the file
  * Select the maximum and minimum in the input type in `window_scatter_max` and `window_scatter_min`. The input was converted to the output type first, so a float input with an integer `source` could select the wrong element. Complex inputs now raise an `ArgumentError`
  * Select the last of equal values in `window_scatter_max` and `window_scatter_min` when the windows have padding, as documented. This also fixes where the gradients of `window_max` and `window_min` go on ties
  * Unpack `s2`, `u2`, `s4` and `u4` arguments that are not on an EXLA device before passing them to a compiled function, such as `Nx.BinaryBackend` tensors. Compiled functions, including ones using `window_scatter_max` and `window_scatter_min`, could read wrong values or raise a decode error

## v1.1.0 (2026-11-27)

### Enhancements

  * Add `EXLA.to_executable/3` to compile a function and return the executable without running it
  * Add `EXLA.Executable.memory_stats/1`, `optimized_hlo/1` and `cost_analysis/1` to inspect a compiled executable
  * Lower metadata nodes with a `barrier: true` key to optimization barriers

### Bug fixes

  * Do not donate the inputs of eager `EXLA.Backend` operations, which raised for donatable tensors passed to operations that change their shape
  * Compile every `Nx.block/4` body on its own instead of sharing one compiled body between blocks with the same struct and argument shapes
  * Support f16 in `Nx.LinAlg.triangular_solve/3` on CUDA, which raised "Invalid type for triangular solve"

## v1.0.0 (2026-09-10)

### Enhancements

  * Add `EXLA.load_dylib/1` for loading custom call libraries
  * Support custom call MLIR attributes
  * Support container arguments in `shard_jit` input shardings
  * Support `runtime_raise` inside `defn`
  * Rename hooks to `io_call`; buffer donation is now handled by `Nx.Defn` instead of EXLA

### Bug fixes

  * Use the per-partition device id when preparing `shard_jit` input buffers
  * Restore the `OutputBuffer` default constructor for the CUDA callback path
  * Install `libexla.so` atomically to avoid corrupting processes that have it memory-mapped
  * Return the modified tensor expression from the cache computation for `:hooks`

## v0.13.1 (2026-08-10)

### Bug fixes

* Update to latest Nx to resolve bug (#1804)

## v0.13.0 (2026-07-17)

### Enhancements

  * Update to latest Nx
  * Add `:pjrt_plugin` platform for loading external PJRT plugins via `:device_type` and `:plugin_path`
  * Implement hooks via host callback without outfeed
  * Add backend documentation guides

### Bug fixes

  * Mitigate false positives on the recompilation check

## v0.12.0 (2026-05-15)

### Enhancements

  * Update to latest Nx
  * Support `Nx.runtime_call/3` on GPU devices
  * Support configurable shared memory (IPC) permissions for device memory sharing via `:shm_permissions` client option
  * Introduce `EXLA.CustomCall` protocol for extensible block lowering
  * Warn when closure-captured tensors cause recompilation storms

### Bug fixes

  * Fix `CallbackServer` lifecycle (now started at runtime per invocation instead of at boot)
  * Fix cross-client outfeed queue corruption via device-level lock
  * Fix closures in `while` loop return bodies causing incorrect compilation

## v0.11.0 (2026-02-19)

### Enhancements

  * Update to latest Nx
  * Update XLA to latest and improve compilation times by bundling custom functions as part of XLA
  * Add `EXLA.MemoryTracking`
  * Add FP8 E4M3FN support
  * Add `EXLA.shard_jit/3` for execution over multiple devices

## v0.10.0 (2025-06-17)

### Enhancements

  * NIFs now use Fine for wrapping the C++ code
  * `Nx.to_pointer/2` and `Nx.from_pointer/5` now raise on errors
  * LU decomposition is now supported in all devices
  * New EXLA_CPU_ONLY compilation flag for disabling the CUDA-specific EXLA files
  * Update XLA to latest version

### Bug fixes

  * Device id is now respected when automatic transfers are disabled
  * Improve vectorized gather implementation
  * Fix hook order inside while loop

## v0.9.2 (2024-11-16)

### Enhancements

  * Support cross-compilation for use with Nerves
  * Optimize LU with a custom call

## v0.9.1 (2024-10-08)

### Enhancements

  * Improve compilation times of native code

### Bug fixes

  * Fix encoding of binary floats

## v0.9.0 (2024-09-26)

### Enhancements

  * Overall improvements to the Nx.Defn compiler
  * Compiled functions now work across BEAM nodes
  * Add `cache: "path/to/file"` for disk caching JIT/compiled functions

### Bug fixes

  * Use a single thread pool for MLIR contexts

## v0.8.0 (2024-08-19)

  * Add `EXLA.to_mlir_module/2`
  * The precompiled XLA CUDA binaries now require CUDA 12.1+ and cuDNN 9.1+
  * Renamed `XLA_TARGET` value "cuda120" to "cuda12"
  * `XLA_TARGET` automatically defaults to "cuda12" when CUDA installation is detected
  * Allow NIF modules to be upgradable

## v0.7.1 (2024-02-27)

  * Add CustomCallOp for QR decomposition
  * Minor improvements to the MLIR modules generated
  * MLIR Context pooling for better concurrency

## v0.7.0 (2024-02-22)

  * Update to latest Nx
  * Introduce a `:mlir` based compiler and use it by default. The previous `:xla` based compiler is deprecatead. You can temporarily revert to the previous compiler by setting `config :exla, :compiler_mode, :xla`

## v0.6.4 (2023-11-13)

  * Update to latest Nx
  * Allow `:automatic_transfers` configuration on client
  * Do not discard client/device in `EXLA.Backend` when it is host
  * Always sort NaN last
  * Improve the `:axes` option in `gather`, `indexed_add`, and `indexed_put`

## v0.6.3 (2023-11-09)

  * Update to latest Nx
  * Fix mixed device usage on EXLA.Backend

## v0.6.1 (2023-09-12)

  * Update to latest Nx

## v0.6.0 (2023-08-15)

  * Allow cross-device transfers on host
  * Update dependencies to OpenXLA
  * Update to latest Nx

## v0.5.3 (2023-04-14)

  * Fix compilation issue on certain macOS caused by O3
  * Fix optimization which would cause EXLA to return a complete tuple instead of a subset

## v0.5.2 (2023-03-21)

  * Automatically transfer tensors between nodes

## v0.5.1 (2023-02-18)

  * Support `top_k`

## v0.5.0 (2023-02-10)

  * Optimize backend_transfer/backend_copy within EXLA backends
  * Use relative symlinks on compilation whenever possible

## v0.4.2 (2023-01-13)

### Enhancements

  * Automatically transfer from `:host` to other devices
  * Support `lazy_transfers: :always` on `EXLA.jit/3` and `EXLA.compile/2`
  * Run hooks concurrently once they have received the data

### Bug fixes

  * Respect default `EXLA.Backend` client when jitting argumentless operations
  * Do not pick client without devices when loading initial client
  * Consider the first conditional of a `cond` part of the current scope

## v0.4.1 (2022-12-07)

### Enhancements

  * [EXLA] Require Nx ~> 0.4.1
  * [EXLA] Update `XLA` to TF2.11
  * [EXLA.Defn] Send telemetry event after XLA compilation
  * [EXLA.Op] Add optimization barriers as operations

### Bug fixes

  * [EXLA] Validate backend options
  * [EXLA.Backend] Fix `Nx.{any,all}` with `:keep_axes`
  * [EXLA.Backend] Make SVD return `V` instead of `transpose(V)`
  * [EXLA.Backend] Preserve NaNs in `window` and `reduce` operations

## v0.4.0 (2022-10-25)

### Enhancements

  * Support zero copy binaries
  * Redirect group leader for EXLA hooks

### Bug fixes

  * Always hoist `cond` expressions
  * Fix conditional inside `Nx.map`

## v0.3.0 (2022-08-13)

### Enhancements

  * Support `debug: true` option on `defn` compiler
  * Allow specifying preferred clients via the application environment
  * Support new callbacks added in Nx v0.3.0

### Deprecations

  * Deprecate `set_as_nx_default`

## v0.2.3 (2022-07-05)

### Bug fixes

  * Fix predicate handling inside `cond`/`while`
  * Set Nx backend globally

## v0.2.2 (2022-06-15)

### Bug fixes

  * Fix invalid cache expiration when defn received functions as arguments

## v0.2.1 (2022-06-04)

### Enhancements

  * Implement `EXLA.Backend.to_batched_list/3`

### Bug fixes

  * Improve support for non-finite values in `EXLA` compiler
  * Fix segmentation fault while deallocating tensors

## v0.2.0 (2022-04-28)

First release.
