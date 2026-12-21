default_device = System.get_env("TORCHX_DEFAULT_DEVICE", "cpu") |> String.to_existing_atom()

Application.put_env(:nx, :default_backend, {Torchx.Backend, device: default_device})

skip_apple_arm64 = Application.get_env(:torchx, :is_apple_arm64)
device_is_mps = default_device == :mps

# The expected values of the conformance tests differ from the results in the
# last bits.
conformance_ulps =
  if device_is_mps do
    [
      {"Nx.acosh/1", "real values", ulps: 1},
      {"Nx.acosh/1", "vectorized input", ulps: 1}
    ]
  else
    [
      {"Nx.acosh/1", "complex values", ulps: 1},
      {"Nx.atan2/2", "broadcasts a scalar over named axes", ulps: 1}
    ]
  end

Nx.Testing.conformance(conformance_ulps)

# On MPS, all_close returns a tensor that logical_and rejects as its first
# argument, so assert_equal raises on the result.
mps_all_close_logical_and =
  if device_is_mps do
    [
      {"Nx.all_close/2", "shifted integers"},
      {"Nx.all_close/3", "custom tolerances"},
      {"Nx.all_close/3", "infinite values"},
      {"Nx.all_close/3", "integer inputs"},
      {"Nx.all_close/3", "broadcasts named axes"},
      {"Nx.all_close/3", "nan values"},
      {"Nx.all_close/3", "nan values with equal_nan"},
      {"Nx.all_close/3", "values outside the default tolerance"},
      {"Nx.all_close/3", "values within the default tolerance"}
    ]
  else
    []
  end

# On MPS, all_close of vectorized inputs casts to f64.
mps_all_close_f64 =
  if device_is_mps do
    [
      {"Nx.all_close/2", "different vectorized axes"},
      {"Nx.all_close/2", "vectorized input"}
    ]
  else
    []
  end

conformance_exclude =
  Nx.Testing.conformance_exclude(
    [
      # Torchx does not support population_count.
      "Nx.population_count/1",
      # Torchx does not support custom reductions.
      "Nx.reduce/4"
    ] ++ mps_all_close_f64 ++ mps_all_close_logical_and
  )

ExUnit.start(
  exclude:
    [
      # Torchx has no compiler.
      :jit,
      # MPS does not support f64 and c128.
      f64: device_is_mps,
      c128: device_is_mps,
      skip_apple_arm64: skip_apple_arm64,
      mps_f64_not_supported: device_is_mps,
      mps_round_difference: device_is_mps
    ] ++ conformance_exclude
)
