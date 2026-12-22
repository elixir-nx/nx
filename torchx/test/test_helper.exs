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
      {"Nx.acosh/1", "vectorized input", ulps: 1},
      {"Nx.variance/2", "promotes integers to floats", ulps: 1},
      {"Nx.covariance/1", "calculates the covariance of a tensor", ulps: 2},
      {"Nx.covariance/1", "with tensor batch", ulps: 2},
      {"Nx.covariance/2", "uses optional ddof", ulps: 1},
      {"Nx.covariance/2", "population covariance", ulps: 2},
      {"Nx.covariance/2", "promotes integers to floats", ulps: 1},
      {"Nx.covariance/2", "batched input", ulps: 2},
      {"Nx.covariance/2", "complex values", ulps: 1},
      {"Nx.logsumexp/2", "promotes integers to floats", ulps: 1},
      {"Nx.logsumexp/2", "exp scaling factor", ulps: 1},
      {"Nx.logsumexp/2", "keeps the reduced axes", ulps: 1},
      {"Nx.logsumexp/2", "vectorized input", ulps: 1}
    ]
  else
    [
      # x86 results differ from the expected values in the last bits.
      {"Nx.covariance/2", "batched input", ulps: 2},
      {"Nx.covariance/2", "promotes integers to floats", ulps: 1},
      {"Nx.standard_deviation/2", "integers along one axis", ulps: 1},
      {"Nx.standard_deviation/2", "uses optional axes", ulps: 1},
      {"Nx.acosh/1", "complex values", ulps: 1},
      {"Nx.atan2/2", "broadcasts a scalar over named axes", ulps: 1},
      {"Nx.variance/2", "promotes integers to floats", ulps: 1},
      {"Nx.covariance/1", "calculates the covariance of a tensor", ulps: 2},
      {"Nx.covariance/1", "with tensor batch", ulps: 2},
      {"Nx.covariance/2", "uses optional ddof", ulps: 1},
      {"Nx.covariance/2", "population covariance", ulps: 2},
      {"Nx.covariance/2", "sample covariance", ulps: 1},
      {"Nx.covariance/2", "complex values", ulps: 1}
    ]
  end

Nx.Testing.conformance(conformance_ulps)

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
      # Torchx argmax ignores NaN.
      {"Nx.argmax/2", "works with non finites"},
      # Torchx argmin ignores NaN.
      {"Nx.argmin/2", "works with non finites"},
      # Torchx does not support population_count.
      "Nx.population_count/1",
      # Torchx does not support custom reductions.
      "Nx.reduce/4"
    ] ++ mps_all_close_f64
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
