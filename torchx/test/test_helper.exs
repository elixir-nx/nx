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
      {"Nx.logsumexp/2", "vectorized input", ulps: 1},
      {"Nx.logsumexp/2", "each axis of a named tensor", ulps: 1},
      {"Nx.pow/2", "complex scalars", ulps: 1},
      {"Nx.acosh/1", "complex scalar", ulps: 1},
      {"Nx.atan2/2", "named tensor and scalar", ulps: 1},
      {"Nx.atan2/2", "scalar and named tensor", ulps: 1},
      {"Nx.fft/2", "axis -1", ulps: 1},
      {"Nx.fft/2", "six elements", ulps: 1},
      {"Nx.rfft/2", "six elements", ulps: 1},
      {"Nx.exp/1", "NaN and infinity", ulps: 1},
      {"Nx.exp/1", "keeps axis names", ulps: 1},
      {"Nx.exp/1", "promotes integers to floats", ulps: 1},
      {"Nx.exp/1", "real values", ulps: 1},
      {"Nx.exp/1", "vectorized input", ulps: 1},
      {"Nx.log/1", "promotes integers to floats", ulps: 1},
      {"Nx.sigmoid/1", "complex scalar", ulps: 1},
      {"Nx.cos/1", "complex scalar", ulps: 1},
      {"Nx.tan/1", "complex scalar", ulps: 1},
      {"Nx.sinh/1", "complex scalar", ulps: 1},
      {"Nx.tanh/1", "complex scalar", ulps: 1},
      {"Nx.acos/1", "complex scalar", ulps: 1},
      {"Nx.asin/1", "complex scalar", ulps: 1},
      {"Nx.atan/1", "complex scalar", ulps: 1},
      {"Nx.asinh/1", "complex scalar", ulps: 1},
      {"Nx.sqrt/1", "complex scalar", ulps: 1},
      {"Nx.cbrt/1", "complex scalar", ulps: 1},
      {"Nx.log/2", "integer base", ulps: 1},
      {"Nx.expm1/1", "NaN and infinity", ulps: 1},
      {"Nx.expm1/1", "keeps axis names", ulps: 1},
      {"Nx.expm1/1", "promotes integers to floats", ulps: 1},
      {"Nx.expm1/1", "real values", ulps: 1},
      {"Nx.expm1/1", "vectorized input", ulps: 1},
      {"Nx.log1p/1", "vectorized input", ulps: 1},
      {"Nx.LinAlg.norm/2", ":axes and :keep_axes options", ulps: 1},
      {"Nx.LinAlg.least_squares/3", "overdetermined system", ulps: 1},
      {"Nx.LinAlg.least_squares/3", "underdetermined system", ulps: 1},
      {"Nx.LinAlg.solve/2", "batched matrix right-hand sides", ulps: 1},
      {"Nx.LinAlg.triangular_solve/3", "integer upper matrix", ulps: 1},
      {"Nx.LinAlg.pinv/2", "vector", ulps: 1}
    ]
  else
    [
      # x86 results differ from the expected values in the last bits.
      {"Nx.log/1", "complex values", ulps: 1},
      {"Nx.acos/1", "complex scalar", ulps: 1},
      {"Nx.acosh/1", "named tensor", ulps: 1},
      {"Nx.asin/1", "named tensor", ulps: 1},
      {"Nx.atan/1", "named tensor", ulps: 1},
      {"Nx.atanh/1", "named tensor", ulps: 1},
      {"Nx.atanh/1", "scalar", ulps: 1},
      {"Nx.erf/1", "named tensor", ulps: 1},
      {"Nx.erf/1", "scalar", ulps: 1},
      {"Nx.erfc/1", "named tensor", ulps: 2},
      {"Nx.erfc/1", "scalar", ulps: 1},
      {"Nx.exp/1", "complex scalar", ulps: 1},
      {"Nx.exp/1", "complex values", ulps: 1},
      {"Nx.sinh/1", "named tensor", ulps: 1},
      {"Nx.sqrt/1", "near zero or one", ulps: 1},
      {"Nx.tan/1", "named tensor", ulps: 1},
      {"Nx.tan/1", "scalar", ulps: 1},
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
      {"Nx.covariance/2", "complex values", ulps: 1},
      {"Nx.divide/2", "complex scalars", ulps: 1},
      {"Nx.pow/2", "complex scalars", ulps: 1},
      {"Nx.exp/1", "vectorized input", ulps: 1},
      {"Nx.sigmoid/1", "complex scalar", ulps: 1},
      {"Nx.cos/1", "complex scalar", ulps: 1},
      {"Nx.tan/1", "complex scalar", ulps: 1},
      {"Nx.cosh/1", "complex scalar", ulps: 1},
      {"Nx.sinh/1", "complex scalar", ulps: 1},
      {"Nx.tanh/1", "complex scalar", ulps: 1},
      {"Nx.asin/1", "complex scalar", ulps: 2},
      {"Nx.atanh/1", "complex scalar", ulps: 1},
      {"Nx.sqrt/1", "complex scalar", ulps: 1},
      {"Nx.rsqrt/1", "complex scalar", ulps: 1},
      {"Nx.cbrt/1", "complex scalar", ulps: 1},
      {"Nx.erf_inv/1", "named tensor", ulps: 1},
      {"Nx.erf_inv/1", "scalar", ulps: 1},
      {"Nx.expm1/1", "double precision", ulps: 1},
      {"Nx.expm1/1", "near zero or one", ulps: 1},
      {"Nx.log1p/1", "double precision", ulps: 1},
      {"Nx.log1p/1", "near zero or one", ulps: 1},
      {"Nx.LinAlg.determinant/1", "5x5 integer matrix", ulps: 1},
      {"Nx.LinAlg.determinant/1", "batched matrices", ulps: 2},
      {"Nx.LinAlg.least_squares/3", "overdetermined system", ulps: 1},
      {"Nx.LinAlg.least_squares/3", "underdetermined system", ulps: 1},
      {"Nx.LinAlg.lu/1", "u of a 3x3 matrix", ulps: 2},
      {"Nx.LinAlg.lu/1", "u of batched matrices", ulps: 1},
      {"Nx.LinAlg.lu/1", "u of vectorized matrices", ulps: 1},
      {"Nx.LinAlg.lu/1", "factors of batched matrices multiply back", ulps: 2},
      {"Nx.LinAlg.matrix_power/2", "inverse", ulps: 1},
      {"Nx.LinAlg.solve/2", "batched matrix right-hand sides", ulps: 1},
      {"Nx.LinAlg.triangular_solve/3", "integer upper matrix", ulps: 1}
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

# MPS does not support conjugate for complex.
mps_conjugate = if device_is_mps, do: [{"Nx.conjugate/1", "integer"}], else: []

# MPS does not support conjugate for complex, which these linear algebra tests need.
mps_linalg_conjugate =
  if device_is_mps do
    [
      {"Nx.LinAlg.cholesky/1", "random positive definite matrices reconstruct"},
      {"Nx.LinAlg.determinant/1", "complex anti-diagonal matrix"},
      {"Nx.LinAlg.invert/1", "complex matrix"},
      {"Nx.LinAlg.lu/1", "random factorizable matrices reconstruct"},
      {"Nx.LinAlg.matrix_power/2", "complex matrix with negative exponent"},
      {"Nx.LinAlg.solve/2", "complex matrix"}
    ]
  else
    []
  end

# On MPS, eigh of close eigenvalues raises "Tensor has been deallocated".
mps_eigh =
  if device_is_mps do
    [{"Nx.LinAlg.eigh/2", "orthonormal eigenvectors when eigenvalues are close"}]
  else
    []
  end

# MPS index_put does not support complex or s64.
mps_index_put =
  if device_is_mps do
    [
      {"Nx.indexed_add/3", "complex updates"},
      {"Nx.indexed_add/4", "s64 updates widen an s32 target"}
    ]
  else
    []
  end

# On CPU, Torchx round rounds ties to even.
cpu_round = if device_is_mps, do: [], else: [{"Nx.round/1", "named tensor"}]

# On x86, Torchx converts non-finite floats to integers differently.
x86_non_finite_to_integer =
  if String.starts_with?(List.to_string(:erlang.system_info(:system_architecture)), "x86_64") do
    [
      {"Nx.as_type/2", "non-finite values to s32"},
      {"Nx.as_type/2", "non-finite values to u8"}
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
      "Nx.reduce/4",
      # Torchx does not support count_leading_zeros.
      "Nx.count_leading_zeros/1",
      # Torchx does not support complex values for expm1.
      {"Nx.expm1/1", "complex values"},
      # Torchx does not support complex values for log1p.
      {"Nx.log1p/1", "complex values"},
      # Torchx sign returns 0 for NaN.
      {"Nx.sign/1", "returns NaN for NaN"},
      # Float32 noise in the zero entries exceeds the 1.0e-9 tolerance.
      {"Nx.fft/2", "Bluestein clause"},
      # Torchx does not support window_reduce.
      "Nx.window_reduce/5",
      # Torchx raises a shape mismatch when slicing with a tensor index.
      {"Nx.slice/3", "access with tensor indices"},
      # Torchx index_put reads some unsigned index types as a mask.
      {"Nx.indexed_add/3", "all integer types in indices"},
      # Torchx cannot create a complex iota.
      {"Nx.conv/3", "complex tensor or kernel"},
      # Torchx does not support :batch_group_size, which vectorized conv needs.
      {"Nx.conv/2", "vectorized inputs"},
      # Torchx to_binary pads sub-byte tensors to whole bytes.
      {"Nx.from_binary/2", "round-trips sub-byte tensors whose binary is not byte-aligned"},
      # Torchx lu returns the permutation matrix as f32.
      {"Nx.LinAlg.lu/1", "p of a 3x3 matrix"},
      {"Nx.LinAlg.lu/1", "p of a singular matrix"},
      {"Nx.LinAlg.lu/1", "p of batched matrices"},
      {"Nx.LinAlg.lu/1", "p of vectorized matrices"},
      # Torchx eigh orders eigenvalues differently.
      {"Nx.LinAlg.eigh/2", "eigenvalues of vectorized matrices"},
      {"Nx.LinAlg.eigh/2", "eigenvectors of vectorized matrices"},
      {"Nx.LinAlg.eigh/2", "Hermitian matrix"},
      {"Nx.LinAlg.eigh/2", "random matrices with different eigenvalues"},
      {"Nx.LinAlg.eigh/2", "random matrices with close eigenvalues"},
      {"Nx.LinAlg.eigh/2", "converges to f64 precision"},
      {"Nx.LinAlg.eigh/2", "default eps reaches the precision of the input type"},
      # Torchx eigh returns different small eigenvalues.
      {"Nx.LinAlg.eigh/2", "keeps eigenvalues that are small only in absolute terms"},
      # Torchx eigh orthogonality error is about 1.0e-6 on 32x32 float32 matrices.
      {"Nx.LinAlg.eigh/2", "orthonormal eigenvectors for larger matrices"},
      # Torchx pinv returns large values for zero singular values.
      {"Nx.LinAlg.pinv/2", "zero singular values"},
      # Torchx svd returns singular vectors with different signs.
      {"Nx.LinAlg.svd/2", "u of a diagonal matrix"},
      {"Nx.LinAlg.svd/2", "vt of a diagonal matrix"},
      # Torchx qr does not support integer input.
      {"Nx.LinAlg.qr/2", "q of vectorized integer matrices"},
      {"Nx.LinAlg.qr/2", "r of vectorized integer matrices"},
      # Torchx qr returns different signs for complex input.
      {"Nx.LinAlg.qr/2", "complex matrix"},
      # Torchx qr does not support f16.
      {"Nx.LinAlg.qr/2", "wide and rank deficient f16 matrices"},
      # Torchx determinant does not support f16.
      {"Nx.LinAlg.determinant/1", "linearly dependent rows give 0"},
      {"Nx.LinAlg.invert/1", "keeps the input type"},
      # Torchx does not support left_side: false.
      {"Nx.LinAlg.triangular_solve/3",
       "lower, upper, right side and transposed solutions reconstruct"},
      {"Nx.LinAlg.triangular_solve/3", "conjugate transform of real matrices"},
      {"Nx.LinAlg.triangular_solve/3", "right side"},
      # Torchx triangular_solve rejects these batched inputs.
      {"Nx.LinAlg.triangular_solve/3", "batched input"},
      {"Nx.LinAlg.triangular_solve/3", "distinct vectorized axes"},
      # Torchx triangular_solve does not support f16.
      {"Nx.LinAlg.triangular_solve/3", "f16 matrices"}
    ] ++
      mps_all_close_f64 ++
      mps_conjugate ++
      mps_linalg_conjugate ++
      mps_eigh ++ mps_index_put ++ cpu_round ++ x86_non_finite_to_integer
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
