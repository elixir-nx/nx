target = System.get_env("EXLA_TARGET", "host")
client = EXLAHelpers.client()

try_starting_epmd? = fn ->
  case :os.type() do
    {:unix, _} ->
      {"", 0} == System.cmd("epmd", ["-daemon"])

    _ ->
      true
  end
end

if System.get_env("DEBUG") in ["1", "true"] do
  IO.gets("Press enter to continue... -- PID: #{System.pid()}")
end

Nx.Defn.global_default_options(compiler: EXLA)

# XLA and the expected values differ in the last bits for these tests.
# Other EXLA tests build tensors at compile time, so EXLA.Backend is the
# default backend of the conformance tests only.
Nx.Testing.conformance(
  [
    # The expected values come from macOS and differ on Linux in the last digit.
    {"Nx.atan/1", "named tensor", ulps: 1},
    {"Nx.cbrt/1", "named tensor", ulps: 1},
    {"Nx.erf/1", "named tensor", ulps: 1},
    {"Nx.erf/1", "scalar", ulps: 1},
    {"Nx.rsqrt/1", "double precision", ulps: 1},
    {"Nx.rsqrt/1", "near zero or one", ulps: 1},
    {"Nx.tan/1", "named tensor", ulps: 1},
    {"Nx.tan/1", "scalar", ulps: 1},
    {"Nx.acosh/1", "complex values", ulps: 1},
    {"Nx.atan2/2", "broadcasts a scalar over named axes", ulps: 1},
    {"Nx.mean/2", "keeps the reduced axis", ulps: 1},
    {"Nx.mean/2", "promotes integers to floats", ulps: 1},
    {"Nx.standard_deviation/2", "keeps the reduced axis", ulps: 1},
    {"Nx.standard_deviation/2", "small spread around a large mean", ulps: 6},
    {"Nx.standard_deviation/2", "uses optional axes", ulps: 1},
    {"Nx.variance/2", "uses optional axes", ulps: 1},
    {"Nx.variance/2", "promotes integers to floats", ulps: 1},
    {"Nx.covariance/1", "calculates the covariance of a tensor", ulps: 1},
    {"Nx.covariance/1", "with tensor batch", ulps: 2},
    {"Nx.covariance/2", "with mean", ulps: 1},
    {"Nx.covariance/2", "with mean batch", ulps: 1},
    {"Nx.covariance/2", "population covariance", ulps: 1},
    {"Nx.covariance/2", "sample covariance", ulps: 1},
    {"Nx.covariance/2", "promotes integers to floats", ulps: 1},
    {"Nx.covariance/2", "batched input", ulps: 1},
    {"Nx.covariance/3", "supplied mean", ulps: 1},
    {"Nx.covariance/3", "mean broadcast over the batch", ulps: 1},
    {"Nx.logsumexp/2", "exp scaling factor", ulps: 1},
    {"Nx.logsumexp/2", "vectorized input", ulps: 1},
    {"Nx.logsumexp/2", "each axis of a named tensor", ulps: 1},
    {"Nx.pow/2", "complex scalars", ulps: 1},
    {"Nx.acosh/1", "complex scalar", ulps: 1},
    {"Nx.exp/1", "complex values", ulps: 1},
    {"Nx.exp/1", "double precision", ulps: 1},
    {"Nx.exp/1", "vectorized input", ulps: 1},
    {"Nx.log/1", "complex scalar", ulps: 1},
    {"Nx.log/1", "complex values", ulps: 1},
    {"Nx.sigmoid/1", "complex scalar", ulps: 1},
    {"Nx.cos/1", "complex scalar", ulps: 1},
    {"Nx.cosh/1", "named tensor", ulps: 1},
    {"Nx.cosh/1", "scalar", ulps: 1},
    {"Nx.sinh/1", "complex scalar", ulps: 1},
    {"Nx.sinh/1", "named tensor", ulps: 1},
    {"Nx.sinh/1", "scalar", ulps: 1},
    {"Nx.tanh/1", "complex scalar", ulps: 1},
    {"Nx.acos/1", "complex scalar", ulps: 1},
    {"Nx.asin/1", "complex scalar", ulps: 1},
    {"Nx.asin/1", "named tensor", ulps: 1},
    {"Nx.asinh/1", "named tensor", ulps: 1},
    {"Nx.asinh/1", "scalar", ulps: 1},
    {"Nx.atanh/1", "complex scalar", ulps: 1},
    {"Nx.atanh/1", "named tensor", ulps: 1},
    {"Nx.sqrt/1", "complex scalar", ulps: 1},
    {"Nx.rsqrt/1", "complex scalar", ulps: 1},
    {"Nx.rsqrt/1", "complex values", ulps: 1},
    {"Nx.log10/1", "powers of ten", ulps: 1},
    {"Nx.erf_inv/1", "named tensor", ulps: 1},
    {"Nx.erf_inv/1", "scalar", ulps: 1},
    {"Nx.erfc/1", "named tensor", ulps: 1},
    {"Nx.erfc/1", "scalar", ulps: 1},
    {"Nx.expm1/1", "NaN and infinity", ulps: 1},
    {"Nx.expm1/1", "compiled", ulps: 1},
    {"Nx.expm1/1", "complex values", ulps: 1},
    {"Nx.expm1/1", "double precision", ulps: 1},
    {"Nx.expm1/1", "keeps axis names", ulps: 1},
    {"Nx.expm1/1", "near zero or one", ulps: 1},
    {"Nx.expm1/1", "promotes integers to floats", ulps: 1},
    {"Nx.expm1/1", "real values", ulps: 1},
    {"Nx.expm1/1", "vectorized input", ulps: 1},
    {"Nx.log1p/1", "complex values", ulps: 1},
    {"Nx.log1p/1", "double precision", ulps: 1},
    {"Nx.log1p/1", "near zero or one", ulps: 1},
    {"Nx.LinAlg.least_squares/3", "overdetermined system", ulps: 1},
    {"Nx.LinAlg.least_squares/3", "underdetermined system", ulps: 1},
    {"Nx.LinAlg.lu/1", "factors of batched matrices multiply back", ulps: 1},
    {"Nx.LinAlg.solve/2", "batched matrix right-hand sides", ulps: 1},
    {"Nx.LinAlg.triangular_solve/3", "integer upper matrix", ulps: 1}
  ],
  backend: EXLA.Backend
)

conformance_exclude =
  Nx.Testing.conformance_exclude([
    # EXLA may return a different NaN index for argmax, which Nx allows.
    {"Nx.argmax/2", "works with non finites"},
    # EXLA may return a different NaN index for argmin, which Nx allows.
    {"Nx.argmin/2", "works with non finites"},
    # EXLA does not support cbrt for complex.
    {"Nx.cbrt/1", "complex scalar"},
    # float32 noise in the zero entries exceeds the 1.0e-9 tolerance.
    {"Nx.fft/2", "Bluestein clause"},
    # XLA reduces a window in an unspecified order, which breaks a reducer that
    # is not associative.
    {"Nx.window_reduce/5", "sum of squares with same padding"},
    # EXLA eigh returns eigenvectors with different signs.
    {"Nx.LinAlg.eigh/2", "eigenvectors of vectorized matrices"},
    # EXLA eigh leaves an orthogonality error of 2.3e-6 on 32x32 float32 matrices.
    {"Nx.LinAlg.eigh/2", "orthonormal eigenvectors for larger matrices"}
  ])

exclude_multi_device =
  if client.device_count > 1 and client.platform == :host, do: [], else: [:multi_device]

exclude =
  case client.platform do
    :tpu ->
      [:unsupported_dilated_window_reduce, :unsupported_64_bit_op, :host_custom_call]

    :host ->
      []

    _ ->
      [:conditional_inside_map_reduce, :host_custom_call]
  end

exclude_cuda = if client.platform == :cuda, do: [:skip_cuda], else: []

case {:os.type(), List.to_string(:erlang.system_info(:system_architecture))} do
  {{:unix, :darwin}, "aarch64" <> _} ->
    Application.put_env(:exla, :is_mac_arm, true)

  _ ->
    Application.put_env(:exla, :is_mac_arm, false)
end

if client.platform == :host and client.device_count == 1 and System.schedulers_online() > 1 do
  IO.puts(
    "To run multi-device tests: XLA_FLAGS=--xla_force_host_platform_device_count=#{System.schedulers_online()} mix test"
  )
end

cuda_required =
  if Map.has_key?(EXLA.Client.get_supported_platforms(), :cuda) do
    []
  else
    [:cuda_required]
  end

distributed_exclude =
  cond do
    :distributed in Keyword.get(ExUnit.configuration(), :exclude, []) ->
      [:distributed]

    Code.ensure_loaded?(:peer) and try_starting_epmd?.() and
        match?({:ok, _}, Node.start(:"primary@127.0.0.1", :longnames)) ->
      {:ok, _pid, node2} = :peer.start(%{name: :"secondary@127.0.0.1"})
      {:ok, _pid, node3} = :peer.start(%{name: :"tertiary@127.0.0.1", args: ~w(-hidden)c})

      for node <- [node2, node3] do
        true = :erpc.call(node, :code, :set_path, [:code.get_path()])
        {:ok, _} = :erpc.call(node, :application, :ensure_all_started, [:nx])
        {:ok, _} = :erpc.call(node, :application, :ensure_all_started, [:exla])
      end

      Application.put_env(:exla, :test_peer_nodes, [node2, node3])
      []

    true ->
      [:distributed]
  end

ExUnit.start(
  exclude:
    [:platform, :integration] ++
      exclude_multi_device ++
      exclude ++ exclude_cuda ++ cuda_required ++ distributed_exclude ++ conformance_exclude,
  include: [platform: String.to_atom(target)],
  assert_receive_timeout: 1000
)
