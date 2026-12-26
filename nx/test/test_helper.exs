# The complex acosh differs from the expected values by one ulp.
Nx.Testing.conformance([
  # The Linux and Windows math libraries differ from macOS in the last digit.
  {"Nx.acos/1", "named tensor", ulps: 1},
  {"Nx.acosh/1", "named tensor", ulps: 1},
  {"Nx.asin/1", "named tensor", ulps: 1},
  {"Nx.atan/1", "named tensor", ulps: 1},
  {"Nx.atanh/1", "named tensor", ulps: 1},
  {"Nx.atanh/1", "scalar", ulps: 1},
  {"Nx.erf/1", "named tensor", ulps: 1},
  {"Nx.erf/1", "scalar", ulps: 1},
  {"Nx.erfc/1", "named tensor", ulps: 2},
  {"Nx.erfc/1", "scalar", ulps: 2},
  {"Nx.sinh/1", "named tensor", ulps: 1},
  {"Nx.tan/1", "named tensor", ulps: 1},
  {"Nx.tan/1", "scalar", ulps: 1},
  {"Nx.acosh/1", "complex values", ulps: 1},
  # The expected values are correctly rounded; Complex can be one ulp away.
  {"Nx.expm1/1", "near zero or one", ulps: 1},
  {"Nx.log1p/1", "near zero or one", ulps: 1}
])

ExUnit.start(assert_receive_timeout: 1000)

try_starting_epmd? = fn ->
  case :os.type() do
    {:unix, _} ->
      {"", 0} == System.cmd("epmd", ["-daemon"])

    _ ->
      true
  end
end

cond do
  :distributed in Keyword.get(ExUnit.configuration(), :exclude, []) ->
    :ok

  Code.ensure_loaded?(:peer) and try_starting_epmd?.() and
      match?({:ok, _}, Node.start(:"primary@127.0.0.1", :longnames)) ->
    {:ok, _pid, node2} = :peer.start(%{name: :"secondary@127.0.0.1"})
    {:ok, _pid, node3} = :peer.start(%{name: :"tertiary@127.0.0.1", args: ~w(-hidden)c})

    for node <- [node2, node3] do
      true = :erpc.call(node, :code, :set_path, [:code.get_path()])
      {:ok, _} = :erpc.call(node, :application, :ensure_all_started, [:nx])
    end

  true ->
    ExUnit.configure(exclude: [:distributed])
end
