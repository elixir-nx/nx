defmodule Nx.Conformance.ConfigTest do
  use ExUnit.Case, async: true

  alias Nx.Conformance.{Assertions, Config}

  @atan2 {Nx, :atan2, 2}
  @tags %{
    group: :element_wise,
    nx_fun: @atan2,
    conformance_case: "signed zeros",
    f64: true,
    signed_zero: true
  }

  defp config(opts), do: Config.validate!([backend: Nx.BinaryBackend] ++ opts)

  test "validates the backend, compiler and group options" do
    assert_raise ArgumentError, fn -> Config.validate!([]) end

    for opts <- [
          [backend: {Nx.BinaryBackend, :invalid}],
          [compiler: String],
          [async: nil],
          [groups: []],
          [groups: [:missing]],
          [groups: [:aggregation, :aggregation]],
          [tolerance: [default: [ulps: 1]]],
          [unknown: true]
        ] do
      assert_raise ArgumentError, fn ->
        Config.validate!(Keyword.put_new(opts, :backend, Nx.BinaryBackend))
      end
    end
  end

  test "rejects malformed selectors and reasons" do
    for selector <- [
          ~r/zeros/,
          {@atan2, ~r/zeros/},
          {@atan2, nil},
          {@atan2, []},
          {@atan2, [:f64, 1]},
          {Nx, :atan2, -1}
        ] do
      assert_raise ArgumentError, fn -> config(exclude: [{selector, "reason"}]) end
      assert_raise ArgumentError, fn -> config(overrides: [{selector, [ulps: 2]}]) end
    end

    assert_raise ArgumentError, fn -> config(exclude: [jit: true]) end
    assert_raise ArgumentError, fn -> config(exclude: [:jit]) end
    assert_raise ArgumentError, fn -> config(overrides: [unknown: [ulps: 1]]) end
  end

  test "matches all overlapping selectors, requiring every tag and an exact name" do
    matching = [
      :f64,
      {:group, :element_wise},
      @atan2,
      {@atan2, :signed_zero},
      {@atan2, [:signed_zero, :f64]},
      {@atan2, "signed zeros"}
    ]

    other = [
      :f32,
      {:group, :aggregation},
      {Nx, :atan2, 1},
      {{Nx, :acosh, 1}, :f64},
      {@atan2, [:jit, :f64]},
      {@atan2, "zeros"}
    ]

    exclude = for selector <- matching ++ other, do: {selector, "reason"}
    matches = Config.match_exclude(config(exclude: exclude), @atan2, "signed zeros", @tags)
    assert Enum.map(matches, &elem(&1, 0)) == matching
  end

  test "more specific tolerances replace the whole previous spec regardless of order" do
    layers = [
      {:default, [ulps: 5]},
      {:f64, [atol: 1.0e-8, rtol: 0]},
      {{:group, :element_wise}, [ulps: 3]},
      {@atan2, [atol: 1.0e-9]},
      {{@atan2, [:f64, :signed_zero]}, [ulps: 2]},
      {{@atan2, "signed zeros"}, [rtol: 1.0e-10]}
    ]

    defaults = %{tolerance: [ulps: 0], equal_nan: true}
    assert Config.resolve_overrides(config([]), @tags) == defaults
    assert Config.resolve_overrides(config(overrides: [f32: [ulps: 2]]), @tags) == defaults

    for count <- 1..length(layers) do
      entries = Enum.take(layers, count)
      {_, expected} = List.last(entries)

      for overrides <- [entries, Enum.reverse(entries)] do
        resolved = Config.resolve_overrides(config(overrides: overrides), @tags)
        assert Keyword.equal?(resolved.tolerance, expected)
      end
    end

    tags = Map.put(@tags, :conformance_opts, ulps: 0)
    assert Config.resolve_overrides(config(overrides: layers), tags) == defaults
  end

  test "resolves NaN handling independently of the tolerance for each case" do
    config =
      config(
        overrides: [
          {:default, [ulps: 2, equal_nan: false]},
          {@atan2, [atol: 1.0e-6]},
          {{@atan2, "signed zeros"}, [equal_nan: true]}
        ]
      )

    assert Config.resolve_overrides(config, @tags) == %{
             tolerance: [atol: 1.0e-6],
             equal_nan: true
           }

    other = %{@tags | conformance_case: "other"}

    assert Config.resolve_overrides(config, other) == %{
             tolerance: [atol: 1.0e-6],
             equal_nan: false
           }

    tags = Map.put(@tags, :conformance_opts, equal_nan: false)
    assert Config.resolve_overrides(config, tags) == Config.resolve_overrides(config, other)
  end

  test "validates configured and per-test assertion options" do
    for spec <- [
          [],
          [ulps: -1],
          [ulps: 1.5],
          [ulps: 0, rtol: 0],
          [ulps: 1, atol: 0, equal_nan: false],
          [equal_nan: nil],
          [skip: "unsupported"],
          [atol: -1],
          [rtol: nil],
          [eps: 1]
        ] do
      assert_raise ArgumentError, fn -> config(overrides: [default: spec]) end

      assert_raise ArgumentError, fn ->
        Config.resolve_overrides(config([]), Map.put(@tags, :conformance_opts, spec))
      end
    end
  end

  test "only the matching case rejects matching NaNs" do
    config = config(overrides: [{{@atan2, "signed zeros"}, [equal_nan: false]}])
    input = Nx.tensor([:nan])
    Nx.Conformance.Case.setup_defaults(config, @tags)

    assert_raise ExUnit.AssertionError, fn ->
      Assertions.assert_conforms(&Function.identity/1, [input], input)
    end

    Nx.Conformance.Case.setup_defaults(config, %{@tags | conformance_case: "other"})
    Assertions.assert_conforms(&Function.identity/1, [input], input)
  end

  test "setup sets defaults only in the test process" do
    Nx.Conformance.Case.setup_defaults(config([]), @tags)
    assert Config.get_tolerance() == [ulps: 0]
    assert Nx.default_backend() == {Nx.BinaryBackend, []}
    assert Nx.Defn.default_options() == [compiler: Nx.Defn.Evaluator]
    assert Task.async(&Config.get_tolerance/0) |> Task.await() == nil

    assert_raise ExUnit.AssertionError, fn ->
      Nx.Testing.assert_all_close(Nx.tensor(1.0), Nx.add(1.0, Nx.Constants.epsilon(:f32)))
    end
  end

  @exclude [
    {{@atan2, "signed zeros"}, "signed zero is unsupported"},
    {:signed_zero, "overlaps the case selector"},
    {:callback_fun, "callbacks are unsupported"},
    {:missing, "unused"},
    {:also_missing, "also unused"}
  ]

  config = Config.validate!(backend: Nx.BinaryBackend, exclude: @exclude)

  defmodule ElementWise do
    use Nx.Conformance.Case, config: config, register: false
    include_group(:element_wise)

    conformance_describe "custom description", {Nx, :atan2, 2} do
      conformance_test "custom case" do
        :ok
      end
    end
  end

  defmodule Aggregation do
    use Nx.Conformance.Case, config: config, register: false
    include_group(:aggregation)
  end

  defmodule Unexcluded do
    use Nx.Conformance.Case,
      config: Config.validate!(backend: Nx.BinaryBackend, compiler: Nx.Defn.Evaluator),
      register: false

    include_group(:element_wise)
  end

  test "uses the formatted MFA unless the caller supplies a description" do
    tests = ElementWise.__ex_unit__().tests
    assert Enum.any?(tests, &(&1.name == :"test Nx.atan2/2 all four quadrants"))
    custom = Enum.find(tests, &(&1.name == :"test custom description custom case"))
    assert custom.tags.nx_fun == @atan2
  end

  test "generates tags before ExUnit runs setup" do
    tags = Enum.map(Unexcluded.__ex_unit__().tests, & &1.tags)
    signed = Enum.find(tags, & &1[:signed_zero])
    assert signed.group == :element_wise
    assert signed.mfa == @atan2
    assert signed.nx_fun == @atan2
    assert signed.nx_fun_type == {@atan2, :f64}
    assert signed.dtype == :f64
    assert signed.case_name == "signed zeros"
    assert signed.conformance_case == "signed zeros"
    refute Enum.any?(tags, & &1[:skip])
  end

  test "does not define excluded tests or leak their tags" do
    tests = ElementWise.__ex_unit__().tests ++ Aggregation.__ex_unit__().tests
    tags = Enum.map(tests, & &1.tags)

    refute Enum.any?(tags, &(&1[:signed_zero] || &1[:callback_fun] || &1[:jit] || &1[:skip]))
    refute Enum.any?(tests, &(&1.name == :"test Nx.atan2/2 signed zeros"))
    assert Enum.any?(tests, &(&1.name == :"test Nx.atan2/2 all four quadrants"))

    assert length(Unexcluded.__ex_unit__().tests) > length(ElementWise.__ex_unit__().tests)
  end

  test "warns once for stale selectors across both groups" do
    output =
      ExUnit.CaptureIO.capture_io(:stderr, fn ->
        Nx.Conformance.warn_unmatched(@exclude, [ElementWise, Aggregation], __ENV__)
      end)

    assert output =~ "exclude selectors matched no tests: [:missing, :also_missing]"
  end

  test "JIT tests trace the target function once with tensor arguments" do
    Nx.Conformance.Case.setup_defaults(config(compiler: Nx.Defn.Evaluator), @tags)

    fun = fn input ->
      send(self(), {:input, input.data.__struct__})
      Nx.acosh(input)
    end

    Assertions.assert_conforms(fun, [Nx.tensor([2.0])], Nx.tensor([1.3169579]), jit: true)
    assert_received {:input, Nx.Defn.Expr}
    refute_received {:input, _}
  end

  defmodule CopyOnlyBackend do
    defstruct [:binary]

    def init(opts), do: opts

    def from_binary(tensor, binary, _opts) do
      %{tensor | data: %__MODULE__{binary: binary}}
    end

    def backend_copy(tensor, Nx.BinaryBackend, opts) do
      send(self(), {:copy, Nx.default_backend(), Nx.Defn.default_options()})
      Nx.BinaryBackend.from_binary(tensor, tensor.data.binary, opts)
    end
  end

  describe "assertions" do
    setup do
      Nx.default_backend(CopyOnlyBackend)
      Nx.Defn.default_options(compiler: Nx.Defn.Debug, debug: true)
      :ok
    end

    test "restores the previous backend and compiler options on error" do
      assert_raise RuntimeError, "reference failed", fn ->
        Assertions.on_host(fn ->
          assert Nx.default_backend() == {Nx.BinaryBackend, []}
          assert Nx.Defn.default_options() == [compiler: Nx.Defn.Evaluator]
          raise "reference failed"
        end)
      end

      assert Nx.default_backend() == {CopyOnlyBackend, []}
      assert Nx.Defn.default_options() == [compiler: Nx.Defn.Debug, debug: true]
    end

    test "copies each device result and expected tensor once and returns the host tensor" do
      for value <- [1.0, 42] do
        assert %Nx.Tensor{data: %Nx.BinaryBackend{}} =
                 Assertions.assert_conforms(fn -> Nx.tensor([value]) end, [], Nx.tensor([value]))

        assert_received {:copy, {Nx.BinaryBackend, []}, [compiler: Nx.Defn.Evaluator]}
        assert_received {:copy, {Nx.BinaryBackend, []}, [compiler: Nx.Defn.Evaluator]}
        refute_received {:copy, _, _}
      end

      assert Nx.default_backend() == {CopyOnlyBackend, []}
      assert Nx.Defn.default_options() == [compiler: Nx.Defn.Debug, debug: true]
    end

    test "compares each tensor in a container" do
      expected = {Nx.tensor([1, 2]), %{value: Nx.tensor([3.0])}}

      assert {%Nx.Tensor{data: %Nx.BinaryBackend{}}, %{value: %Nx.Tensor{}}} =
               Assertions.assert_conforms(fn -> expected end, [], expected)

      assert_raise ExUnit.AssertionError, ~r/Tensor assertion failed/, fn ->
        Assertions.assert_conforms(
          fn -> {Nx.tensor([1, 2]), %{value: Nx.tensor([3.0])}} end,
          [],
          {Nx.tensor([1, 3]), %{value: Nx.tensor([3.0])}}
        )
      end

      assert_raise ExUnit.AssertionError, ~r/expected/, fn ->
        Assertions.assert_conforms(
          fn -> {Nx.tensor([1])} end,
          [],
          {Nx.tensor([1]), Nx.tensor([2])}
        )
      end
    end

    test "uses the host input and result for failure diagnostics" do
      input = Nx.tensor([1.0])

      assert_raise ExUnit.AssertionError, ~r/max absolute difference: 1.0/, fn ->
        Assertions.assert_conforms(
          fn
            %Nx.Tensor{data: %CopyOnlyBackend{}} -> Nx.tensor([2.0])
            host -> host
          end,
          [input],
          Nx.tensor([1.0])
        )
      end

      assert_received {:copy, {Nx.BinaryBackend, []}, [compiler: Nx.Defn.Evaluator]}
      assert_received {:copy, {Nx.BinaryBackend, []}, [compiler: Nx.Defn.Evaluator]}
      assert_received {:copy, {Nx.BinaryBackend, []}, [compiler: Nx.Defn.Evaluator]}
      refute_received {:copy, _, _}
      assert Nx.default_backend() == {CopyOnlyBackend, []}
      assert Nx.Defn.default_options() == [compiler: Nx.Defn.Debug, debug: true]
    end

    test "rejects mismatched types, shapes, names and vectorized axes" do
      Assertions.on_host(fn ->
        expected = Nx.tensor([1.0])

        for actual <- [
              Nx.tensor([1]),
              Nx.tensor(1.0),
              Nx.tensor([1.0], names: [:x]),
              Nx.vectorize(Nx.tensor([[1.0]]), :batch)
            ] do
          assert_raise ExUnit.AssertionError, fn ->
            Assertions.assert_metadata(actual, expected)
          end
        end
      end)
    end
  end
end
