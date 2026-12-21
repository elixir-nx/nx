defmodule Nx.Conformance do
  @moduledoc """
  Runs the same ExUnit tests against an Nx backend.

  Each test passes its inputs and an expected tensor to `assert_conforms/4`.
  The suite checks each result's type, shape, names, and vectorized axes
  before comparing values. It generates one test module per group under
  the caller's module.

      defmodule MyBackend.ConformanceTest do
        use Nx.Conformance,
          backend: MyBackend,
          compiler: MyCompiler,
          exclude: [{{Nx, :reduce, 4}, "callbacks are not supported"}],
          overrides: [{{{Nx, :acosh, 1}, :f64}, [ulps: 1, equal_nan: false]}]
      end

  `:backend` accepts a module or `{module, options}`. Omit `:compiler` to
  leave out the JIT tests. `:groups` defaults to every group and
  `:async` defaults to `false`.

  Each `:exclude` entry pairs a selector with a reason. Select a tag, a group
  (`{:group, :aggregation}`), or a function (`{Nx, :atan2, 2}`). To narrow
  a function selector, pair it with a tag, a list of required tags, or an
  exact case name, such as `{{Nx, :atan2, 2}, "signed zeros"}`.
  The suite does not define excluded tests, so they do not appear in the ExUnit
  report.

  `:overrides` pairs selectors with assertion options. Floating-point and
  complex comparisons default to `ulps: 0, equal_nan: true`. For each test,
  the suite applies matching overrides in order: `:default`, type, group,
  function, function with tags, function with case name, then the test's
  `:conformance_opts` tag.

  Set `:ulps` or `:atol` and `:rtol` to replace the previous tolerance.
  Set `:equal_nan` independently to control whether matching NaNs compare equal.
  """

  @doc false
  def groups do
    [
      :element_wise,
      :aggregation,
      :ordering,
      :arithmetic,
      :window,
      :indexing,
      :linear,
      :shape,
      :linalg
    ]
  end

  defmacro __using__(opts) do
    quote do
      config = Nx.Conformance.Config.validate!(unquote(opts))
      Nx.Conformance.define_tests(__ENV__, config)
    end
  end

  @doc false
  def define_tests(env, config) do
    modules =
      for group <- config.groups do
        module = Module.concat(env.module, group |> Atom.to_string() |> Macro.camelize())

        body =
          quote do
            use Nx.Conformance.Case,
              async: unquote(config.async),
              config: unquote(Macro.escape(config))

            include_group(unquote(group))
          end

        Module.create(module, body, Macro.Env.location(env))
        module
      end

    warn_unmatched(config.exclude, modules, env)
  end

  @doc false
  def warn_unmatched(exclude, modules, env) do
    matched = Enum.flat_map(modules, & &1.__conformance_matched_excludes__())
    stale = for {selector, _} <- exclude, selector not in matched, do: selector

    if stale != [] do
      IO.warn("Nx.Conformance exclude selectors matched no tests: #{inspect(stale)}", env)
    end
  end
end
