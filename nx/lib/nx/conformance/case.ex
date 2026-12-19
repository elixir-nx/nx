defmodule Nx.Conformance.Case do
  @moduledoc false
  use ExUnit.CaseTemplate

  alias Nx.Conformance.Config

  using opts do
    quote do
      import Nx.Conformance.Case
      import Nx.Conformance.Assertions
      import Nx.Testing

      @conformance_config unquote(opts)[:config]
      Module.register_attribute(__MODULE__, :conformance_matched_skips, accumulate: true)
      @before_compile Nx.Conformance.Case

      setup tags do
        Nx.Conformance.Case.setup_defaults(@conformance_config, tags)
      end
    end
  end

  def setup_defaults(config, tags) do
    Nx.default_backend(config.backend)
    Nx.Defn.default_options(compiler: config.compiler || Nx.Defn.Evaluator)
    Config.put_tolerance(Config.resolve_tolerance(config, tags))
    :ok
  end

  defmacro conformance_describe(description \\ nil, mfa, do: block) do
    quote do
      {module, function, arity} = mfa = unquote(mfa)
      description = unquote(description) || Exception.format_mfa(module, function, arity)

      describe description do
        @describetag nx_fun: mfa, mfa: mfa
        unquote(block)
      end
    end
  end

  defmacro conformance_test(case_name, do: block) do
    quote do
      @tag conformance_case: unquote(case_name), case_name: unquote(case_name)
      Nx.Conformance.Case.tag_test(__MODULE__, @conformance_config)

      test unquote(case_name) do
        unquote(block)
      end
    end
  end

  def tag_test(module, config) do
    tags =
      for attribute <- [:moduletag, :describetag, :tag],
          tag <- Enum.reverse(Module.get_attribute(module, attribute)),
          entry <- List.wrap(tag),
          into: %{} do
        if is_atom(entry), do: {entry, true}, else: entry
      end

    if dtype = Config.dtype(tags) do
      Module.put_attribute(module, :tag, dtype: dtype, nx_fun_type: {tags.nx_fun, dtype})
    end

    matches = Config.match_skip(config, tags.nx_fun, tags.conformance_case, tags)

    for {selector, _reason} <- matches do
      Module.put_attribute(module, :conformance_matched_skips, selector)
    end

    case matches do
      [{_, reason} | _] ->
        Module.put_attribute(module, :tag, skip: reason)

      [] ->
        if tags[:jit] && is_nil(config.compiler) do
          Module.put_attribute(module, :tag, skip: "no compiler configured")
        end
    end
  end

  defmacro __before_compile__(env) do
    matched = Module.get_attribute(env.module, :conformance_matched_skips) |> Enum.uniq()

    quote do
      def __conformance_matched_skips__, do: unquote(Macro.escape(matched))
    end
  end
end
