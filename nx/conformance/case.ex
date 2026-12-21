defmodule Nx.Conformance.Case do
  @moduledoc false
  use ExUnit.CaseTemplate

  alias Nx.Conformance.Config

  using opts do
    quote do
      import Nx.Conformance.Case
      import Nx.Conformance.Assertions
      import Nx.Testing
      import Nx, only: :sigils

      @conformance_config unquote(opts)[:config]
      Module.register_attribute(__MODULE__, :conformance_matched_excludes, accumulate: true)
      @before_compile Nx.Conformance.Case

      setup tags do
        Nx.Conformance.Case.setup_defaults(@conformance_config, tags)
      end
    end
  end

  @cases_path Path.expand("cases", __DIR__)

  @doc """
  Defines the tests of a conformance group in the calling module.

  The group's cases live in `cases/<group>.exs`. The file is compiled in
  the caller, so the cases can use the macros imported by this module.
  """
  defmacro include_group(group) when is_atom(group) do
    path = Path.join(@cases_path, "#{group}.exs")
    quoted = path |> File.read!() |> Code.string_to_quoted!(file: path)

    quote do
      @external_resource unquote(path)
      @moduletag group: unquote(group)
      unquote(quoted)
    end
  end

  def setup_defaults(config, tags) do
    Nx.default_backend(config.backend)
    Nx.Defn.default_options(compiler: config.compiler || Nx.Defn.Evaluator)
    Config.put_overrides(Config.resolve_overrides(config, tags))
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

      if Nx.Conformance.Case.tag_test(__MODULE__, @conformance_config) == :run do
        test unquote(case_name) do
          unquote(block)
        end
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

    matches = Config.match_exclude(config, tags.nx_fun, tags.conformance_case, tags)

    for {selector, _reason} <- matches do
      Module.put_attribute(module, :conformance_matched_excludes, selector)
    end

    exclude? = matches != [] or (tags[:jit] && is_nil(config.compiler))

    if exclude? do
      # Drop the pending tags so they do not apply to the next test.
      Module.delete_attribute(module, :tag)
      :exclude
    else
      :run
    end
  end

  defmacro __before_compile__(env) do
    matched = Module.get_attribute(env.module, :conformance_matched_excludes) |> Enum.uniq()

    quote do
      def __conformance_matched_excludes__, do: unquote(Macro.escape(matched))
    end
  end
end
