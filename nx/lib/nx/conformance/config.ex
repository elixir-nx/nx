defmodule Nx.Conformance.Config do
  @moduledoc false

  @types ~w(s2 s4 s8 s16 s32 s64 u2 u4 u8 u16 u32 u64 f8 f8_e4m3fn f16 bf16 f32 f64 c64 c128)a
  @tolerance_key {Nx.Testing, :default_tolerance}

  def validate!(opts) do
    groups = Keyword.keys(Nx.Conformance.groups())

    config =
      opts
      |> Keyword.validate!(
        backend: nil,
        compiler: nil,
        groups: groups,
        async: false,
        skip: [],
        tolerance: []
      )
      |> Map.new()

    {backend, options} =
      case config.backend do
        {module, options} -> {module, options}
        module -> {module, []}
      end

    unless exports?(backend, :init, 1) and Keyword.keyword?(options) do
      raise ArgumentError, "expected :backend to be an Nx backend or {backend, options}"
    end

    unless is_nil(config.compiler) or exports?(config.compiler, :__jit__, 5) do
      raise ArgumentError, "expected :compiler to be an Nx compiler or nil"
    end

    unless is_list(config.groups) and config.groups != [] and
             config.groups -- groups == [] do
      raise ArgumentError, "expected :groups to be a non-empty subset of #{inspect(groups)}"
    end

    unless is_boolean(config.async), do: raise(ArgumentError, "expected :async to be a boolean")

    skip = entries!(config.skip, :skip)

    for {selector, reason} <- skip do
      unless valid_selector?(selector) and is_binary(reason) and reason != "" do
        raise ArgumentError, "invalid skip selector or reason: #{inspect({selector, reason})}"
      end
    end

    tolerance = entries!(config.tolerance, :tolerance)

    for {selector, spec} <- tolerance do
      unless selector in [:default | @types] or (is_tuple(selector) and valid_selector?(selector)) do
        raise ArgumentError, "invalid tolerance selector: #{inspect(selector)}"
      end

      validate_tolerance!(spec)
    end

    %{config | skip: skip, tolerance: Enum.sort_by(tolerance, &priority/1, :desc)}
  end

  defp exports?(module, name, arity) do
    is_atom(module) and Code.ensure_loaded?(module) and function_exported?(module, name, arity)
  end

  defp entries!(entries, key) do
    unless (is_list(entries) or is_non_struct_map(entries)) and
             Enum.all?(entries, &match?({_, _}, &1)) do
      raise ArgumentError, "expected #{inspect(key)} to contain selector/value pairs"
    end

    Enum.to_list(entries)
  end

  defp valid_selector?({:group, group}), do: valid_tag?(group)

  defp valid_selector?({module, fun, arity}),
    do: valid_tag?(module) and valid_tag?(fun) and arity in 0..255

  defp valid_selector?({{_, _, _} = mfa, filter}) do
    valid_selector?(mfa) and
      (is_binary(filter) or valid_tag?(filter) or
         (is_list(filter) and filter != [] and Enum.all?(filter, &valid_tag?/1)))
  end

  defp valid_selector?(tag), do: valid_tag?(tag)

  defp valid_tag?(tag), do: is_atom(tag) and tag not in [nil, true, false]

  defp validate_tolerance!(spec) do
    unless Keyword.keyword?(spec) and spec != [] and
             Enum.all?(spec, fn
               {:ulps, n} -> is_integer(n) and n >= 0 and length(spec) == 1
               {key, n} -> key in [:atol, :rtol] and is_number(n) and n >= 0
             end) do
      raise ArgumentError, "expected non-negative :ulps or :atol/:rtol, got: #{inspect(spec)}"
    end

    spec
  end

  def dtype(tags), do: Enum.find(@types, &tags[&1])

  def match_skip(config, mfa, case_name, tags) do
    for {selector, _} = entry <- config.skip,
        matches?(selector, mfa, case_name, tags),
        do: entry
  end

  def resolve_tolerance(config, tags) do
    case Map.fetch(tags, :conformance_opts) do
      {:ok, opts} ->
        validate_tolerance!(opts)

      :error ->
        Enum.find_value(config.tolerance, [ulps: 0], fn {selector, spec} ->
          if selector == :default or matches?(selector, tags.nx_fun, tags.conformance_case, tags),
            do: spec
        end)
    end
  end

  defp priority({:default, _}), do: 0
  defp priority({type, _}) when is_atom(type), do: 1
  defp priority({{:group, _}, _}), do: 2
  defp priority({{_, _, _}, _}), do: 3
  defp priority({{_, name}, _}) when is_binary(name), do: 5
  defp priority({{_, _}, _}), do: 4

  defp matches?({:group, group}, _, _, tags), do: tags[:group] == group
  defp matches?({_, _, _} = selector, mfa, _, _), do: selector == mfa
  defp matches?({mfa, name}, mfa, case_name, _) when is_binary(name), do: name == case_name
  defp matches?({mfa, filter}, mfa, _, tags), do: Enum.all?(List.wrap(filter), &tags[&1])
  defp matches?(tag, _, _, tags) when is_atom(tag), do: tags[tag]
  defp matches?(_, _, _, _), do: false

  def put_tolerance(spec), do: Process.put(@tolerance_key, validate_tolerance!(spec))
  def get_tolerance, do: Process.get(@tolerance_key)
end
