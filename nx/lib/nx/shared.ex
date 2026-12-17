defmodule Nx.Shared do
  # A collection of **private** helpers and macros shared in Nx.
  @moduledoc false

  alias Nx.Tensor, as: T

  ## Type macros

  defmacro generated_case(expr, do: clauses) do
    clauses =
      Enum.map(clauses, fn {:->, meta, args} -> {:->, [generated: true] ++ meta, args} end)

    {:case, [generated: true], [expr, [do: clauses]]}
  end

  @doc """
  Match the cartesian product of all given types.

  A macro that allows us to write all possible match types
  in the most efficient format. This is done by looking at @0,
  @1, etc., and replacing them with the currently matched type at the
  given position. In other words, this:

     match_types [input_type, output_type] do
       for <<match!(seg, 0) <- data>>, into: <<>>, do: <<write!(read!(seg, 0) + right, 1)>>
     end

  Is compiled into:

     for <<seg::float-native-size(...) <- data>>, into: <<>>, do: <<seg+right::float-native-size(...)>>

  for all possible valid types between input and output types.

  `match!` is used in matches and must always be followed by a `read!`.
  `write!` is used to write to the binary.

  The implementation unfolds the loops at the top level. In particular,
  note that a rolled out case such as:

      for <<seg::size(^size)-signed-integer <- data>>, into: <<>> do
        <<seg+number::signed-integer-size(size)>>
      end

  is twice as fast and uses half the memory compared to:

      for <<seg::size(^size)-signed-integer <- data>>, into: <<>> do
        case output_type do
          {:s, size} ->
            <<seg+number::signed-integer-size(size)>>
          {:f, size} ->
            <<seg+number::float-native-size(size)>>
          {:u, size} ->
            <<seg+number::unsigned-integer-size(size)>>
        end
      end
  """
  defmacro match_types([_ | _] = args, do: block) do
    sizes = Macro.generate_arguments(length(args), __MODULE__)
    matches = match_types(sizes)

    clauses =
      Enum.flat_map(matches, fn match ->
        block =
          Macro.prewalk(block, fn
            {:match!, _, [var, pos]} when is_integer(pos) ->
              {type, size} = Enum.fetch!(match, pos)
              match_bin_modifier(var, type, size)

            {:read!, _, [var, pos]} when is_integer(pos) ->
              {type, size} = Enum.fetch!(match, pos)
              read_bin_modifier(var, type, size)

            {:write!, _, [var, pos]} when is_integer(pos) ->
              {type, size} = Enum.fetch!(match, pos)
              write_bin_modifier(var, type, size)

            other ->
              other
          end)

        quote do
          {unquote_splicing(match)} -> unquote(block)
        end
      end)

    quote do
      case {unquote_splicing(args)}, do: unquote(clauses)
    end
  end

  @all_types [:s, :f, :f8_e4m3fn, :bf, :u, :c]

  defp match_types([h | t]) do
    for type <- @all_types, t <- match_types(t) do
      [{type, h} | t]
    end
  end

  defp match_types([]), do: [[]]

  defp match_bin_modifier(var, type, size) when type in [:f, :f8_e4m3fn, :bf, :c],
    do: quote(do: unquote(var) :: bitstring - size(^unquote(size)))

  defp match_bin_modifier(var, type, size),
    do: shared_bin_modifier(var, type, {:^, [], [size]})

  defp read_bin_modifier(var, :c, size) do
    quote do: Nx.Shared.read_complex(unquote(var), unquote(size))
  end

  defp read_bin_modifier(var, :bf, _) do
    quote do: Nx.Floating.load_bf16(unquote(var))
  end

  defp read_bin_modifier(var, :f, 8) do
    quote do: Nx.Floating.load_f8(unquote(var))
  end

  defp read_bin_modifier(var, :f8_e4m3fn, _size) do
    quote do: Nx.Floating.load_f8_e4m3fn(unquote(var))
  end

  defp read_bin_modifier(var, :f, size) do
    quote do
      case unquote(var) do
        _ when unquote(size) == 8 -> Nx.Floating.load_f8(unquote(var))
        <<var::float-native-size(^unquote(size))>> -> var
        var -> Nx.Shared.read_non_finite(var, unquote(size))
      end
    end
  end

  defp read_bin_modifier(var, _, _),
    do: var

  defp write_bin_modifier(var, :bf, _) do
    quote do
      Nx.Floating.dump_bf16(unquote(var)) :: binary
    end
  end

  defp write_bin_modifier(var, :c, size) do
    quote do
      case unquote(var) do
        x when is_number(x) ->
          elem_size = div(unquote(size), 2)
          <<x::float-native-size(elem_size), 0::float-native-size(elem_size)>>

        %Complex{re: re, im: im} ->
          Nx.Shared.write_complex(re, im, div(unquote(size), 2))

        x ->
          elem_size = div(unquote(size), 2)
          Nx.Shared.write_non_finite(x, elem_size) <> <<0::float-native-size(elem_size)>>
      end :: binary
    end
  end

  defp write_bin_modifier(var, :f, size) do
    quote do
      case unquote(var) do
        x when is_number(x) and unquote(size) != 8 -> <<x::float-native-size(unquote(size))>>
        x when is_number(x) -> Nx.Floating.dump_f8(unquote(var))
        x -> Nx.Shared.write_non_finite(x, unquote(size))
      end :: binary
    end
  end

  defp write_bin_modifier(var, :f8_e4m3fn, _size) do
    quote do
      Nx.Floating.dump_f8_e4m3fn(unquote(var)) :: binary
    end
  end

  defp write_bin_modifier(var, type, size),
    do: shared_bin_modifier(var, type, size)

  defp shared_bin_modifier(var, :s, size),
    do: quote(do: unquote(var) :: signed - integer - native - size(unquote(size)))

  defp shared_bin_modifier(var, :u, size),
    do: quote(do: unquote(var) :: unsigned - integer - native - size(unquote(size)))

  @doc """
  C64 and C128 callback.
  """
  def read_complex(val, size) do
    elem_size = div(size, 2)
    <<real_part::bitstring-size(^elem_size), imag_part::bitstring-size(^elem_size)>> = val

    re =
      case real_part do
        <<x::float-native-size(^elem_size)>> -> x
        _ -> read_non_finite(real_part, elem_size)
      end

    im =
      case imag_part do
        <<x::float-native-size(^elem_size)>> -> x
        _ -> read_non_finite(imag_part, elem_size)
      end

    Complex.new(re, im)
  end

  @doc """
  Complex write callback.
  """
  def write_complex(re, im, size) when is_number(re) and is_number(im) do
    <<re::float-native-size(size), im::float-native-size(size)>>
  end

  def write_complex(re, im, size) when is_number(re) and not is_number(im) do
    <<re::float-native-size(size)>> <> write_non_finite(im, size)
  end

  def write_complex(re, im, size) when not is_number(re) and is_number(im) do
    write_non_finite(re, size) <> <<im::float-native-size(size)>>
  end

  def write_complex(re, im, size) when not is_number(re) and not is_number(im) do
    write_non_finite(re, size) <> write_non_finite(im, size)
  end

  @doc """
  Non-finite read callback.
  """
  def read_non_finite(data, 8) do
    case data do
      <<0xFC::8-native>> -> :neg_infinity
      <<0x7C::8-native>> -> :infinity
      _ -> :nan
    end
  end

  def read_non_finite(data, 16) do
    case data do
      <<0xFC00::16-native>> -> :neg_infinity
      <<0x7C00::16-native>> -> :infinity
      _ -> :nan
    end
  end

  def read_non_finite(data, 32) do
    case data do
      <<0xFF800000::32-native>> -> :neg_infinity
      <<0x7F800000::32-native>> -> :infinity
      _ -> :nan
    end
  end

  def read_non_finite(data, 64) do
    case data do
      <<0xFFF0000000000000::64-native>> -> :neg_infinity
      <<0x7FF0000000000000::64-native>> -> :infinity
      _ -> :nan
    end
  end

  @doc """
  Non-finite write callback.
  """
  for size <- [8, 16, 32, 64] do
    def write_non_finite(data, unquote(size)) do
      case data do
        :infinity -> unquote(Nx.Type.infinity_binary({:f, size}))
        :neg_infinity -> unquote(Nx.Type.neg_infinity_binary({:f, size}))
        :nan -> unquote(Nx.Type.nan_binary({:f, size}))
      end
    end
  end

  ## Kernel helper macros

  @doc """
  Defines a macro that delegates to Elixir.Kernel when inside a guard.
  """
  defmacro defnguard(call, fallback) do
    {name, args} = Macro.decompose_call(call)

    quote do
      defmacro unquote(name)(unquote_splicing(args)) do
        {module, name} =
          case __CALLER__.context do
            ctx when ctx in [:guard, :match] -> {Kernel, unquote(name)}
            _ -> {__MODULE__, unquote(fallback)}
          end

        {{:., [], [module, name]}, [], unquote(args)}
      end
    end
  end

  ## Reflection

  @doc """
  Returns the definition of mathematical unary funs.
  """
  def unary_math_funs,
    do: [
      exp: {"exponential", quote(do: Complex.exp(var!(x))), "$$exp(z) = e^z$$"},
      expm1:
        {"exponential minus one",
         quote do
           var!(x)
           |> Complex.exp()
           |> Complex.subtract(1)
         end, "$$expm1(z) = e^z - 1$$"},
      log:
        {"natural log", quote(do: Complex.log(var!(x))),
         ~S"""
         $$log(z) = ln(z),\quad \text{if z} \in \Reals$$

         $$log(z) = ln(r) + i\theta,\quad\text{if }z = re^{i\theta} \in \Complex$$
         """},
      log1p:
        {"natural log plus one", quote(do: Complex.log(Complex.add(var!(x), 1))),
         "$$log1p(z) = log(z + 1)$$"},
      sigmoid:
        {"sigmoid",
         quote do
           var!(x)
           |> Complex.negate()
           |> Complex.exp()
           |> Complex.add(1)
           |> then(&Complex.divide(1, &1))
         end, "$$sigmoid(z) = \\frac{1}{1 + e^{-z}}$$"},
      cos:
        {"cosine", quote(do: Complex.cos(var!(x))), "$$cos(z) = \\frac{e^{iz} + e^{-iz}}{2}$$"},
      sin: {"sine", quote(do: Complex.sin(var!(x))), "$$sin(z) = \\frac{e^{iz} - e^{-iz}}{2i}$$"},
      tan: {"tangent", quote(do: Complex.tan(var!(x))), "$$tan(z) = \\frac{sin(z)}{cos(z)}$$"},
      cosh:
        {"hyperbolic cosine", quote(do: Complex.cosh(var!(x))),
         "$$cosh(z) = \\frac{e^z + e^{-z}}{2}$$"},
      sinh:
        {"hyperbolic sine", quote(do: Complex.sinh(var!(x))),
         "$$sinh(z) = \\frac{e^z - e^{-z}}{2}$$"},
      tanh:
        {"hyperbolic tangent", quote(do: Complex.tanh(var!(x))),
         "$$sinh(z) = \\frac{e^z - e^{-z}}{e^z + e^{-z}}$$"},
      acos: {"inverse cosine", quote(do: Complex.acos(var!(x))), "$$acos(cos(z)) = z$$"},
      asin: {"inverse sine", quote(do: Complex.asin(var!(x))), "$$asin(sin(z)) = z$$"},
      atan: {"inverse tangent", quote(do: Complex.atan(var!(x))), "$$atan(tan(z)) = z$$"},
      acosh:
        {"inverse hyperbolic cosine", quote(do: Complex.acosh(var!(x))), "$$acosh(cosh(z)) = z$$"},
      asinh:
        {"inverse hyperbolic sine", quote(do: Complex.asinh(var!(x))), "$$asinh(sinh(z)) = z$$"},
      atanh:
        {"inverse hyperbolic tangent", quote(do: Complex.atanh(var!(x))),
         "$$atanh(tanh(z)) = z$$"},
      sqrt: {"square root", quote(do: Complex.sqrt(var!(x))), "$$sqrt(z) = \\sqrt{z}$$"},
      rsqrt:
        {"reverse square root", quote(do: Complex.divide(1, Complex.sqrt(var!(x)))),
         "$$rsqrt(z) = \\frac{1}{\\sqrt{z}}$$"},
      cbrt: {"cube root", quote(do: Complex.cbrt(var!(x))), "$$cbrt(z) = z^{\\frac{1}{3}}$$"},
      erf:
        {"error function", quote(do: Complex.erf(var!(x))),
         "$$erf(z) = \\frac{2}{\\sqrt{\\pi}} \\int_{0}^{z} e^{-t^2}dt$$"},
      erfc:
        {"one minus error function", quote(do: Complex.erfc(var!(x))), "$$erfc(z) = 1 - erf(z)$$"},
      erf_inv:
        {"inverse error function", quote(do: Nx.Shared.erf_inv_f64(var!(x))),
         "$$erf\\text{\\textunderscore}inv(erf(z)) = z$$"}
    ]

  ## Types

  @doc """
  Builds the type of an element-wise binary operation.
  """
  def binary_type(a, b) when is_number(a) and is_number(b),
    do: Nx.Type.infer(a + b)

  def binary_type(a, b) when is_number(a), do: Nx.Type.merge_number(type(b), a)
  def binary_type(a, b) when is_number(b), do: Nx.Type.merge_number(type(a), b)
  def binary_type(a, b), do: Nx.Type.merge(type(a), type(b))

  # For unknown types, return {:f, 32} as the caller
  # should validate the input in a later pass.
  defp type(%T{type: type}), do: type
  defp type({_, _} = type), do: type
  defp type(%Complex{}), do: {:c, 64}
  defp type(_other), do: {:f, 32}

  ## Helpers

  @doc """
  Appends an element to a tuple.
  """
  def tuple_append(tuple, elem) do
    Tuple.insert_at(tuple, tuple_size(tuple), elem)
  end

  @doc """
  Extracts the backend from the given options.
  """
  def backend_from_options!(opts) do
    case Keyword.fetch(opts, :backend) do
      {:ok, backend} when is_atom(backend) ->
        {backend, []}

      {:ok, {backend, options}} when is_atom(backend) and is_list(options) ->
        {backend, options}

      {:ok, other} ->
        raise ArgumentError,
              ":backend must be an atom or a tuple {backend, options}, got: #{inspect(other)}"

      :error ->
        nil
    end
  end

  @doc """
  Asserts on the given keys.
  """
  def assert_keys!(keyword, valid) do
    for kv <- keyword do
      case kv do
        {k, _} ->
          if k not in valid do
            raise ArgumentError,
                  "unknown key #{inspect(k)} in #{inspect(keyword)}, " <>
                    "expected one of #{inspect(valid)}"
          end

        _ ->
          raise ArgumentError,
                "expected a keyword list with keys #{inspect(valid)}, got: #{inspect(keyword)}"
      end
    end
  end

  @doc """
  Gets the implementation of a tensor.
  """
  def impl!(%T{data: %struct{}}), do: struct

  def impl!(%T{data: %struct1{}}, %T{data: %struct2{}}),
    do: pick_struct(struct1, struct2)

  def impl!(%T{data: %struct1{}}, %T{data: %struct2{}}, %T{data: %struct3{}}),
    do: struct1 |> pick_struct(struct2) |> pick_struct(struct3)

  @doc """
  Gets the implementation of a list of maybe tensors.
  """
  def list_impl!(list) do
    case for(%T{data: %struct{}} <- list, do: struct) do
      [] -> raise ArgumentError, "expected at least one tensor in list_impl!"
      [head | tail] -> Enum.reduce(tail, head, &pick_struct/2)
    end
  end

  defp pick_struct(Nx.BinaryBackend, struct), do: struct
  defp pick_struct(struct, Nx.BinaryBackend), do: struct
  defp pick_struct(struct, struct), do: struct

  defp pick_struct(struct1, struct2) do
    raise Nx.Defn.IncompatibleBackendsError, backend1: struct1, backend2: struct2
  end

  @doc false
  def raise_complex_not_supported(function, arity) do
    raise ArgumentError, "Nx.#{function}/#{arity} does not support complex inputs"
  end

  @doc false
  def raise_complex_not_supported({:c, _}, function, arity),
    do: raise_complex_not_supported(function, arity)

  def raise_complex_not_supported(_, _, _), do: nil

  @doc false
  def raise_complex_not_implemented_yet(function, arity) do
    raise ArgumentError, "Nx.#{function}/#{arity} is not yet implemented for complex inputs"
  end

  @doc false
  def raise_complex_not_implemented_yet({:c, _}, function, arity),
    do: raise_complex_not_implemented_yet(function, arity)

  def raise_complex_not_implemented_yet(_, _, _), do: nil

  @doc false
  def raise_vectorized_not_implemented_yet(%T{vectorized_axes: [_ | _]}, {function, arity}) do
    raise ArgumentError, "#{function}/#{arity} is not yet implemented for vectorized inputs"
  end

  def raise_vectorized_not_implemented_yet(_, _), do: nil

  @doc false
  def raise_vectorization_not_supported(%T{vectorized_axes: [_ | _]}, {function, arity}) do
    raise ArgumentError, "#{function}/#{arity} does not support vectorized inputs"
  end

  def raise_vectorization_not_supported(_, _), do: nil

  @doc """
  The process dictionary key to store default backend under.
  """
  def backend_pdict_key, do: {Nx, :default_backend}

  # Giles' double-precision erfinv polynomial, the same algorithm used by
  # StableHLO's erfInv64. Erlang floats are always f64 at runtime, so this
  # gives full double-precision accuracy for all real inputs.
  #
  # Three coefficient arrays evaluated with Horner's method:
  #   w < 6.25  → innermost region, w adjusted by w - 3.125 (23 terms)
  #   w < 16.0  → middle region, adjusted by sqrt(w) - 3.25 (19 terms)
  #   otherwise → outer region, adjusted by sqrt(w) - 5.0 (17 terms)
  # where w = -log(1 - x^2).
  #
  # Reference: M. Giles (2010), "Approximating the erfinv function".
  # Coefficients taken from stablehlo/transforms/ChloLegalizeToStablehlo.cpp.
  @w_lt_625 [
    -3.6444120640178196996e-21, -1.685059138182016589e-19,
    1.2858480715256400167e-18, 1.115787767802518096e-17,
    -1.333171662854620906e-16, 2.0972767875968561637e-17,
    6.6376381343583238325e-15, -4.0545662729752068639e-14,
    -8.1519341976054721522e-14, 2.6335093153082322977e-12,
    -1.2975133253453532498e-11, -5.4154120542946279317e-11,
    1.051212273321532285e-09, -4.1126339803469836976e-09,
    -2.9070369957882005086e-08, 4.2347877827932403518e-07,
    -1.3654692000834678645e-06, -1.3882523362786468719e-05,
    0.0001867342080340571352, -0.00074070253416626697512,
    -0.0060336708714301490533, 0.24015818242558961693,
    1.6536545626831027356
  ]

  @w_lt_16 [
    2.2137376921775787049e-09, 9.0756561938885390979e-08,
    -2.7517406297064545428e-07, 1.8239629214389227755e-08,
    1.5027403968909827627e-06, -4.013867526981545969e-06,
    2.9234449089955446044e-06, 1.2475304481671778723e-05,
    -4.7318229009055733981e-05, 6.8284851459573175448e-05,
    2.4031110387097893999e-05, -0.0003550375203628474796,
    0.00095328937973738049703, -0.0016882755560235047313,
    0.0024914420961078508066, -0.0037512085075692412107,
    0.005370914553590063617, 1.0052589676941592334,
    3.0838856104922207635
  ]

  @w_gt_16 [
    -2.7109920616438573243e-11, -2.5556418169965252055e-10,
    1.5076572693500548083e-09, -3.7894654401267369937e-09,
    7.6157012080783393804e-09, -1.4960026627149240478e-08,
    2.9147953450901080826e-08, -6.7711997758452339498e-08,
    2.2900482228026654717e-07, -9.9298272942317002539e-07,
    4.5260625972231537039e-06, -1.9681778105531670567e-05,
    7.5995277030017761139e-05, -0.00021503011930044477347,
    -0.00013871931833623122026, 1.0103004648645343977,
    4.8499064014085844221
  ]

  @doc false
  def erf_inv_f64(x) when is_number(x) and x == 1, do: :infinity
  def erf_inv_f64(x) when is_number(x) and x == -1, do: :neg_infinity
  def erf_inv_f64(x) when is_number(x) and (x > 1 or x < -1), do: :nan

  def erf_inv_f64(x) when is_number(x) do
    # w = -log(1 - x^2); computing (1 - x)*(1 + x) instead of 1 - x*x avoids
    # catastrophic cancellation near x = 0 and matches the form used by
    # Complex.erf_inv/1.
    w = -:math.log((1 - x) * (1 + x))

    p =
      cond do
        w < 6.25 -> erf_inv_horner(@w_lt_625, w - 3.125)
        w < 16.0 -> erf_inv_horner(@w_lt_16, :math.sqrt(w) - 3.25)
        true -> erf_inv_horner(@w_gt_16, :math.sqrt(w) - 5.0)
      end

    p * x
  end

  # Non-finite inputs propagate as NaN (erf_inv domain is [-1, 1])
  def erf_inv_f64(_non_finite), do: :nan

  defp erf_inv_horner([c | cs], t) do
    Enum.reduce(cs, c, fn coeff, acc -> coeff + acc * t end)
  end
end
