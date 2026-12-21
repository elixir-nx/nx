defmodule Nx.Floating do
  @moduledoc """
  Functions for loading and dumping floating-point formats
  not supported by the Erlang VM.
  """

  ## BF16

  @doc """
  Loads a BF16 (Brain Float 16) value from its binary representation.

  Returns a float, `:nan`, `:infinity`, or `:neg_infinity`.

  ## Examples

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(1.0))
      1.0

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(:infinity))
      :infinity

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(:neg_infinity))
      :neg_infinity

  """
  def load_bf16(<<0xFF80::16-native>>), do: :neg_infinity
  def load_bf16(<<0x7F80::16-native>>), do: :infinity

  if System.endianness() == :little do
    def load_bf16(<<1::1, _::7, _sign::1, 127::7>>), do: :nan

    def load_bf16(bf16) do
      <<x::float-little-32>> = <<0::16, bf16::binary>>
      x
    end
  else
    def load_bf16(<<_sign::1, 255::8, _::7>>), do: :nan

    def load_bf16(bf16) do
      <<x::float-big-32>> = <<bf16::binary, 0::16>>
      x
    end
  end

  @doc """
  Dumps an Elixir value to BF16 (Brain Float 16) binary representation.

  A number that BF16 cannot represent is rounded to the nearest value
  it can, and to the one with an even last bit when two are equally near.

  ## Examples

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(1.0))
      1.0

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(-2.5))
      -2.5

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(0.3))
      0.30078125

      iex> Nx.Floating.load_bf16(Nx.Floating.dump_bf16(:nan))
      :nan

  """
  def dump_bf16(x) when is_number(x) do
    # BF16 is the upper half of an f32, so the lower half decides the rounding.
    <<kept::16, dropped::16>> = f32 = <<x::float-big-32>>
    <<round_upper_half(x, kept, dropped, 0x8000, f32)::16-native>>
  end

  def dump_bf16(:infinity), do: unquote(Nx.Type.infinity_binary({:bf, 16}))
  def dump_bf16(:neg_infinity), do: unquote(Nx.Type.neg_infinity_binary({:bf, 16}))
  def dump_bf16(:nan), do: unquote(Nx.Type.nan_binary({:bf, 16}))

  ## F8 (E5M2)

  @doc """
  Loads an F8 (E5M2) value from its binary representation.

  Returns a float, `:nan`, `:infinity`, or `:neg_infinity`.

  ## Examples

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(1.0))
      1.0

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(:infinity))
      :infinity

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(:neg_infinity))
      :neg_infinity

  """
  def load_f8(<<0xFC::8-native>>), do: :neg_infinity
  def load_f8(<<0x7C::8-native>>), do: :infinity
  def load_f8(<<_sign::1, 31::5, mantissa::2>>) when mantissa != 0, do: :nan

  # E5M2 is the high byte of an F16, as dump_f8/1 writes it.
  def load_f8(<<byte::8>>) do
    <<float::float-big-16>> = <<byte, 0>>
    float
  end

  @doc """
  Dumps an Elixir value to F8 (E5M2) binary representation.

  A number that F8 cannot represent is rounded to the nearest value
  it can, and to the one with an even last bit when two are equally near.

  ## Examples

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(1.0))
      1.0

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(-2.0))
      -2.0

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(1.2))
      1.25

      iex> Nx.Floating.load_f8(Nx.Floating.dump_f8(:nan))
      :nan

  """
  def dump_f8(x) when is_number(x) do
    # E5M2 is the upper half of an f16, so the lower half decides the rounding.
    <<kept::8, dropped::8>> = f16 = <<x::float-big-16>>
    <<round_upper_half(x, kept, dropped, 0x80, f16)>>
  end

  def dump_f8(:infinity), do: unquote(Nx.Type.infinity_binary({:f, 8}))
  def dump_f8(:neg_infinity), do: unquote(Nx.Type.neg_infinity_binary({:f, 8}))
  def dump_f8(:nan), do: unquote(Nx.Type.nan_binary({:f, 8}))

  ## F8 E4M3FN

  @doc """
  Loads an F8 E4M3FN value from its binary representation.

  Returns a float or `:nan` (E4M3FN has no infinity).

  ## Examples

      iex> Nx.Floating.load_f8_e4m3fn(Nx.Floating.dump_f8_e4m3fn(1.0))
      1.0

      iex> Nx.Floating.load_f8_e4m3fn(Nx.Floating.dump_f8_e4m3fn(:nan))
      :nan

      iex> Nx.Floating.load_f8_e4m3fn(Nx.Floating.dump_f8_e4m3fn(0.0))
      0.0

      iex> Nx.Floating.load_f8_e4m3fn(Nx.Floating.dump_f8_e4m3fn(448.0))
      448.0

  """
  # E4M3FN format: 1 sign bit, 4 exponent bits, 3 mantissa bits
  # Exponent bias: 7
  # Per OFP8 spec: E4M3FN has NO infinity (FN = "Finite, No infinities")
  # Only S.1111.111 is NaN; all other S.1111.xxx are finite values

  # Only mantissa = 111 (0x7) is NaN in E4M3FN
  def load_f8_e4m3fn(<<_sign::1, 15::4, 7::3>>), do: :nan

  def load_f8_e4m3fn(<<0::1, 0::4, mantissa::3>>) do
    # Denormalized positive
    :math.pow(2, -6) * (mantissa / 8.0)
  end

  def load_f8_e4m3fn(<<1::1, 0::4, mantissa::3>>) do
    # Denormalized negative
    -:math.pow(2, -6) * (mantissa / 8.0)
  end

  def load_f8_e4m3fn(<<sign::1, exp::4, mantissa::3>>) do
    # Normalized
    float = :math.pow(2, exp - 7) * (1 + mantissa / 8.0)

    case sign do
      0 -> float
      _ -> -float
    end
  end

  @doc """
  Dumps an Elixir value to F8 E4M3FN binary representation.

  Finite values are clamped to the E4M3FN range [-448.0, 448.0].
  Since E4M3FN has no infinity, `:infinity` and `:neg_infinity` saturate
  to max/min finite values. Only `:nan` maps to NaN.

  Within that range, a number that E4M3FN cannot represent is rounded to
  the nearest value it can, and to the one with an even last bit when two
  are equally near.

  ## Examples

      iex> Nx.Floating.dump_f8_e4m3fn(1.0)
      <<0x38>>

      iex> Nx.Floating.load_f8_e4m3fn(Nx.Floating.dump_f8_e4m3fn(1.97))
      2.0

      iex> Nx.Floating.dump_f8_e4m3fn(0.0)
      <<0x00>>

      iex> Nx.Floating.dump_f8_e4m3fn(448.0)
      <<0x7E>>

      iex> Nx.Floating.dump_f8_e4m3fn(-448.0)
      <<0xFE>>

      iex> Nx.Floating.dump_f8_e4m3fn(:infinity)
      <<0x7E>>

      iex> Nx.Floating.dump_f8_e4m3fn(:neg_infinity)
      <<0xFE>>

      iex> Nx.Floating.dump_f8_e4m3fn(:nan)
      <<0x7F>>

  """
  # E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa
  # Max value: 448.0 (0x7E), Min value: -448.0 (0xFE)
  def dump_f8_e4m3fn(0), do: <<0b0000_0000>>
  def dump_f8_e4m3fn(+0.0), do: <<0b0000_0000>>
  def dump_f8_e4m3fn(-0.0), do: <<0b1000_0000>>

  def dump_f8_e4m3fn(x) when is_number(x) do
    sign = if x < 0, do: 1, else: 0
    magnitude = min(abs(x) * 1.0, 448.0)

    # The exponent of the value, or the one subnormals share when it is lower.
    <<_sign::1, biased_exponent::11, _fraction::52>> = <<magnitude::float-big-64>>
    exponent = max(biased_exponent - 1023, -6)

    # Counted in steps of the spacing at this exponent, a normal value is a
    # whole number from 8 to 15 and a subnormal one from 0 to 7.
    steps = magnitude * :math.pow(2, 3 - exponent)
    below = trunc(steps)

    steps =
      cond do
        steps - below > 0.5 -> below + 1
        steps - below < 0.5 -> below
        true -> below + rem(below, 2)
      end

    # The 7 bits after the sign count these steps across exponents, so a
    # value that rounds up to 16 steps lands on the next exponent. 0x7E is
    # the largest finite value.
    <<sign::1, min((exponent + 6) * 8 + steps, 0x7E)::7>>
  end

  # Saturate infinity to max/min finite values (not NaN)
  # This preserves sign and matches overflow saturation behavior
  def dump_f8_e4m3fn(:infinity), do: unquote(Nx.Type.infinity_binary({:f8_e4m3fn, 8}))
  def dump_f8_e4m3fn(:neg_infinity), do: unquote(Nx.Type.neg_infinity_binary({:f8_e4m3fn, 8}))
  def dump_f8_e4m3fn(:nan), do: unquote(Nx.Type.nan_binary({:f8_e4m3fn, 8}))

  # Rounds a float to its upper half, where `kept` and `dropped` are the two
  # halves of `wide` and `tie` is the dropped half of a value halfway between
  # two results. Adding one to `kept` gives the next value up, also when that
  # is the next exponent or infinity.
  defp round_upper_half(_x, kept, dropped, tie, _wide) when dropped < tie, do: kept
  defp round_upper_half(_x, kept, dropped, tie, _wide) when dropped > tie, do: kept + 1

  defp round_upper_half(x, kept, _dropped, _tie, wide) do
    nearest =
      case wide do
        <<float::float-big-32>> -> float
        <<float::float-big-16>> -> float
      end

    # If writing x as `wide` rounded it onto the halfway point, the side it
    # came from decides. Otherwise the result with an even last bit wins.
    cond do
      abs(x) > abs(nearest) -> kept + 1
      abs(x) < abs(nearest) -> kept
      true -> kept + rem(kept, 2)
    end
  end
end
