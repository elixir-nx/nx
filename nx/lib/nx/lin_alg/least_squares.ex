defmodule Nx.LinAlg.LeastSquares do
  @moduledoc false

  # Minimum-norm solution of least-squares problems, computed as x = pinv(A) · b
  #
  # A is divided by a power of two first, so that the SVD neither overflows nor
  # underflows. Since pinv(A / scale) = scale · pinv(A), the result is divided by
  # the same scale.

  import Nx.Defn

  defn least_squares(a, b, opts) do
    {scale, factor} = stop_grad(scales(a))

    # An absolute eps applies to the singular values of A, not of A / scale.
    eps =
      case opts[:eps] do
        nil -> nil
        eps -> eps / scale
      end

    a
    |> Nx.divide(scale)
    |> Nx.LinAlg.pinv(eps: eps)
    |> Nx.divide(factor)
    |> Nx.dot(b)
    |> Nx.divide(scale / factor)
  end

  defnp scales(a) do
    # Dividing by a power of two does not round. This one is between a quarter and
    # half of the largest entry, so it is finite even if the logarithm rounds up.
    # It is clipped so that the scale and its inverse are normal numbers.
    exponent = Nx.floor(Nx.log2(Nx.reduce_max(Nx.abs(a)) / 2))
    limit = -Nx.round(Nx.log2(Nx.Constants.smallest_positive_normal(a.type)))
    exponent = Nx.clip(exponent, -limit, limit)

    # Dividing by the whole scale before or after the dot product can overflow or
    # give subnormal numbers when the solution does not, so up to half of the
    # exponent range is divided before it and the rest after.
    half = Nx.floor(limit / 2)
    {2 ** exponent, 2 ** Nx.clip(exponent, -half, half)}
  end
end
