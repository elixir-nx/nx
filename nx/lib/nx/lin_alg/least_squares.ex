defmodule Nx.LinAlg.LeastSquares do
  @moduledoc false

  # Minimum-norm solution of least-squares problems, computed as x = pinv(A) · b
  #
  # The gradient of pinv(A) = V · S⁺ · Uᵀ follows from the derivative of the SVD in
  # https://j-towns.github.io/papers/svd-derivative.pdf
  #
  # The gaps between retained singular values cancel out, so it is also defined when
  # they are equal. When the discarded singular values are zero, it is the formula of:
  #
  # * Golub, Gene H., and Victor Pereyra.
  #   "The differentiation of pseudo-inverses and nonlinear least squares problems
  #   whose variables separate." SIAM Journal on Numerical Analysis 10, no. 2
  #   (1973): 413-432.
  #   https://doi.org/10.1137/0710036

  import Nx.Defn

  defn least_squares(a, b, opts) do
    # Dividing by a power of two does not round. This one is between a quarter and
    # half of the largest entry, so it is finite even if the logarithm rounds up.
    exponent = Nx.floor(Nx.log2(stop_grad(Nx.reduce_max(Nx.abs(a))) / 2))
    exponent = Nx.select(2 ** exponent == 0, 0, exponent)
    scale = 2 ** exponent

    # The inverse of a scale near the ends of the range may not fit the type, so
    # what is beyond half of the largest exponent is only divided out at the end.
    limit = Nx.floor(Nx.log2(Nx.Constants.max_finite(scale.type)) / 2)
    factor = 2 ** Nx.clip(exponent, -limit, limit)
    Nx.dot(scaled_pinv(a, scale, opts) / factor, b) / (scale / factor)
  end

  # The pseudo-inverse of A / scale.
  defnp scaled_pinv(a, scale, opts) do
    {m, n} = Nx.shape(a)
    {u, s, vt} = svd(a / scale, opts)

    # NaN singular values are not discarded, so they reach the solution.
    discard =
      case opts[:eps] do
        nil -> s <= Kernel.max(m, n) * Nx.Constants.epsilon(s.type) * Nx.reduce_max(s)
        eps -> s < eps / scale or s == 0
      end

    inverse = Nx.select(discard, 0, 1 / Nx.select(discard, 1, s))
    pinv = Nx.dot(Nx.transpose(vt), Nx.new_axis(inverse, 1) * Nx.transpose(u))
    put_pinv_grad(pinv, a, {u, s, vt, discard, inverse, scale})
  end

  # The default cutoff needs the singular values that svd/2 would round to zero.
  deftransformp svd(a, opts) do
    svd_opts = if opts[:eps], do: [], else: [eps: 0]
    Nx.LinAlg.svd(a, [full_matrices?: false] ++ svd_opts)
  end

  deftransformp put_pinv_grad(pinv, a, factors) do
    axes = a.vectorized_axes
    {pinv, a} = Nx.devectorize({pinv, a}, keep_names: false)

    pinv
    |> Nx.Defn.Kernel.custom_grad([a], fn g ->
      [g |> Nx.vectorize(axes) |> pinv_grad(factors) |> Nx.devectorize(keep_names: false)]
    end)
    |> Nx.vectorize(axes)
  end

  defnp pinv_grad(g, {u, s, vt, discard, inverse, scale}) do
    g = Nx.transpose(g)
    v = Nx.transpose(vt)
    ut_g = Nx.dot(Nx.transpose(u), g)
    inner = Nx.dot(ut_g, v)

    # The parts of g outside of the retained column space and row space of A.
    left = Nx.dot(g, v) - Nx.dot(u, Nx.select(Nx.new_axis(discard, 1), 0, inner))
    right = ut_g - Nx.dot(Nx.select(discard, 0, inner), vt)

    # Pairs of a retained and a discarded singular value. This is zero if the
    # discarded one is.
    mixed = discard != Nx.new_axis(discard, 1)
    large = Nx.select(mixed, Nx.max(s, Nx.new_axis(s, 1)), 1)
    small = Nx.select(mixed, Nx.min(s, Nx.new_axis(s, 1)), 0)
    ratio = small / large
    rotated = ratio * (ratio * inner + Nx.transpose(inner)) / (large - small) / (large + small)

    # Each term divides by two singular values. One of them is that of A itself,
    # because the gradient for A / scale may not fit the type.
    unscaled = inverse / scale
    left = left * inverse * unscaled
    right = right * Nx.new_axis(inverse, 1) * Nx.new_axis(unscaled, 1)
    core = rotated / scale - Nx.transpose(inner) * inverse * Nx.new_axis(unscaled, 1)

    Nx.dot(left, vt) + Nx.dot(u, right + Nx.dot(core, vt))
  end
end
