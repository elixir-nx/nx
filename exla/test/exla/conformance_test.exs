defmodule EXLA.ConformanceTest do
  use Nx.Conformance,
    backend: EXLA.Backend,
    compiler: EXLA,
    exclude: [
      {{{Nx, :argmin, 2}, "works with non finites"}, "EXLA argmin ignores NaN"},
      {{{Nx, :argmax, 2}, "works with non finites"}, "EXLA argmax ignores NaN"},
      {{{Nx, :reduce_min, 2}, "works with non finites"}, "EXLA reduce_min ignores NaN"},
      {{{Nx, :reduce_max, 2}, "works with non finites"}, "EXLA reduce_max ignores NaN"}
    ],
    overrides: [
      {{{Nx, :standard_deviation, 1}, "uses optional axes"}, [ulps: 1]},
      {{{Nx, :variance, 1}, "uses optional axes"}, [ulps: 1]},
      {{{Nx, :covariance, 1}, "calculates the covariance of a tensor"}, [ulps: 1]},
      {{{Nx, :covariance, 1}, "with tensor batch"}, [ulps: 1]},
      {{{Nx, :covariance, 1}, "with mean"}, [ulps: 1]},
      {{{Nx, :covariance, 1}, "with mean batch"}, [ulps: 1]},
      {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
      {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
      {{{Nx, :standard_deviation, 2}, "keeps the reduced axis"}, [ulps: 1]},
      {{{Nx, :mean, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :mean, 2}, "keeps the reduced axis"}, [ulps: 1]},
      {{{Nx, :variance, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :covariance, 2}, "population covariance"}, [ulps: 1]},
      {{{Nx, :covariance, 2}, "sample covariance"}, [ulps: 1]},
      {{{Nx, :covariance, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :covariance, 2}, "batched input"}, [ulps: 1]},
      {{{Nx, :covariance, 3}, "supplied mean"}, [ulps: 1]},
      {{{Nx, :covariance, 3}, "mean broadcast over the batch"}, [ulps: 1]},
      {{{Nx, :logsumexp, 2}, "exp scaling factor"}, [ulps: 1]},
      {{{Nx, :logsumexp, 2}, "vectorized input"}, [ulps: 1]}
    ]
end
