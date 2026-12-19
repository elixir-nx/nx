defmodule EXLA.ConformanceTest do
  use Nx.Conformance,
    backend: EXLA.Backend,
    compiler: EXLA,
    overrides: [
      {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
      {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
      {{{Nx, :standard_deviation, 2}, "keeps the reduced axis"}, [ulps: 1]},
      {{{Nx, :standard_deviation, 2}, "small spread around a large mean"}, [ulps: 6]},
      {{{Nx, :reduce, 4}, "sums repeated tenths"}, [ulps: 12]},
      {{{Nx, :sum, 2}, "sums repeated tenths"}, [ulps: 12]},
      {{{Nx, :mean, 2}, "averages repeated tenths"}, [ulps: 2]},
      {{{Nx, :mean, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :mean, 2}, "keeps the reduced axis"}, [ulps: 1]},
      {{{Nx, :variance, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :variance, 2}, "small spread around a large mean"}, [ulps: 6]},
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
