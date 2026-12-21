defmodule EXLA.ConformanceTest do
  use Nx.Conformance,
    backend: EXLA.Backend,
    compiler: EXLA,
    exclude: [
      {{{Nx, :reduce_min, 2}, "works with non finites"}, "EXLA reduce_min ignores NaN"},
      {{{Nx, :reduce_max, 2}, "works with non finites"}, "EXLA reduce_max ignores NaN"}
    ],
    overrides: [
      {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
      {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
      {{{Nx, :standard_deviation, 2}, "keeps the reduced axis"}, [ulps: 1]},
      {{{Nx, :mean, 2}, "promotes integers to floats"}, [ulps: 1]},
      {{{Nx, :mean, 2}, "keeps the reduced axis"}, [ulps: 1]}
    ]
end
