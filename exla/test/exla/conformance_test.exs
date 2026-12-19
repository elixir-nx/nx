defmodule EXLA.ConformanceTest do
  use Nx.Conformance,
    backend: EXLA.Backend,
    compiler: EXLA,
    tolerance: [
      {{{Nx, :standard_deviation, 2}, "small spread around a large mean"}, [ulps: 6]},
      {{{Nx, :reduce, 4}, "sums repeated tenths"}, [ulps: 12]}
    ]
end
