defmodule Nx.ConformanceTest do
  use Nx.Conformance,
    backend: Nx.BinaryBackend,
    compiler: Nx.Defn.Evaluator,
    async: true,
    tolerance: [default: [ulps: 0]]
end
