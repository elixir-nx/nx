defmodule Nx.ConformanceTest do
  use Nx.Conformance,
    backend: Nx.BinaryBackend,
    compiler: Nx.Defn.Evaluator,
    async: true,
    overrides: [{{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]}]
end
