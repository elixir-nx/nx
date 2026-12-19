defmodule EXLA.ConformanceTest do
  use Nx.Conformance, backend: EXLA.Backend, compiler: EXLA
end
