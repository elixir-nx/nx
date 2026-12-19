defmodule Torchx.ConformanceTest do
  default_device = System.get_env("TORCHX_DEFAULT_DEVICE", "cpu") |> String.to_existing_atom()

  device_skips =
    if default_device == :mps do
      [f64: "MPS does not support f64", c128: "MPS does not support c128"]
    else
      []
    end

  tolerance =
    case default_device do
      :cpu ->
        [{{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]}]

      :mps ->
        [
          {{{Nx, :acosh, 1}, "real values"}, [ulps: 1]},
          {{{Nx, :acosh, 1}, "vectorized input"}, [ulps: 1]}
        ]

      _ ->
        []
    end

  use Nx.Conformance,
    backend: {Torchx.Backend, device: default_device},
    tolerance: tolerance,
    skip: [
      {{Nx, :population_count, 1}, "Torchx does not support population_count"},
      {{Nx, :reduce, 4}, "Torchx does not support custom reductions"}
      | device_skips
    ]
end
