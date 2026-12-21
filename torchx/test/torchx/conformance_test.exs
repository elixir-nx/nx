defmodule Torchx.ConformanceTest do
  default_device = System.get_env("TORCHX_DEFAULT_DEVICE", "cpu") |> String.to_existing_atom()

  device_excludes =
    if default_device == :mps do
      [
        {{{Nx, :all_close, 3}, "Nx.all_close(x, y)"}, "MPS does not support f64"},
        {{{Nx, :all_close, 3}, "Nx.all_close(x, x) (2)"}, "MPS does not support f64"},
        {:f64, "MPS does not support f64"},
        {:c128, "MPS does not support c128"}
      ]
    else
      []
    end

  overrides =
    case default_device do
      :cpu ->
        [
          {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
          {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
          {{{Nx, :mean, 2}, "averages repeated tenths"}, [ulps: 2]}
        ]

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
    overrides: overrides,
    exclude: [
      {{{Nx, :product, 1}, "does not overflow"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :product, 1}, "computes the product across types"},
       "Torchx copies u32 results incorrectly"},
      {{{Nx, :sum, 1}, "does not overflow"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :sum, 1}, "computes the sum across types"}, "Torchx copies u32 results incorrectly"},
      {{Nx, :population_count, 1}, "Torchx does not support population_count"},
      {{Nx, :reduce, 4}, "Torchx does not support custom reductions"},
      {{{Nx, :sum, 2}, "widens unsigned integers"}, "Torchx copies u32 sums incorrectly"}
      | device_excludes
    ]
end
