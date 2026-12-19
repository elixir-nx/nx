defmodule Torchx.ConformanceTest do
  default_device = System.get_env("TORCHX_DEFAULT_DEVICE", "cpu") |> String.to_existing_atom()

  device_skips =
    if default_device == :mps do
      [f64: "MPS does not support f64", c128: "MPS does not support c128"]
    else
      []
    end

  overrides =
    case default_device do
      :cpu ->
        overrides = [
          {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
          {{{Nx, :sum, 2}, "sums repeated tenths"}, [ulps: 11]},
          {{{Nx, :product, 2}, "products of repeated factors"}, [ulps: 5]},
          {{{Nx, :mean, 2}, "averages repeated tenths"}, [ulps: 2]},
          {{{Nx, :variance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "population covariance"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "sample covariance"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "batched input"}, [ulps: 2]},
          {{{Nx, :covariance, 2}, "complex values"}, [ulps: 1]},
          {{{Nx, :exp, 1}, "vectorized input"}, [ulps: 1]},
          {{{Nx, :expm1, 1}, "double precision"}, [ulps: 1]},
          {{{Nx, :expm1, 1}, "near zero or one"}, [ulps: 1]},
          {{{Nx, :log1p, 1}, "double precision"}, [ulps: 1]},
          {{{Nx, :log1p, 1}, "near zero or one"}, [ulps: 1]},
          {{{Nx, :sqrt, 1}, "near zero or one"}, [ulps: 1]}
        ]

        if match?({:win32, _}, :os.type()) do
          [
            {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
            {{{Nx, :exp, 1}, "complex values"}, [ulps: 1]},
            {{{Nx, :log, 1}, "complex values"}, [ulps: 1]}
            | overrides
          ]
        else
          overrides
        end

      :mps ->
        [
          {{{Nx, :acosh, 1}, "real values"}, [ulps: 1]},
          {{{Nx, :acosh, 1}, "vectorized input"}, [ulps: 1]},
          {{{Nx, :variance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "population covariance"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "batched input"}, [ulps: 2]},
          {{{Nx, :covariance, 2}, "complex values"}, [ulps: 1]},
          {{{Nx, :logsumexp, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :logsumexp, 2}, "exp scaling factor"}, [ulps: 1]},
          {{{Nx, :logsumexp, 2}, "keeps the reduced axes"}, [ulps: 1]},
          {{{Nx, :logsumexp, 2}, "vectorized input"}, [ulps: 1]},
          {{Nx, :exp, 1}, [ulps: 1]},
          {{Nx, :expm1, 1}, [ulps: 1]},
          {{{Nx, :log, 1}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :log1p, 1}, "vectorized input"}, [ulps: 1]}
        ]

      _ ->
        []
    end

  use Nx.Conformance,
    backend: {Torchx.Backend, device: default_device},
    overrides: overrides,
    skip: [
      {{Nx, :population_count, 1}, "Torchx does not support population_count"},
      {{Nx, :reduce, 4}, "Torchx does not support custom reductions"},
      {{{Nx, :sum, 2}, "widens unsigned integers"}, "Torchx copies u32 sums incorrectly"},
      {{{Nx, :expm1, 1}, :complex}, "Torchx does not support complex values for expm1"},
      {{{Nx, :log1p, 1}, :complex}, "Torchx does not support complex values for log1p"}
      | device_skips
    ]
end
