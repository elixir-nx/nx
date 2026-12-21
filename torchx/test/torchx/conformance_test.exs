defmodule Torchx.ConformanceTest do
  default_device = System.get_env("TORCHX_DEFAULT_DEVICE", "cpu") |> String.to_existing_atom()

  device_excludes =
    if default_device == :mps do
      [
        {{{Nx, :conjugate, 1}, "correctly returns complex conjugate"},
         "MPS does not support conjugate for complex"},
        {{{Nx, :conjugate, 1}, "Nx.conjugate(1)"}, "MPS does not support conjugate for complex"},
        {{{Nx, :all_close, 3}, "Nx.all_close(x, y)"}, "MPS does not support f64"},
        {{{Nx, :all_close, 3}, "Nx.all_close(x, x) (2)"}, "MPS does not support f64"},
        {{{Nx, :indexed_add, 3}, "complex regression"}, "MPS index_put does not support complex"},
        {{{Nx, :indexed_add, 4}, "s64 updates widen an s32 target"},
         "MPS index_put does not support s64"},
        {:f64, "MPS does not support f64"},
        {:c128, "MPS does not support c128"}
      ]
    else
      []
    end

  overrides =
    case default_device do
      :cpu ->
        overrides = [
          {{{Nx, :acosh, 1}, "named tensor"}, [ulps: 1]},
          {{{Nx, :pow, 2}, "complex scalars"}, [ulps: 1]},
          {{{Nx, :divide, 2}, "complex scalars"}, [ulps: 1]},
          {{{Nx, :sigmoid, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :cos, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :tan, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :cosh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :sinh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :tanh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :asin, 1}, "complex scalar"}, [ulps: 2]},
          {{{Nx, :atanh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :sqrt, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :rsqrt, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :cbrt, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :erf_inv, 1}, "Nx.erf_inv(Nx.tensor([0.1, 0.5, 0.9], names: [:x], type: :f64))"},
           [ulps: 1]},
          {{{Nx, :erf_inv, 1}, "Nx.erf_inv(Nx.tensor(0.1, type: :f64))"}, [ulps: 1]},
          {{{Nx, :atan2, 2}, "broadcasts a scalar over named axes"}, [ulps: 1]},
          {{{Nx, :acosh, 1}, "complex values"}, [ulps: 1]},
          {{{Nx, :variance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :standard_deviation, 2}, "axes and ddof"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "population covariance"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "sample covariance"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "promotes integers to floats"}, [ulps: 1]},
          {{{Nx, :covariance, 2}, "batched input"}, [ulps: 2]},
          {{{Nx, :covariance, 2}, "complex values"}, [ulps: 1]},
          {{{Nx, :covariance, 1}, "calculates the covariance of a tensor"}, [ulps: 1]},
          {{{Nx, :covariance, 1}, "uses optional ddof"}, [ulps: 2]},
          {{{Nx, :covariance, 1}, "with tensor batch"}, [ulps: 1]},
          {{{Nx, :standard_deviation, 1}, "uses optional axes"}, [ulps: 2]},
          {{{Nx, :exp, 1}, "vectorized input"}, [ulps: 1]},
          {{{Nx, :expm1, 1}, "double precision"}, [ulps: 1]},
          {{{Nx, :expm1, 1}, "near zero or one"}, [ulps: 1]},
          {{{Nx, :log1p, 1}, "double precision"}, [ulps: 1]},
          {{{Nx, :log1p, 1}, "near zero or one"}, [ulps: 1]},
          {{{Nx, :sqrt, 1}, "near zero or one"}, [ulps: 1]}
        ]

        if match?({:win32, _}, :os.type()) do
          [
            {{{Nx, :exp, 1}, "complex values"}, [ulps: 1]},
            {{{Nx, :log, 1}, "complex values"}, [ulps: 1]}
            | overrides
          ]
        else
          overrides
        end

      :mps ->
        [
          {{{Nx, :pow, 2}, "complex scalars"}, [ulps: 1]},
          {{{Nx, :sigmoid, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :cos, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :tan, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :sinh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :tanh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :acos, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :asin, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :atan, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :acosh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :asinh, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :sqrt, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :cbrt, 1}, "complex scalar"}, [ulps: 1]},
          {{{Nx, :fft, 2}, "Nx.fft(tensor, axis: -1)"}, [ulps: 1]},
          {{{Nx, :rfft, 2}, "Nx.rfft(Nx.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]))"}, [ulps: 1]},
          {{{Nx, :fft, 2}, "Nx.fft(Nx.tensor([1, 1, 1, 0, 1, 1]))"}, [ulps: 1]},
          {{{Nx, :atan2, 2}, "Nx.atan2(Nx.tensor([1, 2, 3], names: [:data]), 1)"}, [ulps: 1]},
          {{{Nx, :atan2, 2}, "Nx.atan2(1, Nx.tensor([1.0, 2.0, 3.0], names: [:data]))"},
           [ulps: 1]},
          {{{Nx, :log, 2}, "Nx.log(Nx.tensor([3, 9, 27, 81]), 3)"}, [ulps: 1]},
          {{{Nx.LinAlg, :norm, 2}, "correctly support axes option"}, [ulps: 1]},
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
          {{{Nx, :logsumexp, 2}, "each axis of a named tensor"}, [ulps: 1]},
          {{{Nx, :covariance, 1}, "calculates the covariance of a tensor"}, [ulps: 1]},
          {{{Nx, :covariance, 1}, "uses optional ddof"}, [ulps: 2]},
          {{{Nx, :covariance, 1}, "with tensor batch"}, [ulps: 1]},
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
    exclude: [
      {{{Nx, :product, 1}, "does not overflow"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :product, 1}, "computes the product across types"},
       "Torchx copies u32 results incorrectly"},
      {{{Nx, :sum, 1}, "does not overflow"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :sum, 1}, "computes the sum across types"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :ifft, 2},
        "Nx.ifft(Nx.tensor([[1, 1, 0, 0, 2, 3], [1, 0, 0, 0, 2, 3]]), length: 4)"},
       "Torchx ifft with :length returns the conjugate"},
      {{{Nx, :ifft, 2}, "Nx.ifft(Nx.tensor([1, 1, 0]), length: :power_of_two)"},
       "Torchx ifft with :length returns the conjugate"},
      {{{Nx, :ifft, 2}, "Nx.ifft(Nx.tensor([1, 1, 0, 0, 2, 3]), length: 4)"},
       "Torchx ifft with :length returns the conjugate"},
      {{{Nx, :ifft, 2}, "Nx.ifft(tensor, length: 4)"},
       "Torchx ifft with :length returns the conjugate"},
      {{{Nx, :ifft, 2}, "Nx.ifft(Nx.tensor([1, 1]), length: 4)"},
       "Torchx ifft with :length returns the conjugate"},
      {{{Nx, :argsort, 2}, "Nx.argsort(t, axis: :y, direction: :asc, type: :u32)"},
       "Torchx copies u32 results incorrectly"},
      {{{Nx, :quotient, 2}, "Nx.quotient(left, right)"}, "Torchx copies u32 results incorrectly"},
      {{{Nx, :round, 1}, "Nx.round(Nx.tensor([-1.5, -0.5, 0.5, 1.5], names: [:x]))"},
       "Torchx round rounds ties to even"},
      {{Nx, :count_leading_zeros, 1}, "Torchx does not support count_leading_zeros"},
      {{{Nx, :fft, 2}, "Bluestein clause"},
       "float32 noise in the zero entries exceeds the 1.0e-9 tolerance"},
      {{{Nx, :as_type, 2}, "keeps only real part when downcasting complex to real"},
       "Torchx copies u32 results incorrectly"},
      {{{Nx, :abs, 1}, "changes nothing for unsigned types"},
       "Torchx copies u32 results incorrectly"},
      {{{Nx, :sign, 1}, "returns NaN for NaN"}, "Torchx sign returns 0 for NaN"},
      {{{Nx, :from_binary, 3}, "round-trips sub-byte tensors whose binary is not byte-aligned"},
       "Torchx does not keep the original binary"},
      {{Nx, :window_reduce, 5}, "Torchx does not support window_reduce"},
      {{{Nx, :window_sum, 3}, "computes window scatter min with same padding"},
       "Torchx returns a different window_scatter_min result with same padding"},
      {{{Nx, :window_sum, 3}, "computes window reduce (sum of squares) with same padding"},
       "Torchx does not support window_reduce"},
      {{{Nx, :window_sum, 3},
        "computes window reduce (custom sum) matches window_sum with same padding"},
       "Torchx does not support window_reduce"},
      {{{Nx, :slice, 3}, "supports an dynamic tensor"},
       "Torchx raises a shape mismatch when slicing with a tensor index"},
      {{{Nx, :indexed_add, 3}, "works with all integer types in indices"},
       "Torchx index_put rejects some integer index types"},
      {{{Nx, :conv, 3}, "supports complex values"}, "Torchx cannot create complex iota"},
      {{{Nx, :conv, 3}, "vectorization"}, "Torchx does not support :batch_group_size"},
      {{{Nx, :pad, 3}, "with a pad value of a wider type"},
       "Torchx fills interior padding with 0 instead of the pad value"},
      {{{Nx, :pad, 3}, "with interior padding"},
       "Torchx fills interior padding with 0 instead of the pad value"},
      {{{Nx, :argmin, 2}, "works with non finites"}, "Torchx argmin ignores NaN"},
      {{{Nx, :argmax, 2}, "works with non finites"}, "Torchx argmax ignores NaN"},
      {{Nx, :population_count, 1}, "Torchx does not support population_count"},
      {{Nx, :reduce, 4}, "Torchx does not support custom reductions"},
      {{{Nx, :sum, 2}, "widens unsigned integers"}, "Torchx copies u32 sums incorrectly"},
      {{{Nx, :product, 2}, "unsigned input"}, "Torchx copies u32 products incorrectly"},
      {{{Nx, :argmin, 2}, "high tie break with u32 indices"},
       "Torchx copies u32 indices incorrectly"},
      {{{Nx, :argmax, 2}, "high tie break with u32 indices"},
       "Torchx copies u32 indices incorrectly"},
      {{{Nx, :expm1, 1}, :complex}, "Torchx does not support complex values for expm1"},
      {{{Nx, :log1p, 1}, :complex}, "Torchx does not support complex values for log1p"}
      | device_excludes
    ]
end
