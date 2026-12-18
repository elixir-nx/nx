defmodule Nx.RandomTest do
  use ExUnit.Case, async: true

  import Nx.Testing

  doctest Nx.Random

  describe "key/1" do
    test "transforms given integer into PRNG key" do
      key = Nx.Random.key(44)
      assert key == Nx.tensor([0, 44], type: :u32)
    end
  end

  describe "split/2" do
    test "splits key into multiple keys" do
      key = Nx.Random.key(33)

      two_keys = Nx.Random.split(key)
      multiple_keys = Nx.Random.split(key, parts: 12)

      assert two_keys ==
               Nx.tensor(
                 [
                   [671_281_441, 790_285_293],
                   [234_515_160, 3_878_582_434]
                 ],
                 type: :u32
               )

      assert multiple_keys ==
               Nx.tensor(
                 [
                   [966_561_810, 334_783_285],
                   [1_262_072_629, 1_899_563_600],
                   [3_750_833_143, 3_406_870_597],
                   [2_539_864_401, 3_552_854_032],
                   [201_687_315, 590_048_257],
                   [3_348_546_826, 4_091_268_549],
                   [1_610_907_819, 3_073_378_539],
                   [3_054_273_782, 2_286_163_366],
                   [4_120_769_120, 1_468_859_077],
                   [2_405_343_452, 1_650_615_538],
                   [4_063_810_472, 2_490_879_298],
                   [259_087_434, 3_260_250_733]
                 ],
                 type: :u32
               )
    end
  end

  describe "shuffle" do
    test "shuffle tensor for axis other that 0" do
      key = Nx.Random.key(42)
      nums = Nx.iota({3, 4}, axis: 1)
      {result, _} = Nx.Random.shuffle(key, nums, axis: 1)

      assert result ==
               Nx.tensor([
                 [2, 0, 1, 3],
                 [2, 0, 1, 3],
                 [2, 0, 1, 3]
               ])
    end
  end

  describe "distributions" do
    defp distribution_case(name, args: args, expected: expected) do
      seed = :erlang.adler32("#{name}threefry2x32")
      key = Nx.Random.key(seed)
      actual = apply(Nx.Random, name, [key | args])

      assert_all_close(actual, expected)
    end

    test "randint" do
      distribution_case(:randint_split,
        args: [0, 10, [shape: {5}]],
        expected: Nx.tensor([1, 1, 4, 1, 9], type: :s64)
      )
    end

    test "uniform" do
      distribution_case(:uniform_split,
        args: [0.0, 1.0, [shape: {5}]],
        expected:
          Nx.tensor([0.40235483, 0.86897706, 0.87899947, 0.98497891, 0.83098864], type: :f32)
      )
    end
  end

  describe "types" do
    test "randint" do
      key = Nx.Random.key(44)

      # Default
      assert Nx.Random.randint_split(key, Nx.tensor(0, type: :u8), Nx.tensor(100, type: :u8)) ==
               Nx.tensor(12, type: :u8)

      # Explicit
      assert Nx.Random.randint_split(key, 0, 100, type: :u8) == Nx.tensor(12, type: :u8)
      assert Nx.Random.randint_split(key, 0, 100, type: :u64) == Nx.tensor(10, type: :u64)
      assert Nx.Random.randint_split(key, 0, 100, type: :s64) == Nx.tensor(10, type: :s64)
    end

    test "uniform" do
      key = Nx.Random.key(44)

      # default
      assert Nx.Random.uniform_split(key, 0, 100) == Nx.tensor(0.9405970573425293, type: :f32)

      # inference
      assert Nx.Random.uniform_split(key, Nx.tensor(0, type: :bf16), Nx.tensor(100, type: :bf16)) ==
               Nx.tensor(42.75, type: :bf16)

      # int to float cast
      assert Nx.Random.uniform_split(key, 0, 100, type: :bf16) == Nx.tensor(42.75, type: :bf16)

      # f32 to bf16 downcast
      assert Nx.Random.uniform_split(key, 0.0, 100.0, type: :bf16) ==
               Nx.tensor(42.75, type: :bf16)

      # upcast
      assert Nx.Random.uniform_split(key, 0.0, 100.0, type: :f64) ==
               Nx.tensor(49.70372348385783, type: :f64)
    end

    test "f8_e4m3fn" do
      key = Nx.Random.key(44)
      {result, _key} = Nx.Random.uniform(key, type: :f8_e4m3fn)
      assert Nx.type(result) == {:f8_e4m3fn, 8}
    end

    test "normal" do
      key = Nx.Random.key(44)

      # default
      assert Nx.Random.normal_split(key, 0, 100) == Nx.tensor(-234.9235382080078, type: :f32)

      # inference
      assert Nx.Random.normal_split(key, Nx.tensor(0, type: :bf16), Nx.tensor(100, type: :bf16)) ==
               Nx.tensor(-17.625, type: :bf16)

      # int to float cast
      assert Nx.Random.normal_split(key, 0, 100, type: :bf16) == Nx.tensor(-17.625, type: :bf16)

      # f32 to bf16 downcast
      assert Nx.Random.normal_split(key, 0.0, 100.0, type: :bf16) ==
               Nx.tensor(-17.625, type: :bf16)

      # f32 to f16 downcast
      assert Nx.Random.normal_split(key, 0.0, 100.0, type: :f16) ==
               Nx.tensor(-17.15625, type: :f16)

      # complex
      assert Nx.Random.normal_split(key, 0.0, 100.0, type: :c64) ==
               Nx.complex(-0.7426701188087463, 6.513392925262451)

      # upcast
      assert Nx.Random.normal_split(key, 0, 100, type: :f64) ==
               Nx.tensor(-0.7426619192938078, type: :f64)

      # 8-bit floats
      for type <- [:f8_e4m3fn, :f8] do
        result = Nx.Random.normal_split(key, 0, 1, shape: {256}, type: type)
        assert Nx.type(result) == Nx.Type.normalize!(type)
        assert Nx.any(Nx.is_infinity(result)) == Nx.tensor(0, type: :u8)
        assert Nx.any(Nx.is_nan(result)) == Nx.tensor(0, type: :u8)
      end

      # bf16 finiteness and exact type-specific next_after(-1.0) lower bound
      bf16_samples = Nx.Random.normal_split(key, 0, 1, shape: {1000}, type: :bf16)
      assert Nx.any(Nx.is_infinity(bf16_samples)) == Nx.tensor(0, type: :u8)
      assert Nx.any(Nx.is_nan(bf16_samples)) == Nx.tensor(0, type: :u8)

      for {type, expected_min} <- [
            {:f8, -0.875},
            {:f8_e4m3fn, -0.9375},
            {:bf16, -0.99609375},
            {:f16, -0.99951171875}
          ] do
        expr = Nx.Defn.debug_expr(&Nx.Random.normal_split(&1, 0, 1, type: type)).(key)
        %{data: %{op: :metadata, args: [mul, _]}} = expr
        %{data: %{op: :multiply, args: [_sqrt2, erf_inv]}} = mul
        %{data: %{op: :erf_inv, args: [u_meta]}} = erf_inv
        %{data: %{op: :metadata, args: [u_max, _]}} = u_meta
        %{data: %{op: :max, args: [_u_add, min_val]}} = u_max
        %{data: %{op: :constant, args: [actual_min]}} = min_val
        assert actual_min == expected_min
      end
    end

    test "multivariate_normal" do
      key = Nx.Random.key(12)

      # zero mean and identity covariance
      assert Nx.Random.multivariate_normal_split(
               key,
               Nx.tensor([0.0], type: :f32),
               Nx.eye(1, type: :f32)
             ) == Nx.tensor([-0.5135871767997742], type: :f32)

      assert Nx.Random.multivariate_normal_split(
               key,
               Nx.tensor([0.0, 0.0], type: :f32),
               Nx.eye(2, type: :f32)
             ) == Nx.tensor([0.37033140659332275, -0.9389336705207825], type: :f32)

      # int to float cast
      assert Nx.Random.multivariate_normal_split(key, Nx.tensor([0, 0]), Nx.eye(2)) ==
               Nx.tensor([0.37033140659332275, -0.9389336705207825], type: :f32)

      # f32 to bf16 downcast
      assert Nx.Random.multivariate_normal_split(
               key,
               Nx.tensor([0.0, 0.0], type: :f32),
               Nx.eye(2, type: :f32),
               type: :bf16
             ) == Nx.tensor([0.0146484375, 0.1318359375], type: :bf16)

      # f32 to f16 downcast
      assert Nx.Random.multivariate_normal_split(
               key,
               Nx.tensor([0.0, 0.0], type: :f32),
               Nx.eye(2, type: :f32),
               type: :f16
             ) == Nx.tensor([0.037322998046875, 0.1455078125], type: :f16)

      # upcast
      assert Nx.Random.multivariate_normal_split(
               key,
               Nx.tensor([0.0, 0.0], type: :f32),
               Nx.eye(2, type: :f32),
               type: :f64
             ) == Nx.tensor([-1.3117987538790747, -0.7082175895686632], type: :f64)
    end

    test "gumbel" do
      key = Nx.Random.key(44)

      # default
      assert Nx.type(Nx.Random.gumbel_split(key)) == {:f, 32}

      # shorthand atom and tuple types
      for type <- [:f32, {:f, 32}, :f64, :f16, :bf16, :f8_e4m3fn, :f8] do
        result = Nx.Random.gumbel_split(key, shape: {16}, type: type)
        assert Nx.type(result) == Nx.Type.normalize!(type)
        assert Nx.any(Nx.is_infinity(result)) == Nx.tensor(0, type: :u8)
        assert Nx.any(Nx.is_nan(result)) == Nx.tensor(0, type: :u8)
      end

      assert_raise ArgumentError, ~r/output type must be floating-point/, fn ->
        Nx.Random.gumbel_split(key, type: :s32)
      end

      assert_raise ArgumentError, ~r/output type must be floating-point/, fn ->
        Nx.Random.gumbel_split(key, type: :c64)
      end

      assert_raise ArgumentError, ~r/invalid numerical type/, fn ->
        Nx.Random.gumbel_split(key, type: :invalid)
      end
    end
  end

  describe "shapes" do
    test "randint" do
      key = Nx.Random.key(44)
      tensor = Nx.Random.randint_split(key, 0, 100, names: [:foo, :bar], shape: {10, 10})
      assert tensor.names == [:foo, :bar]
      assert tensor.shape == {10, 10}
    end

    test "uniform" do
      key = Nx.Random.key(44)
      tensor = Nx.Random.uniform_split(key, 0, 100, names: [:foo, :bar], shape: {10, 10})
      assert tensor.names == [:foo, :bar]
      assert tensor.shape == {10, 10}
    end

    test "normal" do
      key = Nx.Random.key(44)
      tensor = Nx.Random.normal_split(key, 0, 100, names: [:foo, :bar], shape: {10, 10})
      assert tensor.names == [:foo, :bar]
      assert tensor.shape == {10, 10}
    end

    test "multivariate_normal" do
      key = Nx.Random.key(12)

      tensor =
        Nx.Random.multivariate_normal_split(key, Nx.tensor([0, 0]), Nx.eye(2),
          names: [:foo, :bar, :baz],
          shape: {10, 10}
        )

      assert tensor.names == [:foo, :bar, :baz]
      assert tensor.shape == {10, 10, 2}
    end
  end

  describe "properties" do
    defp continuous_uniform_variance(a, b) do
      (b - a) ** 2 / 12
    end

    # about the mean
    defp discrete_uniform_second_moment(count) do
      (count - 1) * (count + 1) / 12
    end

    defp property_case(name,
           args: args,
           moment: moment,
           expected_func: expected_func,
           expected_args: expected_args
         ) do
      seed = :erlang.adler32("uniformthreefry2x32")
      key = Nx.Random.key(Nx.tensor(seed, type: :s64))
      t = apply(Nx.Random, name, [key | args])

      apply(Nx, moment, [t])
      |> assert_all_close(apply(expected_func, expected_args), rtol: 0.1)

      seed = :erlang.adler32("uniformthreefry2x32")
      key = Nx.Random.key(seed)
      t = apply(Nx.Random, name, [key | args])

      apply(Nx, moment, [t])
      |> assert_all_close(apply(expected_func, expected_args), rtol: 0.1)
    end

    test "uniform mean property" do
      property_case(:uniform_split,
        args: [10, 15, [shape: {10000}]],
        moment: :mean,
        expected_func: fn x -> Nx.tensor(x) end,
        expected_args: [12.5]
      )
    end

    test "randint mean property" do
      property_case(:randint_split,
        args: [10, 95, [shape: {10000}]],
        moment: :mean,
        expected_func: fn x -> Nx.tensor(x) end,
        expected_args: [52.5]
      )
    end

    test "uniform variance property" do
      property_case(:uniform_split,
        args: [Nx.tensor(10), Nx.tensor(15), [shape: {10000}]],
        moment: :variance,
        expected_func: fn a, b -> continuous_uniform_variance(a, b) end,
        expected_args: [10, 15]
      )
    end

    test "randint variance property" do
      property_case(:randint_split,
        args: [Nx.tensor(10), Nx.tensor(95), [shape: {10000}]],
        moment: :variance,
        expected_func: fn x -> discrete_uniform_second_moment(x) end,
        expected_args: [85]
      )
    end

    test "normal properties" do
      key = Nx.Random.key(:rand.uniform(10_000))
      normal = Nx.Random.normal_split(key, 10, 5, shape: {1_000})

      assert_all_close(Nx.mean(normal), 10, rtol: 0.1)
      assert_all_close(Nx.standard_deviation(normal), 5, rtol: 0.1)
    end

    test "multivariate_normal properties" do
      key = Nx.Random.key(:rand.uniform(10_000))

      mean = Nx.tensor([10, 10])
      covariance = Nx.tensor([[25, 25], [25, 25]])

      multivariate_normal =
        Nx.Random.multivariate_normal_split(
          key,
          mean,
          covariance,
          shape: {10_000}
        )

      assert_all_close(Nx.mean(multivariate_normal, axes: [0]), mean, rtol: 0.1)

      assert_all_close(
        Nx.covariance(multivariate_normal, mean),
        covariance,
        rtol: 0.1
      )
    end
  end
end
