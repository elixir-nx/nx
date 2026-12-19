defmodule Nx.Conformance.Aggregation do
  @moduledoc false

  defmacro __using__(_) do
    quote do
      @moduletag group: :aggregation

      conformance_describe {Nx, :standard_deviation, 2} do
        @tag :f64
        conformance_test "sample deviation" do
          input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)
          assert_conforms(&Nx.standard_deviation(&1, ddof: 1), [input])
        end

        @tag :f32
        conformance_test "population deviation" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.standard_deviation(&1, []), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true, ddof: 1]
          assert_conforms(&Nx.standard_deviation(&1, opts), [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.standard_deviation(&1, axes: [0]), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.standard_deviation(&1, axes: [1]), [input], jit: true)
        end

        @tag :f32
        @tag :jit
        conformance_test "small spread around a large mean" do
          input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])
          assert_conforms(&Nx.standard_deviation(&1, []), [input], jit: true)
        end
      end

      conformance_describe {Nx, :reduce, 4} do
        @describetag :callback_fun

        @tag :f32
        conformance_test "full reduction" do
          input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])
          assert_conforms(fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end, [input])
        end

        @tag :f64
        conformance_test "sums repeated tenths" do
          input = Nx.broadcast(Nx.tensor(0.1, type: :f64), {128})
          assert_conforms(fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end, [input])
        end

        @tag :s32
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1, -2, 3], [4, 5, 6]])
          opts = [axes: [1], keep_axes: true]
          assert_conforms(fn t -> Nx.reduce(t, 1, opts, &Nx.multiply/2) end, [input])
        end
      end

      conformance_describe {Nx, :sum, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.sum(&1, []), [input])
        end

        @tag :s8
        conformance_test "widens small integers" do
          input = Nx.tensor([[100, 100, 100], [-128, 127, 5]], type: :s8)
          assert_conforms(&Nx.sum(&1, axes: [1]), [input])
        end

        @tag :u8
        conformance_test "widens unsigned integers" do
          input = Nx.tensor([[200, 200], [255, 1]], type: :u8)
          assert_conforms(&Nx.sum(&1, axes: [0]), [input])
        end

        @tag :f64
        conformance_test "sums repeated tenths" do
          input = Nx.broadcast(Nx.tensor(0.1, type: :f64), {128})
          assert_conforms(&Nx.sum(&1, []), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axes" do
          input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])
          opts = [axes: [:row, :column], keep_axes: true]
          assert_conforms(&Nx.sum(&1, opts), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.iota({2, 2, 3}, type: :s32) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.sum(&1, axes: [1]), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.iota({3, 4}, type: :f32)
          assert_conforms(&Nx.sum(&1, axes: [0]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :product, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 0.5], [4.0, 0.25, -3.0]])
          assert_conforms(&Nx.product(&1, []), [input])
        end

        @tag :s8
        conformance_test "widens small integers" do
          input = Nx.tensor([[10, 10, 10], [-4, 5, 6]], type: :s8)
          assert_conforms(&Nx.product(&1, axes: [1]), [input])
        end

        @tag :f64
        conformance_test "products of repeated factors" do
          input = Nx.broadcast(Nx.tensor(1.01, type: :f64), {64})
          assert_conforms(&Nx.product(&1, []), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.product(&1, opts), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.product(&1, []), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
          assert_conforms(&Nx.product(&1, axes: [1]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :mean, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.mean(&1, []), [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          input = Nx.tensor([[1, 2, 4], [7, 8, 10]])
          assert_conforms(&Nx.mean(&1, axes: [1]), [input])
        end

        @tag :f64
        conformance_test "averages repeated tenths" do
          input = Nx.broadcast(Nx.tensor(0.1, type: :f64), {128})
          assert_conforms(&Nx.mean(&1, []), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.mean(&1, opts), [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.mean(&1, axes: [0]), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.mean(&1, axes: [1]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :reduce_min, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.reduce_min(&1, []), [input])
        end

        @tag :s32
        conformance_test "negative integers" do
          input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])
          assert_conforms(&Nx.reduce_min(&1, axes: [0]), [input])
        end

        @tag :u8
        conformance_test "keeps unsigned type" do
          input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)
          assert_conforms(&Nx.reduce_min(&1, axes: [1]), [input])
        end

        @tag :f32
        conformance_test "infinite values" do
          input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])
          assert_conforms(&Nx.reduce_min(&1, axes: [1]), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.reduce_min(&1, opts), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.reduce_min(&1, []), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])
          assert_conforms(&Nx.reduce_min(&1, axes: [1]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :reduce_max, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.reduce_max(&1, []), [input])
        end

        @tag :s32
        conformance_test "negative integers" do
          input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])
          assert_conforms(&Nx.reduce_max(&1, axes: [0]), [input])
        end

        @tag :u8
        conformance_test "keeps unsigned type" do
          input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)
          assert_conforms(&Nx.reduce_max(&1, axes: [1]), [input])
        end

        @tag :f32
        conformance_test "infinite values" do
          input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])
          assert_conforms(&Nx.reduce_max(&1, axes: [1]), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.reduce_max(&1, opts), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.reduce_max(&1, []), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])
          assert_conforms(&Nx.reduce_max(&1, axes: [1]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :all, 2} do
        @tag :u8
        conformance_test "all elements" do
          input = Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :u8)
          assert_conforms(&Nx.all(&1, []), [input])
        end

        @tag :s32
        conformance_test "zero entries" do
          input = Nx.tensor([[1, 0, 3], [4, 5, 6]])
          assert_conforms(&Nx.all(&1, axes: [1]), [input])
        end

        @tag :f32
        conformance_test "float inputs" do
          input = Nx.tensor([[0.5, 0.0], [-1.0, 2.0]])
          assert_conforms(&Nx.all(&1, axes: [0]), [input])
        end

        @tag :u8
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8, names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.all(&1, opts), [input])
        end

        @tag :u8
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.all(&1, []), [input])
        end

        @tag :u8
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1, 0], [1, 1]], type: :u8)
          assert_conforms(&Nx.all(&1, axes: [0]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :any, 2} do
        @tag :u8
        conformance_test "all elements" do
          input = Nx.tensor([[0, 0, 0], [0, 5, 0]], type: :u8)
          assert_conforms(&Nx.any(&1, []), [input])
        end

        @tag :s32
        conformance_test "zero entries" do
          input = Nx.tensor([[0, 0, 0], [4, 0, 0]])
          assert_conforms(&Nx.any(&1, axes: [1]), [input])
        end

        @tag :f32
        conformance_test "float inputs" do
          input = Nx.tensor([[0.0, 0.0], [-1.0, 0.0]])
          assert_conforms(&Nx.any(&1, axes: [0]), [input])
        end

        @tag :u8
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8, names: [:row, :column])
          opts = [axes: [:column], keep_axes: true]
          assert_conforms(&Nx.any(&1, opts), [input])
        end

        @tag :u8
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.any(&1, []), [input])
        end

        @tag :u8
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[0, 0], [0, 1]], type: :u8)
          assert_conforms(&Nx.any(&1, axes: [0]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :all_close, 3} do
        @tag :f32
        conformance_test "values within the default tolerance" do
          left = Nx.tensor([1.0, 100.0, -1.0e-9])
          right = Nx.tensor([1.000001, 100.0005, 0.0])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        conformance_test "values outside the default tolerance" do
          left = Nx.tensor([1.0, 100.0])
          right = Nx.tensor([1.0, 100.1])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        conformance_test "custom tolerances" do
          left = Nx.tensor([1.0, 2.0])
          right = Nx.tensor([1.05, 2.1])
          assert_conforms(&Nx.all_close(&1, &2, atol: 0.0, rtol: 0.1), [left, right])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "infinite values" do
          left = Nx.tensor([:infinity, :neg_infinity, 1.0])
          right = Nx.tensor([:infinity, :neg_infinity, 1.0])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "nan values" do
          left = Nx.tensor([:nan, 1.0])
          right = Nx.tensor([:nan, 1.0])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "nan values with equal_nan" do
          left = Nx.tensor([:nan, 1.0])
          right = Nx.tensor([:nan, 1.0])
          assert_conforms(&Nx.all_close(&1, &2, equal_nan: true), [left, right])
        end

        @tag :s32
        conformance_test "integer inputs" do
          left = Nx.tensor([1, 2, 3])
          right = Nx.tensor([1, 2, 4])
          assert_conforms(&Nx.all_close(&1, &2, atol: 1.0), [left, right])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "broadcasts named axes" do
          left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], names: [:row, :column])
          right = Nx.tensor([1.0, 2.0], names: [:column])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "mixed vectorized inputs" do
          left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
          right = Nx.tensor([1.0, 2.0])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          left = Nx.tensor([1.0, 2.0])
          right = Nx.tensor([1.000001, 2.5])
          assert_conforms(&Nx.all_close(&1, &2, []), [left, right], jit: true)
        end
      end

      conformance_describe {Nx, :variance, 2} do
        @tag :f64
        conformance_test "sample variance" do
          input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)
          assert_conforms(&Nx.variance(&1, ddof: 1), [input])
        end

        @tag :f32
        conformance_test "population variance" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
          assert_conforms(&Nx.variance(&1, []), [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          input = Nx.tensor([[1, 2, 4], [7, 8, 10]])
          assert_conforms(&Nx.variance(&1, axes: [1], ddof: 2), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axes" do
          input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])
          opts = [axes: [:batch, :column], keep_axes: true]
          assert_conforms(&Nx.variance(&1, opts), [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.variance(&1, ddof: 1), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "small spread around a large mean" do
          input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_000.0, 20_001.0])
          assert_conforms(&Nx.variance(&1, []), [input], jit: true)
        end
      end

      conformance_describe {Nx, :weighted_mean, 3} do
        @tag :f32
        conformance_test "weights with the input shape" do
          input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
          weights = Nx.tensor([[0.5, 1.0, 0.0], [2.0, 1.0, 3.0]])
          assert_conforms(&Nx.weighted_mean(&1, &2, []), [input, weights])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          input = Nx.tensor([[1, 2, 3], [4, 5, 6]])
          weights = Nx.tensor([[1, 1, 0], [2, 1, 3]])
          assert_conforms(&Nx.weighted_mean(&1, &2, axes: [1]), [input, weights])
        end

        @tag :f32
        conformance_test "broadcasts weights over the other axes" do
          input = Nx.iota({2, 3, 2}, type: :f32)
          weights = Nx.tensor([1.0, 0.5, 3.0])
          assert_conforms(&Nx.weighted_mean(&1, &2, axes: [1]), [input, weights])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.iota({2, 2, 3}, type: :f32, names: [:x, :y, :z])
          weights = Nx.tensor([[[0, 1, 2], [1, 1, 0]], [[-1, 1, -1], [1, 1, -1]]], type: :f32)
          opts = [axes: [:z], keep_axes: true]
          assert_conforms(&Nx.weighted_mean(&1, &2, opts), [input, weights])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input and weights" do
          input = Nx.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]) |> Nx.vectorize(:x)
          weights = Nx.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]) |> Nx.vectorize(:y)
          assert_conforms(&Nx.weighted_mean(&1, &2, []), [input, weights])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
          weights = Nx.tensor([[1.0, 0.5], [0.25, 2.0]])
          assert_conforms(&Nx.weighted_mean(&1, &2, axes: [0]), [input, weights], jit: true)
        end
      end

      conformance_describe {Nx, :covariance, 2} do
        @tag :f32
        conformance_test "population covariance" do
          input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
          assert_conforms(&Nx.covariance(&1, []), [input])
        end

        @tag :f64
        conformance_test "sample covariance" do
          input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]], type: :f64)
          assert_conforms(&Nx.covariance(&1, ddof: 1), [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          input = Nx.tensor([[1, 2], [3, 4], [5, 7]])
          assert_conforms(&Nx.covariance(&1, []), [input])
        end

        @tag :f32
        conformance_test "batched input" do
          input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)
          assert_conforms(&Nx.covariance(&1, []), [input])
        end

        @tag :c64
        conformance_test "complex values" do
          input = Nx.tensor([[Complex.new(1, 1), 2], [3, Complex.new(0, -2)], [4, 1]])
          assert_conforms(&Nx.covariance(&1, []), [input])
        end
      end

      conformance_describe {Nx, :covariance, 3} do
        @tag :f32
        conformance_test "supplied mean" do
          input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
          mean = Nx.tensor([4.0, 3.0])
          assert_conforms(&Nx.covariance(&1, &2, []), [input, mean])
        end

        @tag :f32
        conformance_test "supplied mean with ddof" do
          input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
          mean = Nx.tensor([4.0, 3.0])
          assert_conforms(&Nx.covariance(&1, &2, ddof: 1), [input, mean])
        end

        @tag :f32
        conformance_test "mean broadcast over the batch" do
          input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)
          mean = Nx.tensor([4.0, 3.0])
          assert_conforms(&Nx.covariance(&1, &2, []), [input, mean])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
          mean = Nx.tensor([4.0, 3.0])
          assert_conforms(&Nx.covariance(&1, &2, ddof: 1), [input, mean], jit: true)
        end
      end

      conformance_describe {Nx, :logsumexp, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
          assert_conforms(&Nx.logsumexp(&1, []), [input])
        end

        @tag :s32
        conformance_test "promotes integers to floats" do
          input = Nx.tensor([[1, 2], [3, 4], [5, 6]])
          assert_conforms(&Nx.logsumexp(&1, axes: [0]), [input])
        end

        @tag :f32
        conformance_test "large inputs" do
          input = Nx.tensor([[1000.0, 1001.0], [-1000.0, -1001.0]])
          assert_conforms(&Nx.logsumexp(&1, axes: [1]), [input])
        end

        @tag :f32
        conformance_test "exp scaling factor" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
          assert_conforms(&Nx.logsumexp(&1, axes: [1], exp_scaling_factor: 0.5), [input])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "negative infinity" do
          input = Nx.tensor([[:neg_infinity, :neg_infinity], [0.0, :neg_infinity]])
          assert_conforms(&Nx.logsumexp(&1, axes: [1]), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axes" do
          input = Nx.iota({2, 2, 2}, type: :f32, names: [:x, :y, :z])
          opts = [axes: [:x, :z], keep_axes: true]
          assert_conforms(&Nx.logsumexp(&1, opts), [input])
        end

        @tag :f32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) |> Nx.vectorize(:x)
          assert_conforms(&Nx.logsumexp(&1, axes: [0], keep_axes: true), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
          assert_conforms(&Nx.logsumexp(&1, axes: [0]), [input], jit: true)
        end
      end

      conformance_describe {Nx, :argmin, 2} do
        @tag :f32
        conformance_test "index in the flattened tensor" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.argmin(&1, []), [input])
        end

        @tag :s32
        conformance_test "along an axis" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])
          assert_conforms(&Nx.argmin(&1, axis: 1), [input])
        end

        @tag :f32
        conformance_test "ties prefer the lower index" do
          input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
          assert_conforms(&Nx.argmin(&1, axis: 1), [input])
        end

        @tag :f32
        conformance_test "ties prefer the higher index" do
          input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
          assert_conforms(&Nx.argmin(&1, axis: 1, tie_break: :high), [input])
        end

        @tag :u8
        conformance_test "unsigned integers with an s64 result" do
          input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)
          assert_conforms(&Nx.argmin(&1, axis: 0, type: :s64), [input])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "infinite values" do
          input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])
          assert_conforms(&Nx.argmin(&1, axis: 1), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          assert_conforms(&Nx.argmin(&1, axis: :column, keep_axis: true), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.argmin(&1, axis: 0), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])
          assert_conforms(&Nx.argmin(&1, axis: 1), [input], jit: true)
        end
      end

      conformance_describe {Nx, :argmax, 2} do
        @tag :f32
        conformance_test "index in the flattened tensor" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
          assert_conforms(&Nx.argmax(&1, []), [input])
        end

        @tag :s32
        conformance_test "along an axis" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])
          assert_conforms(&Nx.argmax(&1, axis: 1), [input])
        end

        @tag :f32
        conformance_test "ties prefer the lower index" do
          input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
          assert_conforms(&Nx.argmax(&1, axis: 1), [input])
        end

        @tag :f32
        conformance_test "ties prefer the higher index" do
          input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
          assert_conforms(&Nx.argmax(&1, axis: 1, tie_break: :high), [input])
        end

        @tag :u8
        conformance_test "unsigned integers with an s64 result" do
          input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)
          assert_conforms(&Nx.argmax(&1, axis: 0, type: :s64), [input])
        end

        @tag :f32
        @tag :nan_inf
        conformance_test "infinite values" do
          input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])
          assert_conforms(&Nx.argmax(&1, axis: 1), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          assert_conforms(&Nx.argmax(&1, axis: :column, keep_axis: true), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.argmax(&1, axis: 0), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])
          assert_conforms(&Nx.argmax(&1, axis: 1), [input], jit: true)
        end
      end

      conformance_describe {Nx, :median, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])
          assert_conforms(&Nx.median(&1, []), [input])
        end

        @tag :s32
        conformance_test "odd length" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])
          assert_conforms(&Nx.median(&1, axis: 0), [input])
        end

        @tag :s32
        conformance_test "even length" do
          input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])
          assert_conforms(&Nx.median(&1, axis: 1), [input])
        end

        @tag :f64
        conformance_test "even length floats" do
          input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)
          assert_conforms(&Nx.median(&1, axis: 1), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          assert_conforms(&Nx.median(&1, axis: :column, keep_axis: true), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.median(&1, axis: 0), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])
          assert_conforms(&Nx.median(&1, axis: 1), [input], jit: true)
        end
      end

      conformance_describe {Nx, :mode, 2} do
        @tag :f32
        conformance_test "all elements" do
          input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])
          assert_conforms(&Nx.mode(&1, []), [input])
        end

        @tag :s32
        conformance_test "odd length" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])
          assert_conforms(&Nx.mode(&1, axis: 0), [input])
        end

        @tag :s32
        conformance_test "even length" do
          input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])
          assert_conforms(&Nx.mode(&1, axis: 1), [input])
        end

        @tag :f64
        conformance_test "even length floats" do
          input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)
          assert_conforms(&Nx.mode(&1, axis: 1), [input])
        end

        @tag :f32
        @tag :named_axes
        conformance_test "keeps the reduced axis" do
          input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
          assert_conforms(&Nx.mode(&1, axis: :column, keep_axis: true), [input])
        end

        @tag :s32
        @tag :vectorized
        conformance_test "vectorized input" do
          input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)
          assert_conforms(&Nx.mode(&1, axis: 0), [input])
        end

        @tag :f32
        @tag :jit
        conformance_test "compiled" do
          input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])
          assert_conforms(&Nx.mode(&1, axis: 1), [input], jit: true)
        end
      end
    end
  end
end
