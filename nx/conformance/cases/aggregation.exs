conformance_describe "argmin/2 compiled examples", {Nx, :argmin, 2} do
  conformance_test "computes the argmin on an axis" do
    assert_conforms(
      fn t -> Nx.argmin(t, axis: 1) end,
      [Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])],
      Nx.tensor([[1, 1, 0], [1, 0, 0]]),
      jit: true
    )
  end

  conformance_test "computes argmin with keep_axis: true" do
    assert_conforms(
      fn t -> Nx.argmin(t, axis: 1, keep_axis: true) end,
      [Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])],
      Nx.tensor([[[1, 1, 0]], [[1, 0, 0]]]),
      jit: true
    )
  end
end

conformance_describe "argmax/2 compiled examples", {Nx, :argmax, 2} do
  conformance_test "computes the argmax on an axis" do
    assert_conforms(
      fn t -> Nx.argmax(t, axis: 1) end,
      [Nx.tensor([[[1, 1, 1], [1, 1, 3]], [[6, 2, 3], [2, 8, 3]]])],
      Nx.tensor([[0, 0, 1], [0, 1, 0]]),
      jit: true
    )
  end

  conformance_test "computes argmax with tie_break: :high" do
    assert_conforms(
      fn t -> Nx.argmax(t, axis: 1) end,
      [Nx.tensor([[1, 2, 2], [1, 2, 2]])],
      Nx.tensor([1, 1]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.argmax(t, axis: 1, tie_break: :high) end,
      [Nx.tensor([[1, 2, 2], [1, 2, 2]])],
      Nx.tensor([2, 2]),
      jit: true
    )
  end

  conformance_test "computes argmax with keep_axis: true" do
    assert_conforms(
      fn t -> Nx.argmax(t, axis: 1, keep_axis: true) end,
      [Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])],
      Nx.tensor([[[0, 0, 0]], [[0, 1, 0]]]),
      jit: true
    )
  end
end

conformance_describe "argmin/1 compiled examples", {Nx, :argmin, 1} do
  @tag :s8
  @tag :u8
  @tag :bf16
  conformance_test "computes the argmin across types" do
    assert_conforms(fn t -> Nx.argmin(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(0), jit: true)

    assert_conforms(fn t -> Nx.argmin(t) end, [Nx.tensor([1, 2, 3], type: {:s, 8})], Nx.tensor(0),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmin(t) end, [Nx.tensor([1, 2, 3], type: {:u, 8})], Nx.tensor(0),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmin(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.argmin(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.argmin(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:bf, 16})],
      Nx.tensor(0),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmin(t) end, [Nx.tensor([[1, 2, 3], [4, 5, 6]])], Nx.tensor(0),
      jit: true
    )
  end
end

conformance_describe "argmax/1 compiled examples", {Nx, :argmax, 1} do
  @tag :s8
  @tag :u8
  @tag :bf16
  conformance_test "computes the argmax across types" do
    assert_conforms(fn t -> Nx.argmax(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(2), jit: true)

    assert_conforms(fn t -> Nx.argmax(t) end, [Nx.tensor([1, 2, 3], type: {:s, 8})], Nx.tensor(2),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmax(t) end, [Nx.tensor([1, 2, 3], type: {:u, 8})], Nx.tensor(2),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmax(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(2),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.argmax(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(2),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.argmax(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:bf, 16})],
      Nx.tensor(2),
      jit: true
    )

    assert_conforms(fn t -> Nx.argmax(t) end, [Nx.tensor([[1, 2, 3], [4, 5, 6]])], Nx.tensor(5),
      jit: true
    )
  end
end

conformance_describe "reduce_min/2 compiled examples", {Nx, :reduce_min, 2} do
  conformance_test "computes the min on a given axis" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

    assert_conforms(fn t -> Nx.reduce_min(t, axes: [1]) end, [t], Nx.reduce_min(t, axes: [1]),
      jit: true
    )

    assert_conforms(fn t -> Nx.reduce_min(t, axes: [-3]) end, [t], Nx.reduce_min(t, axes: [-3]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_min(t, axes: [1, -3]) end,
      [t],
      Nx.reduce_min(t, axes: [1, -3]),
      jit: true
    )
  end

  conformance_test "keeps dimensions if keep_axes" do
    assert_conforms(
      fn t -> Nx.reduce_min(t, keep_axes: true) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([1]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_min(t, keep_axes: true) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([1.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_min(t, axes: [0, 2], keep_axes: true) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[1], [4]]]),
      jit: true
    )
  end
end

conformance_describe "reduce_min/1 compiled examples", {Nx, :reduce_min, 1} do
  @tag :s8
  @tag :u8
  conformance_test "computes the minimum across types" do
    assert_conforms(fn t -> Nx.reduce_min(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(1), jit: true)

    assert_conforms(
      fn t -> Nx.reduce_min(t) end,
      [Nx.tensor([1, 2, 3], type: {:s, 8})],
      Nx.tensor(1, type: {:s, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_min(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )

    assert_conforms(fn t -> Nx.reduce_min(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(1.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_min(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(1, type: {:f, 32}),
      jit: true
    )
  end

  conformance_test "computes the minimum across nan" do
    assert_conforms(
      fn t -> Nx.reduce_min(t) end,
      [Nx.tensor([:nan, :nan, :nan])],
      Nx.tensor(:nan),
      jit: true
    )
  end
end

conformance_describe "reduce_max/2 compiled examples", {Nx, :reduce_max, 2} do
  conformance_test "computes the max on a given axis" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

    assert_conforms(fn t -> Nx.reduce_max(t, axes: [1]) end, [t], Nx.reduce_max(t, axes: [1]),
      jit: true
    )

    assert_conforms(fn t -> Nx.reduce_max(t, axes: [-3]) end, [t], Nx.reduce_max(t, axes: [-3]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_max(t, axes: [1, -3]) end,
      [t],
      Nx.reduce_max(t, axes: [1, -3]),
      jit: true
    )
  end

  conformance_test "keeps dimensions if keep_axes" do
    assert_conforms(
      fn t -> Nx.reduce_max(t, keep_axes: true) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([3]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_max(t, keep_axes: true) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([3.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_max(t, axes: [0, 2], keep_axes: true) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[3], [6]]]),
      jit: true
    )
  end
end

conformance_describe "reduce_max/1 compiled examples", {Nx, :reduce_max, 1} do
  @tag :s8
  @tag :u8
  conformance_test "computes the maximum across types" do
    assert_conforms(fn t -> Nx.reduce_max(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(3), jit: true)

    assert_conforms(
      fn t -> Nx.reduce_max(t) end,
      [Nx.tensor([1, 2, 3], type: {:s, 8})],
      Nx.tensor(3, type: {:s, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_max(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor(3, type: {:u, 8}),
      jit: true
    )

    assert_conforms(fn t -> Nx.reduce_max(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(3.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.reduce_max(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(3, type: {:f, 32}),
      jit: true
    )
  end
end

conformance_describe "mean/2 compiled examples", {Nx, :mean, 2} do
  conformance_test "computes mean over a single axis" do
    assert_conforms(fn t -> Nx.mean(t, axes: [0]) end, [Nx.tensor([1, 2, 3])], Nx.tensor(2.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.mean(t, axes: [0]) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])],
      Nx.tensor([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
      jit: true
    )
  end

  conformance_test "computes mean over multiple axes" do
    assert_conforms(
      fn t -> Nx.mean(t, axes: [0, 2]) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])],
      Nx.tensor([5.0, 8.0]),
      jit: true
    )
  end

  conformance_test "computes mean over negative axes" do
    assert_conforms(
      fn t -> Nx.mean(t, axes: [-1]) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])],
      Nx.tensor([[2.0, 5.0], [8.0, 11.0]]),
      jit: true
    )
  end

  conformance_test "keeps dimensions if keep_axes" do
    assert_conforms(
      fn t -> Nx.mean(t, keep_axes: true) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([2.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.mean(t, keep_axes: true) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([2.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.mean(t, axes: [0, 2], keep_axes: true) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[2.0], [5.0]]]),
      jit: true
    )
  end
end

conformance_describe "mean/1 compiled examples", {Nx, :mean, 1} do
  @tag :u8
  conformance_test "computes mean without axis" do
    assert_conforms(fn t -> Nx.mean(t) end, [Nx.tensor(42)], Nx.tensor(42.0), jit: true)
    assert_conforms(fn t -> Nx.mean(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(2.0), jit: true)

    assert_conforms(
      fn t -> Nx.mean(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor(2.0, type: {:f, 32}),
      jit: true
    )
  end

  conformance_test "does not overflow" do
    assert_conforms(fn t -> Nx.mean(Nx.equal(t, 1.0)) end, [Nx.tensor(1)], Nx.tensor(1.0),
      jit: true
    )

    assert_conforms(fn t -> Nx.mean(Nx.equal(t, 1.0)) end, [Nx.tensor([1, 1, 1])], Nx.tensor(1.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.mean(Nx.equal(t, 1.0)) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(0.3333333333333333),
      jit: true
    )
  end
end

conformance_describe "product/2 compiled examples", {Nx, :product, 2} do
  conformance_test "computes the sum on a given axis" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

    assert_conforms(fn t -> Nx.product(t, axes: [1]) end, [t], Nx.product(t, axes: [1]),
      jit: true
    )

    assert_conforms(fn t -> Nx.product(t, axes: [-3]) end, [t], Nx.product(t, axes: [-3]),
      jit: true
    )

    assert_conforms(fn t -> Nx.product(t, axes: [1, -3]) end, [t], Nx.product(t, axes: [1, -3]),
      jit: true
    )
  end

  conformance_test "keeps dimensions if keep_axes" do
    assert_conforms(
      fn t -> Nx.product(t, keep_axes: true) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([6]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(t, keep_axes: true) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([6.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(t, axes: [0, 2], keep_axes: true) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[36], [14400]]]),
      jit: true
    )
  end
end

conformance_describe "product/1 compiled examples", {Nx, :product, 1} do
  @tag :s8
  @tag :u8
  @tag :u32
  conformance_test "computes the product across types" do
    assert_conforms(fn t -> Nx.product(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(6), jit: true)

    assert_conforms(
      fn t -> Nx.product(t) end,
      [Nx.tensor([1, 2, 3], type: {:s, 8})],
      Nx.tensor(6),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor(6, type: {:u, 32}),
      jit: true
    )

    assert_conforms(fn t -> Nx.product(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(6.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(6, type: {:f, 32}),
      jit: true
    )
  end

  @tag :u32
  conformance_test "does not overflow" do
    assert_conforms(
      fn t -> Nx.product(Nx.equal(t, 1.0)) end,
      [Nx.tensor(1)],
      Nx.tensor(1, type: {:u, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(Nx.equal(t, 1.0)) end,
      [Nx.tensor([1, 1, 1])],
      Nx.tensor(1, type: {:u, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.product(Nx.equal(t, 1.0)) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(0, type: {:u, 32}),
      jit: true
    )
  end
end

conformance_describe "sum/2 compiled examples", {Nx, :sum, 2} do
  conformance_test "computes the sum on a given axis" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
    assert_conforms(fn t -> Nx.sum(t, axes: [1]) end, [t], Nx.sum(t, axes: [1]), jit: true)
    assert_conforms(fn t -> Nx.sum(t, axes: [-3]) end, [t], Nx.sum(t, axes: [-3]), jit: true)

    assert_conforms(fn t -> Nx.sum(t, axes: [1, -3]) end, [t], Nx.sum(t, axes: [1, -3]),
      jit: true
    )
  end

  conformance_test "keeps dimensions if keep_axes" do
    assert_conforms(
      fn t -> Nx.sum(t, keep_axes: true) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([6]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(t, keep_axes: true) end,
      [Nx.tensor([1.0, 2.0, 3.0])],
      Nx.tensor([6.0]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(t, axes: [0, 2], keep_axes: true) end,
      [Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]])],
      Nx.tensor([[[12], [30]]]),
      jit: true
    )
  end
end

conformance_describe "sum/1 compiled examples", {Nx, :sum, 1} do
  @tag :s8
  @tag :u8
  @tag :u32
  conformance_test "computes the sum across types" do
    assert_conforms(fn t -> Nx.sum(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(6), jit: true)

    assert_conforms(fn t -> Nx.sum(t) end, [Nx.tensor([1, 2, 3], type: {:s, 8})], Nx.tensor(6),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(t) end,
      [Nx.tensor([1, 2, 3], type: {:u, 8})],
      Nx.tensor(6, type: {:u, 32}),
      jit: true
    )

    assert_conforms(fn t -> Nx.sum(t) end, [Nx.tensor([1.0, 2.0, 3.0])], Nx.tensor(6.0),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(t) end,
      [Nx.tensor([1.0, 2.0, 3.0], type: {:f, 32})],
      Nx.tensor(6, type: {:f, 32}),
      jit: true
    )
  end

  @tag :u32
  conformance_test "does not overflow" do
    assert_conforms(
      fn t -> Nx.sum(Nx.equal(t, 1.0)) end,
      [Nx.tensor(1)],
      Nx.tensor(1, type: {:u, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(Nx.equal(t, 1.0)) end,
      [Nx.tensor([1, 1, 1])],
      Nx.tensor(3, type: {:u, 32}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.sum(Nx.equal(t, 1.0)) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(1, type: {:u, 32}),
      jit: true
    )
  end
end

conformance_describe "any/2 compiled examples", {Nx, :any, 2} do
  @tag :u8
  conformance_test "computes the bitwise and on given axes" do
    assert_conforms(
      fn t -> Nx.any(t, axes: [0]) end,
      [Nx.tensor([[0, 1, 0], [0, 1, 2]])],
      Nx.tensor([0, 1, 1], type: {:u, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.any(t, axes: [1]) end,
      [Nx.tensor([[0, 1, 0], [0, 1, 2]])],
      Nx.tensor([1, 1], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "any/1 compiled examples", {Nx, :any, 1} do
  @tag :u8
  conformance_test "computes the bitwise and across types" do
    assert_conforms(fn t -> Nx.any(t) end, [Nx.tensor([-1, 0, 1])], Nx.tensor(1, type: {:u, 8}),
      jit: true
    )

    assert_conforms(fn t -> Nx.any(t) end, [Nx.tensor([0, 0, 0])], Nx.tensor(0, type: {:u, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.any(t) end,
      [Nx.tensor([-1.0, 0.0, 1.0])],
      Nx.tensor(1, type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "all/2 compiled examples", {Nx, :all, 2} do
  @tag :u8
  conformance_test "computes the bitwise and on given axes" do
    assert_conforms(
      fn t -> Nx.all(t, axes: [0]) end,
      [Nx.tensor([[-1, 0, 1], [2, 3, 4]])],
      Nx.tensor([1, 0, 1], type: {:u, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.all(t, axes: [1]) end,
      [Nx.tensor([[-1, 0, 1], [2, 3, 4]])],
      Nx.tensor([0, 1], type: {:u, 8}),
      jit: true
    )
  end

  @tag :u8
  conformance_test "computes the bitwise and keeps axes" do
    assert_conforms(
      fn t -> Nx.all(t, keep_axes: true) end,
      [Nx.tensor([[-1, 0, 1], [2, 3, 4]])],
      Nx.tensor([[0]], type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "all/1 compiled examples", {Nx, :all, 1} do
  @tag :u8
  conformance_test "computes the bitwise and across types" do
    assert_conforms(fn t -> Nx.all(t) end, [Nx.tensor([1, 2, 3])], Nx.tensor(1, type: {:u, 8}),
      jit: true
    )

    assert_conforms(fn t -> Nx.all(t) end, [Nx.tensor([0, 1, 2])], Nx.tensor(0, type: {:u, 8}),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.all(t) end,
      [Nx.tensor([0.0, 1.0, 2.0])],
      Nx.tensor(0, type: {:u, 8}),
      jit: true
    )
  end
end

conformance_describe "weighted_mean/3 more examples", {Nx, :weighted_mean, 3} do
  @tag :u8
  conformance_test "mixed inputs and axes" do
    assert_conforms(fn -> Nx.weighted_mean(Nx.tensor(42), Nx.tensor(2)) end, [], Nx.tensor(42.0))

    assert_conforms(
      fn ->
        Nx.weighted_mean(Nx.tensor([1, 2, 3], names: [:x]), Nx.tensor([4, 5, 6]), axes: [0])
      end,
      [],
      Nx.tensor(2.1333334)
    )

    assert_conforms(
      fn ->
        Nx.weighted_mean(Nx.tensor([1, 2, 3], type: :u8, names: [:x]), Nx.tensor([1, 3, 5]),
          axes: [:x]
        )
      end,
      [],
      Nx.tensor(2.4444444)
    )

    assert_conforms(
      fn -> Nx.weighted_mean(Nx.iota({3, 4}), Nx.tensor([1, 2, 3, 4]), axes: [1]) end,
      [],
      Nx.tensor([2.0, 6.0, 10.0])
    )

    assert_conforms(
      fn -> Nx.weighted_mean(Nx.iota({2, 4, 4, 1}), Nx.broadcast(2, {4, 4}), axes: [1, 2]) end,
      [],
      Nx.tensor([[7.5], [23.5]])
    )

    t = Nx.tensor([[1, 2, 3], [1, 1, 1]]) |> Nx.vectorize(:x)
    w = Nx.tensor([[1, 1, 1], [0, 0, 1]]) |> Nx.vectorize(:y)

    assert_conforms(
      fn -> Nx.weighted_mean(t, w) end,
      [],
      Nx.tensor([[2.0, 3.0], [1.0, 1.0]]) |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "inexact results" do
    assert_conforms(
      fn -> Nx.weighted_mean(Nx.tensor([1, 2, 3]), Nx.tensor([3, 2, 1])) end,
      [],
      Nx.tensor(1.6666666)
    )

    t = Nx.tensor(Nx.iota({2, 2, 3}), names: [:x, :y, :z])
    weights = Nx.tensor([[[0, 1, 2], [1, 1, 0]], [[-1, 1, -1], [1, 1, -1]]])

    assert_conforms(
      fn -> Nx.weighted_mean(t, weights, axes: [-1], keep_axes: true) end,
      [],
      Nx.tensor([[[1.6666666], [3.5]], [[7.0], [8.0]]], names: [:x, :y, :z])
    )
  end
end

conformance_describe "variance/2 more examples", {Nx, :variance, 2} do
  conformance_test "axes, ddof, kept axes and vectorized input" do
    t = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(fn -> Nx.variance(t) end, [], Nx.tensor(1.25))
    assert_conforms(fn -> Nx.variance(t, axes: [0]) end, [], Nx.tensor([1.0, 1.0]))
    assert_conforms(fn -> Nx.variance(t, axes: [1]) end, [], Nx.tensor([0.25, 0.25]))
    assert_conforms(fn -> Nx.variance(t, axes: [0], ddof: 1) end, [], Nx.tensor([2.0, 2.0]))
    assert_conforms(fn -> Nx.variance(t, axes: [1], ddof: 1) end, [], Nx.tensor([0.5, 0.5]))

    assert_conforms(
      fn -> Nx.variance(t, axes: [1], keep_axes: true) end,
      [],
      Nx.tensor([[0.25], [0.25]])
    )

    assert_conforms(
      fn -> Nx.variance(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x)) end,
      [],
      Nx.tensor([0.25, 4.0]) |> Nx.vectorize(:x)
    )
  end

  conformance_test "inexact result with ddof" do
    assert_conforms(
      fn -> Nx.variance(Nx.tensor([[1, 2], [3, 4]]), ddof: 1) end,
      [],
      Nx.tensor(1.6666666)
    )
  end
end

conformance_describe "standard_deviation/2 more examples", {Nx, :standard_deviation, 2} do
  conformance_test "axes, ddof, kept axes and vectorized input" do
    t = Nx.tensor([[1, 2], [10, 20]])

    assert_conforms(fn -> Nx.standard_deviation(t, axes: [0]) end, [], Nx.tensor([4.5, 9.0]))
    assert_conforms(fn -> Nx.standard_deviation(t, axes: [1]) end, [], Nx.tensor([0.5, 5.0]))

    assert_conforms(
      fn -> Nx.standard_deviation(t, axes: [1], ddof: 1) end,
      [],
      Nx.tensor([0.70710677, 7.071068])
    )

    assert_conforms(
      fn -> Nx.standard_deviation(t, keep_axes: true) end,
      [],
      Nx.tensor([[7.628073]])
    )

    assert_conforms(
      fn -> Nx.standard_deviation(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x)) end,
      [],
      Nx.tensor([0.5, 2.0]) |> Nx.vectorize(:x)
    )
  end

  conformance_test "inexact results" do
    t = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(fn -> Nx.standard_deviation(t) end, [], Nx.tensor(1.118034))
    assert_conforms(fn -> Nx.standard_deviation(t, ddof: 1) end, [], Nx.tensor(1.2909944))

    assert_conforms(
      fn -> Nx.standard_deviation(Nx.tensor([[1, 2], [10, 20]]), axes: [0], ddof: 1) end,
      [],
      Nx.tensor([6.363961, 12.727922])
    )
  end
end

conformance_describe "argmin/2", {Nx, :argmin, 2} do
  conformance_test "works with non finites" do
    t =
      Nx.tensor([
        [:neg_infinity, :infinity, 1],
        [:neg_infinity, :nan, 1],
        [:neg_infinity, :neg_infinity, 1],
        [:neg_infinity, 0, 1],
        [:infinity, :infinity, 1],
        [:infinity, :nan, 1],
        [:infinity, :neg_infinity, 1],
        [:infinity, 0, 1],
        [:nan, :infinity, 1],
        [:nan, :nan, 1],
        [:nan, :neg_infinity, 1],
        [:nan, 0, 1]
      ])

    assert_conforms(
      fn -> Nx.argmin(t, axis: 1) end,
      [],
      Nx.tensor([0, 1, 0, 0, 2, 1, 1, 1, 0, 1, 0, 0])
    )
  end
end

conformance_describe "argmax", {Nx, :argmax, 2} do
  conformance_test "works with non finites" do
    t =
      Nx.tensor([
        [:neg_infinity, :infinity, 1],
        [:neg_infinity, :nan, 1],
        [:neg_infinity, :neg_infinity, 1],
        [:neg_infinity, 0, 1],
        [:infinity, :infinity, 1],
        [:infinity, :nan, 1],
        [:infinity, :neg_infinity, 1],
        [:infinity, 0, 1],
        [:nan, :infinity, 1],
        [:nan, :nan, 1],
        [:nan, :neg_infinity, 1],
        [:nan, 0, 1]
      ])

    assert_conforms(
      fn -> Nx.argmax(t, axis: 1) end,
      [],
      Nx.tensor([1, 1, 2, 2, 0, 1, 0, 0, 0, 1, 0, 0])
    )
  end
end

conformance_describe "argmax/2 examples", {Nx, :argmax, 2} do
  conformance_test "Nx.argmax(t, axis: 0)" do
    t = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

    assert_conforms(
      fn ->
        Nx.argmax(t, axis: 0)
      end,
      [],
      Nx.tensor([[1, 0, 0], [1, 1, 0]], type: :s32)
    )
  end

  conformance_test "Nx.argmax(v, keep_axis: true)" do
    v = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.argmax(v, keep_axis: true)
      end,
      [],
      Nx.tensor([[2], [0]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "argmin/2 examples", {Nx, :argmin, 2} do
  conformance_test "Nx.argmin(t, axis: 0)" do
    t = Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]])

    assert_conforms(
      fn ->
        Nx.argmin(t, axis: 0)
      end,
      [],
      Nx.tensor([[0, 0, 0], [0, 0, 0]], type: :s32)
    )
  end

  conformance_test "Nx.argmin(v, keep_axis: true)" do
    v = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.argmin(v, keep_axis: true)
      end,
      [],
      Nx.tensor([[0], [2]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "mode/2 examples", {Nx, :mode, 2} do
  conformance_test "Nx.mode(t, axis: 0)" do
    t =
      Nx.tensor([[[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]], [[1, 2, 2, 2, 5], [5, 2, 2, 2, 1]]])
      |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.mode(t, axis: 0)
      end,
      [],
      Nx.tensor([[1, 1, 2, 3, 1], [1, 2, 2, 2, 1]], type: :s32, names: [:x, nil])
      |> Nx.vectorize([:x])
    )
  end

  conformance_test "Nx.mode(t, axis: 1)" do
    t =
      Nx.tensor([[[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]], [[1, 2, 2, 2, 5], [5, 2, 2, 2, 1]]])
      |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.mode(t, axis: 1)
      end,
      [],
      Nx.tensor([[2, 1], [2, 2]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "median/2", {Nx, :median, 2} do
  conformance_test "uses optional keep axis with unsorted tensor" do
    t = Nx.tensor([[[4, 5, 8], [1, 6, 7]], [[3, 9, 2], [7, 5, 6]]])

    assert_conforms(
      fn -> Nx.median(t, axis: -1, keep_axis: true) end,
      [],
      Nx.tensor([[[5], [6]], [[3], [6]]])
    )
  end
end

conformance_describe "mode", {Nx, :mode, 2} do
  conformance_test "axis" do
    assert_conforms(
      fn -> Nx.tensor([[1, 2, 3]]) |> Nx.mode(axis: 0) end,
      [],
      Nx.tensor([1, 2, 3])
    )

    assert_conforms(
      fn -> Nx.tensor([[1, 2, 3]]) |> Nx.mode(axis: 0, keep_axis: true) end,
      [],
      Nx.tensor([[1, 2, 3]])
    )

    assert_conforms(
      fn -> Nx.mode(Nx.tensor([[1], [2], [1], [3]]), axis: 1) end,
      [],
      Nx.tensor([1, 2, 1, 3])
    )
  end

  conformance_test "keep_axis" do
    assert_conforms(fn -> Nx.mode(Nx.tensor(1), keep_axis: true) end, [], Nx.tensor([1]))

    assert_conforms(
      fn -> Nx.mode(Nx.tensor([[[1]]]), keep_axis: true) end,
      [],
      Nx.tensor([[[1]]])
    )
  end
end

conformance_describe "variance/1", {Nx, :variance, 1} do
  conformance_test "calculates variance of a tensor" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])
    assert_conforms(fn -> Nx.variance(t) end, [], Nx.tensor(2.9166667461395264))
  end

  conformance_test "uses optional ddof" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])
    assert_conforms(fn -> Nx.variance(t, ddof: 1) end, [], Nx.tensor(3.5))
  end

  conformance_test "uses optional axes" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]], names: [:x, :y])

    assert_conforms(
      fn -> Nx.variance(t, axes: [:x]) end,
      [],
      Nx.tensor([1.5555557012557983, 4.222222328186035], names: [:y])
    )

    t = Nx.tensor([[4, 5], [2, 3], [1, 0]], names: [:x, :y])

    assert_conforms(
      fn -> Nx.variance(t, axes: [:y]) end,
      [],
      Nx.tensor([0.25, 0.25, 0.25], names: [:x])
    )
  end

  conformance_test "uses optional keep axes" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.variance(t, keep_axes: true) end,
      [],
      Nx.tensor([[2.9166667461395264]])
    )
  end
end

conformance_describe "standard_deviation/1", {Nx, :standard_deviation, 1} do
  conformance_test "calculates the standard deviation of a tensor" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])
    assert_conforms(fn -> Nx.standard_deviation(t) end, [], Nx.tensor(1.707825127659933))
  end

  conformance_test "uses optional ddof" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.standard_deviation(t, ddof: 1) end,
      [],
      Nx.tensor(1.8708287477493286)
    )
  end

  conformance_test "uses optional axes" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.standard_deviation(t, axes: [0]) end,
      [],
      Nx.tensor([1.247219204902649, 2.054804801940918])
    )
  end

  conformance_test "uses optional keep axes" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.standard_deviation(t, keep_axes: true) end,
      [],
      Nx.tensor([[1.7078251838684082]])
    )
  end
end

conformance_describe "logsumexp/2 examples", {Nx, :logsumexp, 2} do
  conformance_test "Nx.logsumexp(t, exp_scaling_factor: a)" do
    t = Nx.tensor([1, 2, 3, 4, 5, 6])
    a = Nx.tensor([-1, -1, -1, 1, 1, 1])

    assert_conforms(
      fn ->
        Nx.logsumexp(t, exp_scaling_factor: a)
      end,
      [],
      Nx.tensor(6.356537, type: :f32)
    )
  end
end

conformance_describe "standard_deviation/2 examples", {Nx, :standard_deviation, 2} do
  conformance_test "Nx.standard_deviation(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x))" do
    assert_conforms(
      fn ->
        Nx.standard_deviation(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x))
      end,
      [],
      Nx.tensor([0.5, 2.0], type: :f32, names: [:x]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "variance/2 examples", {Nx, :variance, 2} do
  conformance_test "Nx.variance(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x))" do
    assert_conforms(
      fn ->
        Nx.variance(Nx.tensor([[1, 2], [0, 4]]) |> Nx.vectorize(:x))
      end,
      [],
      Nx.tensor([0.25, 4.0], type: :f32, names: [:x]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "weighted_mean/3 examples", {Nx, :weighted_mean, 3} do
  conformance_test "Nx.weighted_mean(t, weights, axes: [1, 2])" do
    t = Nx.iota({2, 4, 4, 1})
    weights = Nx.broadcast(2, {4, 4})

    assert_conforms(
      fn ->
        Nx.weighted_mean(t, weights, axes: [1, 2])
      end,
      [],
      Nx.tensor([[7.5], [23.5]], type: :f32)
    )
  end
end

conformance_describe "covariance/1", {Nx, :covariance, 1} do
  conformance_test "calculates the covariance of a tensor" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.covariance(t) end,
      [],
      Nx.tensor([
        [1.5555554628372192, 2.444444417953491],
        [2.444444417953491, 4.222222328186035]
      ])
    )
  end

  conformance_test "with tensor batch" do
    t = Nx.tensor([[[4, 5], [2, 3], [1, 0]], [[10, 11], [8, 9], [7, 6]]])

    assert_conforms(
      fn -> Nx.covariance(t) end,
      [],
      Nx.tensor([
        [
          [1.5555554628372192, 2.444444417953491],
          [2.444444417953491, 4.222222328186035]
        ],
        [
          [1.5555554628372192, 2.444444417953491],
          [2.444444417953491, 4.222222328186035]
        ]
      ])
    )
  end

  conformance_test "with mean" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])
    mean = Nx.tensor([3, 2])

    assert_conforms(
      fn -> Nx.covariance(t, mean) end,
      [],
      Nx.tensor([
        [2.0, 2.0],
        [2.0, 4.666666507720947]
      ])
    )
  end

  conformance_test "with mean batch" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])
    mean = Nx.tensor([[3, 2], [2, 3]])

    assert_conforms(
      fn -> Nx.covariance(t, mean) end,
      [],
      Nx.tensor([
        [
          [2.0, 2.0],
          [2.0, 4.666666507720947]
        ],
        [
          [1.6666666269302368, 2.3333332538604736],
          [2.3333332538604736, 4.333333492279053]
        ]
      ])
    )
  end

  conformance_test "uses optional ddof" do
    t = Nx.tensor([[4, 5], [2, 3], [1, 0]])

    assert_conforms(
      fn -> Nx.covariance(t, ddof: 1) end,
      [],
      Nx.tensor([
        [2.3333332538604736, 3.6666667461395264],
        [3.6666667461395264, 6.333333492279053]
      ])
    )
  end
end

conformance_describe "weighted_mean/3", {Nx, :weighted_mean, 3} do
  conformance_test "shape of input differs from shape of weights" do
    t = Nx.iota({4, 6})
    weights = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn -> Nx.weighted_mean(t, weights, axes: [0]) end,
      [],
      Nx.tensor([12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
    )
  end
end

conformance_describe "logsumexp", {Nx, :logsumexp, 2} do
  conformance_test "removes the right axes" do
    tensor = Nx.tensor([[[11.0], [12.0], [13.0]]])

    assert_conforms(
      fn -> Nx.logsumexp(tensor, axes: [0]) end,
      [],
      Nx.tensor([
        [11.0],
        [12.0],
        [13.0]
      ])
    )

    assert_conforms(
      fn -> Nx.logsumexp(tensor, axes: [2]) end,
      [],
      Nx.tensor([
        [11.0, 12.0, 13.0]
      ])
    )
  end

  conformance_test "works with infinities" do
    tensor =
      Nx.tensor([
        [:infinity, :infinity, :infinity],
        [:infinity, :infinity, :neg_infinity],
        [:infinity, :infinity, 0.0],
        [:infinity, :neg_infinity, :infinity],
        [:infinity, :neg_infinity, :neg_infinity],
        [:infinity, :neg_infinity, 0.0],
        [:infinity, 0.0, :infinity],
        [:infinity, 0.0, :neg_infinity],
        [:infinity, 0.0, 0.0],
        [:neg_infinity, :infinity, :infinity],
        [:neg_infinity, :infinity, :neg_infinity],
        [:neg_infinity, :infinity, 0.0],
        [:neg_infinity, :neg_infinity, :infinity],
        [:neg_infinity, :neg_infinity, :neg_infinity],
        [:neg_infinity, :neg_infinity, 0.0],
        [:neg_infinity, 0.0, :infinity],
        [:neg_infinity, 0.0, :neg_infinity],
        [:neg_infinity, 0.0, 0.0],
        [0.0, :infinity, :infinity],
        [0.0, :infinity, :neg_infinity],
        [0.0, :infinity, 0.0],
        [0.0, :neg_infinity, :infinity],
        [0.0, :neg_infinity, :neg_infinity],
        [0.0, :neg_infinity, 0.0],
        [0.0, 0.0, :infinity],
        [0.0, 0.0, :neg_infinity]
      ])

    assert_conforms(
      fn -> Nx.logsumexp(tensor, axes: [1]) end,
      [],
      Nx.tensor([
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        :neg_infinity,
        0.0,
        :infinity,
        0.0,
        0.6931471824645996,
        :infinity,
        :infinity,
        :infinity,
        :infinity,
        0.0,
        0.6931471824645996,
        :infinity,
        0.6931471824645996
      ])
    )
  end
end

conformance_describe "reduce_min/2", {Nx, :reduce_min, 2} do
  conformance_test "works with non finites" do
    t =
      Nx.tensor([
        [:neg_infinity, :infinity, 1],
        [:neg_infinity, :nan, 1],
        [:neg_infinity, :neg_infinity, 1],
        [:neg_infinity, 0, 1],
        [:infinity, :infinity, 1],
        [:infinity, :nan, 1],
        [:infinity, :neg_infinity, 1],
        [:infinity, 0, 1],
        [:nan, :infinity, 1],
        [:nan, :nan, 1],
        [:nan, :neg_infinity, 1],
        [:nan, 0, 1]
      ])

    assert_conforms(
      fn -> Nx.reduce_min(t, axes: [1]) end,
      [],
      Nx.tensor([
        :neg_infinity,
        :nan,
        :neg_infinity,
        :neg_infinity,
        1,
        :nan,
        :neg_infinity,
        0,
        :nan,
        :nan,
        :nan,
        :nan
      ])
    )
  end

  conformance_test "removes all axes (scalar) when no axes are specified" do
    t = Nx.tensor([[1, 2, 3], [3, 1, 2]])
    out1 = Nx.reduce_min(t)
    assert_conforms(fn -> out1 end, [], Nx.tensor(1))
  end

  conformance_test "by default removes reduced axes" do
    t = Nx.tensor([[1, 2, 3], [3, 1, 2]])
    out1 = Nx.reduce_min(t, axes: [0])
    assert_conforms(fn -> out1 end, [], Nx.tensor([1, 1, 2]))
    assert out1.shape == {3}
  end

  conformance_test "preserves and reduces given axes to size 1 with :keep_axes as true" do
    t = Nx.tensor([[1, 2, 3], [3, 1, 2]])
    assert t.shape == {2, 3}
    out1 = Nx.reduce_min(t, axes: [0], keep_axes: true)
    assert_conforms(fn -> out1 end, [], Nx.tensor([[1, 1, 2]]))
    assert out1.shape == {1, 3}
  end

  conformance_test "preserves and reduces all dimensions to size 1 when no axes are specified with :keep_axes as true" do
    t = Nx.tensor([[1, 2, 3], [3, 1, 2]])
    assert t.shape == {2, 3}
    out1 = Nx.reduce_min(t, keep_axes: true)
    assert_conforms(fn -> out1 end, [], Nx.tensor([[1]]))
    assert out1.shape == {1, 1}
  end
end

conformance_describe "reduce_max/2", {Nx, :reduce_max, 2} do
  conformance_test "works with non finites" do
    t =
      Nx.tensor([
        [:neg_infinity, :infinity, 1],
        [:neg_infinity, :nan, 1],
        [:neg_infinity, :neg_infinity, 1],
        [:neg_infinity, 0, 1],
        [:infinity, :infinity, 1],
        [:infinity, :nan, 1],
        [:infinity, :neg_infinity, 1],
        [:infinity, 0, 1],
        [:nan, :infinity, 1],
        [:nan, :nan, 1],
        [:nan, :neg_infinity, 1],
        [:nan, 0, 1]
      ])

    assert_conforms(
      fn -> Nx.reduce_max(t, axes: [1]) end,
      [],
      Nx.tensor([
        :infinity,
        :nan,
        1,
        1,
        :infinity,
        :nan,
        :infinity,
        :infinity,
        :nan,
        :nan,
        :nan,
        :nan
      ])
    )
  end

  conformance_test "reduces across trailing contiguous axes" do
    t = Nx.iota({2, 3, 4})

    assert_conforms(
      fn -> Nx.reduce_max(t, axes: [2]) end,
      [],
      Nx.tensor([[3, 7, 11], [15, 19, 23]])
    )

    assert_conforms(fn -> Nx.reduce_max(t, axes: [1, 2]) end, [], Nx.tensor([11, 23]))
  end
end

conformance_describe "all/2 examples", {Nx, :all, 2} do
  @tag :u8
  conformance_test "Nx.all(t, axes: [0], keep_axes: true)" do
    t = Nx.vectorize(Nx.tensor([[0, 1], [1, 1]]), :x)

    assert_conforms(
      fn ->
        Nx.all(t, axes: [0], keep_axes: true)
      end,
      [],
      Nx.tensor([[0], [1]], type: :u8, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "all_close/3 examples", {Nx, :all_close, 3} do
  @tag :u8
  @tag :s8
  conformance_test "Nx.all_close(x, x)" do
    a = Nx.tensor([[5, 6], [7, 8]], type: :s8)
    b = Nx.tensor([[1, 2], [3, 4]], type: :s8)
    x = Nx.left_shift(a, b)

    assert_conforms(
      fn ->
        Nx.all_close(x, x)
      end,
      [],
      Nx.tensor(1, type: :u8)
    )
  end

  @tag :u8
  conformance_test "Nx.all_close(x, x) (2)" do
    x = Nx.tensor([0, 1]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.all_close(x, x)
      end,
      [],
      Nx.tensor([1, 1], type: :u8, names: [:x]) |> Nx.vectorize([:x])
    )
  end

  @tag :u8
  conformance_test "Nx.all_close(x, y)" do
    x = Nx.tensor([0, 1, 2]) |> Nx.vectorize(:x)
    y = Nx.tensor([0, 1]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.all_close(x, y)
      end,
      [],
      Nx.tensor([[1, 0], [0, 1], [0, 0]], type: :u8, names: [:x, :y])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "any/2 examples", {Nx, :any, 2} do
  @tag :u8
  conformance_test "Nx.any(t, axes: [0], keep_axes: true)" do
    t = Nx.vectorize(Nx.tensor([[0, 1], [0, 0]]), :x)

    assert_conforms(
      fn ->
        Nx.any(t, axes: [0], keep_axes: true)
      end,
      [],
      Nx.tensor([[1], [0]], type: :u8, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "mean/2 examples", {Nx, :mean, 2} do
  conformance_test "Nx.mean(t)" do
    t = Nx.iota({2, 5}, vectorized_axes: [x: 2])

    assert_conforms(
      fn ->
        Nx.mean(t)
      end,
      [],
      Nx.tensor([4.5, 4.5], type: :f32, names: [:x]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "product/2 examples", {Nx, :product, 2} do
  conformance_test "Nx.product(t, axes: [0], keep_axes: true)" do
    t = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

    assert_conforms(
      fn ->
        Nx.product(t, axes: [0], keep_axes: true)
      end,
      [],
      Nx.tensor([[2], [12]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "reduce/4 examples", {Nx, :reduce, 4} do
  conformance_test "Nx.reduce(Nx.tensor(42), 0, fn x, y -> Nx.add(x, y) end)" do
    assert_conforms(
      fn ->
        Nx.reduce(Nx.tensor(42), 0, fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor(42, type: :s32)
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [:x]], fn x, y -> Nx.add(x, y) end)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [:x]], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([[8, 10, 12], [14, 16, 18]], type: :s32, names: [:y, :z])
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [:y]], fn x, y -> Nx.add(x, y) end)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [:y]], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([[5, 7, 9], [17, 19, 21]], type: :s32, names: [:x, :z])
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [:x, 2]], fn x, y -> Nx.add(x, y) end)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [:x, 2]], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([30, 48], type: :s32, names: [:y])
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [-1]], fn x, y -> Nx.add(x, y) end)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [-1]], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([[6, 15], [24, 33]], type: :s32, names: [:x, :y])
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [:x]], fn x, y -> Nx.add(x, y) end) (2)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [:x]], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([[8, 10, 12], [14, 16, 18]], type: :s32, names: [:y, :z])
    )
  end

  conformance_test "Nx.reduce(t, 0, [axes: [:x], keep_axes: true], fn x, y -> Nx.add(x, y) end)" do
    t = Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce(t, 0, [axes: [:x], keep_axes: true], fn x, y -> Nx.add(x, y) end)
      end,
      [],
      Nx.tensor([[[8, 10, 12], [14, 16, 18]]], type: :s32, names: [:x, :y, :z])
    )
  end

  conformance_test "Nx.reduce(t, 10, [axes: [1]], &Nx.add/2)" do
    t =
      Nx.tensor([[[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [40, 50, 60]]]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.reduce(t, 10, [axes: [1]], &Nx.add/2)
      end,
      [],
      Nx.tensor([[16, 25], [70, 160]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "reduce_max/2 examples", {Nx, :reduce_max, 2} do
  conformance_test "Nx.reduce_max(t, axes: [:x, :z])" do
    t = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce_max(t, axes: [:x, :z])
      end,
      [],
      Nx.tensor([4, 8], type: :s32, names: [:y])
    )
  end

  conformance_test "Nx.reduce_max(t, axes: [:x, :z], keep_axes: true)" do
    t = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce_max(t, axes: [:x, :z], keep_axes: true)
      end,
      [],
      Nx.tensor([[[4], [8]]], type: :s32, names: [:x, :y, :z])
    )
  end

  conformance_test "Nx.reduce_max(t, axes: [0], keep_axes: true)" do
    t = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

    assert_conforms(
      fn ->
        Nx.reduce_max(t, axes: [0], keep_axes: true)
      end,
      [],
      Nx.tensor([[2], [4]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "reduce_min/2 examples", {Nx, :reduce_min, 2} do
  conformance_test "Nx.reduce_min(t, axes: [:x, :z])" do
    t = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce_min(t, axes: [:x, :z])
      end,
      [],
      Nx.tensor([1, 3], type: :s32, names: [:y])
    )
  end

  conformance_test "Nx.reduce_min(t, axes: [:x, :z], keep_axes: true)" do
    t = Nx.tensor([[[1, 2], [4, 5]], [[2, 4], [3, 8]]], names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.reduce_min(t, axes: [:x, :z], keep_axes: true)
      end,
      [],
      Nx.tensor([[[1], [3]]], type: :s32, names: [:x, :y, :z])
    )
  end

  conformance_test "Nx.reduce_min(t, axes: [0], keep_axes: true)" do
    t = Nx.vectorize(Nx.tensor([[1, 2], [3, 4]]), :x)

    assert_conforms(
      fn ->
        Nx.reduce_min(t, axes: [0], keep_axes: true)
      end,
      [],
      Nx.tensor([[1], [3]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "sum/2 examples", {Nx, :sum, 2} do
  conformance_test "Nx.sum(t)" do
    t =
      Nx.tensor([[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]])
      |> Nx.vectorize(:x)
      |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.sum(t)
      end,
      [],
      Nx.tensor([[3, 7], [11, 15]], type: :s32, names: [:x, :y]) |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "Nx.sum(t, axes: [0])" do
    t =
      Nx.tensor([[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]])
      |> Nx.vectorize(:x)
      |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.sum(t, axes: [0])
      end,
      [],
      Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], type: :s32, names: [:x, :y, nil])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "reduce/4", {Nx, :reduce, 4} do
  conformance_test "reduces dimension to 1 but does not remove it with :keep_axes as true" do
    t = Nx.tensor([1, 2, 3])
    out = Nx.reduce(t, 0, [keep_axes: true], fn x, y -> Nx.add(x, y) end)
    assert Nx.shape(out) == {1}
    assert_conforms(fn -> out end, [], Nx.tensor([6]))
  end
end

conformance_describe {Nx, :standard_deviation, 2} do
  @tag :s32
  conformance_test "axes and ddof" do
    input = Nx.tensor([[1, 2], [10, 20]])

    for {opts, expected} <- [
          {[axes: [1]], Nx.tensor([0.5, 5.0], type: :f32)},
          {[axes: [0], ddof: 1], Nx.tensor([6.363961, 12.727922], type: :f32)},
          {[axes: [1], ddof: 1], Nx.tensor([0.70710677, 7.071068], type: :f32)}
        ] do
      assert_conforms(&Nx.standard_deviation(&1, opts), [input], expected)
    end
  end

  @tag :f64
  conformance_test "sample deviation" do
    input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

    assert_conforms(
      &Nx.standard_deviation(&1, ddof: 1),
      [input],
      Nx.tensor(3.5612205304735998, type: :f64)
    )
  end

  @tag :f32
  conformance_test "population deviation" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

    assert_conforms(
      &Nx.standard_deviation(&1, []),
      [input],
      Nx.tensor(2.5495098, type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true, ddof: 1]

    assert_conforms(
      &Nx.standard_deviation(&1, opts),
      [input],
      Nx.tensor([[1.5275253], [0.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.standard_deviation(&1, axes: [0]),
      [input],
      Nx.tensor([1.0, 2.0], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

    assert_conforms(
      &Nx.standard_deviation(&1, axes: [1]),
      [input],
      Nx.tensor([1.0, 2.0], type: :f32),
      jit: true
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "small spread around a large mean" do
    input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_004.0])

    assert_conforms(
      &Nx.standard_deviation(&1, []),
      [input],
      Nx.tensor(1.7320508, type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :reduce, 4} do
  @describetag :callback_fun

  @tag :f32
  conformance_test "full reduction" do
    input = Nx.tensor([[1.0, -2.5], [0.5, 4.0]])

    assert_conforms(
      fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end,
      [input],
      Nx.tensor(3.0, type: :f32)
    )
  end

  @tag :f64
  conformance_test "sums repeated eighths" do
    input = Nx.broadcast(Nx.tensor(0.125, type: :f64), {128})

    assert_conforms(
      fn t -> Nx.reduce(t, 0.0, [], &Nx.add/2) end,
      [input],
      Nx.tensor(16.0, type: :f64)
    )
  end

  @tag :s32
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1, -2, 3], [4, 5, 6]])
    opts = [axes: [1], keep_axes: true]

    assert_conforms(
      fn t -> Nx.reduce(t, 1, opts, &Nx.multiply/2) end,
      [input],
      Nx.tensor([[-6], [120]], type: :s32)
    )
  end
end

conformance_describe {Nx, :sum, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.sum(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :f32
  conformance_test "float matrix" do
    assert_conforms(
      &Nx.sum(&1, []),
      [Nx.tensor([[1.0, 2.0], [3.0, 4.0]])],
      Nx.tensor(10.0, type: :f32)
    )
  end

  @tag :s16
  conformance_test "s16 input" do
    input = Nx.tensor([[101, 102], [103, 104]], type: :s16)
    assert_conforms(&Nx.sum(&1, []), [input], Nx.tensor(410, type: :s32))
  end

  @tag :s32
  conformance_test "single axis" do
    assert_conforms(
      &Nx.sum(&1, axes: [0]),
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(6, type: :s32)
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

    for {axes, expected} <- [
          {[:x], Nx.tensor([[6, 8, 10], [12, 14, 16]], type: :s32, names: [:y, :z])},
          {[:y], Nx.tensor([[3, 5, 7], [15, 17, 19]], type: :s32, names: [:x, :z])},
          {[:z], Nx.tensor([[3, 12], [21, 30]], type: :s32, names: [:x, :y])},
          {[:x, :z], Nx.tensor([24, 42], type: :s32, names: [:y])},
          {[-3], Nx.tensor([[6, 8, 10], [12, 14, 16]], type: :s32, names: [:y, :z])}
        ] do
      assert_conforms(&Nx.sum(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.sum(&1, []), [input], Nx.tensor(9.25, type: :f32))
  end

  @tag :s8
  conformance_test "widens small integers" do
    input = Nx.tensor([[100, 100, 100], [-128, 127, 5]], type: :s8)
    assert_conforms(&Nx.sum(&1, axes: [1]), [input], Nx.tensor([300, 4], type: :s32))
  end

  @tag :u8
  conformance_test "widens unsigned integers" do
    input = Nx.tensor([[200, 200], [255, 1]], type: :u8)
    assert_conforms(&Nx.sum(&1, axes: [0]), [input], Nx.tensor([455, 201], type: :u32))
  end

  @tag :f64
  conformance_test "sums repeated eighths" do
    input = Nx.broadcast(Nx.tensor(0.125, type: :f64), {128})
    assert_conforms(&Nx.sum(&1, []), [input], Nx.tensor(16.0, type: :f64))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axes" do
    input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])
    opts = [axes: [:row, :column], keep_axes: true]

    assert_conforms(
      &Nx.sum(&1, opts),
      [input],
      Nx.tensor([[[15.0]], [[51.0]]], type: :f32, names: [:batch, :row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.iota({2, 2, 3}, type: :s32) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.sum(&1, axes: [1]),
      [input],
      Nx.tensor([[3, 12], [21, 30]], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.iota({3, 4}, type: :f32)

    assert_conforms(
      &Nx.sum(&1, axes: [0]),
      [input],
      Nx.tensor([12.0, 15.0, 18.0, 21.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :product, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.product(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :f32
  conformance_test "float matrix" do
    assert_conforms(
      &Nx.product(&1, []),
      [Nx.tensor([[1.0, 2.0], [3.0, 4.0]])],
      Nx.tensor(24.0, type: :f32)
    )
  end

  @tag :u8
  conformance_test "unsigned input" do
    input = Nx.tensor([[10, 20], [30, 40]], type: :u8, names: [:x, :y])
    assert_conforms(&Nx.product(&1, []), [input], Nx.tensor(240_000, type: :u32))
  end

  @tag :s32
  conformance_test "single axis" do
    assert_conforms(
      &Nx.product(&1, axes: [0]),
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(6, type: :s32)
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

    for {axes, expected} <- [
          {[:x], Nx.tensor([[0, 7, 16], [27, 40, 55]], type: :s32, names: [:y, :z])},
          {[:y], Nx.tensor([[0, 4, 10], [54, 70, 88]], type: :s32, names: [:x, :z])},
          {[:z], Nx.tensor([[0, 60], [336, 990]], type: :s32, names: [:x, :y])},
          {[:x, :z], Nx.tensor([0, 59400], type: :s32, names: [:y])},
          {[-3], Nx.tensor([[0, 7, 16], [27, 40, 55]], type: :s32, names: [:y, :z])}
        ] do
      assert_conforms(&Nx.product(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 0.5], [4.0, 0.25, -3.0]])
    assert_conforms(&Nx.product(&1, []), [input], Nx.tensor(4.5, type: :f32))
  end

  @tag :s8
  conformance_test "widens small integers" do
    input = Nx.tensor([[10, 10, 10], [-4, 5, 6]], type: :s8)

    assert_conforms(
      &Nx.product(&1, axes: [1]),
      [input],
      Nx.tensor([1000, -120], type: :s32)
    )
  end

  @tag :f64
  conformance_test "products of repeated factors" do
    input = Nx.broadcast(Nx.tensor(3.0, type: :f64), {33})
    assert_conforms(&Nx.product(&1, []), [input], Nx.tensor(5_559_060_566_555_523.0, type: :f64))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.product(&1, opts),
      [input],
      Nx.tensor([[6.0], [120.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.product(&1, []),
      [input],
      Nx.tensor([6, 120], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

    assert_conforms(&Nx.product(&1, axes: [1]), [input], Nx.tensor([2.0, 12.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :mean, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.mean(&1, []), [Nx.tensor(42)], Nx.tensor(42.0, type: :f32))
  end

  @tag :s32
  conformance_test "single axis" do
    assert_conforms(
      &Nx.mean(&1, axes: [0]),
      [Nx.tensor([1, 2, 3])],
      Nx.tensor(2.0, type: :f32)
    )
  end

  @tag :u8
  @tag :named_axes
  conformance_test "unsigned named input" do
    input = Nx.tensor([1, 2, 3], type: :u8, names: [:x])
    assert_conforms(&Nx.mean(&1, axes: [:x]), [input], Nx.tensor(2.0, type: :f32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

    for {axes, expected} <- [
          {[:x], Nx.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], type: :f32, names: [:y, :z])},
          {[:x, :z], Nx.tensor([4.0, 7.0], type: :f32, names: [:y])},
          {[-1], Nx.tensor([[1.0, 4.0], [7.0, 10.0]], type: :f32, names: [:x, :y])}
        ] do
      assert_conforms(&Nx.mean(&1, axes: axes), [input], expected)
    end
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized axes" do
    input = Nx.iota({2, 5}, vectorized_axes: [x: 2])

    for {axes, expected} <- [
          {[],
           Nx.tensor(
             [
               [[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]],
               [[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]]
             ],
             type: :f32
           )
           |> Nx.vectorize(:x)},
          {[0],
           Nx.tensor([[2.5, 3.5, 4.5, 5.5, 6.5], [2.5, 3.5, 4.5, 5.5, 6.5]], type: :f32)
           |> Nx.vectorize(:x)},
          {[1], Nx.tensor([[2.0, 7.0], [2.0, 7.0]], type: :f32) |> Nx.vectorize(:x)}
        ] do
      assert_conforms(&Nx.mean(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.mean(&1, []), [input], Nx.tensor(1.5416666, type: :f32))
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    input = Nx.tensor([[1, 2, 4], [7, 8, 10]])

    assert_conforms(
      &Nx.mean(&1, axes: [1]),
      [input],
      Nx.tensor([2.3333333, 8.333333], type: :f32)
    )
  end

  @tag :f64
  conformance_test "averages repeated eighths" do
    input = Nx.broadcast(Nx.tensor(0.125, type: :f64), {128})
    assert_conforms(&Nx.mean(&1, []), [input], Nx.tensor(0.125, type: :f64))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.mean(&1, opts),
      [input],
      Nx.tensor([[2.3333333], [2.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.mean(&1, axes: [0]),
      [input],
      Nx.tensor([2.0, 6.0], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])

    assert_conforms(&Nx.mean(&1, axes: [1]), [input], Nx.tensor([2.0, 6.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :reduce_min, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.reduce_min(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :f32
  conformance_test "float scalar" do
    assert_conforms(&Nx.reduce_min(&1, []), [Nx.tensor(42.0)], Nx.tensor(42.0, type: :f32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[3, 1, 4], [2, 1, 1]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([2, 1, 1], type: :s32, names: [:y])},
          {[:y], Nx.tensor([1, 1], type: :s32, names: [:x])}
        ] do
      assert_conforms(&Nx.reduce_min(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.reduce_min(&1, []), [input], Nx.tensor(-3.0, type: :f32))
  end

  @tag :s32
  conformance_test "negative integers" do
    input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])

    assert_conforms(
      &Nx.reduce_min(&1, axes: [0]),
      [input],
      Nx.tensor([-5, -9, 0], type: :s32)
    )
  end

  @tag :u8
  conformance_test "keeps unsigned type" do
    input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)
    assert_conforms(&Nx.reduce_min(&1, axes: [1]), [input], Nx.tensor([3, 0], type: :u8))
  end

  @tag :f32
  conformance_test "infinite values" do
    input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])

    assert_conforms(
      &Nx.reduce_min(&1, axes: [1]),
      [input],
      Nx.tensor([2.0, :neg_infinity], type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.reduce_min(&1, opts),
      [input],
      Nx.tensor([[1.0], [0.5]], type: :f32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.reduce_min(&1, []),
      [input],
      Nx.tensor([-1, -6], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

    assert_conforms(
      &Nx.reduce_min(&1, axes: [1]),
      [input],
      Nx.tensor([1.0, -8.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :reduce_max, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.reduce_max(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :f32
  conformance_test "float scalar" do
    assert_conforms(&Nx.reduce_max(&1, []), [Nx.tensor(42.0)], Nx.tensor(42.0, type: :f32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[3, 1, 4], [2, 1, 1]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([3, 1, 4], type: :s32, names: [:y])},
          {[:y], Nx.tensor([4, 2], type: :s32, names: [:x])}
        ] do
      assert_conforms(&Nx.reduce_max(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.reduce_max(&1, []), [input], Nx.tensor(8.0, type: :f32))
  end

  @tag :s32
  conformance_test "negative integers" do
    input = Nx.tensor([[-5, 2, 7], [3, -9, 0]])

    assert_conforms(
      &Nx.reduce_max(&1, axes: [0]),
      [input],
      Nx.tensor([3, 2, 7], type: :s32)
    )
  end

  @tag :u8
  conformance_test "keeps unsigned type" do
    input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

    assert_conforms(
      &Nx.reduce_max(&1, axes: [1]),
      [input],
      Nx.tensor([255, 128], type: :u8)
    )
  end

  @tag :f32
  conformance_test "infinite values" do
    input = Nx.tensor([[:infinity, 2.0], [:neg_infinity, 5.0]])

    assert_conforms(
      &Nx.reduce_max(&1, axes: [1]),
      [input],
      Nx.tensor([:infinity, 5.0], type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.reduce_max(&1, opts),
      [input],
      Nx.tensor([[4.0], [2.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.reduce_max(&1, []),
      [input],
      Nx.tensor([4, 8], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

    assert_conforms(
      &Nx.reduce_max(&1, axes: [1]),
      [input],
      Nx.tensor([3.0, 4.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :all, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[-1, 0, 1], [2, 3, 4]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([1, 0, 1], type: :u8, names: [:y])},
          {[:y], Nx.tensor([0, 1], type: :u8, names: [:x])}
        ] do
      assert_conforms(&Nx.all(&1, axes: axes), [input], expected)
    end
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized scalar elements" do
    input = Nx.vectorize(Nx.tensor([1, 0]), :x)

    assert_conforms(
      &Nx.all(&1, []),
      [input],
      Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:x)
    )
  end

  @tag :u8
  conformance_test "all elements" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :u8)
    assert_conforms(&Nx.all(&1, []), [input], Nx.tensor(1, type: :u8))
  end

  @tag :s32
  conformance_test "zero entries" do
    input = Nx.tensor([[1, 0, 3], [4, 5, 6]])
    assert_conforms(&Nx.all(&1, axes: [1]), [input], Nx.tensor([0, 1], type: :u8))
  end

  @tag :f32
  conformance_test "float inputs" do
    input = Nx.tensor([[0.5, 0.0], [-1.0, 2.0]])
    assert_conforms(&Nx.all(&1, axes: [0]), [input], Nx.tensor([1, 0], type: :u8))
  end

  @tag :u8
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8, names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.all(&1, opts),
      [input],
      Nx.tensor([[0], [1]], type: :u8, names: [:row, :column])
    )
  end

  @tag :u8
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1, 0, 1], [1, 1, 1]], type: :u8) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.all(&1, []),
      [input],
      Nx.tensor([0, 1], type: :u8) |> Nx.vectorize(:batch)
    )
  end

  @tag :u8
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1, 0], [1, 1]], type: :u8)

    assert_conforms(&Nx.all(&1, axes: [0]), [input], Nx.tensor([1, 0], type: :u8), jit: true)
  end
end

conformance_describe {Nx, :any, 2} do
  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[0, 1, 0], [0, 1, 2]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([0, 1, 1], type: :u8, names: [:y])},
          {[:y], Nx.tensor([1, 1], type: :u8, names: [:x])}
        ] do
      assert_conforms(&Nx.any(&1, axes: axes), [input], expected)
    end
  end

  @tag :u8
  conformance_test "all elements" do
    input = Nx.tensor([[0, 0, 0], [0, 5, 0]], type: :u8)
    assert_conforms(&Nx.any(&1, []), [input], Nx.tensor(1, type: :u8))
  end

  @tag :s32
  conformance_test "zero entries" do
    input = Nx.tensor([[0, 0, 0], [4, 0, 0]])
    assert_conforms(&Nx.any(&1, axes: [1]), [input], Nx.tensor([0, 1], type: :u8))
  end

  @tag :f32
  conformance_test "float inputs" do
    input = Nx.tensor([[0.0, 0.0], [-1.0, 0.0]])
    assert_conforms(&Nx.any(&1, axes: [0]), [input], Nx.tensor([1, 0], type: :u8))
  end

  @tag :u8
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8, names: [:row, :column])
    opts = [axes: [:column], keep_axes: true]

    assert_conforms(
      &Nx.any(&1, opts),
      [input],
      Nx.tensor([[1], [0]], type: :u8, names: [:row, :column])
    )
  end

  @tag :u8
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[0, 0, 1], [0, 0, 0]], type: :u8) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.any(&1, []),
      [input],
      Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:batch)
    )
  end

  @tag :u8
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[0, 0], [0, 1]], type: :u8)

    assert_conforms(&Nx.any(&1, axes: [0]), [input], Nx.tensor([0, 1], type: :u8), jit: true)
  end
end

conformance_describe {Nx, :all_close, 3} do
  @tag :f32
  @tag :nan_inf
  conformance_test "NaN against NaN" do
    assert_conforms(
      &Nx.all_close(&1, &2, []),
      [Nx.tensor(:nan), Nx.tensor(:nan)],
      Nx.tensor(0, type: :u8)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "NaN against zero" do
    assert_conforms(
      &Nx.all_close(&1, &2, []),
      [Nx.tensor(:nan), Nx.tensor(0)],
      Nx.tensor(0, type: :u8)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "opposite infinities" do
    left = Nx.tensor(:infinity)
    right = Nx.tensor(:neg_infinity)
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(0, type: :u8))
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "a large number against infinity" do
    assert_conforms(
      &Nx.all_close(&1, &2, []),
      [Nx.tensor(1.0e30), Nx.tensor(:infinity)],
      Nx.tensor(0, type: :u8)
    )
  end

  @tag :f32
  conformance_test "values within the default tolerance" do
    left = Nx.tensor([1.0, 100.0, -1.0e-9])
    right = Nx.tensor([1.000001, 100.0005, 0.0])
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(1, type: :u8))
  end

  @tag :f32
  conformance_test "values outside the default tolerance" do
    left = Nx.tensor([1.0, 100.0])
    right = Nx.tensor([1.0, 100.1])
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(0, type: :u8))
  end

  @tag :f32
  conformance_test "custom tolerances" do
    left = Nx.tensor([1.0, 2.0])
    right = Nx.tensor([1.05, 2.1])

    assert_conforms(
      &Nx.all_close(&1, &2, atol: 0.0, rtol: 0.1),
      [left, right],
      Nx.tensor(1, type: :u8)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "infinite values" do
    left = Nx.tensor([:infinity, :neg_infinity, 1.0])
    right = Nx.tensor([:infinity, :neg_infinity, 1.0])
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(1, type: :u8))
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "nan values" do
    left = Nx.tensor([:nan, 1.0])
    right = Nx.tensor([:nan, 1.0])
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(0, type: :u8))
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "nan values with equal_nan" do
    left = Nx.tensor([:nan, 1.0])
    right = Nx.tensor([:nan, 1.0])

    assert_conforms(
      &Nx.all_close(&1, &2, equal_nan: true),
      [left, right],
      Nx.tensor(1, type: :u8)
    )
  end

  @tag :s32
  conformance_test "integer inputs" do
    left = Nx.tensor([1, 2, 3])
    right = Nx.tensor([1, 2, 4])

    assert_conforms(
      &Nx.all_close(&1, &2, atol: 1.0),
      [left, right],
      Nx.tensor(1, type: :u8)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "broadcasts named axes" do
    left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], names: [:row, :column])
    right = Nx.tensor([1.0, 2.0], names: [:column])
    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(0, type: :u8))
  end

  @tag :f32
  @tag :vectorized
  conformance_test "mixed vectorized inputs" do
    left = Nx.tensor([[1.0, 2.0], [3.0, 4.0]]) |> Nx.vectorize(:batch)
    right = Nx.tensor([1.0, 2.0])

    assert_conforms(
      &Nx.all_close(&1, &2, []),
      [left, right],
      Nx.tensor([1, 0], type: :u8) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    left = Nx.tensor([1.0, 2.0])
    right = Nx.tensor([1.000001, 2.5])

    assert_conforms(&Nx.all_close(&1, &2, []), [left, right], Nx.tensor(0, type: :u8), jit: true)
  end
end

conformance_describe {Nx, :variance, 2} do
  @tag :s32
  conformance_test "axes and ddof" do
    input = Nx.tensor([[1, 2], [3, 4]])

    for {opts, expected} <- [
          {[], Nx.tensor(1.25, type: :f32)},
          {[ddof: 1], Nx.tensor(1.6666666, type: :f32)},
          {[axes: [0]], Nx.tensor([1.0, 1.0], type: :f32)},
          {[axes: [1]], Nx.tensor([0.25, 0.25], type: :f32)},
          {[axes: [0], ddof: 1], Nx.tensor([2.0, 2.0], type: :f32)},
          {[axes: [1], ddof: 1], Nx.tensor([0.5, 0.5], type: :f32)}
        ] do
      assert_conforms(&Nx.variance(&1, opts), [input], expected)
    end
  end

  @tag :f64
  conformance_test "sample variance" do
    input = Nx.tensor([1.25, -2.0, 4.5, 6.0], type: :f64)

    assert_conforms(
      &Nx.variance(&1, ddof: 1),
      [input],
      Nx.tensor(12.682291666666666, type: :f64)
    )
  end

  @tag :f32
  conformance_test "population variance" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]])
    assert_conforms(&Nx.variance(&1, []), [input], Nx.tensor(6.5, type: :f32))
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    input = Nx.tensor([[1, 2, 4], [7, 8, 10]])

    assert_conforms(
      &Nx.variance(&1, axes: [1], ddof: 2),
      [input],
      Nx.tensor([4.666667, 4.6666665], type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axes" do
    input = Nx.iota({2, 3, 2}, type: :f32, names: [:batch, :row, :column])
    opts = [axes: [:batch, :column], keep_axes: true]

    assert_conforms(
      &Nx.variance(&1, opts),
      [input],
      Nx.tensor([[[9.25], [9.25], [9.25]]], type: :f32, names: [:batch, :row, :column])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 3.0], [4.0, 8.0]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.variance(&1, ddof: 1),
      [input],
      Nx.tensor([2.0, 8.0], type: :f32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "small spread around a large mean" do
    input = Nx.tensor([20_000.0, 20_000.0, 20_000.0, 20_004.0])

    assert_conforms(&Nx.variance(&1, []), [input], Nx.tensor(3.0, type: :f32), jit: true)
  end
end

conformance_describe {Nx, :weighted_mean, 3} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(
      &Nx.weighted_mean(&1, &2, []),
      [Nx.tensor(42), Nx.tensor(2)],
      Nx.tensor(42.0, type: :f32)
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "single axis" do
    input = Nx.tensor([1, 2, 3], names: [:x])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, axes: [0]),
      [input, Nx.tensor([4, 5, 6])],
      Nx.tensor(2.1333334, type: :f32)
    )
  end

  @tag :u8
  @tag :named_axes
  conformance_test "unsigned named input" do
    input = Nx.tensor([1, 2, 3], type: :u8, names: [:x])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, axes: [:x]),
      [input, Nx.tensor([1, 3, 5])],
      Nx.tensor(2.4444444, type: :f32)
    )
  end

  @tag :f32
  conformance_test "weights with the input shape" do
    input = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = Nx.tensor([[0.5, 1.0, 0.0], [2.0, 1.0, 3.0]])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, []),
      [input, weights],
      Nx.tensor(4.4666667, type: :f32)
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]])
    weights = Nx.tensor([[1, 1, 0], [2, 1, 3]])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, axes: [1]),
      [input, weights],
      Nx.tensor([1.5, 5.1666665], type: :f32)
    )
  end

  @tag :f32
  conformance_test "broadcasts weights over the other axes" do
    input = Nx.iota({2, 3, 2}, type: :f32)
    weights = Nx.tensor([1.0, 0.5, 3.0])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, axes: [1]),
      [input, weights],
      Nx.tensor([[2.8888888, 3.8888888], [8.888889, 9.888889]], type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.iota({2, 2, 3}, type: :f32, names: [:x, :y, :z])
    weights = Nx.tensor([[[0, 1, 2], [1, 1, 0]], [[-1, 1, -1], [1, 1, -1]]], type: :f32)
    opts = [axes: [:z], keep_axes: true]

    assert_conforms(
      &Nx.weighted_mean(&1, &2, opts),
      [input, weights],
      Nx.tensor([[[1.6666666], [3.5]], [[7.0], [8.0]]], type: :f32, names: [:x, :y, :z])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input and weights" do
    input = Nx.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]) |> Nx.vectorize(:x)
    weights = Nx.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]) |> Nx.vectorize(:y)

    assert_conforms(
      &Nx.weighted_mean(&1, &2, []),
      [input, weights],
      Nx.tensor([[2.0, 3.0], [1.0, 1.0]], type: :f32)
      |> Nx.vectorize(:x)
      |> Nx.vectorize(:y)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
    weights = Nx.tensor([[1.0, 0.5], [0.25, 2.0]])

    assert_conforms(
      &Nx.weighted_mean(&1, &2, axes: [0]),
      [input, weights],
      Nx.tensor([1.4, 3.6], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :covariance, 2} do
  @tag :f32
  conformance_test "population covariance" do
    input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])

    assert_conforms(
      &Nx.covariance(&1, []),
      [input],
      Nx.tensor([[3.388889, 2.6388888], [2.6388888, 2.0555556]], type: :f32)
    )
  end

  @tag :f64
  conformance_test "sample covariance" do
    input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]], type: :f64)

    assert_conforms(
      &Nx.covariance(&1, ddof: 1),
      [input],
      Nx.tensor(
        [[5.083333333333334, 3.9583333333333335], [3.9583333333333335, 3.083333333333333]],
        type: :f64
      )
    )
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    input = Nx.tensor([[1, 2], [3, 4], [5, 7]])

    assert_conforms(
      &Nx.covariance(&1, []),
      [input],
      Nx.tensor([[2.6666667, 3.3333333], [3.3333333, 4.2222223]], type: :f32)
    )
  end

  @tag :f32
  conformance_test "batched input" do
    input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)

    assert_conforms(
      &Nx.covariance(&1, []),
      [input],
      Nx.tensor(
        [
          [[46.222225, 67.55556], [67.55556, 99.55555]],
          [[686.2222, 771.5556], [771.5556, 867.5556]]
        ],
        type: :f32
      )
    )
  end

  @tag :c64
  conformance_test "complex values" do
    input = Nx.tensor([[Complex.new(1, 1), 2], [3, Complex.new(0, -2)], [4, 1]])

    assert_conforms(
      &Nx.covariance(&1, []),
      [input],
      Nx.tensor(
        [
          [Complex.new(1.7777778, 0.0), Complex.new(-0.44444445, -0.5555555)],
          [Complex.new(-0.44444445, 0.5555555), Complex.new(1.5555555, 0.0)]
        ],
        type: :c64
      )
    )
  end
end

conformance_describe {Nx, :covariance, 3} do
  @tag :f32
  conformance_test "supplied mean" do
    input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
    mean = Nx.tensor([4.0, 3.0])

    assert_conforms(
      &Nx.covariance(&1, &2, []),
      [input, mean],
      Nx.tensor([[4.0833335, 1.6666666], [1.6666666, 3.4166667]], type: :f32)
    )
  end

  @tag :f32
  conformance_test "supplied mean with ddof" do
    input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
    mean = Nx.tensor([4.0, 3.0])

    assert_conforms(
      &Nx.covariance(&1, &2, ddof: 1),
      [input, mean],
      Nx.tensor([[6.125, 2.5], [2.5, 5.125]], type: :f32)
    )
  end

  @tag :f32
  conformance_test "mean broadcast over the batch" do
    input = Nx.iota({2, 3, 2}, type: :f32) |> Nx.pow(2)
    mean = Nx.tensor([4.0, 3.0])

    assert_conforms(
      &Nx.covariance(&1, &2, []),
      [input, mean],
      Nx.tensor(
        [
          [[53.333332, 90.666664], [90.666664, 174.66667]],
          [[4613.3335, 5826.6665], [5826.6665, 7374.6665]]
        ],
        type: :f32
      )
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 2.5], [3.0, 4.0], [5.5, 6.0]])
    mean = Nx.tensor([4.0, 3.0])

    assert_conforms(
      &Nx.covariance(&1, &2, ddof: 1),
      [input, mean],
      Nx.tensor([[6.125, 2.5], [2.5, 5.125]], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :logsumexp, 2} do
  @tag :s32
  conformance_test "matrix without axes" do
    assert_conforms(
      &Nx.logsumexp(&1, []),
      [Nx.tensor([[1, 2], [3, 4], [5, 6]])],
      Nx.tensor(6.4561934, type: :f32)
    )
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[1, 2], [3, 4], [5, 6]], names: [:x, :y])

    for {axes, expected} <- [
          {[:x], Nx.tensor([5.1429315, 6.1429315], type: :f32, names: [:y])},
          {[:y], Nx.tensor([2.3132617, 4.3132615, 6.3132615], type: :f32, names: [:x])}
        ] do
      assert_conforms(&Nx.logsumexp(&1, axes: axes), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert_conforms(&Nx.logsumexp(&1, []), [input], Nx.tensor(6.4561934, type: :f32))
  end

  @tag :s32
  conformance_test "promotes integers to floats" do
    input = Nx.tensor([[1, 2], [3, 4], [5, 6]])

    assert_conforms(
      &Nx.logsumexp(&1, axes: [0]),
      [input],
      Nx.tensor([5.1429315, 6.1429315], type: :f32)
    )
  end

  @tag :f32
  conformance_test "large inputs" do
    input = Nx.tensor([[1000.0, 1001.0], [-1000.0, -1001.0]])

    assert_conforms(
      &Nx.logsumexp(&1, axes: [1]),
      [input],
      Nx.tensor([1001.31323, -999.68677], type: :f32)
    )
  end

  @tag :f32
  conformance_test "exp scaling factor" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

    assert_conforms(
      &Nx.logsumexp(&1, axes: [1], exp_scaling_factor: 0.5),
      [input],
      Nx.tensor([1.6201144, 3.6201146], type: :f32)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "negative infinity" do
    input = Nx.tensor([[:neg_infinity, :neg_infinity], [0.0, :neg_infinity]])

    assert_conforms(
      &Nx.logsumexp(&1, axes: [1]),
      [input],
      Nx.tensor([:neg_infinity, 0.0], type: :f32)
    )
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axes" do
    input = Nx.iota({2, 2, 2}, type: :f32, names: [:x, :y, :z])
    opts = [axes: [:x, :z], keep_axes: true]

    assert_conforms(
      &Nx.logsumexp(&1, opts),
      [input],
      Nx.tensor([[[5.3314114], [7.3314114]]], type: :f32, names: [:x, :y, :z])
    )
  end

  @tag :f32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) |> Nx.vectorize(:x)

    assert_conforms(
      &Nx.logsumexp(&1, axes: [0], keep_axes: true),
      [input],
      Nx.tensor([[2.3132617], [4.3132615], [6.3132615]], type: :f32) |> Nx.vectorize(:x)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])

    assert_conforms(
      &Nx.logsumexp(&1, axes: [0]),
      [input],
      Nx.tensor([3.126928, 4.126928], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :argmin, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.argmin(&1, []), [Nx.tensor(4)], Nx.tensor(0, type: :s32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "axes and the low tie break" do
    input =
      Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

    for {opts, expected} <- [
          {[axis: :z], Nx.tensor([[1, 1], [1, 2]], type: :s32, names: [:x, :y])},
          {[axis: :y, tie_break: :low],
           Nx.tensor([[1, 1, 0], [1, 0, 0]], type: :s32, names: [:x, :z])}
        ] do
      assert_conforms(&Nx.argmin(&1, opts), [input], expected)
    end
  end

  @tag :s32
  @tag :named_axes
  conformance_test "high tie break with u32 indices" do
    input =
      Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

    assert_conforms(
      &Nx.argmin(&1, axis: :y, tie_break: :high, type: :u32),
      [input],
      Nx.tensor([[1, 1, 1], [1, 0, 1]], type: :u32, names: [:x, :z])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized axis" do
    input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

    assert_conforms(
      &Nx.argmin(&1, axis: 0),
      [input],
      Nx.tensor([0, 2], type: :s32) |> Nx.vectorize(:x)
    )
  end

  @tag :f32
  conformance_test "index in the flattened tensor" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.argmin(&1, []), [input], Nx.tensor(5, type: :s32))
  end

  @tag :s32
  conformance_test "along an axis" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])
    assert_conforms(&Nx.argmin(&1, axis: 1), [input], Nx.tensor([1, 2, 2], type: :s32))
  end

  @tag :f32
  conformance_test "ties prefer the lower index" do
    input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
    assert_conforms(&Nx.argmin(&1, axis: 1), [input], Nx.tensor([0, 2], type: :s32))
  end

  @tag :f32
  conformance_test "ties prefer the higher index" do
    input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

    assert_conforms(
      &Nx.argmin(&1, axis: 1, tie_break: :high),
      [input],
      Nx.tensor([3, 3], type: :s32)
    )
  end

  @tag :u8
  conformance_test "unsigned integers with an s64 result" do
    input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

    assert_conforms(
      &Nx.argmin(&1, axis: 0, type: :s64),
      [input],
      Nx.tensor([1, 0, 1], type: :s64)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "infinite values" do
    input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])
    assert_conforms(&Nx.argmin(&1, axis: 1), [input], Nx.tensor([2, 0], type: :s32))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.argmin(&1, axis: :column, keep_axis: true),
      [input],
      Nx.tensor([[0], [1]], type: :s32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.argmin(&1, axis: 0),
      [input],
      Nx.tensor([1, 2], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

    assert_conforms(&Nx.argmin(&1, axis: 1), [input], Nx.tensor([0, 1], type: :s32), jit: true)
  end
end

conformance_describe {Nx, :argmax, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.argmax(&1, []), [Nx.tensor(4)], Nx.tensor(0, type: :s32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "axes and the low tie break" do
    input =
      Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

    for {opts, expected} <- [
          {[axis: :z], Nx.tensor([[0, 2], [0, 1]], type: :s32, names: [:x, :y])},
          {[axis: :y, tie_break: :low],
           Nx.tensor([[0, 0, 0], [0, 1, 0]], type: :s32, names: [:x, :z])}
        ] do
      assert_conforms(&Nx.argmax(&1, opts), [input], expected)
    end
  end

  @tag :s32
  @tag :named_axes
  conformance_test "high tie break with u32 indices" do
    input =
      Nx.tensor([[[4, 2, 3], [1, -5, 3]], [[6, 2, 3], [4, 8, 3]]], names: [:x, :y, :z])

    assert_conforms(
      &Nx.argmax(&1, axis: :y, tie_break: :high, type: :u32),
      [input],
      Nx.tensor([[0, 0, 1], [0, 1, 1]], type: :u32, names: [:x, :z])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized axis" do
    input = Nx.tensor([[1, 2, 3], [6, 5, 4]]) |> Nx.vectorize(:x)

    assert_conforms(
      &Nx.argmax(&1, axis: 0),
      [input],
      Nx.tensor([2, 0], type: :s32) |> Nx.vectorize(:x)
    )
  end

  @tag :f32
  conformance_test "index in the flattened tensor" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0]])
    assert_conforms(&Nx.argmax(&1, []), [input], Nx.tensor(4, type: :s32))
  end

  @tag :s32
  conformance_test "along an axis" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6], [4, 8, 0]])
    assert_conforms(&Nx.argmax(&1, axis: 1), [input], Nx.tensor([0, 1, 1], type: :s32))
  end

  @tag :f32
  conformance_test "ties prefer the lower index" do
    input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])
    assert_conforms(&Nx.argmax(&1, axis: 1), [input], Nx.tensor([1, 0], type: :s32))
  end

  @tag :f32
  conformance_test "ties prefer the higher index" do
    input = Nx.tensor([[2.0, 7.0, 7.0, 2.0], [7.0, 7.0, 2.0, 2.0]])

    assert_conforms(
      &Nx.argmax(&1, axis: 1, tie_break: :high),
      [input],
      Nx.tensor([2, 1], type: :s32)
    )
  end

  @tag :u8
  conformance_test "unsigned integers with an s64 result" do
    input = Nx.tensor([[200, 3, 255], [0, 128, 7]], type: :u8)

    assert_conforms(
      &Nx.argmax(&1, axis: 0, type: :s64),
      [input],
      Nx.tensor([0, 1, 0], type: :s64)
    )
  end

  @tag :f32
  @tag :nan_inf
  conformance_test "infinite values" do
    input = Nx.tensor([[:infinity, 2.0, :neg_infinity], [:neg_infinity, 5.0, :infinity]])
    assert_conforms(&Nx.argmax(&1, axis: 1), [input], Nx.tensor([0, 2], type: :s32))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.argmax(&1, axis: :column, keep_axis: true),
      [input],
      Nx.tensor([[2], [0]], type: :s32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.argmax(&1, axis: 0),
      [input],
      Nx.tensor([0, 1], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0], [4.0, -8.0]])

    assert_conforms(&Nx.argmax(&1, axis: 1), [input], Nx.tensor([1, 0], type: :s32), jit: true)
  end
end

conformance_describe {Nx, :median, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.median(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :s32
  conformance_test "flattened tensor" do
    assert_conforms(&Nx.median(&1, []), [Nx.iota({2, 3, 3})], Nx.tensor(8.5, type: :f32))
  end

  @tag :s32
  @tag :named_axes
  conformance_test "each axis of a named tensor" do
    input = Nx.tensor([[1, 2, 3], [4, 5, 6]], names: [:x, :y])

    for {axis, expected} <- [
          {0, Nx.tensor([2.5, 3.5, 4.5], type: :f32, names: [:y])},
          {:y, Nx.tensor([2, 5], type: :s32, names: [:x])}
        ] do
      assert_conforms(&Nx.median(&1, axis: axis), [input], expected)
    end

    input = Nx.iota({2, 2, 3}, names: [:x, :y, :z])

    assert_conforms(
      &Nx.median(&1, axis: :x),
      [input],
      Nx.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], type: :f32, names: [:y, :z])
    )
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])
    assert_conforms(&Nx.median(&1, []), [input], Nx.tensor(2.0, type: :f32))
  end

  @tag :s32
  conformance_test "odd length" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])
    assert_conforms(&Nx.median(&1, axis: 0), [input], Nx.tensor([4, 5, 1], type: :s32))
  end

  @tag :s32
  conformance_test "even length" do
    input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])
    assert_conforms(&Nx.median(&1, axis: 1), [input], Nx.tensor([3.5, 1.5], type: :f32))
  end

  @tag :f64
  conformance_test "even length floats" do
    input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)
    assert_conforms(&Nx.median(&1, axis: 1), [input], Nx.tensor([3.75, 1.5], type: :f64))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.median(&1, axis: :column, keep_axis: true),
      [input],
      Nx.tensor([[2.0], [2.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.median(&1, axis: 0),
      [input],
      Nx.tensor([3, 2], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])

    assert_conforms(&Nx.median(&1, axis: 1), [input], Nx.tensor([2.0, 0.0], type: :f32),
      jit: true
    )
  end
end

conformance_describe {Nx, :mode, 2} do
  @tag :s32
  conformance_test "scalar" do
    assert_conforms(&Nx.mode(&1, []), [Nx.tensor(42)], Nx.tensor(42, type: :s32))
  end

  @tag :s32
  conformance_test "single element matrix" do
    assert_conforms(&Nx.mode(&1, []), [Nx.tensor([[1]])], Nx.tensor(1, type: :s32))
  end

  @tag :s32
  conformance_test "matrix without an axis" do
    input = Nx.tensor([[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]])
    assert_conforms(&Nx.mode(&1, []), [input], Nx.tensor(1, type: :s32))
  end

  @tag :s32
  conformance_test "each axis of a matrix" do
    input = Nx.tensor([[1, 2, 2, 3, 5], [1, 1, 76, 8, 1]])

    for {axis, expected} <- [
          {0, Nx.tensor([1, 1, 2, 3, 1], type: :s32)},
          {1, Nx.tensor([2, 1], type: :s32)}
        ] do
      assert_conforms(&Nx.mode(&1, axis: axis), [input], expected)
    end
  end

  @tag :f32
  conformance_test "all elements" do
    input = Nx.tensor([[1.5, -2.0, 4.25], [0.5, 8.0, -3.0], [2.0, 2.0, 7.0]])
    assert_conforms(&Nx.mode(&1, []), [input], Nx.tensor(2.0, type: :f32))
  end

  @tag :s32
  conformance_test "odd length" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6], [5, 5, 1]])
    assert_conforms(&Nx.mode(&1, axis: 0), [input], Nx.tensor([2, -1, -6], type: :s32))
  end

  @tag :s32
  conformance_test "even length" do
    input = Nx.tensor([[4, -1, 3, 9], [2, 8, -6, 1]])
    assert_conforms(&Nx.mode(&1, axis: 1), [input], Nx.tensor([-1, -6], type: :s32))
  end

  @tag :f64
  conformance_test "even length floats" do
    input = Nx.tensor([[4.5, -1.25, 3.0, 9.75], [2.0, 8.5, -6.0, 1.0]], type: :f64)
    assert_conforms(&Nx.mode(&1, axis: 1), [input], Nx.tensor([-1.25, -6.0], type: :f64))
  end

  @tag :f32
  @tag :named_axes
  conformance_test "keeps the reduced axis" do
    input = Nx.tensor([[1.0, 2.0, 4.0], [2.0, 0.5, 2.0]], names: [:row, :column])

    assert_conforms(
      &Nx.mode(&1, axis: :column, keep_axis: true),
      [input],
      Nx.tensor([[1.0], [2.0]], type: :f32, names: [:row, :column])
    )
  end

  @tag :s32
  @tag :vectorized
  conformance_test "vectorized input" do
    input = Nx.tensor([[4, -1, 3], [2, 8, -6]]) |> Nx.vectorize(:batch)

    assert_conforms(
      &Nx.mode(&1, axis: 0),
      [input],
      Nx.tensor([-1, -6], type: :s32) |> Nx.vectorize(:batch)
    )
  end

  @tag :f32
  @tag :jit
  conformance_test "compiled" do
    input = Nx.tensor([[1.0, 3.0, 2.0], [4.0, -8.0, 0.0]])

    assert_conforms(&Nx.mode(&1, axis: 1), [input], Nx.tensor([1.0, -8.0], type: :f32), jit: true)
  end
end
