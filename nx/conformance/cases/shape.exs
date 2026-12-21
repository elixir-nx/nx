conformance_describe "concatenate/2 compiled examples", {Nx, :concatenate, 2} do
  conformance_test "works 0th axis" do
    t1 = Nx.iota({2, 2, 2})
    t2 = Nx.iota({1, 2, 2})
    t3 = Nx.iota({1, 2, 2})

    assert_conforms(
      fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 0) end,
      [t1, t2, t3],
      Nx.tensor([[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]], [[0, 1], [2, 3]]]),
      jit: true
    )
  end

  conformance_test "works on 1st axis" do
    t1 = Nx.iota({1, 3, 2})
    t2 = Nx.iota({1, 1, 2})
    t3 = Nx.iota({1, 2, 2})

    assert_conforms(
      fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 1) end,
      [t1, t2, t3],
      Nx.tensor([[[0, 1], [2, 3], [4, 5], [0, 1], [0, 1], [2, 3]]]),
      jit: true
    )

    t1 = Nx.iota({2, 2, 2})
    t2 = Nx.add(t1, 10)
    t3 = Nx.add(t1, 20)

    assert_conforms(
      fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 1) end,
      [t1, t2, t3],
      Nx.tensor([
        [[0, 1], [2, 3], [10, 11], [12, 13], [20, 21], [22, 23]],
        [[4, 5], [6, 7], [14, 15], [16, 17], [24, 25], [26, 27]]
      ]),
      jit: true
    )
  end

  conformance_test "works on 2nd axis" do
    t1 = Nx.iota({2, 1, 4})
    t2 = Nx.iota({2, 1, 1})
    t3 = Nx.iota({2, 1, 3})

    assert_conforms(
      fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 2) end,
      [t1, t2, t3],
      Nx.tensor([[[0, 1, 2, 3, 0, 0, 1, 2]], [[4, 5, 6, 7, 1, 3, 4, 5]]]),
      jit: true
    )
  end

  conformance_test "works with 1 input" do
    assert_conforms(
      fn t1 -> Nx.concatenate([t1], axis: 2) end,
      [Nx.iota({2, 1, 4})],
      Nx.tensor([[[0, 1, 2, 3]], [[4, 5, 6, 7]]]),
      jit: true
    )
  end

  @tag :u8
  @tag :bf16
  conformance_test "works with mixed types" do
    t1 = Nx.iota({2, 2, 2}, type: {:f, 32})
    t2 = Nx.iota({1, 2, 2}, type: {:u, 8})
    t3 = Nx.iota({1, 2, 2}, type: {:bf, 16})

    assert_conforms(
      fn t1, t2, t3 -> Nx.concatenate([t1, t2, t3], axis: 0) end,
      [t1, t2, t3],
      Nx.tensor(
        [
          [[0.0, 1.0], [2.0, 3.0]],
          [[4.0, 5.0], [6.0, 7.0]],
          [[0.0, 1.0], [2.0, 3.0]],
          [[0.0, 1.0], [2.0, 3.0]]
        ],
        type: {:f, 32}
      ),
      jit: true
    )
  end

  conformance_test "works with constants" do
    assert_conforms(
      fn -> Nx.concatenate([Nx.tensor([1]), Nx.tensor([2])], axis: 0) end,
      [],
      Nx.tensor([1, 2]),
      jit: true
    )
  end
end

conformance_describe "broadcast/3 compiled examples", {Nx, :broadcast, 3} do
  conformance_test "with axes" do
    assert_conforms(
      fn t -> Nx.broadcast(t, {3, 2}, axes: [0]) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([[1, 1], [2, 2], [3, 3]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.broadcast(t, {2, 3, 2}, axes: [1]) end,
      [Nx.tensor([1, 2, 3])],
      Nx.tensor([[[1, 1], [2, 2], [3, 3]], [[1, 1], [2, 2], [3, 3]]]),
      jit: true
    )
  end
end

conformance_describe "broadcast/2 compiled examples", {Nx, :broadcast, 2} do
  conformance_test "with shape" do
    assert_conforms(
      fn t -> Nx.broadcast(t, {2, 2}) end,
      [Nx.tensor([1, 2])],
      Nx.tensor([[1, 2], [1, 2]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.broadcast(t, {2, 2}) end,
      [Nx.tensor([[1, 2]])],
      Nx.tensor([[1, 2], [1, 2]]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.broadcast(t, {2, 2}) end,
      [Nx.tensor([[1], [2]])],
      Nx.tensor([[1, 1], [2, 2]]),
      jit: true
    )
  end
end

conformance_describe "reshape/2 compiled examples", {Nx, :reshape, 2} do
  conformance_test "with shape" do
    assert_conforms(
      fn t -> Nx.reshape(t, {2, 2}) end,
      [Nx.tensor([1, 2, 3, 4])],
      Nx.tensor([[1, 2], [3, 4]]),
      jit: true
    )
  end

  conformance_test "with tensor" do
    assert_conforms(
      fn t, shape -> Nx.reshape(t, shape) end,
      [Nx.tensor([1, 2, 3, 4]), Nx.tensor([[0, 0], [0, 0]])],
      Nx.tensor([[1, 2], [3, 4]]),
      jit: true
    )

    assert_conforms(
      fn t, shape -> Nx.reshape(t, shape) end,
      [Nx.tensor([1, 2, 3, 4]), Nx.tensor([[0], [0], [0], [0]])],
      Nx.tensor([[1], [2], [3], [4]]),
      jit: true
    )
  end
end

conformance_describe "select/3 compiled examples", {Nx, :select, 3} do
  conformance_test "selects one or the other with a scalar" do
    assert_conforms(
      fn pred, x, y -> Nx.select(pred, x, y) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3]), Nx.tensor([4, 5, 6])],
      Nx.tensor([1, 2, 3]),
      jit: true
    )
  end

  @tag :u8
  conformance_test "selects with type" do
    assert_conforms(
      fn pred, x, y -> Nx.select(pred, x, y) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3], type: {:u, 8}), Nx.tensor([4, 5, 6], type: {:u, 8})],
      Nx.tensor([1, 2, 3], type: {:u, 8}),
      jit: true
    )

    assert_conforms(
      fn pred, x, y -> Nx.select(pred, x, y) end,
      [Nx.tensor(1), Nx.tensor([1, 2, 3], type: {:u, 8}), Nx.tensor([4, 5, 6], type: {:f, 32})],
      Nx.tensor([1, 2, 3], type: {:f, 32}),
      jit: true
    )
  end

  conformance_test "selects with broadcasting" do
    assert_conforms(
      fn pred, x, y -> Nx.select(pred, x, y) end,
      [Nx.tensor([1, 0, 1, 0, 1]), Nx.tensor([10]), Nx.tensor([1, 2, 3, 4, 5])],
      Nx.tensor([10, 2, 10, 4, 10]),
      jit: true
    )

    assert_conforms(
      fn pred, x, y -> Nx.select(pred, x, y) end,
      [Nx.tensor([-2, -1, 0, 1, 2]), Nx.tensor([10]), Nx.tensor([1, 2, 3, 4, 5])],
      Nx.tensor([10, 10, 3, 10, 10]),
      jit: true
    )
  end
end

conformance_describe "reshape", {Nx, :reshape, 3} do
  conformance_test "correctly adds names with same shape" do
    t = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn -> Nx.reshape(t, {2, 2}, names: [:x, :y]) end,
      [],
      Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
    )
  end
end

conformance_describe "flatten", {Nx, :flatten, 1} do
  conformance_test "returns a flattened tensor given N-Dimensional tensor with axes" do
    t = Nx.iota({1, 2, 3, 4, 5, 6})

    expected = Nx.iota({1, 2, 60, 6})

    assert_conforms(fn -> expected end, [], Nx.flatten(t, axes: [2, 3, 4]))
  end

  conformance_test "returns tensor unchanged given a 1 Dimensional tensor" do
    t = Nx.iota({10})

    assert_conforms(fn -> Nx.flatten(t) end, [], t)
  end
end

conformance_describe "broadcast", {Nx, :broadcast, 3} do
  conformance_test "correctly adds names with same shape" do
    t = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn -> Nx.broadcast(t, {2, 2}, names: [:x, :y]) end,
      [],
      Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
    )
  end
end

conformance_describe "fill/3", {Nx, :fill, 3} do
  @tag :s64
  conformance_test "creates an integer value in the type of the result" do
    t = Nx.tensor([1, 2], type: :s64)

    assert_conforms(
      fn -> Nx.fill(t, 2 ** 40) end,
      [],
      Nx.tensor([2 ** 40, 2 ** 40], type: :s64)
    )
  end
end

conformance_describe "tensor/2", {Nx, :tensor, 2} do
  conformance_test "with non-finite" do
    assert_conforms(fn -> Nx.Constants.neg_infinity() end, [], Nx.tensor(:neg_infinity))
    assert_conforms(fn -> Nx.Constants.infinity() end, [], Nx.tensor(:infinity))
    assert_conforms(fn -> Nx.Constants.nan() end, [], Nx.tensor(:nan))
  end
end

conformance_describe "from_binary/3", {Nx, :from_binary, 3} do
  @tag :s2
  @tag :u2
  @tag :u4
  conformance_test "round-trips sub-byte tensors whose binary is not byte-aligned" do
    for {type, values} <- [
          {{:u, 2}, [1, 2, 3]},
          {{:u, 4}, [5, 10, 15]},
          {{:s, 2}, [-1, 0, 1]}
        ] do
      tensor = Nx.tensor(values, type: type)
      data = Nx.to_binary(tensor)

      refute is_binary(data)
      assert_conforms(fn -> Nx.from_binary(data, type) end, [], tensor)
    end
  end
end

conformance_describe "concatenate/2", {Nx, :concatenate, 2} do
  conformance_test "middle axis" do
    t1 = Nx.iota({2, 2, 2})
    t2 = Nx.add(t1, 10)
    t3 = Nx.add(t1, 20)

    assert_conforms(
      fn -> Nx.concatenate([t1, t2, t3], axis: 1) end,
      [],
      Nx.tensor([
        [
          [0, 1],
          [2, 3],
          [10, 11],
          [12, 13],
          [20, 21],
          [22, 23]
        ],
        [
          [4, 5],
          [6, 7],
          [14, 15],
          [16, 17],
          [24, 25],
          [26, 27]
        ]
      ])
    )
  end
end

conformance_describe "sigils", {Nx, :tensor, 2} do
  conformance_test "evaluates to tensor" do
    import Nx

    assert_conforms(fn -> ~MAT[-1 2 3 4] end, [], Nx.tensor([[-1, 2, 3, 4]]))

    assert_conforms(fn -> ~MAT[1
          2
          3
          4] end, [], Nx.tensor([[1], [2], [3], [4]]))

    assert_conforms(fn -> ~MAT[1.0 2  3
          11  12 13] end, [], Nx.tensor([[1.0, 2, 3], [11, 12, 13]]))

    assert_conforms(fn -> ~VEC[4 3 2 1] end, [], Nx.tensor([4, 3, 2, 1]))
  end
end

conformance_describe "linspace/3", {Nx, :linspace, 3} do
  @tag :f64
  conformance_test "works for :f64 (bug fix: https://github.com/elixir-nx/nx/issues/1222)" do
    linear = Nx.linspace(0.0, 0.5, n: 6, type: :f64)
    expected_linear = Nx.tensor([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], type: :f64)
    assert_all_close(linear, expected_linear, atol: 1.0e-15, rtol: 1.0e-15)
  end

  conformance_test "n=1 returns start value" do
    assert_conforms(fn -> Nx.linspace(0, 10, n: 1) end, [], Nx.tensor([0.0]))
  end

  conformance_test "n=1 with same start/stop" do
    assert_conforms(fn -> Nx.linspace(5, 5, n: 1) end, [], Nx.tensor([5.0]))
  end
end

conformance_describe "reflect/2", {Nx, :reflect, 2} do
  conformance_test "reflects over axes of size 1" do
    assert_conforms(
      fn -> Nx.pad_outer(Nx.tensor([1]), :reflect, [{2, 1}]) end,
      [],
      Nx.tensor([1, 1, 1, 1])
    )

    assert_conforms(
      fn -> Nx.pad_outer(Nx.tensor([[[1]]]), :reflect, [{0, 0}, {0, 0}, {2, 1}]) end,
      [],
      Nx.tensor([[[1, 1, 1, 1]]])
    )
  end
end

conformance_describe "vectorization", {Nx, :vectorize, 2} do
  conformance_test "vectorizes and devectorizes containers" do
    container =
      {Nx.tensor([1]), %{a: Nx.tensor([2]), b: {Nx.tensor([3]), Nx.tensor([[4, 5]])}}}

    vectorized = Nx.vectorize(container, x: 1)

    assert_conforms(
      fn -> vectorized end,
      [],
      {Nx.tensor([1]) |> Nx.vectorize(x: 1),
       %{
         a: Nx.tensor([2]) |> Nx.vectorize(x: 1),
         b: {Nx.tensor([3]) |> Nx.vectorize(x: 1), Nx.tensor([[4, 5]]) |> Nx.vectorize(x: 1)}
       }}
    )

    assert_conforms(
      fn -> Nx.devectorize({1, vectorized}, keep_names: false) end,
      [],
      {Nx.tensor(1), container}
    )
  end

  conformance_test "broadcasts work for vectorized scalars vs non-vectorized operand" do
    v = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
    t = Nx.iota({2, 3})

    result =
      Nx.tensor([
        [
          [0, 1, 2],
          [3, 4, 5]
        ],
        [
          [1, 2, 3],
          [4, 5, 6]
        ]
      ])
      |> Nx.vectorize(x: 2)

    assert_conforms(fn -> Nx.add(t, v) end, [], result)
    assert_conforms(fn -> Nx.add(v, t) end, [], result)
  end

  conformance_test "broadcasts work for vectorized 1D tensors vs non-vectorized operand" do
    v = Nx.tensor([[0, 1, 2], [10, 20, 30]]) |> Nx.vectorize(x: 2)
    t = Nx.iota({2, 3})

    result =
      Nx.tensor([
        [
          [0, 2, 4],
          [3, 5, 7]
        ],
        [
          [10, 21, 32],
          [13, 24, 35]
        ]
      ])
      |> Nx.vectorize(x: 2)

    assert_conforms(fn -> Nx.add(t, v) end, [], result)
    assert_conforms(fn -> Nx.add(v, t) end, [], result)
  end

  conformance_test "broadcasts work for vectorized scalars vs vectorized operand" do
    v = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
    t = Nx.iota({2, 3}, vectorized_axes: [x: 1, y: 2])

    result =
      Nx.tensor([
        [
          [
            [0, 1, 2],
            [3, 4, 5]
          ],
          [
            [0, 1, 2],
            [3, 4, 5]
          ]
        ],
        [
          [
            [1, 2, 3],
            [4, 5, 6]
          ],
          [
            [1, 2, 3],
            [4, 5, 6]
          ]
        ]
      ])
      |> Nx.vectorize(x: 2, y: 2)

    assert_conforms(fn -> Nx.add(t, v) end, [], result)
    assert_conforms(fn -> Nx.add(v, t) end, [], result)
  end

  conformance_test "broadcasts work for vectorized 1D tensors vs vectorized operand" do
    v = Nx.tensor([[0, 1, 2], [10, 20, 30]]) |> Nx.vectorize(x: 2)
    t = Nx.iota({2, 3}, vectorized_axes: [x: 1, y: 2])

    result =
      Nx.tensor([
        [
          [
            [0, 2, 4],
            [3, 5, 7]
          ],
          [
            [0, 2, 4],
            [3, 5, 7]
          ]
        ],
        [
          [
            [10, 21, 32],
            [13, 24, 35]
          ],
          [
            [10, 21, 32],
            [13, 24, 35]
          ]
        ]
      ])
      |> Nx.vectorize(x: 2, y: 2)

    assert_conforms(fn -> Nx.add(t, v) end, [], result)
    assert_conforms(fn -> Nx.add(v, t) end, [], result)
  end
end

conformance_describe "select", {Nx, :select, 3} do
  @tag :u8
  # pred is smaller than the output, and on_false is smaller than, larger than or equal to
  # on_true.
  conformance_test "broadcasts a smaller pred, vectorized or not" do
    pred = Nx.tensor([[1], [0]], type: :u8)
    vectorized_pred = Nx.tensor([[[1], [0]], [[0], [1]]], type: :u8) |> Nx.vectorize(:x)

    for {on_true, on_false, expected, expected_vectorized} <- [
          {[[10, 20, 30], [40, 50, 60]], [1, 2, 3], [[10, 20, 30], [1, 2, 3]],
           [[[10, 20, 30], [1, 2, 3]], [[1, 2, 3], [40, 50, 60]]]},
          {[10, 20, 30], [[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [4, 5, 6]],
           [[[10, 20, 30], [4, 5, 6]], [[1, 2, 3], [10, 20, 30]]]},
          {[[10, 20, 30], [40, 50, 60]], [[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [4, 5, 6]],
           [[[10, 20, 30], [4, 5, 6]], [[1, 2, 3], [40, 50, 60]]]}
        ] do
      on_true = Nx.tensor(on_true)
      on_false = Nx.tensor(on_false)

      assert_conforms(fn -> Nx.select(pred, on_true, on_false) end, [], Nx.tensor(expected))

      assert_conforms(
        fn ->
          Nx.select(vectorized_pred, on_true, on_false)
        end,
        [],
        expected_vectorized |> Nx.tensor() |> Nx.vectorize(:x)
      )
    end
  end

  conformance_test "works with vectorized scalar pred" do
    pred = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
    on_true = Nx.tensor([[0, 1, 2]])
    on_false = Nx.tensor([[3, 4, 5]])

    assert_conforms(
      fn -> Nx.select(pred, on_true, on_false) end,
      [],
      Nx.tensor([[[3, 4, 5]], [[0, 1, 2]]]) |> Nx.vectorize(x: 2)
    )

    pred = Nx.tensor([0, 1]) |> Nx.vectorize(x: 2)
    on_true = Nx.tensor([[0, 1, 2]]) |> Nx.vectorize(x: 1)
    on_false = Nx.tensor([[3, 4, 5]]) |> Nx.vectorize(x: 1)

    assert_conforms(
      fn -> Nx.select(pred, on_true, on_false) end,
      [],
      Nx.tensor([[3, 4, 5], [0, 1, 2]]) |> Nx.vectorize(x: 2)
    )
  end

  conformance_test "works with scalar pred and vectorized inputs" do
    assert_conforms(
      fn ->
        Nx.select(
          1,
          Nx.iota({2}, vectorized_axes: [x: 2]),
          Nx.tensor([[3, 4]]) |> Nx.vectorize(x: 1)
        )
      end,
      [],
      Nx.tensor([[0, 1], [0, 1]]) |> Nx.vectorize(x: 2)
    )
  end
end
