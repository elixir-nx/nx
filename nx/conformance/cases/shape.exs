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

conformance_describe "eye/2 compiled examples", {Nx, :eye, 2} do
  conformance_test "generates with type" do
    assert_conforms(fn -> Nx.eye(1, type: {:f, 32}) end, [], Nx.tensor([[1]], type: {:f, 32}),
      jit: true
    )
  end
end

conformance_describe "eye/1 compiled examples", {Nx, :eye, 1} do
  conformance_test "generates with shape" do
    assert_conforms(fn -> Nx.eye(2) end, [], Nx.tensor([[1, 0], [0, 1]]), jit: true)
  end
end

conformance_describe "iota/1 compiled examples", {Nx, :iota, 1} do
  conformance_test "generates without axis" do
    assert_conforms(fn -> Nx.iota({2, 2, 2}) end, [], Nx.iota({2, 2, 2}), jit: true)
  end
end

conformance_describe "iota/2 compiled examples", {Nx, :iota, 2} do
  conformance_test "generates with shape" do
    assert_conforms(fn -> Nx.iota({3, 4, 2, 3}, axis: 2) end, [], Nx.iota({3, 4, 2, 3}, axis: 2),
      jit: true
    )
  end

  conformance_test "generates with type" do
    assert_conforms(
      fn -> Nx.iota({1, 2, 3}, axis: 1, type: {:f, 32}) end,
      [],
      Nx.iota({1, 2, 3}, axis: 1, type: {:f, 32}),
      jit: true
    )
  end

  conformance_test "generates with negative axis" do
    assert_conforms(fn -> Nx.iota({2, 2, 2}, axis: -2) end, [], Nx.iota({2, 2, 2}, axis: -2),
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

conformance_describe "transpose/2 compiled examples", {Nx, :transpose, 2} do
  conformance_test "transposes with axes" do
    assert_conforms(fn t -> Nx.transpose(t, axes: []) end, [Nx.tensor(1)], Nx.tensor(1),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.transpose(t, axes: [2, 1, 0]) end,
      [Nx.iota({2, 3, 4})],
      Nx.tensor([
        [[0, 12], [4, 16], [8, 20]],
        [[1, 13], [5, 17], [9, 21]],
        [[2, 14], [6, 18], [10, 22]],
        [[3, 15], [7, 19], [11, 23]]
      ]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.transpose(t, axes: [2, 0, 1]) end,
      [Nx.iota({2, 3, 4})],
      Nx.tensor([
        [[0, 4, 8], [12, 16, 20]],
        [[1, 5, 9], [13, 17, 21]],
        [[2, 6, 10], [14, 18, 22]],
        [[3, 7, 11], [15, 19, 23]]
      ]),
      jit: true
    )

    assert_conforms(
      fn t -> Nx.transpose(t, axes: [0, 2, 1]) end,
      [Nx.iota({2, 3, 4})],
      Nx.tensor([
        [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]],
        [[12, 16, 20], [13, 17, 21], [14, 18, 22], [15, 19, 23]]
      ]),
      jit: true
    )
  end
end

conformance_describe "transpose/1 compiled examples", {Nx, :transpose, 1} do
  conformance_test "transposes without axes" do
    assert_conforms(fn t -> Nx.transpose(t) end, [Nx.tensor(1)], Nx.tensor(1), jit: true)

    assert_conforms(
      fn t -> Nx.transpose(t) end,
      [Nx.iota({2, 3, 4})],
      Nx.tensor([
        [[0, 12], [4, 16], [8, 20]],
        [[1, 13], [5, 17], [9, 21]],
        [[2, 14], [6, 18], [10, 22]],
        [[3, 15], [7, 19], [11, 23]]
      ]),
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

conformance_describe "broadcast/3 examples", {Nx, :broadcast, 3} do
  conformance_test "Nx.broadcast(Nx.tensor([[1], [2]], names: [:x, :y]), Nx.tensor([[10, 20], [30..." do
    assert_conforms(
      fn ->
        Nx.broadcast(
          Nx.tensor([[1], [2]], names: [:x, :y]),
          Nx.tensor([[10, 20], [30, 40]], names: [:i, :j])
        )
      end,
      [],
      Nx.tensor([[1, 1], [2, 2]], type: :s32, names: [:i, :j])
    )
  end

  conformance_test "Nx.broadcast(Nx.tensor([[1, 2]], names: [:x, :y]), Nx.tensor([[10, 20], [30, ..." do
    assert_conforms(
      fn ->
        Nx.broadcast(
          Nx.tensor([[1, 2]], names: [:x, :y]),
          Nx.tensor([[10, 20], [30, 40]], names: [:i, :j])
        )
      end,
      [],
      Nx.tensor([[1, 2], [1, 2]], type: :s32, names: [:i, :j])
    )
  end

  conformance_test "Nx.broadcast(t, {3, 2}, axes: [0], names: [:x, :y])" do
    t = Nx.tensor([1, 2, 3])

    assert_conforms(
      fn ->
        Nx.broadcast(t, {3, 2}, axes: [0], names: [:x, :y])
      end,
      [],
      Nx.tensor([[1, 1], [2, 2], [3, 3]], type: :s32, names: [:x, :y])
    )
  end

  conformance_test "Nx.broadcast(t, {2, 3, 2}, axes: [1], names: [:x, :y, :z])" do
    t = Nx.tensor([1, 2, 3])

    assert_conforms(
      fn ->
        Nx.broadcast(t, {2, 3, 2}, axes: [1], names: [:x, :y, :z])
      end,
      [],
      Nx.tensor([[[1, 1], [2, 2], [3, 3]], [[1, 1], [2, 2], [3, 3]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.broadcast(a, {2, 3})" do
    a = Nx.tensor([[[1, 2, 3]], [[4, 5, 6]]]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.broadcast(a, {2, 3})
      end,
      [],
      Nx.tensor([[[1, 2, 3], [1, 2, 3]], [[4, 5, 6], [4, 5, 6]]],
        type: :s32,
        names: [:x, nil, nil]
      )
      |> Nx.vectorize([:x])
    )
  end

  conformance_test "Nx.broadcast(a, b, axes: [1], names: [:i, :j])" do
    a = Nx.tensor([[1, 2, 3], [4, 5, 6]]) |> Nx.vectorize(:x)
    b = Nx.tensor([[[1, 2, 3], [4, 5, 6]]], names: [nil, nil, :y]) |> Nx.vectorize(:a)

    assert_conforms(
      fn ->
        Nx.broadcast(a, b, axes: [1], names: [:i, :j])
      end,
      [],
      Nx.tensor([[[1, 2, 3], [1, 2, 3]], [[4, 5, 6], [4, 5, 6]]],
        type: :s32,
        names: [:x, :i, :j]
      )
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "broadcast_vectors/2 examples", {Nx, :broadcast_vectors, 2} do
  conformance_test "broadcast_x of Nx.broadcast_vectors([x, xy], align_ranks: true)" do
    x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
    xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        [broadcast_x, __broadcast_xy] = Nx.broadcast_vectors([x, xy], align_ranks: true)
        broadcast_x
      end,
      [],
      Nx.tensor([[[1], [1]], [[2], [2]]], type: :s32, names: [:x, :y, nil])
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "broadcast_xy of Nx.broadcast_vectors([x, xy], align_ranks: true)" do
    x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
    xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        [__broadcast_x, broadcast_xy] = Nx.broadcast_vectors([x, xy], align_ranks: true)
        broadcast_xy
      end,
      [],
      Nx.tensor([[[5], [6]], [[5], [6]]], type: :s32, names: [:x, :y, nil])
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "broadcast_x of Nx.broadcast_vectors([xy, x])" do
    x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
    xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        [__broadcast_xy, broadcast_x] = Nx.broadcast_vectors([xy, x])
        broadcast_x
      end,
      [],
      Nx.tensor([[1, 2], [1, 2]], type: :s32, names: [:y, :x]) |> Nx.vectorize([:y, :x])
    )
  end

  conformance_test "broadcast_xy of Nx.broadcast_vectors([xy, x])" do
    x = Nx.tensor([1, 2]) |> Nx.vectorize(:x)
    xy = Nx.tensor([[[5]], [[6]]]) |> Nx.vectorize(:y) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        [broadcast_xy, __broadcast_x] = Nx.broadcast_vectors([xy, x])
        broadcast_xy
      end,
      [],
      Nx.tensor([[[5], [5]], [[6], [6]]], type: :s32, names: [:y, :x, nil])
      |> Nx.vectorize([:y, :x])
    )
  end
end

conformance_describe "concatenate/2 examples", {Nx, :concatenate, 2} do
  @tag :s64
  @tag :u8
  @tag :f32
  conformance_test "Nx.concatenate([t1, t2, t3], axis: :x)" do
    t1 = Nx.iota({2, 2, 2}, names: [:x, :y, :z], type: :f32)
    t2 = Nx.iota({1, 2, 2}, names: [:x, :y, :z], type: :u8)
    t3 = Nx.iota({1, 2, 2}, names: [:x, :y, :z], type: :s64)

    assert_conforms(
      fn ->
        Nx.concatenate([t1, t2, t3], axis: :x)
      end,
      [],
      Nx.tensor(
        [
          [[0.0, 1.0], [2.0, 3.0]],
          [[4.0, 5.0], [6.0, 7.0]],
          [[0.0, 1.0], [2.0, 3.0]],
          [[0.0, 1.0], [2.0, 3.0]]
        ],
        type: :f32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.concatenate([t1, t2, t3], axis: :y)" do
    t1 = Nx.iota({1, 3, 2}, names: [:x, :y, :z])
    t2 = Nx.iota({1, 1, 2}, names: [:x, :y, :z])
    t3 = Nx.iota({1, 2, 2}, names: [:x, :y, :z])

    assert_conforms(
      fn ->
        Nx.concatenate([t1, t2, t3], axis: :y)
      end,
      [],
      Nx.tensor([[[0, 1], [2, 3], [4, 5], [0, 1], [0, 1], [2, 3]]],
        type: :s32,
        names: [:x, :y, :z]
      )
    )
  end

  conformance_test "Nx.concatenate({x, y, z})" do
    x = Nx.tensor([[1, 2]]) |> Nx.vectorize(:x)
    y = Nx.tensor([[3, 4], [5, 6]]) |> Nx.vectorize(:y)
    z = Nx.tensor([[10], [11]]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.concatenate({x, y, z})
      end,
      [],
      Nx.tensor(
        [[[1, 2, 3, 4, 10], [1, 2, 5, 6, 10]], [[1, 2, 3, 4, 11], [1, 2, 5, 6, 11]]],
        type: :s32,
        names: [:x, :y, nil]
      )
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "eye/2 examples", {Nx, :eye, 2} do
  conformance_test "Nx.eye({1, 2})" do
    assert_conforms(
      fn ->
        Nx.eye({1, 2})
      end,
      [],
      Nx.tensor([[1, 0]], type: :s32)
    )
  end

  conformance_test "Nx.eye({2, 4, 3})" do
    assert_conforms(
      fn ->
        Nx.eye({2, 4, 3})
      end,
      [],
      Nx.tensor(
        [
          [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
          [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
        ],
        type: :s32
      )
    )
  end

  conformance_test "Nx.eye({3}, vectorized_axes: [x: 1, y: 2])" do
    assert_conforms(
      fn ->
        Nx.eye({3}, vectorized_axes: [x: 1, y: 2])
      end,
      [],
      Nx.tensor([[[1, 0, 0], [1, 0, 0]]], type: :s32, names: [:x, :y, nil])
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "Nx.eye({2, 3}, vectorized_axes: [x: 2])" do
    assert_conforms(
      fn ->
        Nx.eye({2, 3}, vectorized_axes: [x: 2])
      end,
      [],
      Nx.tensor([[[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]]],
        type: :s32,
        names: [:x, nil, nil]
      )
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "fill/3 examples", {Nx, :fill, 3} do
  conformance_test "Nx.fill(tensor, 5)" do
    tensor = Nx.iota({2, 2}) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.fill(tensor, 5)
      end,
      [],
      Nx.tensor([[5, 5], [5, 5]], type: :s32, names: [:x, nil]) |> Nx.vectorize([:x])
    )
  end

  @tag :u8
  conformance_test "Nx.fill(tensor, 5, type: :u8)" do
    tensor = Nx.iota({2, 2})

    assert_conforms(
      fn ->
        Nx.fill(tensor, 5, type: :u8)
      end,
      [],
      Nx.tensor([[5, 5], [5, 5]], type: :u8)
    )
  end

  conformance_test "Nx.fill(tensor, 5.0)" do
    tensor = Nx.iota({2, 2})

    assert_conforms(
      fn ->
        Nx.fill(tensor, 5.0)
      end,
      [],
      Nx.tensor([[5.0, 5.0], [5.0, 5.0]], type: :f32)
    )
  end
end

conformance_describe "iota/2 examples", {Nx, :iota, 2} do
  conformance_test "Nx.iota({3, 3}, axis: 1, names: [:batch, nil])" do
    assert_conforms(
      fn ->
        Nx.iota({3, 3}, axis: 1, names: [:batch, nil])
      end,
      [],
      Nx.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]], type: :s32, names: [:batch, nil])
    )
  end

  conformance_test "Nx.iota({3, 3}, axis: -1)" do
    assert_conforms(
      fn ->
        Nx.iota({3, 3}, axis: -1)
      end,
      [],
      Nx.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]], type: :s32)
    )
  end

  @tag :f64
  conformance_test "Nx.iota({3, 4, 3}, axis: 0, type: :f64)" do
    assert_conforms(
      fn ->
        Nx.iota({3, 4, 3}, axis: 0, type: :f64)
      end,
      [],
      Nx.tensor(
        [
          [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
          [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
          [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
        ],
        type: :f64
      )
    )
  end

  conformance_test "Nx.iota({1, 3, 2}, axis: 2)" do
    assert_conforms(
      fn ->
        Nx.iota({1, 3, 2}, axis: 2)
      end,
      [],
      Nx.tensor([[[0, 1], [0, 1], [0, 1]]], type: :s32)
    )
  end

  conformance_test "Nx.iota({2, 3}, axis: 0, vectorized_axes: [x: 1, y: 2])" do
    assert_conforms(
      fn ->
        Nx.iota({2, 3}, axis: 0, vectorized_axes: [x: 1, y: 2])
      end,
      [],
      Nx.tensor([[[[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 1]]]],
        type: :s32,
        names: [:x, :y, nil, nil]
      )
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "linspace/3 examples", {Nx, :linspace, 3} do
  conformance_test "Nx.linspace(0, 10, n: 5, endpoint: false, name: :x)" do
    assert_conforms(
      fn ->
        Nx.linspace(0, 10, n: 5, endpoint: false, name: :x)
      end,
      [],
      Nx.tensor([0.0, 2.0, 4.0, 6.0, 8.0], type: :f32, names: [:x])
    )
  end

  @tag :u8
  conformance_test "Nx.linspace(0, 24, n: 8, type: {:u, 8}, endpoint: true)" do
    assert_conforms(
      fn ->
        Nx.linspace(0, 24, n: 8, type: {:u, 8}, endpoint: true)
      end,
      [],
      Nx.tensor([0, 3, 6, 10, 13, 17, 20, 24], type: :u8)
    )
  end

  conformance_test "Nx.linspace(0, 24, n: 8, type: {:s, 32}, endpoint: false)" do
    assert_conforms(
      fn ->
        Nx.linspace(0, 24, n: 8, type: {:s, 32}, endpoint: false)
      end,
      [],
      Nx.tensor([0, 3, 6, 9, 12, 15, 18, 21], type: :s32)
    )
  end

  @tag :u8
  conformance_test "Nx.linspace(Nx.tensor([[[0, 10]]]), Nx.tensor([[[10, 100]]]), n: 10, name: :s..." do
    assert_conforms(
      fn ->
        Nx.linspace(Nx.tensor([[[0, 10]]]), Nx.tensor([[[10, 100]]]),
          n: 10,
          name: :samples,
          type: {:u, 8}
        )
      end,
      [],
      Nx.tensor(
        [[[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10], [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]]],
        type: :u8,
        names: [nil, nil, nil, :samples]
      )
    )
  end

  conformance_test "Nx.linspace(0, Nx.vectorize(Nx.tensor([10, 20]), :x), n: 5)" do
    assert_conforms(
      fn ->
        Nx.linspace(0, Nx.vectorize(Nx.tensor([10, 20]), :x), n: 5)
      end,
      [],
      Nx.tensor([[0.0, 2.5, 5.0, 7.5, 10.0], [0.0, 5.0, 10.0, 15.0, 20.0]],
        type: :f32,
        names: [:x, nil]
      )
      |> Nx.vectorize([:x])
    )
  end

  conformance_test "Nx.linspace(start, stop, n: 5)" do
    start = Nx.vectorize(Nx.tensor([0, 1]), :x)
    stop = Nx.vectorize(Nx.tensor([10, 20]), :y)

    assert_conforms(
      fn ->
        Nx.linspace(start, stop, n: 5)
      end,
      [],
      Nx.tensor(
        [
          [[0.0, 2.5, 5.0, 7.5, 10.0], [0.0, 5.0, 10.0, 15.0, 20.0]],
          [[1.0, 3.25, 5.5, 7.75, 10.0], [1.0, 5.75, 10.5, 15.25, 20.0]]
        ],
        type: :f32,
        names: [:x, :y, nil]
      )
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "Nx.linspace(start, stop, n: 5) (2)" do
    start = Nx.vectorize(Nx.tensor([0, 1]), :x)
    stop = Nx.vectorize(Nx.tensor([10, 10]), :x)

    assert_conforms(
      fn ->
        Nx.linspace(start, stop, n: 5)
      end,
      [],
      Nx.tensor([[0.0, 2.5, 5.0, 7.5, 10.0], [1.0, 3.25, 5.5, 7.75, 10.0]],
        type: :f32,
        names: [:x, nil]
      )
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "pad/3 examples", {Nx, :pad, 3} do
  conformance_test "Nx.pad(Nx.tensor([0, 1, 2, 3, 0]), 0, [{-1, -1, 0}])" do
    assert_conforms(
      fn ->
        Nx.pad(Nx.tensor([0, 1, 2, 3, 0]), 0, [{-1, -1, 0}])
      end,
      [],
      Nx.tensor([1, 2, 3], type: :s32)
    )
  end

  conformance_test "Nx.pad(tensor, 0, [{-1, 0, 0}, {-1, -1, 0}, {0, -1, 0}])" do
    tensor =
      Nx.tensor([
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [1, 2, 0], [3, 4, 0], [0, 0, 0]],
        [[0, 0, 0], [5, 6, 0], [7, 8, 0], [0, 0, 0]]
      ])

    assert_conforms(
      fn ->
        Nx.pad(tensor, 0, [{-1, 0, 0}, {-1, -1, 0}, {0, -1, 0}])
      end,
      [],
      Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], type: :s32)
    )
  end

  conformance_test "Nx.pad(tensor, 0, [{0, 0, 0}, {-1, 1, 0}])" do
    tensor = Nx.tensor([[0, 1, 2, 3], [0, 4, 5, 6]])

    assert_conforms(
      fn ->
        Nx.pad(tensor, 0, [{0, 0, 0}, {-1, 1, 0}])
      end,
      [],
      Nx.tensor([[1, 2, 3, 0], [4, 5, 6, 0]], type: :s32)
    )
  end

  @tag :f32
  conformance_test "Nx.pad(tensor, 0, [{-1, 2, 0}, {1, -1, 0}])" do
    tensor = Nx.tensor([[0, 1, 2], [3, 4, 5]], type: :f32)

    assert_conforms(
      fn ->
        Nx.pad(tensor, 0, [{-1, 2, 0}, {1, -1, 0}])
      end,
      [],
      Nx.tensor([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], type: :f32)
    )
  end

  conformance_test "Nx.pad(t, 0, [{1, 1, 0}])" do
    t = Nx.tensor([[1], [2], [3]], names: [nil, :data]) |> Nx.vectorize(:x)

    assert_conforms(
      fn ->
        Nx.pad(t, 0, [{1, 1, 0}])
      end,
      [],
      Nx.tensor([[0, 1, 0], [0, 2, 0], [0, 3, 0]], type: :s32, names: [:x, :data])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "pad_outer/3 examples", {Nx, :pad_outer, 3} do
  conformance_test "Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0, [{1, 1}, {1, 1}])" do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6]]), 0, [{1, 1}, {1, 1}])
      end,
      [],
      Nx.tensor([[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]],
        type: :s32
      )
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{-1, -1}, {-1,..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{-1, -1}, {-1, -1}])
      end,
      [],
      Nx.tensor([[5]], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{1, -1}, {1, -..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, [{1, -1}, {1, -1}])
      end,
      [],
      Nx.tensor([[0, 0, 0], [0, 1, 2], [0, 4, 5]], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([0, 1, 2]), :cyclic, [{3, 1}])" do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([0, 1, 2]), :cyclic, [{3, 1}])
      end,
      [],
      Nx.tensor([0, 1, 2, 0, 1, 2, 0], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :cyclic, [{2..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :cyclic, [
          {2, 0},
          {2, 1}
        ])
      end,
      [],
      Nx.tensor(
        [[1, 2, 0, 1, 2, 0], [4, 5, 3, 4, 5, 3], [1, 2, 0, 1, 2, 0], [4, 5, 3, 4, 5, 3]],
        type: :s32,
        names: [:x, :y]
      )
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([0, 1, 2]), :mirror, [{3, 3}])" do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([0, 1, 2]), :mirror, [{3, 3}])
      end,
      [],
      Nx.tensor([2, 1, 0, 0, 1, 2, 2, 1, 0], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :mirror, [{1..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :mirror, [
          {1, 1},
          {2, 2}
        ])
      end,
      [],
      Nx.tensor(
        [
          [1, 0, 0, 1, 2, 2, 1],
          [1, 0, 0, 1, 2, 2, 1],
          [4, 3, 3, 4, 5, 5, 4],
          [4, 3, 3, 4, 5, 5, 4]
        ],
        type: :s32,
        names: [:x, :y]
      )
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([0, 1, 2]), :reflect, [{3, 1}])" do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([0, 1, 2]), :reflect, [{3, 1}])
      end,
      [],
      Nx.tensor([1, 2, 1, 0, 1, 2, 1], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :reflect, [{..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :reflect, [
          {2, 0},
          {2, 1}
        ])
      end,
      [],
      Nx.tensor(
        [[2, 1, 0, 1, 2, 1], [5, 4, 3, 4, 5, 4], [2, 1, 0, 1, 2, 1], [5, 4, 3, 4, 5, 4]],
        type: :s32,
        names: [:x, :y]
      )
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([0, 1, 2]), :replicate, [{3, 1}])" do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([0, 1, 2]), :replicate, [{3, 1}])
      end,
      [],
      Nx.tensor([0, 0, 0, 0, 1, 2, 2], type: :s32)
    )
  end

  conformance_test "Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :replicate, ..." do
    assert_conforms(
      fn ->
        Nx.pad_outer(Nx.tensor([[0, 1, 2], [3, 4, 5]], names: [:x, :y]), :replicate, [
          {2, 2},
          {2, 2}
        ])
      end,
      [],
      Nx.tensor(
        [
          [0, 0, 0, 1, 2, 2, 2],
          [0, 0, 0, 1, 2, 2, 2],
          [0, 0, 0, 1, 2, 2, 2],
          [3, 3, 3, 4, 5, 5, 5],
          [3, 3, 3, 4, 5, 5, 5],
          [3, 3, 3, 4, 5, 5, 5]
        ],
        type: :s32,
        names: [:x, :y]
      )
    )
  end
end

conformance_describe "revectorize/3 examples", {Nx, :revectorize, 3} do
  conformance_test "Nx.revectorize(t, temp: :auto, x: 2) # Note that if we don't pass `:target_sh..." do
    t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)

    assert_conforms(
      fn ->
        # Note that if we don't pass `:target_shape`, `:auto` will only act upon the vectorized axes
        Nx.revectorize(t, temp: :auto, x: 2)
      end,
      [],
      Nx.tensor([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], type: :s32, names: [:temp, :x, nil])
      |> Nx.vectorize([:temp, :x])
    )
  end

  conformance_test "Nx.revectorize(t, [temp: :auto, x: 2], target_shape: {})" do
    t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)

    assert_conforms(
      fn ->
        Nx.revectorize(t, [temp: :auto, x: 2], target_shape: {})
      end,
      [],
      Nx.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], type: :s32, names: [:temp, :x])
      |> Nx.vectorize([:temp, :x])
    )
  end

  conformance_test "Nx.revectorize(revec, [new_vec: 2], target_shape: {1, 4}, target_names: [:x, ..." do
    t = Nx.iota({2, 2, 2}) |> Nx.vectorize(x: 2, y: 2)
    revec = Nx.revectorize(t, [temp: :auto, x: 2], target_shape: {})

    assert_conforms(
      fn ->
        Nx.revectorize(revec, [new_vec: 2], target_shape: {1, 4}, target_names: [:x, :last])
      end,
      [],
      Nx.tensor([[[0, 1, 2, 3]], [[4, 5, 6, 7]]], type: :s32, names: [:new_vec, :x, :last])
      |> Nx.vectorize([:new_vec])
    )
  end
end

conformance_describe "reverse/2 examples", {Nx, :reverse, 2} do
  conformance_test "Nx.reverse(v)" do
    v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)

    assert_conforms(
      fn ->
        Nx.reverse(v)
      end,
      [],
      Nx.tensor([[[5, 4, 3], [2, 1, 0]]], type: :s32, names: [:x, nil, nil])
      |> Nx.vectorize([:x])
    )
  end

  conformance_test "Nx.reverse(v, axes: [1])" do
    v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)

    assert_conforms(
      fn ->
        Nx.reverse(v, axes: [1])
      end,
      [],
      Nx.tensor([[[2, 1, 0], [5, 4, 3]]], type: :s32, names: [:x, nil, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "select/3 examples", {Nx, :select, 3} do
  conformance_test "Nx.select(0, Nx.tensor([[1, 2]], names: [:x, :y]), Nx.tensor([[3], [4]], name..." do
    assert_conforms(
      fn ->
        Nx.select(
          0,
          Nx.tensor([[1, 2]], names: [:x, :y]),
          Nx.tensor([[3], [4]], names: [:x, :y])
        )
      end,
      [],
      Nx.tensor([[3, 3], [4, 4]], type: :s32, names: [:x, :y])
    )
  end

  conformance_test "Nx.select(Nx.tensor([0, 1, 0], names: [:x]), Nx.tensor([1, 2, 3], names: [:y]..." do
    assert_conforms(
      fn ->
        Nx.select(
          Nx.tensor([0, 1, 0], names: [:x]),
          Nx.tensor([1, 2, 3], names: [:y]),
          Nx.tensor([4, 5, 6], names: [:z])
        )
      end,
      [],
      Nx.tensor([4, 2, 6], type: :s32, names: [:x])
    )
  end

  conformance_test "Nx.select(Nx.greater(x, y), Nx.tensor([2, 4, 6], names: [:i]), Nx.tensor([1, ..." do
    x = Nx.tensor([2, 4, 6], names: [:x])
    y = Nx.tensor([3, 2, 1])

    assert_conforms(
      fn ->
        Nx.select(
          Nx.greater(x, y),
          Nx.tensor([2, 4, 6], names: [:i]),
          Nx.tensor([1, 3, 5], names: [:j])
        )
      end,
      [],
      Nx.tensor([1, 4, 6], type: :s32, names: [:x])
    )
  end

  conformance_test "Nx.select(Nx.greater(x, y), Nx.tensor(2), Nx.tensor([1, 3, 5, 7, 9], names: [..." do
    x = Nx.tensor([2, 4, 6, 8, 10], names: [:x])
    y = Nx.tensor([1, 6, 2, 11, 2], names: [:x])

    assert_conforms(
      fn ->
        Nx.select(Nx.greater(x, y), Nx.tensor(2), Nx.tensor([1, 3, 5, 7, 9], names: [:x]))
      end,
      [],
      Nx.tensor([2, 3, 2, 7, 2], type: :s32, names: [:x])
    )
  end

  @tag :u8
  conformance_test "Nx.select(Nx.tensor([0, 1, 2], type: :u8), Nx.tensor([0, 0, 0]), Nx.tensor([1..." do
    assert_conforms(
      fn ->
        Nx.select(
          Nx.tensor([0, 1, 2], type: :u8),
          Nx.tensor([0, 0, 0]),
          Nx.tensor([1, 1, 1])
        )
      end,
      [],
      Nx.tensor([1, 0, 0], type: :s32)
    )
  end

  conformance_test "Nx.select(Nx.tensor([0, 1, 0]), Nx.tensor([1, 1, 1]), Nx.tensor([2.0, 2.0, 2...." do
    assert_conforms(
      fn ->
        Nx.select(Nx.tensor([0, 1, 0]), Nx.tensor([1, 1, 1]), Nx.tensor([2.0, 2.0, 2.0]))
      end,
      [],
      Nx.tensor([2.0, 1.0, 2.0], type: :f32)
    )
  end

  conformance_test "Nx.select(pred, on_true, on_false)" do
    pred = Nx.tensor([[0, 1, 0], [1, 1, 0]]) |> Nx.vectorize(:x)
    on_true = 1
    on_false = Nx.tensor([2, 3]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.select(pred, on_true, on_false)
      end,
      [],
      Nx.tensor([[[2, 1, 2], [3, 1, 3]], [[1, 1, 2], [1, 1, 3]]],
        type: :s32,
        names: [:x, :y, nil]
      )
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "Nx.select(pred, on_true, on_false) (2)" do
    pred = 1
    on_true = Nx.tensor([1, 2, 3]) |> Nx.vectorize(:x)
    on_false = Nx.tensor([4, 5]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.select(pred, on_true, on_false)
      end,
      [],
      Nx.tensor([[1, 1], [2, 2], [3, 3]], type: :s32, names: [:x, :y])
      |> Nx.vectorize([:x, :y])
    )
  end

  conformance_test "Nx.select(pred, on_true, on_false) (3)" do
    pred = Nx.tensor([1, 0, 0]) |> Nx.vectorize(:x)
    on_true = Nx.tensor([[2]]) |> Nx.vectorize(:x) |> Nx.vectorize(:y)
    on_false = Nx.tensor([3, 4]) |> Nx.vectorize(:y)

    assert_conforms(
      fn ->
        Nx.select(pred, on_true, on_false)
      end,
      [],
      Nx.tensor([[2, 2], [3, 4], [3, 4]], type: :s32, names: [:x, :y])
      |> Nx.vectorize([:x, :y])
    )
  end
end

conformance_describe "split/3 examples", {Nx, :split, 3} do
  conformance_test "left of Nx.split(t, 2, axis: 0)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {left, __right} = Nx.split(t, 2, axis: 0)
        left
      end,
      [],
      Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], type: :s32)
    )
  end

  conformance_test "right of Nx.split(t, 2, axis: 0)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {__left, right} = Nx.split(t, 2, axis: 0)
        right
      end,
      [],
      Nx.tensor([[8, 9, 10, 11]], type: :s32)
    )
  end

  conformance_test "left of Nx.split(t, 2, axis: 1)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {left, __right} = Nx.split(t, 2, axis: 1)
        left
      end,
      [],
      Nx.tensor([[0, 1], [4, 5], [8, 9]], type: :s32)
    )
  end

  conformance_test "right of Nx.split(t, 2, axis: 1)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {__left, right} = Nx.split(t, 2, axis: 1)
        right
      end,
      [],
      Nx.tensor([[2, 3], [6, 7], [10, 11]], type: :s32)
    )
  end

  conformance_test "left of Nx.split(t, 0.5, axis: 0)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {left, __right} = Nx.split(t, 0.5, axis: 0)
        left
      end,
      [],
      Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], type: :s32)
    )
  end

  conformance_test "right of Nx.split(t, 0.5, axis: 0)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {__left, right} = Nx.split(t, 0.5, axis: 0)
        right
      end,
      [],
      Nx.tensor([[8, 9, 10, 11]], type: :s32)
    )
  end

  conformance_test "left of Nx.split(t, 0.75, axis: 1)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {left, __right} = Nx.split(t, 0.75, axis: 1)
        left
      end,
      [],
      Nx.tensor([[0, 1, 2], [4, 5, 6], [8, 9, 10]], type: :s32)
    )
  end

  conformance_test "right of Nx.split(t, 0.75, axis: 1)" do
    t = Nx.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    assert_conforms(
      fn ->
        {__left, right} = Nx.split(t, 0.75, axis: 1)
        right
      end,
      [],
      Nx.tensor([[3], [7], [11]], type: :s32)
    )
  end

  conformance_test "left of Nx.split(t, -1)" do
    t = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn ->
        {left, __right} = Nx.split(t, -1)
        left
      end,
      [],
      Nx.tensor([1, 2, 3], type: :s32)
    )
  end

  conformance_test "right of Nx.split(t, -1)" do
    t = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn ->
        {__left, right} = Nx.split(t, -1)
        right
      end,
      [],
      Nx.tensor([4], type: :s32)
    )
  end
end

conformance_describe "stack/2 examples", {Nx, :stack, 2} do
  conformance_test "Nx.stack([Nx.tensor([1, 2, 3]), Nx.tensor([4, 5, 6])])" do
    assert_conforms(
      fn ->
        Nx.stack([Nx.tensor([1, 2, 3]), Nx.tensor([4, 5, 6])])
      end,
      [],
      Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :s32)
    )
  end

  conformance_test "Nx.stack([t1, t2, t3], axis: -1)" do
    t1 = Nx.iota({2, 1, 4})
    t2 = Nx.iota({2, 1, 4})
    t3 = Nx.iota({2, 1, 4})

    assert_conforms(
      fn ->
        Nx.stack([t1, t2, t3], axis: -1)
      end,
      [],
      Nx.tensor(
        [
          [[[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]],
          [[[4, 4, 4], [5, 5, 5], [6, 6, 6], [7, 7, 7]]]
        ],
        type: :s32
      )
    )
  end

  conformance_test "Nx.stack({Nx.tensor([1, 2]), {Nx.tensor([3, 4]), Nx.tensor([5, 6])}})" do
    assert_conforms(
      fn ->
        Nx.stack({Nx.tensor([1, 2]), {Nx.tensor([3, 4]), Nx.tensor([5, 6])}})
      end,
      [],
      Nx.tensor([[1, 2], [3, 4], [5, 6]], type: :s32)
    )
  end
end

conformance_describe "tile/2 examples", {Nx, :tile, 2} do
  conformance_test "Nx.tile(a, [2])" do
    a = Nx.tensor([0, 1, 2])

    assert_conforms(
      fn ->
        Nx.tile(a, [2])
      end,
      [],
      Nx.tensor([0, 1, 2, 0, 1, 2], type: :s32)
    )
  end

  conformance_test "Nx.tile(a, [1, 2])" do
    a = Nx.tensor([0, 1, 2])

    assert_conforms(
      fn ->
        Nx.tile(a, [1, 2])
      end,
      [],
      Nx.tensor([[0, 1, 2, 0, 1, 2]], type: :s32)
    )
  end

  conformance_test "Nx.tile(a, [2, 2])" do
    a = Nx.tensor([0, 1, 2])

    assert_conforms(
      fn ->
        Nx.tile(a, [2, 2])
      end,
      [],
      Nx.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]], type: :s32)
    )
  end

  conformance_test "Nx.tile(a, [2, 1])" do
    a = Nx.tensor([0, 1, 2])

    assert_conforms(
      fn ->
        Nx.tile(a, [2, 1])
      end,
      [],
      Nx.tensor([[0, 1, 2], [0, 1, 2]], type: :s32)
    )
  end

  conformance_test "Nx.tile(a, [2, 1, 2])" do
    a = Nx.tensor([0, 1, 2])

    assert_conforms(
      fn ->
        Nx.tile(a, [2, 1, 2])
      end,
      [],
      Nx.tensor([[[0, 1, 2, 0, 1, 2]], [[0, 1, 2, 0, 1, 2]]], type: :s32)
    )
  end

  conformance_test "Nx.tile(b, [2])" do
    b = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn ->
        Nx.tile(b, [2])
      end,
      [],
      Nx.tensor([[1, 2, 1, 2], [3, 4, 3, 4]], type: :s32)
    )
  end

  conformance_test "Nx.tile(b, [2, 1])" do
    b = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn ->
        Nx.tile(b, [2, 1])
      end,
      [],
      Nx.tensor([[1, 2], [3, 4], [1, 2], [3, 4]], type: :s32)
    )
  end

  conformance_test "Nx.tile(b, [1, 2])" do
    b = Nx.tensor([[1, 2], [3, 4]])

    assert_conforms(
      fn ->
        Nx.tile(b, [1, 2])
      end,
      [],
      Nx.tensor([[1, 2, 1, 2], [3, 4, 3, 4]], type: :s32)
    )
  end

  conformance_test "Nx.tile(c, [4,1])" do
    c = Nx.tensor([1, 2, 3, 4])

    assert_conforms(
      fn ->
        Nx.tile(c, [4, 1])
      end,
      [],
      Nx.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], type: :s32)
    )
  end

  conformance_test "Nx.tile(t, [1, 3, 1])" do
    t = Nx.vectorize(Nx.tensor([[1, 2, 3], [4, 5, 6]]), :x)

    assert_conforms(
      fn ->
        Nx.tile(t, [1, 3, 1])
      end,
      [],
      Nx.tensor([[[[1, 2, 3], [1, 2, 3], [1, 2, 3]]], [[[4, 5, 6], [4, 5, 6], [4, 5, 6]]]],
        type: :s32,
        names: [:x, nil, nil, nil]
      )
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "transpose/2 examples", {Nx, :transpose, 2} do
  conformance_test "Nx.transpose(Nx.iota({2, 3, 4}, names: [:x, :y, :z]))" do
    assert_conforms(
      fn ->
        Nx.transpose(Nx.iota({2, 3, 4}, names: [:x, :y, :z]))
      end,
      [],
      Nx.tensor(
        [
          [[0, 12], [4, 16], [8, 20]],
          [[1, 13], [5, 17], [9, 21]],
          [[2, 14], [6, 18], [10, 22]],
          [[3, 15], [7, 19], [11, 23]]
        ],
        type: :s32,
        names: [:z, :y, :x]
      )
    )
  end

  conformance_test "Nx.transpose(Nx.iota({2, 3, 4}, names: [:batch, :x, :y]), axes: [2, 1, :batch])" do
    assert_conforms(
      fn ->
        Nx.transpose(Nx.iota({2, 3, 4}, names: [:batch, :x, :y]), axes: [2, 1, :batch])
      end,
      [],
      Nx.tensor(
        [
          [[0, 12], [4, 16], [8, 20]],
          [[1, 13], [5, 17], [9, 21]],
          [[2, 14], [6, 18], [10, 22]],
          [[3, 15], [7, 19], [11, 23]]
        ],
        type: :s32,
        names: [:y, :x, :batch]
      )
    )
  end

  conformance_test "Nx.transpose(v)" do
    v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)

    assert_conforms(
      fn ->
        Nx.transpose(v)
      end,
      [],
      Nx.tensor([[[0, 3], [1, 4], [2, 5]]], type: :s32, names: [:x, nil, nil])
      |> Nx.vectorize([:x])
    )
  end

  conformance_test "Nx.transpose(v, axes: [1, 0])" do
    v = Nx.vectorize(Nx.iota({1, 2, 3}), :x)

    assert_conforms(
      fn ->
        Nx.transpose(v, axes: [1, 0])
      end,
      [],
      Nx.tensor([[[0, 3], [1, 4], [2, 5]]], type: :s32, names: [:x, nil, nil])
      |> Nx.vectorize([:x])
    )
  end
end

conformance_describe "tri/3 examples", {Nx, :tri, 3} do
  @tag :u8
  conformance_test "Nx.tri(num_rows, num_cols)" do
    tensor = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    {num_rows, num_cols} = Nx.shape(tensor)

    assert_conforms(
      fn ->
        Nx.tri(num_rows, num_cols)
      end,
      [],
      Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], type: :u8)
    )
  end

  @tag :u8
  conformance_test "Nx.tri(num_rows, num_cols, k: 1)" do
    tensor = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    {num_rows, num_cols} = Nx.shape(tensor)

    assert_conforms(
      fn ->
        Nx.tri(num_rows, num_cols, k: 1)
      end,
      [],
      Nx.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1]], type: :u8)
    )
  end
end

conformance_describe "tril/2 examples", {Nx, :tril, 2} do
  conformance_test "Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))" do
    assert_conforms(
      fn ->
        Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
      end,
      [],
      Nx.tensor([[1, 0, 0], [4, 5, 0], [7, 8, 9]], type: :s32)
    )
  end

  conformance_test "Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)" do
    assert_conforms(
      fn ->
        Nx.tril(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)
      end,
      [],
      Nx.tensor([[1, 2, 0], [4, 5, 6], [7, 8, 9]], type: :s32)
    )
  end

  conformance_test "Nx.tril(Nx.iota({2, 3, 4}))" do
    assert_conforms(
      fn ->
        Nx.tril(Nx.iota({2, 3, 4}))
      end,
      [],
      Nx.tensor(
        [
          [[0, 0, 0, 0], [4, 5, 0, 0], [8, 9, 10, 0]],
          [[12, 0, 0, 0], [16, 17, 0, 0], [20, 21, 22, 0]]
        ],
        type: :s32
      )
    )
  end
end

conformance_describe "triu/2 examples", {Nx, :triu, 2} do
  conformance_test "Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))" do
    assert_conforms(
      fn ->
        Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
      end,
      [],
      Nx.tensor([[1, 2, 3], [0, 5, 6], [0, 0, 9]], type: :s32)
    )
  end

  conformance_test "Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)" do
    assert_conforms(
      fn ->
        Nx.triu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), k: 1)
      end,
      [],
      Nx.tensor([[0, 2, 3], [0, 0, 6], [0, 0, 0]], type: :s32)
    )
  end

  conformance_test "Nx.triu(Nx.iota({2, 3, 4}))" do
    assert_conforms(
      fn ->
        Nx.triu(Nx.iota({2, 3, 4}))
      end,
      [],
      Nx.tensor(
        [
          [[0, 1, 2, 3], [0, 5, 6, 7], [0, 0, 10, 11]],
          [[12, 13, 14, 15], [0, 17, 18, 19], [0, 0, 22, 23]]
        ],
        type: :s32
      )
    )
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
