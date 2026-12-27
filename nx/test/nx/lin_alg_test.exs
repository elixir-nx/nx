defmodule Nx.LinAlgTest do
  use ExUnit.Case, async: true

  import Nx.Testing
  import Nx, only: :sigils

  doctest Nx.LinAlg

  describe "norm/2" do
    test "raises for rank 3 or greater tensors" do
      t = Nx.iota({2, 2, 2})

      assert_raise(
        ArgumentError,
        "expected 1-D or 2-D tensor, got tensor with shape {2, 2, 2}",
        fn ->
          Nx.LinAlg.norm(t)
        end
      )
    end

    test "raises for unknown :ord value" do
      t = Nx.iota({2, 2})

      assert_raise(ArgumentError, "unknown ord :blep", fn ->
        Nx.LinAlg.norm(t, ord: :blep)
      end)
    end

    test "raises for invalid :ord integer value" do
      t = Nx.iota({2, 2})

      assert_raise(ArgumentError, "invalid :ord for 2-D tensor, got: -3", fn ->
        Nx.LinAlg.norm(t, ord: -3)
      end)
    end

    test "correctly support axes option" do
      t =
        Nx.tensor([
          [-1.0, -1.0],
          [0.0, 0.0],
          [1.0, 1.0]
        ])

      result = Nx.tensor([1.4142135381698608, 0.0, 1.4142135381698608])
      assert Nx.LinAlg.norm(t, axes: [1]) == result
      assert Nx.LinAlg.norm(t, axes: [1], keep_axes: true) == Nx.reshape(result, {3, 1})
    end
  end

  describe "qr" do
    test "skips the reflection when the tail norm is at or below eps" do
      a = Nx.tensor([[0.0], [0.125]])

      {q, _r} = Nx.LinAlg.qr(a, eps: 0.125)
      assert_equal(q, Nx.tensor([[1.0], [0.0]]))

      {q, r} = Nx.LinAlg.qr(a, eps: 0.0625)
      assert_all_close(Nx.dot(q, r), a)
    end

    test "keeps the reflector finite for a nearly triangular f16 matrix" do
      a = Nx.tensor([[1.0, 0.0], [0.001, 1.0]], type: :f16)
      {q, r} = Nx.LinAlg.qr(a)
      assert_all_close(Nx.dot(q, r), a, atol: 1.0e-4)
      assert_all_close(r[1][0], 0, atol: 1.0e-4)
    end

    test "keeps the reflector finite for a nearly triangular f16 matrix with a negative pivot" do
      a = Nx.tensor([[-1.0, 0.0], [0.001, 1.0]], type: :f16)
      {q, r} = Nx.LinAlg.qr(a)
      assert_all_close(Nx.dot(q, r), a, atol: 1.0e-4)
      assert_all_close(r[1][0], 0, atol: 1.0e-4)
    end

    test "factors a square matrix" do
      t = Nx.tensor([[2, -2, 18], [2, 1, 0], [1, 2, 0]])
      assert {q, %{type: output_type} = r} = Nx.LinAlg.qr(t)
      assert t |> Nx.round() |> Nx.as_type(output_type) == q |> Nx.dot(r) |> Nx.round()

      expected_q =
        Nx.tensor([
          [2 / 3, 2 / 3, 1 / 3],
          [2 / 3, -1 / 3, -2 / 3],
          [1 / 3, -2 / 3, 2 / 3]
        ])

      assert_all_close(q, expected_q, atol: 1.0e-7)

      expected_r =
        Nx.tensor([
          [3.0, 0.0, 12.0],
          [0.0, -3.0, 12.0],
          [0.0, 0.0, 6.0]
        ])

      assert_all_close(r, expected_r, atol: 1.0e-6)

      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-6)
    end

    test "factors tall matrix" do
      t = Nx.tensor([[1.0, -1.0, 4.0], [1.0, 4.0, -2.0], [1.0, 4.0, 2.0], [1.0, -1.0, 0.0]])

      # Reduced mode
      {q, r} = Nx.LinAlg.qr(t, mode: :reduced)

      expected_q =
        Nx.tensor([
          [0.5, -0.5, 0.5],
          [0.5, 0.5, -0.5],
          [0.5, 0.5, 0.5],
          [0.5, -0.5, -0.5]
        ])

      assert_all_close(q, expected_q, atol: 1.0e-7)

      expected_r =
        Nx.tensor([
          [2.0, 3.0, 2.0],
          [0.0, 5.0, -2.0],
          [0.0, 0.0, 4.0]
        ])

      assert_all_close(r, expected_r, atol: 1.0e-7)

      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-7)

      # Complete mode
      {q, r} = Nx.LinAlg.qr(t, mode: :complete)

      expected_q =
        Nx.tensor([
          [0.5, -0.5, 0.5, -0.5],
          [0.5, 0.5, -0.5, -0.5],
          [0.5, 0.5, 0.5, 0.5],
          [0.5, -0.5, -0.5, 0.5]
        ])

      assert_all_close(q, expected_q, atol: 1.0e-7)

      expected_r =
        Nx.tensor([
          [2.0, 3.0, 2.0],
          [0.0, 5.0, -2.0],
          [0.0, 0.0, 4.0],
          [0.0, 0.0, 0.0]
        ])

      assert_all_close(r, expected_r, atol: 1.0e-7)

      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-7)
    end

    test "factors wide matrix" do
      t =
        Nx.tensor([
          [1.0, 1.0, 1.0, 1.0],
          [-1.0, 4.0, 4.0, -1.0],
          [4.0, -2.0, 2.0, 0.0]
        ])

      # Reduced mode
      {q, r} = Nx.LinAlg.qr(t, mode: :reduced)

      expected_q =
        Nx.tensor([
          [0.23570226, 0.42637839, -0.87329601],
          [-0.23570226, 0.89686489, 0.37426972],
          [0.94280904, 0.11762162, 0.31189143]
        ])

      assert_all_close(q, expected_q, atol: 1.0e-7)

      expected_r =
        Nx.tensor([
          [4.24264069, -2.59272486, 1.1785113, 0.47140452],
          [0.0, 3.77859468, 4.24908118, -0.4704865],
          [0.0, 0.0, 1.24756572, -1.24756572]
        ])

      assert_all_close(r, expected_r, atol: 1.0e-6)
      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-6)

      # Complete mode
      {q, r} = Nx.LinAlg.qr(t, mode: :complete)

      assert_all_close(q, expected_q, atol: 1.0e-7)
      assert_all_close(r, expected_r, atol: 1.0e-6)
    end
  end

  describe "eigh" do
    test "computes eigenvalues and eigenvectors" do
      t =
        Nx.tensor([
          [5, -1, 0, 1, 2],
          [-1, 5, 0, 5, 3],
          [0, 0, 4, 7, 2],
          [1, 5, 7, 0, 9],
          [2, 3, 2, 9, 2]
        ])

      assert {eigenvals, eigenvecs} = Nx.LinAlg.eigh(t)

      # Eigenvalues
      assert_all_close(eigenvals, Nx.tensor([16.394, -9.738, 5.901, 4.334, -0.892]),
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      # Eigenvectors
      assert_all_close(
        eigenvecs,
        Nx.tensor([
          [0.112, 0.004, 0.828, -0.440, -0.328],
          [0.395, -0.163, -0.533, -0.534, -0.497],
          [0.427, -0.326, 0.137, 0.700, -0.452],
          [0.603, 0.783, 0.008, 0.079, 0.130],
          [0.534, -0.504, 0.103, -0.160, 0.651]
        ]),
        atol: 1.0e-3,
        rtol: 1.0e-3
      )
    end
  end

  describe "svd" do
    test "keeps singular values below the default cutoff with eps: 0" do
      a = Nx.tensor([[1.0, 0], [0, 1.0e-8]])
      {u, s, vt} = Nx.LinAlg.svd(a, full_matrices?: false, eps: 0)

      assert_all_close(Nx.divide(s[1], 1.0e-8), Nx.tensor(1.0))
      assert_all_close(Nx.dot(Nx.transpose(u), u), Nx.eye(2))
      assert_all_close(Nx.dot(vt, Nx.transpose(vt)), Nx.eye(2))

      {_, rounded, _} = Nx.LinAlg.svd(a, full_matrices?: false)
      assert_equal(rounded[1], Nx.tensor(0.0))
    end

    test "resolves small singular directions in a batch containing a zero matrix" do
      for type <- [:f32, :f64] do
        eps = Nx.to_number(Nx.Constants.epsilon(type))
        # The last two rows are orthogonal, with lengths 5 eps and 2.5 eps.
        a = Nx.tensor([[1, 0, 0], [0, 3 * eps, 4 * eps], [0, -2 * eps, 1.5 * eps]], type: type)
        batch = Nx.stack([a, Nx.broadcast(Nx.tensor(0, type: type), {3, 3})])

        {u, s, vt} =
          Nx.LinAlg.svd(batch, full_matrices?: false, eps: 0)

        assert_all_close(Nx.divide(s[0][1..2], eps), Nx.tensor([5.0, 2.5], type: type))
        assert_equal(s[1], Nx.broadcast(Nx.tensor(0, type: type), {3}))

        for i <- [0, 1] do
          assert_all_close(Nx.dot(Nx.transpose(u[i]), u[i]), Nx.eye(3, type: type))
          assert_all_close(Nx.dot(vt[i], Nx.transpose(vt[i])), Nx.eye(3, type: type))
          restored = Nx.dot(Nx.multiply(u[i], s[i]), vt[i])
          tail = Nx.slice(restored, [1, 1], [2, 2])
          expected = Nx.slice(batch[i], [1, 1], [2, 2])
          assert_all_close(Nx.divide(tail, eps), Nx.divide(expected, eps))
        end
      end
    end

    test "preserves coupled directions near the Gram precision limit" do
      for type <- [:f32, :f64], {factor, coupling} <- [{0.8, 1.0}, {1.2, 0.4}] do
        t = factor * :math.sqrt(Nx.to_number(Nx.Constants.epsilon(type)))
        a = Nx.tensor([[1, 0, 0], [0, t, coupling * t], [0, 0, t]], type: type)
        {u, s, vt} = Nx.LinAlg.svd(a, full_matrices?: false, eps: 0)
        tail = Nx.slice(Nx.dot(Nx.multiply(u, s), vt), [1, 1], [2, 2])
        assert_all_close(Nx.divide(tail, t), Nx.tensor([[1, coupling], [0, 1]], type: type))
      end
    end

    test "resolves small singular values of a rotated matrix" do
      key = Nx.Random.key(1)
      {x, key} = Nx.Random.normal(key, shape: {8, 4}, type: :f64)
      {y, _key} = Nx.Random.normal(key, shape: {4, 4}, type: :f64)
      {u0, _} = Nx.LinAlg.qr(x)
      {v0, _} = Nx.LinAlg.qr(y)
      expected = Nx.tensor([1.0, 0.5, 3.0e-9, 1.0e-9], type: :f64)
      a = Nx.dot(Nx.multiply(u0, expected), Nx.transpose(v0))

      for opts <- [[], [eps: 0]] do
        {u, s, vt} = Nx.LinAlg.svd(a, [full_matrices?: false] ++ opts)

        assert_all_close(Nx.divide(s, expected), Nx.broadcast(1.0, {4}), atol: 1.0e-6)
        assert_all_close(Nx.dot(Nx.multiply(u, s), vt), a, atol: 1.0e-14, rtol: 0)
      end
    end

    test "rounds singular values at or below a relative :eps" do
      a = Nx.tensor([[1.0, 0], [0, 1.0e-3]])

      # The cutoff is max(m, n) * eps * s_max = 2 * eps.
      {u, s, _vt} = Nx.LinAlg.svd(a, full_matrices?: false, eps: 1.0e-3)
      assert_equal(s[1], Nx.tensor(0.0))
      assert_equal(u[[.., 1]], Nx.tensor([0.0, 0.0]))

      {_u, s, _vt} = Nx.LinAlg.svd(a, full_matrices?: false, eps: 1.0e-4)
      assert_all_close(s, Nx.tensor([1.0, 1.0e-3]))
    end

    test "raises on an invalid :eps" do
      a = Nx.tensor([[1.0, 0], [0, 1.0]])

      for eps <- [-1.0, Nx.tensor(0.0)] do
        assert_raise ArgumentError, ~r/expected :eps to be a non-negative number/, fn ->
          Nx.LinAlg.svd(a, full_matrices?: false, eps: eps)
        end
      end
    end

    test "finds the singular values of tall matrices" do
      t = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])

      assert {%{type: output_type} = u, %{type: output_type} = s, %{type: output_type} = v} =
               Nx.LinAlg.svd(t, max_iter: 1000)

      s_matrix = 0 |> Nx.broadcast({4, 3}) |> Nx.put_diagonal(s)

      assert_all_close(t, u |> Nx.dot(s_matrix) |> Nx.dot(v), atol: 1.0e-2, rtol: 1.0e-2)

      # Only the first `rank` columns of U are uniquely determined
      # (columns corresponding to zero singular values span the null space)
      assert_all_close(
        Nx.slice(u, [0, 0], [4, 2]),
        Nx.tensor([
          [0.141, -0.825],
          [0.344, -0.426],
          [0.547, -0.028],
          [0.75, 0.371]
        ]),
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      assert_all_close(Nx.tensor([25.462, 1.291, 0.0]), s, atol: 1.0e-3, rtol: 1.0e-3)

      assert_all_close(
        Nx.tensor([
          [0.504, 0.575, 0.644],
          [0.761, 0.057, -0.647],
          [-0.408, 0.816, -0.408]
        ]),
        v,
        atol: 1.0e-3,
        rtol: 1.0e-3
      )
    end

    test "finds the singular values triangular matrices" do
      t = Nx.tensor([[1.0, 2.0, 3.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]])

      assert {%{type: output_type} = u, %{type: output_type} = s, %{type: output_type} = v} =
               Nx.LinAlg.svd(t)

      # turn s into a {4, 3} tensor
      s_matrix =
        0
        |> Nx.broadcast({3, 3})
        |> Nx.put_diagonal(s)

      assert_all_close(t, u |> Nx.dot(s_matrix) |> Nx.dot(v) |> Nx.abs(),
        atol: 1.0e-1,
        rtol: 1.0e-1
      )

      assert_all_close(
        u,
        Nx.tensor([
          [0.335, 0.408, 0.849],
          [0.036, 0.895, -0.445],
          [0.941, -0.18, -0.286]
        ]),
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      # The expected value is ~ [9, 5, 1] since the eigenvalues of
      # a triangular matrix are the diagonal elements. Close enough!
      assert_all_close(Nx.tensor([9.52, 4.433, 0.853]), s, atol: 1.0e-3, rtol: 1.0e-3)

      assert_all_close(
        Nx.tensor([
          [0.035, 0.0856, 0.996],
          [0.092, 0.992, -0.089],
          [0.995, -0.094, -0.027]
        ]),
        v,
        atol: 1.0e-3,
        rtol: 1.0e-3
      )
    end

    test "works with f16" do
      x = Nx.tensor([[0, 0], [0, 0]], type: :f16)
      assert Nx.LinAlg.svd(x) == {Nx.eye(2, type: :f16), ~VEC"0.0 0.0"f16, Nx.eye(2, type: :f16)}

      x = Nx.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], type: :f16)
      assert {u, s, vt} = Nx.LinAlg.svd(x)
      assert u.type == {:f, 16}
      assert s.type == {:f, 16}
      assert vt.type == {:f, 16}
    end

    test "works with f64" do
      x = Nx.tensor([[0, 0], [0, 0]], type: :f64)
      assert Nx.LinAlg.svd(x) == {Nx.eye(2, type: :f64), ~VEC"0.0 0.0"f64, Nx.eye(2, type: :f64)}

      x = Nx.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], type: :f64)
      assert {u, s, vt} = Nx.LinAlg.svd(x)
      assert u.type == {:f, 64}
      assert s.type == {:f, 64}
      assert vt.type == {:f, 64}
    end
  end

  describe "pinv" do
    test "supports multiple batch dimensions for the all-zeros branch" do
      zeros = Nx.broadcast(0.0, {3, 2, 1, 2})
      assert Nx.shape(Nx.LinAlg.pinv(zeros)) == {3, 2, 2, 1}
      assert Nx.to_flat_list(Nx.LinAlg.pinv(zeros)) |> Enum.all?(&(&1 == 0.0))
    end

    test "uses a cutoff relative to the largest singular value with eps: nil" do
      eps = Nx.to_number(Nx.Constants.epsilon(:f32))
      a = Nx.tensor([[1.0e-11, 0], [0, 1.0e-11 * eps]])
      assert_all_close(Nx.LinAlg.pinv(a, eps: nil), Nx.tensor([[1.0e11, 0], [0, 0]]))

      batch = Nx.stack([Nx.tensor([[1.0, 0], [0, 0.5]]), Nx.tensor([[1.0, 0], [0, eps]])])
      expected = Nx.tensor([[[1.0, 0], [0, 2]], [[1.0, 0], [0, 0]]])
      assert_all_close(Nx.LinAlg.pinv(batch, eps: nil), expected)
    end

    test "discards zero singular values when eps underflows the type" do
      a = Nx.tensor([[1, 1], [1, 1]], type: :f16)
      assert_all_close(Nx.LinAlg.pinv(a, eps: 1.0e-15), Nx.broadcast(0.25, {2, 2}), atol: 1.0e-2)
    end

    test "has a finite gradient at the identity" do
      grad = Nx.Defn.grad(Nx.eye(2), fn a -> a |> Nx.LinAlg.pinv() |> Nx.sum() end)
      assert_all_close(grad, Nx.broadcast(-1.0, {2, 2}))
    end

    test "differentiates matrices with repeated singular values" do
      for {m, n} <- [{4, 4}, {5, 4}, {4, 5}],
          {values, eps} <- [
            {[2.0, 2.0, 1.0, 1.0], nil},
            {[1.0, 1.0, 1.0, 1.0], 1.0e-10},
            # Repeated values on both sides of the cutoff
            {[3.0, 3.0, 0.4, 0.4], 0.7}
          ] do
        a = matrix_with_singular_values(m, n, values)
        fun = fn a -> a |> Nx.LinAlg.pinv(eps: eps) |> Nx.sin() end
        assert Nx.Testing.check_grads(fun, [a]) == :ok
      end
    end

    test "differentiates matrices of constant deficient rank" do
      left = matrix_with_singular_values(4, 2, [1.0, 1.0])
      right = matrix_with_singular_values(2, 3, [2.0, 2.0])
      fun = fn left, right -> left |> Nx.dot(right) |> Nx.LinAlg.pinv() |> Nx.sin() end
      assert Nx.Testing.check_grads(fun, [left, right]) == :ok
    end

    test "differentiates twice" do
      second = fn a ->
        Nx.Defn.grad(a, fn a ->
          a |> Nx.Defn.grad(fn a -> a |> Nx.LinAlg.pinv() |> Nx.sum() end) |> Nx.sum()
        end)
      end

      # The singular values are equal, but their computed values can differ by one ulp
      expected = Nx.tensor([[0.576, 0.192], [0.192, 0.064]])
      assert_all_close(second.(Nx.tensor([[1.0, 2.0], [2.0, -1.0]])), expected, atol: 1.0e-5)
      assert_all_close(second.(Nx.eye(2)), Nx.broadcast(4.0, {2, 2}))

      for {m, n} <- [{4, 3}, {3, 4}],
          {values, eps} <- [
            {[2.0, 2.0, 1.0], nil},
            # Deficient rank
            {[2.0, 2.0], 0.5},
            {[2.0], 0.5},
            # Discards a nonzero singular value
            {[3.0, 2.0, 0.4], 0.7}
          ] do
        fun = fn a -> a |> Nx.LinAlg.pinv(eps: eps) |> Nx.sin() |> Nx.sum() end
        a = matrix_with_singular_values(m, n, values)
        assert Nx.Testing.check_grads(&Nx.Defn.grad(&1, fun), [a]) == :ok
      end
    end

    test "differentiates each matrix of a batch" do
      a =
        Nx.stack([
          matrix_with_singular_values(3, 2, [1.0, 1.0]),
          matrix_with_singular_values(3, 2, [3.0, 0.5])
        ])

      grad = fn a, eps ->
        Nx.Defn.grad(a, fn a -> a |> Nx.LinAlg.pinv(eps: eps) |> Nx.sin() |> Nx.sum() end)
      end

      expected = Nx.stack([grad.(a[0], 0.7), grad.(a[1], 0.7)])
      assert_all_close(grad.(a, 0.7), expected)
      assert_all_close(grad.(Nx.vectorize(a, :x), 0.7), Nx.vectorize(expected, :x))

      # a lacks the vectorized axis of eps, so its gradient is the sum over that axis
      eps = Nx.vectorize(Nx.tensor([0.1, 0.7], type: :f64), :eps)
      assert_all_close(grad.(a[1], eps), Nx.add(grad.(a[1], 0.1), grad.(a[1], 0.7)))
    end

    defp matrix_with_singular_values(m, n, values) do
      k = length(values)

      {u, _} =
        {m, k} |> Nx.iota(type: :f64) |> Nx.add(1) |> Nx.pow(2) |> Nx.sin() |> Nx.LinAlg.qr()

      {v, _} =
        {n, k} |> Nx.iota(type: :f64) |> Nx.add(1) |> Nx.pow(2) |> Nx.cos() |> Nx.LinAlg.qr()

      u |> Nx.multiply(Nx.tensor(values, type: :f64)) |> Nx.dot(Nx.transpose(v))
    end
  end

  describe "least_squares" do
    test "differentiates A with repeated singular values" do
      loss = fn a -> a |> Nx.LinAlg.least_squares(Nx.tensor([1.0, 2.0])) |> Nx.sum() end
      assert_all_close(Nx.Defn.grad(Nx.eye(2), loss), Nx.tensor([[-1.0, -2.0], [-1.0, -2.0]]))
    end

    test "uses the dimensions and precision of the matrix for the default cutoff" do
      for type <- [:f32, :f64] do
        eps = Nx.to_number(Nx.Constants.epsilon(type))
        a = Nx.tensor([[1, 0], [0, 3 * eps]], type: type)
        b = Nx.tensor([1, 3 * eps], type: type)
        assert_all_close(Nx.LinAlg.least_squares(a, b), Nx.tensor([1, 1], type: type))

        tall = Nx.stack([a[0], a[1], Nx.tensor([0, 0], type: type)])
        rhs = Nx.tensor([1, 3 * eps, 0], type: type)
        assert_all_close(Nx.LinAlg.least_squares(tall, rhs), Nx.tensor([1, 0], type: type))
      end
    end

    test "preserves the absolute cutoff when eps is given" do
      scale = :math.pow(2, -51)
      a = Nx.multiply(Nx.eye(2), scale)
      b = Nx.multiply(Nx.tensor([1.0, 2]), scale)
      assert_equal(Nx.LinAlg.least_squares(a, b, eps: 1.0e-15), Nx.tensor([0.0, 0]))

      a = Nx.tensor([[1.0, 0], [0, 0.5]])
      b = Nx.tensor([1.0, 0.5])
      assert_all_close(Nx.LinAlg.least_squares(a, b, eps: 0.5), Nx.tensor([1.0, 1]))
    end

    test "treats a nil eps as the default" do
      a = Nx.tensor([[1.0, 1], [2, 2]])
      b = Nx.tensor([1.0, 2])
      assert_equal(Nx.LinAlg.least_squares(a, b, eps: nil), Nx.LinAlg.least_squares(a, b))
    end

    test "accepts a tensor eps" do
      a = Nx.tensor([[1.0, 0.2], [0.1, 0.3]])
      b = Nx.tensor([1.0, 2.0])
      fun = fn a, b, eps -> Nx.LinAlg.least_squares(a, b, eps: eps) end

      for eps <- [0.1, 0.5] do
        assert_equal(Nx.Defn.jit_apply(fun, [a, b, eps]), fun.(a, b, eps))
      end

      eps = Nx.vectorize(Nx.tensor([0.1, 0.5]), :eps)
      expected = Nx.stack([fun.(a, b, 0.1), fun.(a, b, 0.5)])
      assert_equal(fun.(a, b, eps), Nx.vectorize(expected, :eps))

      a = Nx.vectorize(Nx.tensor([[[1.0, 0], [0, 1]], [[2, 0], [0, 2]]]), :x)
      b = Nx.vectorize(Nx.tensor([[1.0, 1], [2, 2], [4, 4]]), :y)
      assert_equal(fun.(a, b, Nx.tensor(0.1)), Nx.LinAlg.least_squares(a, b, eps: 0.1))
    end

    test "discards zero singular values with eps: 0" do
      a = Nx.tensor([[1.0, 1], [1, 1]])

      assert_all_close(
        Nx.LinAlg.least_squares(a, Nx.tensor([1, 1]), eps: 0),
        Nx.tensor([0.5, 0.5])
      )
    end

    test "uses an absolute default for low-precision types" do
      b = Nx.tensor([1, 1])

      for type <- [:f16, :bf16] do
        a = Nx.tensor([[1, 1], [1, 1]], type: type)
        assert_all_close(Nx.LinAlg.least_squares(a, b), Nx.tensor([0.5, 0.5]), atol: 1.0e-2)
      end

      a = Nx.multiply(Nx.eye(2, type: :bf16), 1.0e-16)
      assert_equal(Nx.LinAlg.least_squares(a, b), Nx.tensor([0.0, 0.0]))
    end

    test "does not overflow when the solution fits the type" do
      a = Nx.tensor([[0.01], [0.01]], type: :f16)
      b = Nx.tensor([500, -499], type: :f16)
      assert_all_close(Nx.LinAlg.least_squares(a, b), Nx.tensor([50.0]), atol: 0.1)

      a = Nx.tensor([[100, 0], [0, 1]], type: :f16)
      b = Nx.tensor([100, 10000], type: :f16)
      assert_all_close(Nx.LinAlg.least_squares(a, b), Nx.tensor([1, 10000]), rtol: 1.0e-2)
    end

    test "differentiates the solution with an explicit eps" do
      # The second singular value is about 0.27.
      a = Nx.tensor([[1.0, 0.2], [0.1, 0.3]], type: :f64)
      b = Nx.tensor([1.0, 2.0], type: :f64)
      fun = fn a, b -> a |> Nx.LinAlg.least_squares(b, eps: 0.5) |> Nx.sin() |> Nx.sum() end
      assert Nx.Testing.check_grads(fun, [a, b]) == :ok
    end

    test "chooses the minimum-norm solution independently for each vectorized matrix" do
      scale = :math.pow(2, -51)
      a = Nx.tensor([[1.0, 1], [2, 2]])

      matrices =
        Nx.stack([Nx.eye(2), Nx.multiply(a, scale), Nx.multiply(a, 0)]) |> Nx.vectorize(:i)

      b = Nx.tensor([1.0, 2])
      rhs = Nx.stack([b, Nx.multiply(b, scale), b]) |> Nx.vectorize(:i)
      x = Nx.LinAlg.least_squares(matrices, rhs)
      assert_all_close(x, Nx.tensor([[1.0, 2], [0.5, 0.5], [0, 0]]) |> Nx.vectorize(:i))
    end

    test "factorizes A once per matrix when only b is vectorized" do
      a = Nx.iota({6, 3}, type: :f32) |> Nx.sin()
      b = Nx.iota({4, 6}, type: :f32) |> Nx.cos() |> Nx.vectorize(:j)

      expr = Nx.Defn.debug_expr(&Nx.LinAlg.least_squares/2).(a, b)
      %Nx.Tensor{data: %Nx.Defn.Expr{op: op, args: args}} = expr
      assert op == :block
      [_, [a_arg, b_arg] | _] = args
      assert a_arg.shape == {6, 3}
      assert b_arg.shape == {4, 6}

      x = Nx.LinAlg.least_squares(a, b)
      expected = for j <- 0..3, do: Nx.LinAlg.least_squares(a, Nx.devectorize(b)[j])
      assert_all_close(x, Nx.stack(expected) |> Nx.vectorize(:j))
    end

    test "passes the axes of A first to the block when b has them last" do
      a = Nx.iota({2, 6, 3}, type: :f32) |> Nx.sin() |> Nx.vectorize(:i)
      b = Nx.iota({4, 2, 6}, type: :f32) |> Nx.cos() |> Nx.vectorize([:j, :i])

      expr = Nx.Defn.debug_expr(&Nx.LinAlg.least_squares/2).(a, b)
      %Nx.Tensor{data: %Nx.Defn.Expr{op: :block, args: [_, [a_arg, b_arg] | _]}} = expr
      assert a_arg.shape == {2, 6, 3}
      assert b_arg.shape == {2, 4, 6}

      expected =
        for i <- 0..1 do
          Nx.stack(
            for j <- 0..3 do
              Nx.LinAlg.least_squares(Nx.devectorize(a)[i], Nx.devectorize(b)[j][i])
            end
          )
        end

      assert_all_close(
        Nx.LinAlg.least_squares(a, b),
        Nx.stack(expected) |> Nx.vectorize([:i, :j])
      )
    end

    test "differentiates A and b with different vectorized axes" do
      a =
        Nx.tensor(
          [
            [[2.0, -1.0, 0.5], [0.3, 1.2, -0.7], [1.0, 0.0, 2.0], [-0.5, 0.8, 0.1]],
            [[1.0, 0.5, 0.0], [0.2, -1.0, 0.4], [0.0, 0.3, 1.5], [0.7, 0.1, -0.2]]
          ],
          type: :f64
        )
        |> Nx.vectorize(:i)

      b = Nx.tensor([[1.0, -2.0, 0.5, 3.0], [0.5, 1.0, -1.0, 2.0]], type: :f64)
      b = Nx.vectorize(b, :j)
      fun = fn a, b -> a |> Nx.LinAlg.least_squares(b) |> Nx.sin() |> Nx.sum() end
      assert Nx.Testing.check_grads(fun, [a, b]) == :ok
    end

    test "differentiates A broadcast from a vectorized axis of size 1" do
      a = Nx.tensor([[[2.0, -1.0], [0.3, 1.2], [1.0, 0.0]]], type: :f64) |> Nx.vectorize(:i)
      b = Nx.tensor([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0]], type: :f64) |> Nx.vectorize(:i)
      loss = fn {a, b} -> a |> Nx.LinAlg.least_squares(b) |> Nx.sin() |> Nx.sum() end
      {da, db} = Nx.Defn.grad({a, b}, loss)

      matrix = Nx.devectorize(a)[0]
      grads = for j <- 0..1, do: Nx.Defn.grad({matrix, Nx.devectorize(b)[j]}, loss)
      expected = grads |> Enum.map(&elem(&1, 0)) |> Enum.reduce(&Nx.add/2)
      assert_all_close(Nx.devectorize(da)[0], expected)
      assert_all_close(db, grads |> Enum.map(&elem(&1, 1)) |> Nx.stack() |> Nx.vectorize(:i))
    end

    test "differentiates the gradient of a batch per matrix" do
      a = Nx.tensor([[[2, 1], [0, 1], [1, 0]], [[1, 2], [2, 5], [3, 6]]], type: :f64)
      b = Nx.tensor([1.0, 2.0, 3.5], type: :f64)

      second = fn a ->
        Nx.Defn.grad(a, fn a ->
          a
          |> Nx.Defn.grad(fn a -> a |> Nx.LinAlg.least_squares(b) |> Nx.sin() |> Nx.sum() end)
          |> Nx.pow(2)
          |> Nx.sum()
        end)
      end

      batch = second.(Nx.vectorize(a, :x))
      assert batch.vectorized_axes == [x: 2]

      assert_all_close(
        Nx.devectorize(batch, keep_names: false),
        Nx.stack([second.(a[0]), second.(a[1])]),
        atol: 1.0e-12
      )
    end

    test "differentiates A when a broadcast axis comes before one it owns" do
      a =
        Nx.tensor([[[2.0, -1.0], [0.3, 1.2], [1.0, 0.0]], [[1.0, 0.5], [0.2, -1.0], [0.0, 0.3]]])

      b = Nx.iota({3, 2, 3}, type: :f32) |> Nx.sin()
      loss = fn {a, b} -> a |> Nx.LinAlg.least_squares(b) |> Nx.sin() |> Nx.sum() end
      vectorized = {a |> Nx.new_axis(0) |> Nx.vectorize([:i, :j]), Nx.vectorize(b, [:i, :j])}
      {da, db} = Nx.Defn.grad(vectorized, loss)

      grads = for i <- 0..2, do: for(j <- 0..1, do: Nx.Defn.grad({a[j], b[i][j]}, loss))
      expected = for row <- grads, do: row |> Enum.map(&elem(&1, 0)) |> Nx.stack()
      assert_all_close(Nx.devectorize(da)[0], Enum.reduce(expected, &Nx.add/2))
      expected = for row <- grads, do: row |> Enum.map(&elem(&1, 1)) |> Nx.stack()
      assert_all_close(Nx.devectorize(db, keep_names: false), Nx.stack(expected))
    end

    test "raises when names of A match the vectorized axes of b" do
      a = Nx.tensor([[1.0, 2], [3, 4], [5, 7]], names: [:i, :j])
      b = Nx.vectorize(Nx.tensor([[1.0, 2, 3], [2, 4, 6]]), :i)

      assert_raise ArgumentError, ~r/cannot use name :i for new vectorized axes/, fn ->
        Nx.LinAlg.least_squares(a, b)
      end
    end

    test "differentiates vectorized inputs computed by other operations" do
      a =
        Nx.tensor([[[2.0, -1.0], [0.3, 1.2], [1.0, 0.0]], [[1.0, 0.5], [0.2, -1.0], [0.0, 0.3]]])

      b = Nx.tensor([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0]])
      loss = fn {a, b} -> Nx.multiply(2, a) |> Nx.LinAlg.least_squares(Nx.exp(b)) |> Nx.sum() end
      {da, db} = Nx.Defn.grad({Nx.vectorize(a, :i), Nx.vectorize(b, :i)}, loss)

      grads = for i <- 0..1, do: Nx.Defn.grad({a[i], b[i]}, loss)
      assert_all_close(da, grads |> Enum.map(&elem(&1, 0)) |> Nx.stack() |> Nx.vectorize(:i))
      assert_all_close(db, grads |> Enum.map(&elem(&1, 1)) |> Nx.stack() |> Nx.vectorize(:i))
    end

    test "solves systems at the largest finite value" do
      for type <- [:f32, :f64] do
        max = Nx.Constants.max_finite(type)
        a = Nx.multiply(Nx.eye(2, type: type), max)
        x = Nx.LinAlg.least_squares(a, Nx.multiply(Nx.tensor([1, 0.5], type: type), max))
        assert_all_close(x, Nx.tensor([1, 0.5], type: type))
      end
    end

    test "scales A without rounding its entries" do
      a = Nx.tensor([[1, 2], [3, 4], [5, 7]])
      x = Nx.LinAlg.least_squares(a, Nx.tensor([1, 2, 3]))
      assert_all_close(x, Nx.tensor([-1 / 14, 0.5]), atol: 3.0e-7, rtol: 0)
    end

    test "scaling both inputs preserves the solution" do
      for type <- [:f32, :f64] do
        scale = :math.pow(2, -51)
        a = Nx.multiply(Nx.eye(2, type: type), scale)
        b = Nx.multiply(Nx.tensor([1, 2], type: type), scale)
        assert_all_close(Nx.LinAlg.least_squares(a, b), Nx.tensor([1, 2], type: type))
      end
    end

    test "the forward solution follows small rotations across the cutoff" do
      for type <- [:f32, :f64] do
        h = 0.875 * Nx.to_number(Nx.Constants.epsilon(type))
        step = 0.001
        b = Nx.tensor([0, 0, h], type: type)

        matrices =
          for t <- [-step, 0, step] do
            Nx.tensor([[1, 0, 0], [0, 4 * h, t * h], [0, 0, 3 * h]], type: type)
          end

        batch = Nx.vectorize(Nx.stack(matrices), :matrix)
        solutions = Nx.devectorize(Nx.LinAlg.least_squares(batch, b))
        slope = Nx.divide(Nx.subtract(solutions[2][1], solutions[0][1]), 2 * step)
        assert_all_close(slope, Nx.tensor(3 / 28, type: type), atol: 1.0e-6, rtol: 1.0e-6)
        assert_all_close(solutions[1], Nx.tensor([0, 0, 0], type: type))
      end
    end

    test "keeps the residual gradient when the squared scale would underflow" do
      scale = :math.pow(2, -80)
      a = Nx.tensor([[scale], [0.0]])
      b = Nx.tensor([scale, scale])

      da = Nx.Defn.grad(a, fn a -> Nx.multiply(Nx.sum(Nx.LinAlg.least_squares(a, b)), scale) end)
      assert_all_close(da, Nx.tensor([[-1.0], [1]]))
    end
  end
end
