defmodule Nx.Conformance.LinalgTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3, assert_equal: 2, __conformance__: 1]
  import Nx, only: :sigils

  setup :__conformance__

  describe "Nx.LinAlg.adjoint/1" do
    @tag :complex
    test "complex matrix", %{conformance: opts} do
      result = Nx.LinAlg.adjoint(Nx.tensor([[1, Complex.new(0, 2)], [3, Complex.new(0, -4)]]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            [Complex.new(1.0, -0.0), Complex.new(3.0, -0.0)],
            [Complex.new(0.0, -2.0), Complex.new(0.0, 4.0)]
          ],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {2, 2}
    end
  end

  describe "Nx.LinAlg.cholesky/1" do
    @tag :vectorized
    @tag :named_axes
    test "vectorized matrices", %{conformance: opts} do
      t =
        Nx.tensor([[[4.0, 2.0], [2.0, 10.0]], [[1.0, 0.0], [0.0, 1.0]]]) |> Nx.vectorize(x: 2)

      result = Nx.LinAlg.cholesky(t)

      assert_all_close(
        result,
        Nx.tensor([[[2.0, 0.0], [1.0, 3.0]], [[1.0, 0.0], [0.0, 1.0]]],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :f32
    @tag :complex
    test "random positive definite matrices reconstruct" do
      :rand.seed(:exsss, 1)

      for _ <- 1..10, type <- [{:f, 32}, {:c, 64}] do
        # Generate random L matrix so we can construct
        # a factorizable A matrix:
        shape = {3, 4, 4}

        a_prime = random(shape, type, &:rand.normal/0)

        a_prime = Nx.add(a_prime, Nx.eye(shape))
        b = Nx.dot(Nx.LinAlg.adjoint(a_prime), [-1], [0], a_prime, [-2], [0])

        d = Nx.eye(shape) |> Nx.multiply(0.1)

        a = Nx.add(b, d)

        assert l = Nx.LinAlg.cholesky(a)

        assert_all_close(Nx.dot(l, [2], [0], Nx.LinAlg.adjoint(l), [1], [0]), a, atol: 1.0e-2)
      end
    end
  end

  describe "Nx.LinAlg.determinant/1" do
    test "5x5 integer matrix", %{conformance: opts} do
      result =
        Nx.LinAlg.determinant(
          Nx.tensor([
            [0, 0, 0, 0, -1],
            [0, 1, 2, 3, 0],
            [0, 1, -2, 3, 0],
            [0, 7, 8, 9, 0],
            [1, 0, 0, 0, 0]
          ])
        )

      assert_all_close(result, Nx.tensor(47.999996, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    @tag :vectorized
    @tag :named_axes
    test "vectorized matrices", %{conformance: opts} do
      t = Nx.tensor([[[1, 0], [0, 2]], [[3, 0], [0, 4]]]) |> Nx.vectorize(x: 2)
      result = Nx.LinAlg.determinant(t)

      assert_all_close(
        result,
        Nx.tensor([2.0, 12.0], type: :f32, names: [:x]) |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
      assert result.vectorized_axes == [x: 2]
    end

    @tag :complex
    test "complex diagonal matrix", %{conformance: opts} do
      t = Nx.tensor([[1, 0, 0], [0, Complex.new(0, 2), 0], [0, 0, 3]])
      result = Nx.LinAlg.determinant(t)

      assert_all_close(result, Nx.tensor(Complex.new(0.0, 6.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :complex
    test "complex anti-diagonal matrix", %{conformance: opts} do
      t = Nx.tensor([[0, 0, 0, 1], [0, Complex.new(0, 2), 0, 0], [0, 0, 3, 0], [1, 0, 0, 0]])
      result = Nx.LinAlg.determinant(t)

      assert_all_close(result, Nx.tensor(Complex.new(-0.0, -6.0), type: :c64), opts)
      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {}
    end

    @tag :named_axes
    test "does not preserve names", %{conformance: opts} do
      two_by_two = Nx.tensor([[1, 2], [3, 4]], names: [:x, :y])
      result = Nx.LinAlg.determinant(two_by_two)

      assert_all_close(result, Nx.tensor(-2.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}

      three_by_three =
        Nx.tensor([[1.0, 2.0, 3.0], [1.0, -2.0, 3.0], [7.0, 8.0, 9.0]], names: [:x, :y])

      result = Nx.LinAlg.determinant(three_by_three)

      assert_all_close(result, Nx.tensor(48.0), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "batched matrices", %{conformance: opts} do
      two_by_two = Nx.tensor([[[2, 3], [4, 5]], [[6, 3], [4, 8]]])
      result = Nx.LinAlg.determinant(two_by_two)

      assert_all_close(result, Nx.tensor([-2.0, 36.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}

      three_by_three =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [1.0, 5.0, 3.0], [7.0, 6.0, 9.0]],
          [[5.0, 2.0, 3.0], [8.0, 5.0, 4.0], [3.0, 1.0, -9.0]]
        ])

      result = Nx.LinAlg.determinant(three_by_three)

      assert_all_close(result, Nx.tensor([-36.0, -98.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}

      four_by_four =
        Nx.tensor([
          [
            [1.0, 2.0, 3.0, 0.0],
            [1.0, 5.0, 3.0, 0.0],
            [7.0, 6.0, 9.0, 0.0],
            [0.0, -11.0, 2.0, 3.0]
          ],
          [
            [5.0, 2.0, 3.0, 0.0],
            [8.0, 5.0, 4.0, 0.0],
            [3.0, 1.0, -9.0, 0.0],
            [8.0, 2.0, -4.0, 5.0]
          ]
        ])

      assert_all_close(Nx.LinAlg.determinant(four_by_four), Nx.tensor([-108.0, -490]),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    @tag :f64
    test "linearly dependent rows give 0" do
      for type <- [bf: 16, f: 16, f: 32, f: 64] do
        assert_all_close(
          Nx.LinAlg.determinant(Nx.tensor([[1.0, 0.0], [3.0, 0.0]], type: type)),
          Nx.tensor(0),
          atol: 1.0e-4,
          rtol: 1.0e-4
        )

        assert_all_close(
          Nx.LinAlg.determinant(
            Nx.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]], type: type)
          ),
          Nx.tensor(0),
          atol: 1.0e-4,
          rtol: 1.0e-4
        )

        assert_all_close(
          Nx.LinAlg.determinant(
            Nx.tensor(
              [
                [1.0, 2.0, 3.0, 0],
                [-1.0, -2.0, -3.0, 0],
                [4.0, 5.0, 6.0, 0],
                [4.0, 5.0, 6.0, 0]
              ],
              type: type
            )
          ),
          Nx.tensor(0),
          atol: 1.0e-4,
          rtol: 1.0e-4
        )

        assert_all_close(
          Nx.LinAlg.determinant(
            Nx.tensor(
              [
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 3.0, 4.0]
              ],
              type: type
            )
          ),
          Nx.tensor(0),
          atol: 1.0e-4,
          rtol: 1.0e-4
        )
      end
    end

    @tag :f64
    test "f64 permutation-like matrix" do
      tensor =
        Nx.f64([
          [-1.0, 1.0, -1.0, 0.0],
          [1.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
          [0.0, 1.0, 0.0, 0.0]
        ])

      result = Nx.LinAlg.determinant(tensor)

      assert_all_close(result, Nx.tensor(1.0, type: :f64), atol: 1.0e-4, rtol: 1.0e-4)
    end
  end

  describe "Nx.LinAlg.eigh/2" do
    @tag :vectorized
    @tag :named_axes
    test "eigenvalues of vectorized matrices", %{conformance: opts} do
      t = Nx.tensor([[[2, 5], [5, 6]], [[1, 0], [0, 4]]]) |> Nx.vectorize(x: 2)
      {eigenvals, _eigenvecs} = Nx.LinAlg.eigh(t)
      result = Nx.round(eigenvals)

      assert_all_close(
        result,
        Nx.tensor([[9.0, -1.0], [4.0, 1.0]], type: :f32, names: [:x, nil])
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :vectorized
    @tag :named_axes
    test "eigenvectors of vectorized matrices", %{conformance: opts} do
      t = Nx.tensor([[[2, 5], [5, 6]], [[1, 0], [0, 4]]]) |> Nx.vectorize(x: 2)
      {_eigenvals, result} = Nx.LinAlg.eigh(t)

      assert_all_close(
        result,
        Nx.tensor(
          [[[0.56062883, 0.82806724], [0.82806724, -0.56062883]], [[0.0, 1.0], [1.0, 0.0]]],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :f64
    test "batched 1x1 matrices", %{conformance: opts} do
      t = Nx.tensor([[[2.0]], [[5.0]]], type: :f64)

      {eigenvals, eigenvecs} = Nx.LinAlg.eigh(t)

      assert_all_close(eigenvals, Nx.tensor([[2.0], [5.0]], type: :f64), opts)
      assert Nx.type(eigenvals) == {:f, 64}
      assert Nx.shape(eigenvals) == {2, 1}
      assert_all_close(eigenvecs, Nx.tensor([[[1.0]], [[1.0]]], type: :f64), opts)
      assert Nx.type(eigenvecs) == {:f, 64}
      assert Nx.shape(eigenvecs) == {2, 1, 1}

      # double batch
      t2 = Nx.iota({3, 2, 1, 1}, type: :f64) |> Nx.add(1.0)
      {vals2, vecs2} = Nx.LinAlg.eigh(t2)
      assert Nx.shape(vals2) == {3, 2, 1}
      assert Nx.shape(vecs2) == {3, 2, 1, 1}
      assert_all_close(vals2, Nx.reshape(t2, {3, 2, 1}), atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "keeps eigenvalues that are small only in absolute terms" do
      a = Nx.tensor([[2.0e-5, 1.0e-5], [1.0e-5, 2.0e-5]])

      {evals, _evecs} = Nx.LinAlg.eigh(a)

      assert_all_close(evals, Nx.tensor([3.0e-5, 1.0e-5]), atol: 1.0e-10, rtol: 1.0e-5)
    end

    @tag :f32
    @tag :complex
    test "random matrices with different eigenvalues" do
      # Generate real Hermitian matrices with different eigenvalues
      # from random matrices based on the relation A = Q.Λ.Q^*
      # where Λ is the diagonal matrix of eigenvalues and Q is unitary matrix.
      :rand.seed(:exsss, 2)

      for type <- [f: 32, c: 64] do
        # Unitary matrix from a random matrix
        base = random({2, 3, 3}, type, &:rand.uniform/0)
        {q, _} = Nx.LinAlg.qr(base)

        # Different eigenvalues from random values
        evals_test =
          [100, 10, 1]
          |> Enum.map(fn magnitude ->
            sign =
              if :rand.uniform() - 0.5 > 0 do
                1
              else
                -1
              end

            rand = :rand.uniform() * magnitude * 0.1 + magnitude
            rand * sign
          end)
          |> Nx.tensor(type: type)

        evals_test_diag =
          evals_test
          |> Nx.make_diagonal()
          |> Nx.reshape({1, 3, 3})
          |> Nx.tile([2, 1, 1])

        # Hermitian matrix with different eigenvalues
        # using A = A^* = Q^*.Λ.Q.
        a =
          q
          |> Nx.LinAlg.adjoint()
          |> Nx.dot([2], [0], evals_test_diag, [1], [0])
          |> Nx.dot([2], [0], q, [1], [0])

        # Eigenvalues and eigenvectors
        assert {evals, evecs} = Nx.LinAlg.eigh(a, eps: 1.0e-8)

        assert_all_close(evals_test, evals[0], atol: 1.0e-7)
        assert_all_close(evals_test, evals[1], atol: 1.0e-7)

        evals =
          evals
          |> Nx.vectorize(:x)
          |> Nx.make_diagonal()
          |> Nx.devectorize(keep_names: false)

        # Eigenvalue equation
        evecs_evals = Nx.dot(evecs, [2], [0], evals, [1], [0])
        a_evecs = Nx.dot(evecs_evals, [2], [0], Nx.LinAlg.adjoint(evecs), [1], [0])

        # a_evecs comes out of f32 matrix products, so its rounding error grows
        # with the norm of a, not with each entry. A fixed atol of 1.0e-7 fails
        # on the small off-diagonal entries of a matrix with norm around 100.
        norm =
          a
          |> Nx.vectorize(:x)
          |> Nx.LinAlg.norm()
          |> Nx.devectorize()
          |> Nx.reduce_max()

        eps = :f32 |> Nx.Constants.epsilon() |> Nx.to_number()

        # The factor 16 is about 3 times the largest error seen over thousands of runs.
        assert_all_close(Nx.divide(a, norm), Nx.divide(a_evecs, norm), atol: 16 * eps)
      end
    end

    test "random matrices with close eigenvalues" do
      # Generate real Hermitian matrices with close eigenvalues
      # from random matrices based on the relation A = Q.Λ.Q^*
      :rand.seed(:exsss, 3)

      for _ <- 1..3 do
        # Unitary matrix from a random matrix
        base_q = random({3, 3, 3}, :f32, &:rand.uniform/0)
        {q, _} = Nx.LinAlg.qr(base_q)

        # ensure that eval1 is far apart from the other two eigenvals
        eval1 = :rand.uniform() * 10 + 10
        # eval2 is in the range 1 < eval2 < 1.01
        eval2 = :rand.uniform() * 0.01 + 1
        # eval3 also in the same range as eval2
        eval3 = :rand.uniform() * 0.01 + 1

        evals_test = Nx.tensor([eval1, eval2, eval3])

        # Hermitian matrix with different eigenvalues
        # using A = A^* = Q^*ΛQ.
        a =
          q
          |> Nx.LinAlg.adjoint()
          |> Nx.multiply(evals_test)
          |> Nx.dot([2], [0], q, [1], [0])

        # Eigenvalues and eigenvectors
        assert {evals, evecs} = Nx.LinAlg.eigh(a)
        assert_all_close(Nx.broadcast(evals_test, Nx.shape(evals)), evals, atol: 0.1)

        # Eigenvalue equation
        evecs_evals = Nx.multiply(evecs, evals)
        a_evecs = Nx.dot(a, [2], [0], evecs, [1], [0])
        assert_all_close(evecs_evals, a_evecs, atol: 0.1)
      end
    end

    @tag :f64
    test "converges to f64 precision" do
      :rand.seed(:exsss, 4)
      base = random({12, 12}, :f64, &:rand.normal/0)
      {q, _} = Nx.LinAlg.qr(base)

      evals_test = Nx.linspace(12.0, 1.0, n: 12, type: :f64)
      a = q |> Nx.multiply(evals_test) |> Nx.dot(Nx.transpose(q))

      {evals, evecs} = Nx.LinAlg.eigh(a, eps: 1.0e-12)

      assert_all_close(evals, evals_test, atol: 1.0e-10, rtol: 1.0e-10)

      assert_all_close(Nx.dot(a, evecs), Nx.multiply(evecs, evals),
        atol: 1.0e-10,
        rtol: 1.0e-10
      )
    end

    @tag :f64
    test "default eps reaches the precision of the input type" do
      :rand.seed(:exsss, 5)
      base = random({12, 12}, :f64, &:rand.normal/0)
      {q, _} = Nx.LinAlg.qr(base)

      evals_test = Nx.linspace(12.0, 1.0, n: 12, type: :f64)
      a = q |> Nx.multiply(evals_test) |> Nx.dot(Nx.transpose(q))

      {evals, evecs} = Nx.LinAlg.eigh(a)

      assert_all_close(evals, evals_test, atol: 1.0e-10, rtol: 1.0e-10)

      assert_all_close(Nx.dot(a, evecs), Nx.multiply(evecs, evals),
        atol: 1.0e-10,
        rtol: 1.0e-10
      )
    end

    test "orthonormal eigenvectors for larger matrices" do
      :rand.seed(:exsss, 6)
      base = random({2, 32, 32}, :f32, &:rand.normal/0)
      a = Nx.divide(Nx.add(base, Nx.transpose(base, axes: [0, 2, 1])), 2)

      {_evals, evecs} = Nx.LinAlg.eigh(a)

      gram = Nx.dot(Nx.LinAlg.adjoint(evecs), [2], [0], evecs, [1], [0])
      assert_all_close(gram, Nx.broadcast(Nx.eye(32), {2, 32, 32}), atol: 1.0e-6, rtol: 0.0)
    end

    test "orthonormal eigenvectors when eigenvalues are close" do
      :rand.seed(:exsss, 7)
      base = random({8, 4, 4}, :f32, &:rand.uniform/0)
      {q, _} = Nx.LinAlg.qr(base)

      evals_test = Nx.tensor([10.0, 1.0, 1.00005, 1.0002])

      a =
        q
        |> Nx.LinAlg.adjoint()
        |> Nx.multiply(evals_test)
        |> Nx.dot([2], [0], q, [1], [0])

      {_evals, evecs} = Nx.LinAlg.eigh(a)

      gram = Nx.dot(Nx.LinAlg.adjoint(evecs), [2], [0], evecs, [1], [0])
      assert_all_close(gram, Nx.broadcast(Nx.eye(4), {8, 4, 4}), atol: 1.0e-6, rtol: 0.0)
    end
  end

  describe "Nx.LinAlg.invert/1" do
    test "singular matrix gives NaN", %{conformance: opts} do
      result =
        Nx.LinAlg.invert(Nx.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]))

      assert_all_close(
        result,
        Nx.tensor(
          [
            [:nan, :nan, :nan, :nan],
            [:nan, :nan, :nan, :nan],
            [:nan, :nan, :nan, :nan],
            [:nan, :nan, :nan, :nan]
          ],
          type: :f32
        ),
        Keyword.merge([equal_nan: true], opts)
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4, 4}
    end

    @tag :f64
    test "keeps the input type", %{conformance: opts} do
      for type <- [bf: 16, f: 16, f: 32, f: 64] do
        t =
          Nx.tensor(
            [
              [2, 0],
              [0, 4]
            ],
            type: type
          )

        expected =
          Nx.tensor(
            [
              [0.5, 0],
              [0, 0.25]
            ],
            type: type
          )

        result = Nx.LinAlg.invert(t)
        assert Nx.type(result) == Nx.type(expected)
        assert Nx.shape(result) == {2, 2}
        assert_all_close(result, expected, opts)
      end
    end

    test "batched matrices" do
      a = Nx.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
      expected_result = Nx.tensor([[[-2, 1], [1.5, -0.5]], [[-4, 3], [3.5, -2.5]]])

      result = Nx.LinAlg.invert(a)

      assert_all_close(result, expected_result, atol: 1.0e-4, rtol: 1.0e-4)

      assert_all_close(
        Nx.dot(a, [2], [0], result, [1], [0]),
        Nx.broadcast(Nx.eye(2), Nx.shape(a)),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_all_close(
        Nx.dot(result, [2], [0], a, [1], [0]),
        Nx.broadcast(Nx.eye(2), Nx.shape(a)),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    @tag :complex
    test "complex matrix" do
      a = ~MAT[
        1 0 i
        0 -1i 0
        0 0 2
      ]

      expected_result = ~MAT[
        1 0 -0.5i
        0 1i 0
        0 0 0.5
      ]

      result = Nx.LinAlg.invert(a)

      assert_all_close(result, expected_result, atol: 1.0e-4, rtol: 1.0e-4)

      assert_all_close(Nx.dot(a, result), Nx.eye(Nx.shape(a)), atol: 1.0e-4, rtol: 1.0e-4)
      assert_all_close(Nx.dot(result, a), Nx.eye(Nx.shape(a)), atol: 1.0e-4, rtol: 1.0e-4)
    end

    @tag :f64
    test "numerical stability with tiny entries" do
      q =
        Nx.tensor(
          [
            [1, 0.5, 0.5, 0.5],
            [0.5, 1, 0.5, 0.5],
            [0.5, 0.5, 1, 0.5],
            [0.5, 0.5, 0.5, 1]
          ],
          type: :f64
        )
        |> Nx.multiply(1.0e-10)

      invq = Nx.LinAlg.invert(q)
      assert_all_close(Nx.dot(invq, q), Nx.eye(q.shape), atol: 1.0e-15)
    end
  end

  describe "Nx.LinAlg.least_squares/3" do
    test "overdetermined system", %{conformance: opts} do
      result =
        Nx.LinAlg.least_squares(
          Nx.tensor([[0, 1], [1, 1], [2, 1], [3, 1]]),
          Nx.tensor([-1, 0.2, 0.9, 2.1])
        )

      assert_all_close(result, Nx.tensor([0.99999994, -0.94999987], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
    end

    test "underdetermined system", %{conformance: opts} do
      result =
        Nx.LinAlg.least_squares(Nx.tensor([[1, 2, 3], [4, 5, 6]]), Nx.tensor([1, 2]))

      assert_all_close(
        result,
        Nx.tensor([-0.055555582, 0.111111075, 0.27777782], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    test "random noisy linear equations" do
      :rand.seed(:exsss, 8)

      for {m, n} <- [{2, 2}, {3, 2}, {4, 3}] do
        a_base = random({m, n}, :s32, fn -> :rand.uniform(9) end)
        x_temp = random({n}, :s32, fn -> :rand.uniform(9) end)

        noise_eps = 1.0e-2
        a_noise = random({m, n}, :f32, fn -> :rand.uniform() * noise_eps end)
        y_noise = random({m}, :f32, fn -> :rand.uniform() * noise_eps end)

        # Use the same matrix for both steps so the residual at x_temp is just y_noise.
        a = Nx.add(a_base, a_noise)
        y = Nx.add(Nx.dot(a, x_temp), y_noise)

        x = Nx.LinAlg.least_squares(a, y)

        Nx.dot(a, x)
        |> assert_all_close(y, atol: noise_eps * 10)
      end
    end

    @tag :vectorized
    @tag :f32
    test "right-hand side with the axis of the matrix last" do
      a = Nx.tensor([[[1, 0], [0, 1]], [[2, 0], [0, 4]]]) |> Nx.vectorize(:x)
      b = Nx.tensor([[[1, 2], [2, 4]], [[3, 4], [4, 8]], [[5, 6], [6, 12]]])
      b = Nx.vectorize(b, [:y, :x])

      expected =
        Nx.tensor([
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
          [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        ])
        |> Nx.vectorize([:x, :y])

      for opts <- [[], [eps: 0.01]] do
        assert_all_close(Nx.LinAlg.least_squares(a, b, opts), expected, atol: 1.0e-5)
      end
    end

    # A tensor eps does not go through the block.
    @tag :vectorized
    @tag :f32
    @tag :jit
    test "compiled with a tensor eps and the axis of the matrix last" do
      least_squares = Nx.Defn.jit(fn a, b, eps -> Nx.LinAlg.least_squares(a, b, eps: eps) end)
      a = Nx.tensor([[[1, 0], [0, 1]], [[2, 0], [0, 4]]]) |> Nx.vectorize(:x)
      b = Nx.tensor([[[1, 2], [2, 4]], [[3, 4], [4, 8]]]) |> Nx.vectorize([:y, :x])

      assert_all_close(
        least_squares.(a, b, 0.01),
        Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [2.0, 2.0]]])
        |> Nx.vectorize([:x, :y]),
        atol: 1.0e-5
      )

      b = Nx.tensor([4, 8])
      # The second eps for each matrix is above some of its singular values.
      eps = Nx.tensor([[0.01, 0.01], [2.0, 3.0]]) |> Nx.vectorize([:e, :x])

      assert_all_close(
        least_squares.(a, b, eps),
        Nx.tensor([[[4.0, 8.0], [0.0, 0.0]], [[2.0, 2.0], [0.0, 2.0]]])
        |> Nx.vectorize([:x, :e]),
        atol: 1.0e-5
      )
    end
  end

  describe "Nx.LinAlg.lu/1" do
    test "p of a 3x3 matrix" do
      {result, _l, _u} = Nx.LinAlg.lu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))

      assert_equal(result, Nx.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "l of a 3x3 matrix", %{conformance: opts} do
      {_p, result, _u} = Nx.LinAlg.lu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 0.0], [0.14285715, 1.0, 0.0], [0.5714286, 0.4999998, 1.0]],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "u of a 3x3 matrix", %{conformance: opts} do
      {_p, _l, result} = Nx.LinAlg.lu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))

      assert_all_close(
        result,
        Nx.tensor([[7.0, 8.0, 9.0], [0.0, 0.8571428, 1.7142856], [0.0, 0.0, 0.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "factors of a 3x3 matrix multiply back", %{conformance: opts} do
      {p, l, u} = Nx.LinAlg.lu(Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
      result = p |> Nx.dot(l) |> Nx.dot(u)

      assert_all_close(
        result,
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "p of a singular matrix" do
      {result, _l, _u} = Nx.LinAlg.lu(Nx.tensor([[1, 0, 1], [-1, 0, -1], [1, 1, 1]]))

      assert_equal(result, Nx.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "l of a singular matrix", %{conformance: opts} do
      {_p, result, _u} = Nx.LinAlg.lu(Nx.tensor([[1, 0, 1], [-1, 0, -1], [1, 1, 1]]))

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "u of a singular matrix", %{conformance: opts} do
      {_p, _l, result} = Nx.LinAlg.lu(Nx.tensor([[1, 0, 1], [-1, 0, -1], [1, 1, 1]]))

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "factors of a singular matrix multiply back", %{conformance: opts} do
      {p, l, u} = Nx.LinAlg.lu(Nx.tensor([[1, 0, 1], [-1, 0, -1], [1, 1, 1]]))
      result = p |> Nx.dot(l) |> Nx.dot(u)

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 1.0], [-1.0, 0.0, -1.0], [1.0, 1.0, 1.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "p of batched matrices" do
      {result, _l, _u} =
        Nx.LinAlg.lu(
          Nx.tensor([
            [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
            [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]
          ])
        )

      assert_equal(
        result,
        Nx.tensor([[[1, 0, 0], [0, 0, 1], [0, 1, 0]], [[1, 0, 0], [0, 0, 1], [0, 1, 0]]],
          type: :s32
        )
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    test "l of batched matrices", %{conformance: opts} do
      {_p, result, _u} =
        Nx.LinAlg.lu(
          Nx.tensor([
            [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
            [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]
          ])
        )

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[1.0, 0.0, 0.0], [0.33333334, 1.0, 0.0], [0.6666667, 0.5000002, 1.0]],
            [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    test "u of batched matrices", %{conformance: opts} do
      {_p, _l, result} =
        Nx.LinAlg.lu(
          Nx.tensor([
            [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
            [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]
          ])
        )

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[9.0, 8.0, 7.0], [0.0, -0.66666675, -1.3333335], [0.0, 0.0, 0.0]],
            [[-1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    test "factors of batched matrices multiply back", %{conformance: opts} do
      {p, l, u} =
        Nx.LinAlg.lu(
          Nx.tensor([[[9, 8, 7], [6, 5, 4], [3, 2, 1]], [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]])
        )

      result = p |> Nx.dot([2], [0], l, [1], [0]) |> Nx.dot([2], [0], u, [1], [0])

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[9.0, 8.0, 7.0], [6.0, 5.0, 3.9999998], [3.0, 2.0, 0.9999999]],
            [[-1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "p of vectorized matrices" do
      t =
        Nx.tensor([[[9, 8, 7], [6, 5, 4], [3, 2, 1]], [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]])
        |> Nx.vectorize(x: 2)

      {result, _l, _u} = Nx.LinAlg.lu(t)

      assert_equal(
        result,
        Nx.tensor([[[1, 0, 0], [0, 0, 1], [0, 1, 0]], [[1, 0, 0], [0, 0, 1], [0, 1, 0]]],
          type: :s32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x])
      )

      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :vectorized
    @tag :named_axes
    test "l of vectorized matrices", %{conformance: opts} do
      t =
        Nx.tensor([[[9, 8, 7], [6, 5, 4], [3, 2, 1]], [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]])
        |> Nx.vectorize(x: 2)

      {_p, result, _u} = Nx.LinAlg.lu(t)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[1.0, 0.0, 0.0], [0.33333334, 1.0, 0.0], [0.6666667, 0.5000002, 1.0]],
            [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
          ],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :vectorized
    @tag :named_axes
    test "u of vectorized matrices", %{conformance: opts} do
      t =
        Nx.tensor([[[9, 8, 7], [6, 5, 4], [3, 2, 1]], [[-1, 0, -1], [1, 0, 1], [1, 1, 1]]])
        |> Nx.vectorize(x: 2)

      {_p, _l, result} = Nx.LinAlg.lu(t)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[9.0, 8.0, 7.0], [0.0, -0.66666675, -1.3333335], [0.0, 0.0, 0.0]],
            [[-1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
          ],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    test "factors of a permutation-like matrix multiply back" do
      matrix =
        Nx.tensor([
          [-1.0, 1.0, -1.0, 0.0],
          [1.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
          [0.0, 1.0, 0.0, 0.0]
        ])

      {p, l, u} = Nx.LinAlg.lu(matrix)

      assert_all_close(p |> Nx.dot(l) |> Nx.dot(u), matrix, atol: 1.0e-4, rtol: 1.0e-4)
    end

    @tag :f32
    @tag :complex
    test "random factorizable matrices reconstruct" do
      :rand.seed(:exsss, 9)

      for _ <- 1..10, type <- [{:f, 32}, {:c, 64}] do
        # Generate random L and U matrices so we can construct
        # a factorizable A matrix:
        shape = {3, 4, 4}

        lower_selector =
          Nx.iota(shape, axis: 1) |> Nx.greater_equal(Nx.iota(shape, axis: 2))

        upper_selector = Nx.LinAlg.adjoint(lower_selector)

        l_prime = random(shape, type, &:rand.uniform/0)
        l_prime = Nx.multiply(l_prime, lower_selector)

        u_prime = random(shape, type, &:rand.uniform/0)
        u_prime = Nx.multiply(u_prime, upper_selector)

        a = Nx.dot(l_prime, [2], [0], u_prime, [1], [0])

        assert {p, l, u} = Nx.LinAlg.lu(a)

        actual = p |> Nx.dot([2], [0], l, [1], [0]) |> Nx.dot([2], [0], u, [1], [0])
        assert_all_close(actual, a, atol: 1.0e-4, rtol: 1.0e-4)
      end
    end
  end

  describe "Nx.LinAlg.matrix_power/2" do
    test "integer matrix to the sixth power" do
      result = Nx.LinAlg.matrix_power(Nx.tensor([[1, 2], [3, 4]]), 6)

      assert_equal(result, Nx.tensor([[5743, 8370], [12555, 18298]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "identity to a large power" do
      result = Nx.LinAlg.matrix_power(Nx.eye(3), 65535)

      assert_equal(result, Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], type: :s32))
      assert Nx.type(result) == {:s, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "inverse", %{conformance: opts} do
      result = Nx.LinAlg.matrix_power(Nx.tensor([[1, 2], [3, 4]]), -1)

      assert_all_close(
        result,
        Nx.tensor([[-2.0000002, 1.0000001], [1.5000001, -0.50000006]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2}
    end

    test "negative power of exactly invertible matrices", %{conformance: opts} do
      t = Nx.tensor([[[2, 0], [1, 1]], [[2, 1], [0, 4]]])
      result = Nx.LinAlg.matrix_power(t, -3)

      assert_all_close(
        result,
        Nx.tensor([[[0.125, 0.0], [-0.875, 1.0]], [[0.125, -0.0546875], [0.0, 0.015625]]],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :complex
    test "complex matrix with positive exponent" do
      a = ~MAT[
        1 1i
        -1i 1
      ]

      n = 5

      assert_all_close(Nx.LinAlg.matrix_power(a, n), Nx.multiply(2 ** (n - 1), a),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    @tag :complex
    test "complex matrix with zero exponent" do
      a = ~MAT[
        1 1i
        -1i 1
      ]

      assert_all_close(Nx.LinAlg.matrix_power(a, 0), Nx.eye(Nx.shape(a)),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    @tag :complex
    test "complex matrix with negative exponent" do
      a = ~MAT[
        1 -0.5i
        0 0.5
      ]

      result = ~MAT[
        1 15i
        0 16
      ]

      assert_all_close(Nx.LinAlg.matrix_power(a, -4), result, atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "batched matrices" do
      a =
        Nx.tensor([
          [[5, 3], [1, 2]],
          [[9, 0], [4, 7]]
        ])

      result =
        Nx.tensor([
          [[161, 126], [42, 35]],
          [[729, 0], [772, 343]]
        ])

      assert_all_close(Nx.LinAlg.matrix_power(a, 3), result, atol: 1.0e-4, rtol: 1.0e-4)
    end
  end

  describe "Nx.LinAlg.matrix_rank/2" do
    test "full rank 2x2 matrix" do
      result = Nx.LinAlg.matrix_rank(Nx.tensor([[1, 2], [3, 4]]))

      assert_equal(result, Nx.tensor(2, type: :u32))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {}
    end

    test "rank deficient 3x4 matrix" do
      result = Nx.LinAlg.matrix_rank(Nx.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 2, 3, 4]]))

      assert_equal(result, Nx.tensor(2, type: :u32))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {}
    end

    test "full rank 4x3 matrix" do
      result =
        Nx.LinAlg.matrix_rank(Nx.tensor([[1, 1, 1], [2, 2, 2], [8, 9, 10], [-2, 1, 5]]))

      assert_equal(result, Nx.tensor(3, type: :u32))
      assert Nx.type(result) == {:u, 32}
      assert Nx.shape(result) == {}
    end
  end

  describe "Nx.LinAlg.pinv/2" do
    test "scalar", %{conformance: opts} do
      result = Nx.LinAlg.pinv(2)

      assert_all_close(result, Nx.tensor(0.5, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "zero scalar", %{conformance: opts} do
      result = Nx.LinAlg.pinv(0)

      assert_all_close(result, Nx.tensor(0.0, type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {}
    end

    test "vector", %{conformance: opts} do
      result = Nx.LinAlg.pinv(Nx.tensor([0, 1, 2]))

      assert_all_close(result, Nx.tensor([0.0, 0.2, 0.4], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    test "zero vector", %{conformance: opts} do
      result = Nx.LinAlg.pinv(Nx.tensor([0, 0, 0]))

      assert_all_close(result, Nx.tensor([0.0, 0.0, 0.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    test "zero singular values" do
      :rand.seed(:exsss, 10)

      for {m, n} <- [{3, 4}, {3, 3}, {4, 3}] do
        # generate u and vt as random orthonormal matrices
        base_u = random({m, m}, :f32, &:rand.uniform/0)
        {u, _} = Nx.LinAlg.qr(base_u)
        base_vt = random({n, n}, :f32, &:rand.uniform/0)
        {vt, _} = Nx.LinAlg.qr(base_vt)

        # because min(m, n) is always 3, we can use fixed values here
        # the important thing is that there's at least one zero in the
        # diagonal, to ensure that we're guarding against 0 division
        zeros = Nx.broadcast(0, {m, n})
        s = Nx.put_diagonal(zeros, Nx.tensor([1, 4, 0]))
        s_inv = Nx.put_diagonal(Nx.transpose(zeros), Nx.tensor([1, 0.25, 0]))

        # construct t with the given singular values
        t = u |> Nx.dot(s) |> Nx.dot(vt)
        pinv = Nx.LinAlg.pinv(t)

        # ensure that the returned pinv is close to what we expect
        assert_all_close(pinv, Nx.transpose(vt) |> Nx.dot(s_inv) |> Nx.dot(Nx.transpose(u)),
          atol: 1.0e-2
        )
      end
    end

    @tag :f64
    test "multiple batch dimensions of differing sizes" do
      # The zero-branch shape was built from a reversed dimension list and
      # never re-reversed, so unequal batch dims came out transposed.
      :rand.seed(:exsss, 11)

      for shape <- [{3, 2, 2, 2}, {5, 4, 2, 3}] do
        t = random(shape, :f64, fn -> 2 * :rand.uniform() - 1 end)

        rank = tuple_size(shape)
        {rows, cols} = {elem(shape, rank - 2), elem(shape, rank - 1)}
        batch_axes = Enum.to_list(0..(rank - 3))

        pinv = Nx.LinAlg.pinv(t)

        assert Nx.shape(pinv) ==
                 shape |> put_elem(rank - 2, cols) |> put_elem(rank - 1, rows)

        apa =
          t
          |> Nx.dot([rank - 1], batch_axes, pinv, [rank - 2], batch_axes)
          |> Nx.dot([rank - 1], batch_axes, t, [rank - 2], batch_axes)

        assert_all_close(apa, t, atol: 1.0e-3)
      end
    end

    @tag :f64
    test "batched input" do
      :rand.seed(:exsss, 12)

      for shape <- [{2, 3, 3}, {2, 3, 4}, {2, 4, 3}, {2, 2, 3, 3}] do
        t = random(shape, :f64, fn -> 2 * :rand.uniform() - 1 end)

        pinv = Nx.LinAlg.pinv(t)

        rank = tuple_size(shape)
        {rows, cols} = {elem(shape, rank - 2), elem(shape, rank - 1)}

        expected_shape =
          shape |> Tuple.delete_at(rank - 1) |> Tuple.delete_at(rank - 2)

        assert Nx.shape(pinv) ==
                 expected_shape
                 |> Tuple.insert_at(rank - 2, cols)
                 |> Tuple.insert_at(rank - 1, rows)

        # batched result equals the stacked per-matrix results
        batch_dims = shape |> Tuple.to_list() |> Enum.take(rank - 2)
        flat = Nx.reshape(t, {Enum.product(batch_dims), rows, cols})

        per_matrix =
          for i <- 0..(Enum.product(batch_dims) - 1) do
            Nx.LinAlg.pinv(flat[i])
          end

        assert_all_close(
          Nx.reshape(pinv, {Enum.product(batch_dims), cols, rows}),
          Nx.stack(per_matrix),
          atol: 1.0e-6
        )

        # Moore-Penrose: A P A = A, per batch
        batch_axes = Enum.to_list(0..(rank - 3))

        apa =
          t
          |> Nx.dot([rank - 1], batch_axes, pinv, [rank - 2], batch_axes)
          |> Nx.dot([rank - 1], batch_axes, t, [rank - 2], batch_axes)

        assert_all_close(apa, t, atol: 1.0e-3)
      end
    end
  end

  describe "Nx.LinAlg.qr/2" do
    @tag :f32
    test "q in complete mode", %{conformance: opts} do
      t = Nx.tensor([[3, 2, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], type: :f32)
      {result, _r} = Nx.LinAlg.qr(t, mode: :complete)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
          ],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4, 4}
    end

    @tag :f32
    test "r in complete mode", %{conformance: opts} do
      t = Nx.tensor([[3, 2, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], type: :f32)
      {_q, result} = Nx.LinAlg.qr(t, mode: :complete)

      assert_all_close(
        result,
        Nx.tensor([[3.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4, 3}
    end

    @tag :vectorized
    @tag :named_axes
    test "q of vectorized integer matrices", %{conformance: opts} do
      t =
        Nx.tensor([[[-3, 2, 1], [0, 1, 1], [0, 0, -1]], [[3, 2, 1], [0, 1, 1], [0, 0, 1]]])
        |> Nx.vectorize(x: 2)

      {result, _rs} = Nx.LinAlg.qr(t)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
          ],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    @tag :vectorized
    @tag :named_axes
    test "r of vectorized integer matrices", %{conformance: opts} do
      t =
        Nx.tensor([[[-3, 2, 1], [0, 1, 1], [0, 0, -1]], [[3, 2, 1], [0, 1, 1], [0, 0, 1]]])
        |> Nx.vectorize(x: 2)

      {_qs, result} = Nx.LinAlg.qr(t)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [[-3.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, -1.0]],
            [[3.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
          ],
          type: :f32,
          names: [:x, nil, nil]
        )
        |> Nx.vectorize([:x]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
      assert Nx.names(result) == [nil, nil]
      assert result.vectorized_axes == [x: 2]
    end

    test "triangularizes small columns above eps" do
      a = Nx.tensor([[6.0e-7, -8.0e-7], [8.0e-7, 6.0e-7]])
      {q, r} = Nx.LinAlg.qr(a)
      assert_all_close(r[1][0], 0, atol: 1.0e-12)
      assert_all_close(Nx.dot(q, r), a, atol: 1.0e-12)
    end

    test "preserves small entries below a dominant pivot in reduced mode" do
      a = Nx.tensor([[1.0], [1.0e-5]])
      {q, r} = Nx.LinAlg.qr(a)
      assert_all_close(Nx.dot(q, r), a, atol: 1.0e-10)
    end

    test "wide and rank deficient f16 matrices" do
      # A column with no entries below the diagonal has a zero norm in the
      # Householder step. The default eps must stay representable in f16
      # for that guard to work, otherwise the reflector divides by zero.
      for t <- [
            Nx.iota({3, 4}, type: :f16),
            Nx.tensor([[1, 0, 2], [3, 0, 4], [5, 0, 6]], type: :f16)
          ] do
        {q, r} = Nx.LinAlg.qr(t)
        assert Nx.type(q) == {:f, 16}
        assert_all_close(Nx.dot(q, r), t, atol: 2.0e-2)
      end
    end

    @tag :complex
    test "complex matrix" do
      t = ~MAT[
        1 0 1i
        0 2 -1i
        1 1 1
      ]

      {q, r} = Nx.LinAlg.qr(t)

      assert_all_close(
        q,
        ~MAT[
          -0.7071 0.2357  -0.6666
           0      -0.9428   -0.3333
          -0.7071 -0.2357  0.6666
        ],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_all_close(
        r,
        ~MAT[
          -1.4142 -0.7071 -0.7071-0.7071i
          0      -2.1213  -0.2357+1.1785i
          0      0      0.6666-0.3333i
        ],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "batched matrices" do
      t =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]],
          [[1.0, 2.0, 3.0], [0.0, 10.0, 5.0], [0.0, 0.0, 20.0]]
        ])

      {q, r} = Nx.LinAlg.qr(t)

      expected_q =
        Nx.tensor([
          [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
          ],
          [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
          ]
        ])

      assert_all_close(q, expected_q, atol: 1.0e-10)

      expected_r =
        Nx.tensor([
          [
            [1.0, 2.0, 3.0],
            [0.0, 4.0, 5.0],
            [0.0, 0.0, 6.0]
          ],
          [
            [1.0, 2.0, 3.0],
            [0.0, 10.0, 5.0],
            [0.0, 0.0, 20.0]
          ]
        ])

      assert_all_close(r, expected_r, atol: 1.0e-10)

      assert_all_close(Nx.dot(q, [2], [0], r, [1], [0]), t, atol: 1.0e-10)
    end

    @tag :f32
    @tag :complex
    test "random square, tall and wide matrices reconstruct" do
      :rand.seed(:exsss, 13)

      for _ <- 1..10, type <- [{:f, 32}, {:c, 64}] do
        square = random({2, 4, 4}, type, &:rand.uniform/0)
        tall = random({2, 4, 3}, type, &:rand.uniform/0)
        wide = random({2, 3, 4}, type, &:rand.uniform/0)

        assert {q, r} = Nx.LinAlg.qr(square)
        assert_all_close(Nx.dot(q, [2], [0], r, [1], [0]), square, atol: 1.0e-5)

        assert {q, r} = Nx.LinAlg.qr(tall)
        assert_all_close(Nx.dot(q, [2], [0], r, [1], [0]), tall, atol: 1.0e-5)

        assert {q, r} = Nx.LinAlg.qr(wide)
        assert_all_close(Nx.dot(q, [2], [0], r, [1], [0]), wide, atol: 1.0e-5)
      end
    end
  end

  describe "Nx.LinAlg.solve/2" do
    @tag :named_axes
    test "does not preserve names", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 1], [1, 1, 0], [1, 1, 1]], names: [:x, :y])
      result = Nx.LinAlg.solve(a, Nx.tensor([0, 2, 1], names: [:z])) |> Nx.round()

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0]), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
      assert Nx.names(result) == [nil]
    end

    test "batched input" do
      a = Nx.tensor([[[1, 3, -2], [3, 5, 6], [2, 4, 3]], [[1, 1, 1], [6, -4, 5], [5, 2, 2]]])
      b = Nx.tensor([[5, 7, 8], [2, 31, 13]])

      assert_all_close(Nx.dot(a, [2], [0], Nx.LinAlg.solve(a, b), [1], [0]), b,
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    @tag :complex
    test "complex matrix" do
      a = ~MAT[
        1 0 i
        -1i 0 1i
        1 1 1
      ]

      b = ~VEC[3+i 4 2-2i]

      result = ~VEC[i 2 -3i]

      assert_all_close(Nx.LinAlg.solve(a, b), result, atol: 1.0e-4, rtol: 1.0e-4)
    end

    @tag :f64
    test "f64 matrix and vector", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 1], [1, 1, 0], [1, 1, 1]], type: :f64)
      result = Nx.LinAlg.solve(a, Nx.tensor([0, 2, 1]))

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end

    test "matrix right-hand side", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
      b = Nx.tensor([[2, 2, 3], [2, 2, 4], [2, 0, 1]])
      result = Nx.LinAlg.solve(a, b)

      assert_all_close(
        result,
        Nx.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "batched matrix right-hand sides", %{conformance: opts} do
      a = Nx.tensor([[[14, 10], [9, 9]], [[4, 11], [2, 3]]])
      b = Nx.tensor([[[2, 4], [3, 2]], [[1, 5], [-3, -1]]])
      result = Nx.LinAlg.solve(a, b)

      assert_all_close(
        result,
        Nx.tensor(
          [[[-0.3333333, 0.44444442], [0.6666666, -0.2222222]], [[-3.6, -2.6], [1.4, 1.4]]],
          type: :f32
        ),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 2, 2}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes", %{conformance: opts} do
      a = Nx.tensor([[[1, 1], [0, 1]], [[2, 0], [0, 2]]]) |> Nx.vectorize(x: 2)
      b = Nx.tensor([[[2, 1], [5, -1]]]) |> Nx.vectorize(x: 1, y: 2)
      result = Nx.LinAlg.solve(a, b)

      assert_all_close(
        result,
        Nx.tensor([[[1.0, 1.0], [6.0, -1.0]], [[1.0, 0.5], [2.5, -0.5]]],
          type: :f32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [nil]
      assert result.vectorized_axes == [x: 2, y: 2]
    end
  end

  describe "Nx.LinAlg.svd/2" do
    test "u of a diagonal matrix", %{conformance: opts} do
      {result, _s, _vt} = Nx.LinAlg.svd(Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]]))

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "s of a diagonal matrix", %{conformance: opts} do
      {_u, result, _vt} = Nx.LinAlg.svd(Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]]))

      assert_all_close(result, Nx.tensor([1.0, 1.0, 1.0], type: :f32), opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3}
    end

    test "vt of a diagonal matrix", %{conformance: opts} do
      {_u, _s, result} = Nx.LinAlg.svd(Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]]))

      assert_all_close(
        result,
        Nx.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {3, 3}
    end

    test "tall matrices" do
      t = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])

      assert {u, s, v} = Nx.LinAlg.svd(t, max_iter: 1000)
      assert Nx.type(u) == Nx.type(s)
      assert Nx.type(v) == Nx.type(s)

      s_matrix = 0 |> Nx.broadcast({4, 3}) |> Nx.put_diagonal(s)

      assert_all_close(t, u |> Nx.dot(s_matrix) |> Nx.dot(v), atol: 1.0e-2, rtol: 1.0e-2)

      # U and V are orthonormal (exact values are not unique across compute architectures due to differences in convergence and initialization conditions)
      assert_all_close(Nx.dot(Nx.transpose(u), u), Nx.eye(4), atol: 1.0e-3, rtol: 1.0e-3)
      assert_all_close(Nx.dot(u, Nx.transpose(u)), Nx.eye(4), atol: 1.0e-3, rtol: 1.0e-3)
      assert_all_close(Nx.dot(Nx.transpose(v), v), Nx.eye(3), atol: 1.0e-3, rtol: 1.0e-3)
      assert_all_close(Nx.dot(v, Nx.transpose(v)), Nx.eye(3), atol: 1.0e-3, rtol: 1.0e-3)

      # Singular values are unique
      assert_all_close(Nx.tensor([25.462, 1.291, 0.0]), s, atol: 1.0e-3, rtol: 1.0e-3)
    end

    @tag :f32
    test "square matrices" do
      t = Nx.iota({5, 5})

      assert {u, s, vt} = Nx.LinAlg.svd(t)

      assert_all_close(Nx.as_type(t, :f32), u |> Nx.multiply(s) |> Nx.dot(vt) |> Nx.abs(),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )
    end

    @tag :f32
    test "wide matrices" do
      t = Nx.iota({3, 5})

      assert {u, s, vt} = Nx.LinAlg.svd(t)

      assert_all_close(
        Nx.as_type(t, :f32),
        u |> Nx.dot(t.shape |> Nx.eye() |> Nx.put_diagonal(s)) |> Nx.dot(vt),
        atol: 1.0e-1,
        rtol: 1.0e-1
      )
    end

    test "batched matrices" do
      t =
        Nx.tensor([
          [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
          [[1.0, 2.0, 3.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]
        ])

      assert {u, s, v} = Nx.LinAlg.svd(t)

      s_matrix =
        Nx.stack([
          Nx.broadcast(0, {3, 3}) |> Nx.put_diagonal(s[0]),
          Nx.broadcast(0, {3, 3}) |> Nx.put_diagonal(s[1])
        ])

      reconstructed_t =
        u
        |> Nx.dot([2], [0], s_matrix, [1], [0])
        |> Nx.dot([2], [0], v, [1], [0])

      assert_all_close(t, reconstructed_t, atol: 1.0e-2, rtol: 1.0e-2)
    end

    @tag :vectorized
    test "vectorized matrices" do
      t =
        Nx.tensor([
          [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]],
          [[[1.0, 2.0, 3.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]]
        ])
        |> Nx.vectorize(x: 2, y: 1)

      assert {u, s, v} = Nx.LinAlg.svd(t)

      s_matrix = Nx.put_diagonal(Nx.broadcast(0, {3, 3}), s)

      reconstructed_t =
        u
        |> Nx.dot(s_matrix)
        |> Nx.dot(v)

      assert reconstructed_t.vectorized_axes == [x: 2, y: 1]
      assert reconstructed_t.shape == {3, 3}

      assert_all_close(Nx.devectorize(t), Nx.devectorize(reconstructed_t),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )
    end

    test "column vector" do
      t = Nx.tensor([[-2], [1]])

      {u, s, vt} = Nx.LinAlg.svd(t)

      assert_all_close(u |> Nx.dot(Nx.stack([s, Nx.tensor([0])])) |> Nx.dot(vt), t,
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "zero matrices" do
      for {m, n, k} <- [{3, 3, 3}, {3, 4, 3}, {4, 3, 3}] do
        t = Nx.broadcast(0, {m, n})
        {u, s, vt} = Nx.LinAlg.svd(t)
        assert_all_close(u, Nx.eye({m, m}), atol: 1.0e-4, rtol: 1.0e-4)
        assert_all_close(s, Nx.broadcast(0, {k}), atol: 1.0e-4, rtol: 1.0e-4)
        assert_all_close(vt, Nx.eye({n, n}), atol: 1.0e-4, rtol: 1.0e-4)
      end
    end

    test "zero singular values of rank deficient matrices" do
      :rand.seed(:exsss, 14)

      for {m, n} <- [{4, 3}, {3, 4}], _ <- 1..5 do
        a = random({m, 2}, :f32, &:rand.normal/0)
        b = random({2, n}, :f32, &:rand.normal/0)
        t = a |> Nx.dot(b) |> Nx.multiply(100)

        {_u, s, _vt} = Nx.LinAlg.svd(t, full_matrices?: false)
        assert_all_close(s[2], Nx.tensor(0.0), atol: 1.0e-4, rtol: 1.0e-4)
      end
    end

    @tag :f32
    @tag :f64
    test "small singular values next to dominant ones" do
      :rand.seed(:exsss, 15)

      for {type, small, atol} <- [{:f32, 0.1, 2.0e-2}, {:f64, 1.0e-4, 1.0e-7}] do
        a = random({40, 20}, type, &:rand.normal/0)
        b = random({20, 20}, type, &:rand.normal/0)
        {u_test, _} = Nx.LinAlg.qr(a)
        {v_test, _} = Nx.LinAlg.qr(b)

        s_test =
          Nx.concatenate([
            Nx.broadcast(Nx.tensor(100, type: type), {5}),
            Nx.linspace(small, small / 5, n: 15, type: type)
          ])

        t = u_test |> Nx.multiply(s_test) |> Nx.dot(Nx.transpose(v_test))

        {u, s, vt} = Nx.LinAlg.svd(t, full_matrices?: false)

        assert_all_close(s, s_test, atol: atol)
        assert_all_close(u |> Nx.multiply(s) |> Nx.dot(vt), t, atol: atol)
      end
    end

    @tag :f64
    test "converges to f64 precision" do
      :rand.seed(:exsss, 16)
      a = random({20, 8}, :f64, &:rand.normal/0)
      b = random({8, 8}, :f64, &:rand.normal/0)
      {u_test, _} = Nx.LinAlg.qr(a)
      {v_test, _} = Nx.LinAlg.qr(b)

      s_test = Nx.linspace(8.0, 1.0, n: 8, type: :f64)
      t = u_test |> Nx.multiply(s_test) |> Nx.dot(Nx.transpose(v_test))

      opts = [atol: 1.0e-10, rtol: 1.0e-10]

      for full_matrices? <- [true, false] do
        {u, s, vt} = Nx.LinAlg.svd(t, full_matrices?: full_matrices?)
        u = Nx.slice_along_axis(u, 0, 8, axis: 1)

        assert_all_close(s, s_test, opts)
        assert_all_close(Nx.dot(Nx.transpose(u), u), Nx.eye(8, type: :f64), opts)
        assert_all_close(u |> Nx.multiply(s) |> Nx.dot(vt), t, opts)
      end
    end

    @tag :f64
    test "batched size-1 dimensions, also through pinv" do
      {_u, s, _vt} = Nx.LinAlg.svd(Nx.tensor([[[3.0, 4.0]], [[6.0, 8.0]]], type: :f64))
      assert_all_close(s, Nx.tensor([[5.0], [10.0]], type: :f64), atol: 1.0e-4, rtol: 1.0e-4)

      {_u2, s2, _vt2} = Nx.LinAlg.svd(Nx.tensor([[[3.0], [4.0]], [[6.0], [8.0]]], type: :f64))
      assert_all_close(s2, Nx.tensor([[5.0], [10.0]], type: :f64), atol: 1.0e-4, rtol: 1.0e-4)

      pinv = Nx.LinAlg.pinv(Nx.tensor([[[2.0]], [[4.0]]], type: :f64))

      assert_all_close(pinv, Nx.tensor([[[0.5]], [[0.25]]], type: :f64),
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end
  end

  describe "Nx.LinAlg.triangular_solve/3" do
    test "f16 matrices" do
      a =
        Nx.tensor(
          [
            [
              [2, 0, 0],
              [1, 4, 0],
              [-1, 2, 8]
            ],
            [
              [4, 0, 0],
              [-2, 2, 0],
              [3, 1, -4]
            ]
          ],
          type: :f16
        )

      b =
        Nx.tensor(
          [
            [[1.0, 2.0], [-3.0, 0.5], [2.0, 1.0]],
            [[0.5, -1.0], [2.0, 4.0], [-2.0, 3.0]]
          ],
          type: :f16
        )

      for left_side <- [true, false],
          lower <- [true, false],
          transform_a <- [:none, :transpose] do
        opts = [left_side: left_side, lower: lower, transform_a: transform_a]
        a = if lower, do: a, else: Nx.transpose(a, axes: [0, 2, 1])
        b = if left_side, do: b, else: Nx.transpose(b, axes: [0, 2, 1])

        x = Nx.LinAlg.triangular_solve(a, b, opts)

        assert Nx.type(x) == {:f, 16}

        assert_all_close(
          x,
          Nx.LinAlg.triangular_solve(Nx.as_type(a, :f32), Nx.as_type(b, :f32), opts),
          atol: 1.0e-2,
          rtol: 1.0e-2
        )
      end
    end

    test "batched input", %{conformance: opts} do
      a = Nx.tensor([[[-1, 0, 0], [1, 1, 0], [1, 1, 1]], [[2, 0, 0], [4, -2, 0], [-5, 1, 3]]])
      b = Nx.tensor([[1.0, 2.0, 3.0], [6, 10, 1]])
      result = Nx.dot(a, [2], [0], Nx.LinAlg.triangular_solve(a, b), [1], [0])

      assert_all_close(result, b, opts)
      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :f64
    test "right-hand side with more columns than rows", %{conformance: opts} do
      a =
        Nx.tensor(
          [
            [1, 0],
            [1, 1]
          ],
          type: :f64
        )

      b =
        Nx.tensor(
          [
            [1, 1, 1],
            [2, 2, 2]
          ],
          type: :f64
        )

      result = Nx.LinAlg.triangular_solve(a, b)

      assert_all_close(
        result,
        Nx.tensor(
          [
            [1, 1, 1],
            [1, 1, 1]
          ],
          type: :f64
        ),
        opts
      )

      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {2, 3}
    end

    test "lower, upper, right side and transposed solutions reconstruct", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 1]])
      b = Nx.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 4.0], [2.0, 0.0, 1.0]])
      assert_all_close(Nx.dot(a, Nx.LinAlg.triangular_solve(a, b)), b, opts)

      upper = Nx.transpose(a)

      assert_all_close(
        Nx.dot(upper, Nx.LinAlg.triangular_solve(upper, b, lower: false)),
        b,
        opts
      )

      assert_all_close(
        Nx.dot(
          Nx.LinAlg.triangular_solve(upper, b, left_side: false, lower: false),
          upper
        ),
        b,
        opts
      )

      assert_all_close(
        Nx.LinAlg.triangular_solve(a, b, transform_a: :transpose),
        Nx.LinAlg.triangular_solve(upper, b, lower: false),
        opts
      )

      assert_all_close(
        Nx.dot(
          Nx.transpose(a),
          Nx.LinAlg.triangular_solve(a, b, transform_a: :transpose)
        ),
        b,
        opts
      )
    end

    test "conjugate transform of real matrices", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 1]])
      b = Nx.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 4.0], [2.0, 0.0, 1.0]])

      # For real tensors, conjugate is identity, so results match :none
      assert_all_close(
        Nx.LinAlg.triangular_solve(a, b, transform_a: :conjugate),
        Nx.LinAlg.triangular_solve(a, b),
        opts
      )

      upper = Nx.transpose(a)

      assert_all_close(
        Nx.LinAlg.triangular_solve(upper, b, transform_a: :conjugate, lower: false),
        Nx.LinAlg.triangular_solve(upper, b, lower: false),
        opts
      )

      assert_all_close(
        Nx.LinAlg.triangular_solve(upper, b,
          transform_a: :conjugate,
          left_side: false,
          lower: false
        ),
        Nx.LinAlg.triangular_solve(upper, b, left_side: false, lower: false),
        opts
      )
    end

    @tag :f64
    test "f64 lower matrix", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], type: :f64)
      result = Nx.LinAlg.triangular_solve(a, Nx.tensor([1, 2, 1]))

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end

    test "integer upper matrix", %{conformance: opts} do
      a = Nx.tensor([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 2], [0, 0, 0, 3]])
      result = Nx.LinAlg.triangular_solve(a, Nx.tensor([2, 4, 2, 4]), lower: false)

      assert_all_close(
        result,
        Nx.tensor([-1.3333334, 2.6666667, -0.6666667, 1.3333334], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {4}
    end

    @tag :f64
    test "f64 transposed upper matrix", %{conformance: opts} do
      a = Nx.tensor([[1, 1, 1], [0, 1, 1], [0, 0, 1]], type: :f64)

      result =
        Nx.LinAlg.triangular_solve(a, Nx.tensor([1, 2, 1]),
          transform_a: :transpose,
          lower: false
        )

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :f64
    test "f64 with no transform", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], type: :f64)
      result = Nx.LinAlg.triangular_solve(a, Nx.tensor([1, 2, 1]), transform_a: :none)

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end

    test "right side", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 2, 1]])
      b = Nx.tensor([[0, 1, 3], [2, 1, 3]])
      result = Nx.LinAlg.triangular_solve(a, b, left_side: false)

      assert_all_close(
        result,
        Nx.tensor([[2.0, -5.0, 3.0], [4.0, -5.0, 3.0]], type: :f32),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2, 3}
    end

    @tag :complex
    test "complex matrix", %{conformance: opts} do
      a =
        Nx.tensor([
          [1, 0, 0],
          [1, Complex.new(0, 1), 0],
          [Complex.new(0, 1), 1, 1]
        ])

      b = Nx.tensor([1, -1, Complex.new(3, 3)])
      result = Nx.LinAlg.triangular_solve(a, b)

      assert_all_close(
        result,
        Nx.tensor([Complex.new(1.0, 0.0), Complex.new(0.0, 2.0), Complex.new(3.0, 0.0)],
          type: :c64
        ),
        opts
      )

      assert Nx.type(result) == {:c, 64}
      assert Nx.shape(result) == {3}
    end

    @tag :vectorized
    @tag :named_axes
    test "distinct vectorized axes", %{conformance: opts} do
      a = Nx.tensor([[[1, 1], [0, 1]], [[2, 0], [0, 2]]]) |> Nx.vectorize(x: 2)
      b = Nx.tensor([[[2, 1], [5, -1]]]) |> Nx.vectorize(x: 1, y: 2)
      result = Nx.LinAlg.triangular_solve(a, b, lower: false)

      assert_all_close(
        result,
        Nx.tensor([[[1.0, 1.0], [6.0, -1.0]], [[1.0, 0.5], [2.5, -0.5]]],
          type: :f32,
          names: [:x, :y, nil]
        )
        |> Nx.vectorize([:x, :y]),
        opts
      )

      assert Nx.type(result) == {:f, 32}
      assert Nx.shape(result) == {2}
      assert Nx.names(result) == [nil]
      assert result.vectorized_axes == [x: 2, y: 2]
    end

    @tag :f64
    test "f64 with a conjugate transform", %{conformance: opts} do
      a = Nx.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], type: :f64)
      result = Nx.LinAlg.triangular_solve(a, Nx.tensor([1, 2, 1]), transform_a: :conjugate)

      assert_all_close(result, Nx.tensor([1.0, 1.0, -1.0], type: :f64), opts)
      assert Nx.type(result) == {:f, 64}
      assert Nx.shape(result) == {3}
    end
  end

  # Draws from :rand with a seed set by each test, so every backend
  # gets the same inputs.
  defp random(shape, type, draw) do
    complex? = type |> Nx.Type.normalize!() |> Nx.Type.complex?()

    values =
      for _ <- 1..Tuple.product(shape) do
        if complex?, do: Complex.new(draw.(), draw.()), else: draw.()
      end

    values |> Nx.tensor(type: type) |> Nx.reshape(shape)
  end
end
