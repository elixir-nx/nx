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
  end
end
