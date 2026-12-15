defmodule Nx.OptionalTest do
  use ExUnit.Case, async: false

  import Nx.Defn, only: [defn: 2]

  defmodule CustomImplTestBackend do
    defstruct [:state]
    alias Nx.BinaryBackend

    def init(opts), do: opts

    def from_binary(tensor, data, _opts) do
      %{tensor | data: %__MODULE__{state: data}}
    end

    def backend_transfer(tensor, Nx.Tensor, opts) do
      backend_transfer(tensor, Nx.BinaryBackend, opts)
    end

    def backend_transfer(%{data: %{state: data}} = tensor, backend, _opts) do
      %{tensor | data: struct(backend, state: data)}
    end

    def iota(t, axis, opts) do
      t
      |> Nx.BinaryBackend.iota(axis, opts)
      |> Nx.backend_transfer(__MODULE__)
    end

    def block(%Nx.Block.LinAlg.Solve{}, out, [a, b], _fun), do: solve(out, a, b)
    def block(%Nx.Block.LinAlg.Determinant{}, out, [t], _fun), do: determinant(out, t)

    def block(%Nx.Block.LinAlg.QR{} = qr, _out, [a], fun) do
      send(self(), :called_custom_impl)
      {q, r} = fun.(qr, Nx.backend_transfer(a, BinaryBackend))
      {Nx.negate(q), Nx.negate(r)}
    end

    def block(%Nx.Block.LinAlg.SVD{} = svd, _out, [a], fun) do
      send(self(), :called_custom_impl)
      {u, s, vt} = fun.(svd, Nx.backend_transfer(a, BinaryBackend))
      flip_svd({u, s, vt})
    end

    def block(%Nx.Block.LinAlg.Eigh{} = eigh, _out, [a], fun) do
      send(self(), :called_custom_impl)
      {eigenvals, eigenvecs} = fun.(eigh, Nx.backend_transfer(a, BinaryBackend))
      flip_eigh({eigenvals, eigenvecs})
    end

    def block(%Nx.Block.LinAlg.LU{}, _out, [a], _fun) do
      send(self(), :called_custom_impl)
      lu_without_pivoting(Nx.backend_transfer(a, BinaryBackend))
    end

    def block(struct, _output, args, fun) do
      apply(fun, [struct | args])
    end

    # The factors below are valid but differ from the ones the default
    # implementations return. The tests use them to build the expected gradients.
    def flip_svd({u, s, vt}), do: {Nx.negate(u), s, Nx.negate(vt)}
    def flip_eigh({eigenvals, eigenvecs}), do: {eigenvals, Nx.negate(eigenvecs)}

    # Doolittle LU without row swaps: A = L U with P = I.
    def lu_without_pivoting(a) do
      n = Nx.axis_size(a, 0)
      rows = Nx.iota({n, 1})

      zeros = Nx.broadcast(Nx.tensor(0, type: a.type), {n, n})

      {l, u} =
        Enum.reduce(0..(n - 2)//1, {zeros, a}, fn k, {l, u} ->
          multipliers = Nx.select(Nx.greater(rows, k), Nx.divide(u[[.., k..k]], u[[k, k]]), 0)
          l = Nx.put_slice(l, [0, k], multipliers)
          {l, Nx.subtract(u, Nx.multiply(multipliers, u[[k..k, ..]]))}
        end)

      {Nx.eye(n, type: a.type), Nx.add(l, Nx.eye(n, type: a.type)), Nx.triu(u)}
    end

    def solve(_out, a, b) do
      send(self(), :called_custom_impl)

      out =
        Nx.LinAlg.solve(
          Nx.backend_transfer(a, BinaryBackend),
          Nx.backend_transfer(b, BinaryBackend)
        )

      Nx.backend_transfer(out, __MODULE__)
    end

    def determinant(_out, t) do
      send(self(), :called_custom_impl)

      t
      |> Nx.backend_transfer()
      |> Nx.LinAlg.determinant()
      |> Nx.backend_transfer(__MODULE__)
    end
  end

  defmodule NonCustomImplTestBackend do
    defstruct [:state]
    alias Nx.BinaryBackend

    def init(opts), do: opts

    def from_binary(tensor, data, _opts) do
      %{tensor | data: %__MODULE__{state: data}}
    end

    def backend_transfer(tensor, Nx.Tensor, opts) do
      backend_transfer(tensor, Nx.BinaryBackend, opts)
    end

    def backend_transfer(%{data: %{state: data}} = tensor, backend, _opts) do
      %{tensor | data: struct(backend, state: data)}
    end

    def iota(t, axis, opts) do
      t
      |> Nx.BinaryBackend.iota(axis, opts)
      |> Nx.backend_transfer(__MODULE__)
    end

    def block(struct, _output, args, fun) do
      args = Enum.map(args, &block_arg_to_binary/1)
      res = apply(fun, [struct | args])
      tensor_from_binary(res)
    end

    defp block_arg_to_binary(list) when is_list(list), do: list
    defp block_arg_to_binary(%Nx.Tensor{} = t), do: Nx.backend_transfer(t, BinaryBackend)

    defp tensor_from_binary(%Nx.Tensor{} = t), do: Nx.backend_transfer(t, __MODULE__)

    defp tensor_from_binary(tuple) when is_tuple(tuple) do
      tuple |> Tuple.to_list() |> Enum.map(&tensor_from_binary/1) |> List.to_tuple()
    end

    def as_type(out, t) do
      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.as_type(out.type)
      |> Nx.backend_transfer(__MODULE__)
    end

    def add(_, a, b) do
      Nx.add(Nx.backend_transfer(a, BinaryBackend), Nx.backend_transfer(b, BinaryBackend))
      |> Nx.backend_transfer(__MODULE__)
    end

    def subtract(_, a, b) do
      Nx.subtract(Nx.backend_transfer(a, BinaryBackend), Nx.backend_transfer(b, BinaryBackend))
      |> Nx.backend_transfer(__MODULE__)
    end

    def reverse(_, t, axes) do
      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.reverse(axes: axes)
      |> Nx.backend_transfer(__MODULE__)
    end

    def product(_, t, opts) do
      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.product(opts)
      |> Nx.backend_transfer(__MODULE__)
    end

    def transpose(_, t, _) do
      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.transpose()
      |> Nx.backend_transfer(__MODULE__)
    end

    def qr(_, a, _) do
      a
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.LinAlg.qr()
      |> Nx.backend_transfer(__MODULE__)
    end

    def lu(_, a, _) do
      a
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.LinAlg.lu()
      |> Nx.backend_transfer(__MODULE__)
    end

    def triangular_solve(_, a, b, _) do
      a
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.LinAlg.triangular_solve(Nx.backend_transfer(b, BinaryBackend))
      |> Nx.backend_transfer(__MODULE__)
    end

    def gather(_, t, indices, opts) do
      send(self(), {:called_default_impl, :gather})

      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.gather(indices, opts)
      |> Nx.backend_transfer(__MODULE__)
    end

    def broadcast(_, t, shape, axes) do
      send(self(), {:called_default_impl, :broadcast})

      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.broadcast(shape, axes: axes)
      |> Nx.backend_transfer(__MODULE__)
    end

    def reshape(out, t) do
      send(self(), {:called_default_impl, :reshape})

      t
      |> Nx.backend_transfer(BinaryBackend)
      |> Nx.reshape(out.shape)
      |> Nx.backend_transfer(__MODULE__)
    end

    def dot(_, a, _, _, b, _, _) do
      send(self(), {:called_default_impl, :dot})

      out =
        Nx.dot(
          Nx.backend_transfer(a, BinaryBackend),
          Nx.backend_transfer(b, BinaryBackend)
        )

      Nx.backend_transfer(out, __MODULE__)
    end
  end

  defn det_print(t) do
    t
    |> Nx.LinAlg.determinant()
    |> print_expr()
  end

  describe "optional callbacks (def)" do
    test "calls the default impl if specific is not present" do
      a = Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], backend: NonCustomImplTestBackend)
      b = Nx.tensor([1, 2, 3], backend: NonCustomImplTestBackend)

      x = Nx.LinAlg.solve(a, b)

      assert Nx.all_close(x, Nx.backend_transfer(b, Nx.BinaryBackend))
    end

    test "calls the custom impl if it is present" do
      a = Nx.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], backend: CustomImplTestBackend)
      b = Nx.tensor([1, 2, 3], backend: CustomImplTestBackend)

      Nx.LinAlg.solve(a, b)

      assert_receive :called_custom_impl
    end
  end

  describe "optional callbacks (defn)" do
    test "calls the custom impl if it exists" do
      a = Nx.tensor([[1, 1], [2, 1]], backend: CustomImplTestBackend)

      Nx.LinAlg.determinant(a)

      assert_receive :called_custom_impl
    end

    test "QR gradient uses the signs chosen by the backend" do
      a = Nx.tensor([[1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])

      # Since Q has orthonormal columns, the squared norms of R and A are equal.
      grad =
        Nx.Defn.grad(fn x ->
          {_, r} = Nx.LinAlg.qr(x)
          Nx.sum(Nx.multiply(r, r))
        end)

      input = Nx.backend_copy(a, CustomImplTestBackend)
      {first, second} = Nx.Defn.value_and_grad(input, grad, &Nx.sum/1)

      assert_receive :called_custom_impl
      Nx.Testing.assert_all_close(first, Nx.multiply(a, 2))
      Nx.Testing.assert_all_close(second, Nx.broadcast(2.0, Nx.shape(a)))
    end

    test "SVD gradient uses the signs chosen by the backend" do
      a = Nx.tensor([[3.0, 1.0], [1.0, 2.0], [0.5, 1.0]], type: :f64)
      u_weights = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], type: :f64)
      vt_weights = Nx.tensor([[1.0, -2.0], [3.0, 4.0]], type: :f64)

      loss = fn {u, s, vt} ->
        Nx.sum(Nx.multiply(u, u_weights))
        |> Nx.add(Nx.sum(s))
        |> Nx.add(Nx.sum(Nx.multiply(vt, vt_weights)))
      end

      svd = &Nx.LinAlg.svd(&1, full_matrices?: false)

      assert_backend_grad(
        a,
        svd,
        &(&1 |> svd.() |> CustomImplTestBackend.flip_svd()),
        loss
      )
    end

    test "eigh gradient uses the signs chosen by the backend" do
      a = Nx.tensor([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]], type: :f64)
      weights = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f64)

      loss = fn {eigenvals, eigenvecs} ->
        Nx.add(Nx.sum(eigenvals), Nx.sum(Nx.multiply(eigenvecs, weights)))
      end

      assert_backend_grad(
        a,
        &Nx.LinAlg.eigh/1,
        &(&1 |> Nx.LinAlg.eigh() |> CustomImplTestBackend.flip_eigh()),
        loss
      )
    end

    test "LU gradient uses the factors chosen by the backend" do
      # The default implementation swaps rows here, the backend does not.
      a = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], type: :f64)
      l_weights = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f64)
      u_weights = Nx.tensor([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]], type: :f64)

      loss = fn {_p, l, u} ->
        Nx.add(Nx.sum(Nx.multiply(l, l_weights)), Nx.sum(Nx.multiply(u, u_weights)))
      end

      assert_backend_grad(
        a,
        &Nx.LinAlg.lu/1,
        &CustomImplTestBackend.lu_without_pivoting/1,
        loss
      )
    end

    test "calls the default impl if custom does not exist" do
      a = Nx.tensor([[1, 1], [2, 1]], backend: NonCustomImplTestBackend)

      d = Nx.LinAlg.determinant(a)

      assert Nx.all_close(d, Nx.tensor(-1.0))
    end
  end

  # Differentiates `loss` over the output of `decompose` on the custom backend,
  # which returns other valid factors than the default implementation. The
  # expected gradient comes from `reference`, a function that computes the same
  # factors as the backend and goes through the default gradient rules.
  defp assert_backend_grad(input, decompose, reference, loss) do
    expected = Nx.Defn.grad(input, fn x -> x |> reference.() |> loss.() end)

    actual =
      input
      |> Nx.backend_copy(CustomImplTestBackend)
      |> Nx.Defn.grad(fn x -> x |> decompose.() |> loss.() end)

    assert_receive :called_custom_impl
    Nx.Testing.assert_all_close(actual, expected)
  end

  describe "inspect" do
    for backend <- [NonCustomImplTestBackend, CustomImplTestBackend] do
      test "works with defn call for backend #{backend}" do
        assert ExUnit.CaptureIO.capture_io(fn ->
                 assert 0 ==
                          {3, 3}
                          |> Nx.iota(backend: unquote(backend))
                          |> det_print()
                          |> Nx.backend_transfer(Nx.BinaryBackend)
                          |> Nx.sum()
                          |> Nx.to_number()
               end) =~ """
               #Nx.Tensor<
                 f32
               \s\s
                 Nx.Defn.Expr
                 parameter a:0                                 s32[3][3]
                 b = block %Nx.Block.LinAlg.Determinant{}, a   f32
               >
               """
      end
    end

    test "works with direct call" do
      assert ExUnit.CaptureIO.capture_io(fn ->
               Nx.Defn.jit(&det_print/1).(Nx.iota({3, 3}))
             end) =~
               """
               #Nx.Tensor<
                 f32
               \s\s
                 Nx.Defn.Expr
                 parameter a:0                                 s32[3][3]
                 b = block %Nx.Block.LinAlg.Determinant{}, a   f32
               >
               """
    end
  end
end
