defmodule EXLA.ClientTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureLog

  doctest EXLA.Client

  describe "get_supported_platforms/0" do
    test "returns supported platforms with device information" do
      %{host: _} = EXLA.Client.get_supported_platforms()
    end
  end

  describe "fetch!/1" do
    test "raises in the caller if the client cannot be built" do
      clients = Application.fetch_env!(:exla, :clients)
      invalid_host = [platform: :host, default_device_id: -1]
      Application.put_env(:exla, :clients, [invalid_host: invalid_host] ++ clients)
      on_exit(fn -> Application.put_env(:exla, :clients, clients) end)

      pid = Process.whereis(EXLA.Client)

      log =
        capture_log(fn ->
          assert_raise ArgumentError, ~r/client :invalid_host/, fn ->
            EXLA.Client.fetch!(:invalid_host)
          end
        end)

      assert log =~ "could not build EXLA client :invalid_host"
      assert log =~ "EXLA.Client.build_client/2"
      assert Process.whereis(EXLA.Client) == pid
      assert %EXLA.Client{name: :other_host} = EXLA.Client.fetch!(:other_host)
    end
  end

  describe "build_client/2" do
    test "unknown platform names the client and the supported platforms" do
      exception =
        assert_raise ArgumentError, fn ->
          EXLA.Client.build_client(:diag, platform: :not_a_platform)
        end

      assert exception.message =~ "client :diag"
      assert exception.message =~ ":not_a_platform"
      assert exception.message =~ ":host"
    end

    test "invalid default device names the client and platform" do
      exception =
        assert_raise ArgumentError, fn ->
          EXLA.Client.build_client(:diag, platform: :host, default_device_id: -1)
        end

      assert exception.message =~ "client :diag"
      assert exception.message =~ ":host"
      assert exception.message =~ "-1"
    end
  end
end
