defmodule EXLA.LoggerTest do
  use ExUnit.Case, async: false

  describe "restart" do
    test "restarting EXLA.Logger does not abort the VM" do
      old_pid = Process.whereis(EXLA.Logger)
      assert is_pid(old_pid)

      ref = Process.monitor(old_pid)
      Process.exit(old_pid, :kill)
      assert_receive {:DOWN, ^ref, :process, ^old_pid, :killed}

      new_pid = wait_for_logger(old_pid)
      assert is_pid(new_pid)
      assert new_pid != old_pid
    end

    test "start_log_sink can be called again" do
      assert :ok = EXLA.NIF.start_log_sink(self())
      assert :ok = EXLA.NIF.start_log_sink(Process.whereis(EXLA.Logger))
    end

    test "ignores unknown messages" do
      pid = Process.whereis(EXLA.Logger)
      send(pid, :unexpected)
      assert :sys.get_state(pid) == :unused_state
      assert Process.whereis(EXLA.Logger) == pid
    end
  end

  defp wait_for_logger(old_pid, attempts \\ 50) do
    case Process.whereis(EXLA.Logger) do
      pid when is_pid(pid) and pid != old_pid ->
        pid

      _ when attempts > 0 ->
        Process.sleep(20)
        wait_for_logger(old_pid, attempts - 1)

      _ ->
        flunk("EXLA.Logger was not restarted")
    end
  end
end
