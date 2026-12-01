"""SshSessionChannel: adapter-held key; never exposes PEM to agent workspace."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from multivac_rsi.compute.ssh_channel import SshSessionChannel, SshTarget, ssh_channel_from_machine_entry
from multivac_rsi.compute.ssh_channel import _transport_environment


def test_windows_ssh_startup_environment_preserves_profile_without_provider_keys():
    environment = {'PATH': 'ssh-bin', 'SYSTEMROOT': 'C:/Windows', 'USERPROFILE': 'C:/Users/test',
        'RSI_DRIVER_KEY': 'private-provider-key', 'RJOB_TOKEN': 'private-scheduler-key'}
    with patch('multivac_rsi.compute.ssh_channel.os', SimpleNamespace(name='nt', environ=environment)):
        selected = _transport_environment()
    assert selected['SYSTEMROOT'] == 'C:/Windows' and selected['USERPROFILE'] == 'C:/Users/test'
    assert 'private-provider-key' not in selected.values() and 'private-scheduler-key' not in selected.values()


def test_ssh_channel_builds_argv_with_temp_identity():
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nfake\n-----END OPENSSH PRIVATE KEY-----\n"
    ch = SshSessionChannel(
        SshTarget(
            host="cluster.example",
            user="root",
            port=22,
            identity_pem=pem,
        )
    )
    ident = ch._ensure_identity()
    assert ident is not None and ident.is_file()
    assert ident.read_text(encoding="utf-8") == pem
    assert "workspace" not in str(ident).lower()

    fake = MagicMock()
    fake.returncode = 0
    fake.stdout = "hold-ok\n"
    fake.stderr = ""
    with patch("multivac_rsi.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"):
        with patch("multivac_rsi.compute.ssh_channel.subprocess.run", return_value=fake) as run:
            res = ch.run(["echo", "hold-ok"], timeout_s=10)
    assert res.exit_code == 0 and "hold-ok" in res.stdout
    cmd = run.call_args[0][0]
    assert cmd[0] == "/usr/bin/ssh"
    assert "-i" in cmd
    assert "ForwardAgent=no" in cmd
    assert f"{ch.target.user}@{ch.target.host}" in cmd
    assert cmd[-1] == "echo hold-ok"
    assert "BEGIN" not in " ".join(cmd)

    ch.close()
    assert not ident.exists()


def test_ssh_channel_from_machine_entry_no_keys_in_entry():
    entry = {
        "host": "cluster.example",
        "port": 22,
        "user": "job",
        "protocol": "ssh",
        "lease_id": "lease-x",
    }
    ch = ssh_channel_from_machine_entry(entry, identity_file="/host-only/id_rsa")
    assert ch.target.host == "cluster.example"
    assert ch.target.identity_file == Path("/host-only/id_rsa")
    assert "key" not in entry


def test_ssh_channel_refuses_empty_argv():
    ch = SshSessionChannel(SshTarget(host="127.0.0.1", user="job"))
    try:
        ch.run([], timeout_s=1)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_ssh_channel_sends_secret_script_on_stdin_not_argv():
    ch = SshSessionChannel(SshTarget(host="cluster.example", user="job"))
    fake = MagicMock(returncode=0, stdout="ok\n", stderr="")
    script = "export OPENAI_API_KEY=sensitive-test-key\nexec python3 -V\n"
    with patch("multivac_rsi.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"):
        with patch("multivac_rsi.compute.ssh_channel.subprocess.run", return_value=fake) as run:
            result = ch.run(["bash", "-s"], timeout_s=10, stdin_text=script)
    assert result.exit_code == 0
    assert "sensitive-test-key" not in " ".join(run.call_args.args[0])
    assert run.call_args.kwargs["input"] == script


def test_the_channel_argv_carries_a_connect_and_a_dead_peer_deadline():
    """A tunnel carries no command whose wall could expire, so ssh's own
    deadlines are the only thing that can end it. Before 2026-11-01 the argv
    had neither, and a pod agent session sat idle for 6h08m holding an H200."""
    argv = SshSessionChannel(SshTarget(host="pod", user="root"))._ssh_base()
    assert "ConnectTimeout=45" in argv
    assert "ServerAliveInterval=30" in argv
    assert "ServerAliveCountMax=6" in argv

    tuned = SshSessionChannel(
        SshTarget(host="pod", user="root", connect_timeout_s=10,
                  keepalive_interval_s=5, keepalive_max_misses=2)
    )._ssh_base()
    assert "ConnectTimeout=10" in tuned
    assert "ServerAliveInterval=5" in tuned
    assert "ServerAliveCountMax=2" in tuned


def test_a_connect_failure_is_retried_because_nothing_ran_remotely():
    from multivac_rsi.compute.ssh_channel import ExecResult

    refused = ExecResult(exit_code=255, stdout="",
                         stderr="ssh: connect to host pod port 22: Connection refused",
                         duration_s=0.2)
    ran = ExecResult(exit_code=0, stdout="ok", stderr="", duration_s=0.3)
    outcomes = [refused, refused, ran]
    seen = []

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return outcomes[len(seen) - 1]

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        result = ch.run(["true"], 600)
    assert result is ran
    assert len(seen) == 3


def test_a_failure_from_the_remote_command_is_never_retried():
    """Retrying what already ran could repeat a side effect, so the condition is
    proof that ssh never established the session -- not merely that it failed."""
    from multivac_rsi.compute.ssh_channel import ExecResult

    for outcome in (
        ExecResult(exit_code=1, stdout="", stderr="train.py: no such file", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="the unit exited 255 on its own", duration_s=0.2),
        ExecResult(exit_code=255, stdout="partial output", stderr="connection refused", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="Permission denied (publickey).", duration_s=0.2),
    ):
        seen = []

        def attempt(self, argv, timeout_s, stdin_text, _outcome=outcome):
            seen.append(timeout_s)
            return _outcome

        ch = SshSessionChannel(SshTarget(host="pod", user="root"))
        with patch.object(SshSessionChannel, "_attempt", attempt), \
             patch("multivac_rsi.compute.ssh_channel.time.sleep"):
            assert ch.run(["true"], 600) is outcome
        assert seen == [600], "retried %r" % (outcome.stderr,)


def test_a_retry_never_outlives_the_wall_the_caller_asked_for():
    """A caller that asked for N seconds must not wait 2N because ssh retried."""
    from multivac_rsi.compute.ssh_channel import ExecResult

    refused = ExecResult(exit_code=255, stdout="",
                         stderr="ssh: connect to host pod port 22: Connection timed out",
                         duration_s=45.0)
    seen = []
    clock = iter([0.0, 0.0, 600.0, 600.0, 600.0])

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return refused

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("multivac_rsi.compute.ssh_channel.time.monotonic", lambda: next(clock)), \
         patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        assert ch.run(["true"], 60) is refused
    assert seen == [60], "a retry started after the caller's wall was spent"


# ── inactivity deadline ───────────────────────────────────────────────────────
# A wedged remote application answers keepalives like a healthy one, so these
# cover the only signals that tell them apart: bytes arriving from the command,
# and an out-of-band probe of the device the lease holds.


def _local_channel(**target) -> SshSessionChannel:
    """A channel whose transport is the local shell, so the remote command runs here."""
    channel = SshSessionChannel(SshTarget(host="cluster.example", user="root", **target))
    channel._ssh_base = lambda: ["/bin/sh", "-c"]  # type: ignore[method-assign]
    return channel


def test_inactivity_deadline_ends_a_command_that_stopped_producing_output():
    channel = _local_channel(inactivity_timeout_s=1)
    result = channel.run(["sh", "-c", "printf progress; sleep 30"], timeout_s=30)
    assert result.timed_out and result.exit_code == 124
    assert "progress" in result.stdout  # what it did manage to say is kept
    assert "no progress" in result.stderr and "wedged" in result.stderr
    assert result.duration_s < 20  # the wall was 30s; the deadline is what fired


def test_inactivity_deadline_leaves_a_command_that_keeps_producing_output():
    channel = _local_channel(inactivity_timeout_s=2)
    result = channel.run(["sh", "-c", "for i in 1 2 3 4 5 6; do printf .; sleep 0.4; done"],
                         timeout_s=30)
    assert result.exit_code == 0 and not result.timed_out
    assert result.stdout == "......"


def test_liveness_probe_extends_a_quiet_command_that_is_still_working():
    calls = []
    channel = _local_channel(inactivity_timeout_s=1)
    channel.liveness = lambda: calls.append(1) or True
    result = channel.run(["sh", "-c", "sleep 4; printf done"], timeout_s=30)
    assert result.exit_code == 0 and not result.timed_out and result.stdout == "done"
    assert calls, "a command silent for longer than the deadline must consult the probe"


def test_liveness_probe_reporting_an_idle_device_ends_the_command():
    channel = _local_channel(inactivity_timeout_s=1)
    channel.liveness = lambda: False
    result = channel.run(["sh", "-c", "sleep 30"], timeout_s=30)
    assert result.timed_out and result.exit_code == 124
    assert "idle device" in result.stderr
    assert result.duration_s < 20


def test_a_probe_that_cannot_answer_does_not_disable_the_deadline_forever():
    attempts = []

    def unavailable():
        attempts.append(1)
        raise RuntimeError("nvidia-smi unavailable")

    channel = _local_channel(inactivity_timeout_s=1, inactivity_unknown_limit=2)
    channel.liveness = unavailable
    result = channel.run(["sh", "-c", "sleep 30"], timeout_s=30)
    assert result.timed_out and result.exit_code == 124
    assert "did not answer" in result.stderr
    # The deadline applied, but only after the probe had been given its chances.
    assert len(attempts) >= 2 and result.duration_s < 20


def test_without_an_inactivity_timeout_the_wall_stays_the_only_deadline():
    channel = _local_channel()
    assert channel.target.inactivity_timeout_s == 0
    result = channel.run(["sh", "-c", "sleep 30"], timeout_s=2)
    assert result.timed_out and result.exit_code == 124
    assert "timed out after 2s" in result.stderr


# ── transient handshake / dial retries & run_io retries ──────────────────────


def test_run_retries_on_bastion_handshake_timeout():
    from multivac_rsi.compute.ssh_channel import ExecResult

    handshake = ExecResult(
        exit_code=255,
        stdout="",
        stderr="Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: read tcp 10.0.0.2:41234->10.0.0.1:22: i/o timeout",
        duration_s=15.0,
    )
    ok = ExecResult(exit_code=0, stdout="ok\n", stderr="", duration_s=0.1)
    outcomes = [handshake, ok]
    seen = []

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return outcomes[len(seen) - 1]

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        result = ch.run(["true"], 90)
    assert result is ok
    assert len(seen) == 2


def test_run_retries_on_bastion_dial_timeout():
    from multivac_rsi.compute.ssh_channel import ExecResult

    dial = ExecResult(
        exit_code=255,
        stdout="",
        stderr="Dial subject 10.0.0.1:22: i/o timeout",
        duration_s=15.0,
    )
    ok = ExecResult(exit_code=0, stdout="ok\n", stderr="", duration_s=0.1)
    outcomes = [dial, ok]
    seen = []

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return outcomes[len(seen) - 1]

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        result = ch.run(["true"], 90)
    assert result is ok
    assert len(seen) == 2


def test_run_does_not_retry_bare_io_timeout_or_auth_or_stdout_or_non_255():
    from multivac_rsi.compute.ssh_channel import ExecResult

    for outcome in (
        ExecResult(exit_code=255, stdout="", stderr="read tcp 10.0.0.2:12345->10.0.0.1:8080: i/o timeout", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="Permission denied (publickey).", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="Host key verification failed.", duration_s=0.2),
        ExecResult(exit_code=255, stdout="partial", stderr="ssh: handshake failed: EOF", duration_s=0.2),
        ExecResult(exit_code=1, stdout="", stderr="ssh: handshake failed: remote failure", duration_s=0.2),
    ):
        seen = []

        def attempt(self, argv, timeout_s, stdin_text, _outcome=outcome):
            seen.append(timeout_s)
            return _outcome

        ch = SshSessionChannel(SshTarget(host="pod", user="root"))
        with patch.object(SshSessionChannel, "_attempt", attempt), \
             patch("multivac_rsi.compute.ssh_channel.time.sleep"):
            assert ch.run(["true"], 90) is outcome
        assert seen == [90], f"unexpectedly retried {outcome!r}"


def test_run_io_uncontrolled_retries_when_no_bytes_written_and_preserves_handles(tmp_path):
    in_file = tmp_path / "in.bin"
    out_file = tmp_path / "out.bin"
    in_file.write_bytes(b"payload-bytes")

    seen_inputs = []
    calls = 0

    def fake_run(cmd, *, stdin, stdout, stderr, timeout, env):
        nonlocal calls
        calls += 1
        seen_inputs.append(stdin.read())
        if calls == 1:
            return SimpleNamespace(
                returncode=255,
                stderr=b"Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: i/o timeout",
            )
        stdout.write(b"downloaded-bytes")
        return SimpleNamespace(returncode=0, stderr=b"")

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch("multivac_rsi.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"), \
         patch("multivac_rsi.compute.ssh_channel.subprocess.run", side_effect=fake_run), \
         patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        res = ch.run_io(["cat"], 90, input_path=in_file, output_path=out_file)

    assert res.exit_code == 0
    assert calls == 2
    assert seen_inputs == [b"payload-bytes", b"payload-bytes"]
    assert out_file.read_bytes() == b"downloaded-bytes"


def test_run_io_uncontrolled_does_not_retry_if_output_written_or_auth_or_non_255(tmp_path):
    for scenario in ("partial_output", "permission_denied", "non_255"):
        out_file = tmp_path / f"out-{scenario}.bin"
        calls = 0

        def fake_run(cmd, *, stdin, stdout, stderr, timeout, env, _scenario=scenario):
            nonlocal calls
            calls += 1
            if _scenario == "partial_output":
                stdout.write(b"partial")
                return SimpleNamespace(returncode=255, stderr=b"Dial subject 10.0.0.1:22: i/o timeout")
            if _scenario == "permission_denied":
                return SimpleNamespace(returncode=255, stderr=b"Permission denied (publickey).")
            return SimpleNamespace(returncode=1, stderr=b"ssh: handshake failed")

        ch = SshSessionChannel(SshTarget(host="pod", user="root"))
        with patch("multivac_rsi.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"), \
             patch("multivac_rsi.compute.ssh_channel.subprocess.run", side_effect=fake_run), \
             patch("multivac_rsi.compute.ssh_channel.time.sleep"):
            res = ch.run_io(["cat"], 90, output_path=out_file)

        assert calls == 1, f"unexpectedly retried {scenario}"
        assert res.exit_code == (1 if scenario == "non_255" else 255)


def test_run_io_controlled_retries_on_connect_failure_and_stops_when_bytes_moved(tmp_path):
    import sys
    from multivac_rsi.compute.backend import TransferControl

    counter = tmp_path / "count.txt"
    out_ok = tmp_path / "ok.bin"
    script_ok = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(counter)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "if n == 1:\n"
        "    sys.stderr.write('Dial subject 10.0.0.1:22: i/o timeout\\n')\n"
        "    sys.exit(255)\n"
        "sys.stdout.buffer.write(b'streamed-ok')\n"
    )
    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    ch._ssh_base = lambda: [sys.executable, "-c", script_ok]  # type: ignore[method-assign]
    with patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        res = ch.run_io(["pack"], 90, output_path=out_ok, control=TransferControl())
    assert res.exit_code == 0
    assert int(counter.read_text()) == 2
    assert out_ok.read_bytes() == b"streamed-ok"

    # Must NOT retry once any byte has moved
    counter_partial = tmp_path / "count_partial.txt"
    out_partial = tmp_path / "partial.bin"
    script_partial = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(counter_partial)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "sys.stdout.buffer.write(b'x')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.write('Dial subject 10.0.0.1:22: i/o timeout\\n')\n"
        "sys.exit(255)\n"
    )
    ch2 = SshSessionChannel(SshTarget(host="pod", user="root"))
    ch2._ssh_base = lambda: [sys.executable, "-c", script_partial]  # type: ignore[method-assign]
    with patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        res2 = ch2.run_io(["pack"], 90, output_path=out_partial, control=TransferControl())
    assert res2.exit_code == 255
    assert int(counter_partial.read_text()) == 1

    # Must NOT retry on Permission denied or non-255 exit
    for err_msg, code in (("Permission denied (publickey).", 255), ("ssh: handshake failed", 1)):
        c_no = tmp_path / f"count_no_{code}.txt"
        out_no = tmp_path / f"no_{code}.bin"
        script_no = (
            "import pathlib, sys\n"
            f"p = pathlib.Path({str(c_no)!r})\n"
            "n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "p.write_text(str(n))\n"
            f"sys.stderr.write({err_msg!r})\n"
            f"sys.exit({code})\n"
        )
        ch3 = SshSessionChannel(SshTarget(host="pod", user="root"))
        ch3._ssh_base = lambda _s=script_no: [sys.executable, "-c", _s]  # type: ignore[method-assign]
        with patch("multivac_rsi.compute.ssh_channel.time.sleep"):
            res3 = ch3.run_io(["pack"], 90, output_path=out_no, control=TransferControl())
        assert res3.exit_code == code
        assert int(c_no.read_text()) == 1


def test_run_io_controlled_retries_input_path_after_pipe_write_and_stops_on_output(tmp_path):
    import sys
    from multivac_rsi.compute.backend import TransferCancelled, TransferControl

    small_file = tmp_path / "payload.bin"
    small_file.write_bytes(b"small-upload-payload")
    counter = tmp_path / "upload_count.txt"
    received = tmp_path / "received.bin"
    progress_events: list[tuple[int, int | None]] = []

    script_upload = (
        "import pathlib, sys, time\n"
        f"p = pathlib.Path({str(counter)!r})\n"
        f"out = pathlib.Path({str(received)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "if n == 1:\n"
        "    # Give parent time to flush small_file into the local OS pipe buffer (moved > 0) before ssh exits 255.\n"
        "    time.sleep(0.15)\n"
        "    sys.stderr.write('Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: read tcp 10.0.0.2:41234->10.0.0.1:22: i/o timeout\\n')\n"
        "    sys.exit(255)\n"
        "out.write_bytes(sys.stdin.buffer.read())\n"
    )
    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    ch._ssh_base = lambda: [sys.executable, "-c", script_upload]  # type: ignore[method-assign]
    ctrl = TransferControl(progress=lambda moved, total: progress_events.append((moved, total)))
    with patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        res = ch.run_io(["unpack"], 90, input_path=small_file, control=ctrl)
    assert res.exit_code == 0
    assert int(counter.read_text()) == 2
    assert received.read_bytes() == b"small-upload-payload"
    assert progress_events.count((len(b"small-upload-payload"), len(b"small-upload-payload"))) == 2

    # Output written before exit 255 must still NOT retry.
    out_counter = tmp_path / "out_count.txt"
    out_file = tmp_path / "partial_out.bin"
    script_out = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(out_counter)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "sys.stdout.buffer.write(b'partial-byte')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.write('Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: read tcp 10.0.0.2:41234->10.0.0.1:22: i/o timeout\\n')\n"
        "sys.exit(255)\n"
    )
    ch2 = SshSessionChannel(SshTarget(host="pod", user="root"))
    ch2._ssh_base = lambda: [sys.executable, "-c", script_out]  # type: ignore[method-assign]
    with patch("multivac_rsi.compute.ssh_channel.time.sleep"):
        res2 = ch2.run_io(["pack"], 90, output_path=out_file, control=TransferControl())
    assert res2.exit_code == 255
    assert int(out_counter.read_text()) == 1
    assert out_file.read_bytes() == b"partial-byte"

    # Cancellation checked before sleeping/retrying on connect-phase failure.
    cancel_counter = tmp_path / "cancel_count.txt"
    script_cancel = (
        "import pathlib, sys, time\n"
        f"p = pathlib.Path({str(cancel_counter)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "time.sleep(0.15)\n"
        "sys.stderr.write('Dial subject 10.0.0.1:22: i/o timeout\\n')\n"
        "sys.exit(255)\n"
    )
    checks = 0

    def cancel_after_first():
        nonlocal checks
        checks += 1
        return checks >= 1

    ch3 = SshSessionChannel(SshTarget(host="pod", user="root"))
    ch3._ssh_base = lambda: [sys.executable, "-c", script_cancel]  # type: ignore[method-assign]
    ctrl_cancel = TransferControl(cancelled=cancel_after_first)
    try:
        with patch("multivac_rsi.compute.ssh_channel.time.sleep") as sleep_mock:
            ch3.run_io(["unpack"], 90, input_path=small_file, control=ctrl_cancel)
        assert False, "expected TransferCancelled"
    except TransferCancelled:
        pass
    assert int(cancel_counter.read_text()) == 1
    sleep_mock.assert_not_called()
