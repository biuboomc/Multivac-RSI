"""The predicate the signaller cannot do without.

``Host.stop_model_service`` is the only place in the platform that sends a
*terminating* signal to a PID read out of a file (``child_runs`` sends signal
0 to a recorded PID, which asks whether it exists rather than ending it), and
the file is
``serve.serve_pid_path(port)`` -- ``/tmp/model-serve-<port>.pid``, a fixed path
in storage the deployment shares. Every other reader of that same file
(``driver_services.process_identity.PROBE_SOURCE``) already refuses a symlink,
an over-long file, a non-numeric body and a PID below 1, because a crashed
server, a recycled PID or a second deployment on the same port can each leave
it naming the wrong process. Reading the wrong PID returns a wrong answer;
*signalling* the wrong PID ends an unrelated process -- and 0 names the
sender's whole process group while -1 names everything the UID can reach.

These clauses drive the guard directly and never signal anything: the guard
resolves and refuses, and the signalling in ``stop_model_service`` happens
after it. A clause that handed a live PID to something that signals would be
the very accident this file exists to prevent.
"""
import json
import ast as _ast
import os
import subprocess
import sys
import time

import pytest

from multivac_rsi.host import SERVE_PID_GUARD, _serve_stop_source


@pytest.fixture
def guard():
    namespace = {}
    exec(SERVE_PID_GUARD, namespace)
    return namespace


def pid_file(tmp_path, body):
    path = tmp_path / 'model-serve-8111.pid'
    path.write_bytes(body if isinstance(body, bytes) else str(body).encode())
    return path

def _imported_modules(source):
    """Every module the program imports, however the import is written.

    ``'import signal' not in source`` passed on
    ``import pathlib, signal, sys``: the name was there and the spelling was
    not. A set of names does not depend on how the line is laid out.
    """
    found = set()
    for node in _ast.walk(_ast.parse(source)):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                found.add(alias.name.split('.')[0])
        elif isinstance(node, _ast.ImportFrom) and node.module:
            found.add(node.module.split('.')[0])
            for alias in node.names:
                found.add('%s.%s' % (node.module.split('.')[0], alias.name))
    return found


def _sends_a_signal(source):
    """Does this program call anything that signals a process?

    Catches ``os.kill(...)``, ``kill(...)`` after ``from os import kill``, and
    ``os.killpg``. Not a proof of absence -- an alias through a variable would
    slip past -- but it no longer depends on the exact spelling of a line.
    """
    for node in _ast.walk(_ast.parse(source)):
        if not isinstance(node, _ast.Call):
            continue
        func = node.func
        if isinstance(func, _ast.Attribute) and func.attr in ('kill', 'killpg'):
            return True
        if isinstance(func, _ast.Name) and func.id in ('kill', 'killpg',
                                                       'signal_unless_gone'):
            return True
    return False


def test_a_pid_of_zero_is_refused_because_it_names_the_senders_process_group(guard, tmp_path):
    """kill(0, SIGKILL) ends every process in the sender's group, not a server."""
    with pytest.raises(ValueError, match='process group'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, 0)))


def test_a_pid_of_one_is_refused_because_it_names_init(guard, tmp_path):
    with pytest.raises(ValueError, match='init'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, 1)))


def test_a_negative_pid_is_refused_before_it_can_name_a_process_group(guard, tmp_path):
    """int() accepts '-1'; str.isdigit() does not, which is why the check is isdigit."""
    with pytest.raises(ValueError, match='does not hold a PID'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, -1)))


def test_a_body_that_is_not_a_number_is_refused(guard, tmp_path):
    with pytest.raises(ValueError, match='does not hold a PID'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, b'wat\n')))


def test_an_over_long_file_is_refused_rather_than_parsed(guard, tmp_path):
    """The same 32-byte bound the identity probe uses on this file."""
    with pytest.raises(ValueError, match='does not hold a PID'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, b'9' * 40)))


def test_a_symlink_is_refused(guard, tmp_path):
    """Deployment storage is shared, so the path can be pointed elsewhere."""
    real = pid_file(tmp_path, os.getpid())
    link = tmp_path / 'link.pid'
    link.symlink_to(real)
    with pytest.raises(ValueError, match='symlink'):
        guard['resolve_serve_pid'](str(link))


def test_the_signalling_process_itself_is_refused(guard, tmp_path):
    """Safe to assert: the guard resolves and refuses, it never signals."""
    with pytest.raises(ValueError, match='signalling process or its parent'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, os.getpid())))


def test_the_parent_of_the_signalling_process_is_refused(guard, tmp_path):
    with pytest.raises(ValueError, match='signalling process or its parent'):
        guard['resolve_serve_pid'](str(pid_file(tmp_path, os.getppid())))


def test_a_pid_that_is_gone_is_not_an_error_but_has_no_ticks(guard, tmp_path):
    """A reload after the server already exited is the same request as before it."""
    dead = subprocess.Popen([sys.executable, '-c', ''])
    dead.wait()
    pid, ticks = guard['resolve_serve_pid'](str(pid_file(tmp_path, dead.pid)))
    assert pid == dead.pid
    assert ticks is None


def test_a_live_process_resolves_to_its_start_ticks(guard, tmp_path):
    """The positive case, and where the anti-recycling comparison comes from."""
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        pid, ticks = guard['resolve_serve_pid'](str(pid_file(tmp_path, child.pid)))
        assert pid == child.pid
        assert ticks is not None and ticks.isdigit()
    finally:
        child.kill()
        child.wait()


def _program_body(source):
    """The program, without the guard it embeds.

    Both of the clauses below once read the whole source and so matched the
    guard's own ``def resolve_serve_pid`` and its refusal text instead of the
    program's calls. Two mutations survived because of it. A substring test is
    only as narrow as the text it reads.
    """
    assert SERVE_PID_GUARD in source, 'the guard must be embedded'
    return source.split(SERVE_PID_GUARD, 1)[1]


def test_the_stop_program_resolves_before_it_signals(guard):
    """Order, not presence: a guard computed after the signal guards nothing."""
    body = _program_body(_serve_stop_source())
    tree = _ast.parse(body)

    # By the syntax tree, not by a substring index: the helper's own
    # definition now sits above the resolve call, so an index finds the def
    # and reports the wrong order. A call is a Call node; a def is not.
    def calls_to(name, inside_helper=False):
        seen = []
        for node in _ast.walk(tree):
            if not isinstance(node, _ast.FunctionDef):
                continue
            if (node.name == 'signal_unless_gone') != inside_helper:
                continue
            for inner in _ast.walk(node):
                if (isinstance(inner, _ast.Call)
                        and isinstance(inner.func, _ast.Name)
                        and inner.func.id == name):
                    seen.append(inner.lineno)
        for node in tree.body:
            if isinstance(node, _ast.FunctionDef):
                continue
            for inner in _ast.walk(node):
                if (isinstance(inner, _ast.Call)
                        and isinstance(inner.func, _ast.Name)
                        and inner.func.id == name):
                    seen.append(inner.lineno)
        return sorted(seen)

    resolving = calls_to('resolve_serve_pid')
    signalling = calls_to('signal_unless_gone')
    assert resolving, 'the program must resolve, not read the PID itself'
    assert signalling, 'the program must signal through the helper'
    assert min(resolving) < min(signalling), (
        'the signal must not be reachable before the guard: resolve at %s, '
        'signal at %s' % (resolving, signalling))


def test_a_server_that_goes_on_sigterm_is_not_escalated_to_sigkill(guard, tmp_path):
    """The decision driven, not read.

    A process that ended politely must not be sent SIGKILL: by then the PID
    may be someone else's. A substring assertion over the program could not
    tell this apart from ``if True:`` -- a mutation that did exactly that
    survived until this clause existed.
    """
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        path = pid_file(tmp_path, child.pid)
        pid, ticks = guard['resolve_serve_pid'](str(path))
        done = _run_stop(path, pid, ticks)
        assert done.returncode == 0, done.stderr[-400:]
        assert json.loads(done.stdout) == {'stopped': True, 'pid': pid, 'killed': False,
                                           'alive_after': False}
        assert child.wait(timeout=10) is not None, 'SIGTERM should have ended it'
        assert not path.exists(), 'a completed stop takes the file away'
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_a_server_that_ignores_sigterm_is_escalated(guard, tmp_path):
    """The other half: the grace passes, the process is still the same one."""
    ready = tmp_path / 'handler-installed'
    child = subprocess.Popen([sys.executable, '-c',
                              'import pathlib, signal, sys, time\n'
                              'signal.signal(signal.SIGTERM, lambda *a: None)\n'
                              'pathlib.Path(sys.argv[1]).write_text(\'ok\')\n'
                              'time.sleep(30)', str(ready)])
    try:
        for _ in range(200):
            if ready.exists():
                break
            time.sleep(0.05)
        assert ready.exists(), 'the child never installed its SIGTERM handler'
        path = pid_file(tmp_path, child.pid)
        pid, ticks = guard['resolve_serve_pid'](str(path))
        done = _run_stop(path, pid, ticks)
        assert done.returncode == 0, done.stderr[-400:]
        value = json.loads(done.stdout)
        assert value['killed'] is True, value
        assert value['alive_after'] is False, value
        assert child.wait(timeout=10) is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_escalation_is_allowed_for_the_process_that_was_signalled(guard, tmp_path):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        _pid, ticks = guard['resolve_serve_pid'](str(pid_file(tmp_path, child.pid)))
        assert guard['should_escalate'](child.pid, ticks) is True
    finally:
        child.kill()
        child.wait()


def test_escalation_is_refused_for_a_pid_that_is_alive_but_is_someone_else(guard):
    """The recycled case: existence says yes, start_ticks says no.

    This is the clause a mutation that escalates on mere existence has to
    fail, and the reason the decision is a predicate instead of a substring.
    """
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        assert guard['should_escalate'](child.pid, '1') is False
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


def test_escalation_is_refused_for_a_pid_that_is_gone(guard):
    dead = subprocess.Popen([sys.executable, '-c', ''])
    dead.wait()
    assert guard['should_escalate'](dead.pid, '1') is False


# ---------------------------------------------------------------------------
# Resolve, journal, then signal. The PID lives on the deployment, so naming
# the target before signalling it costs a second round trip; a journal line
# written after the signal can only say what happened, not what was intended,
# and the failure worth recording here is the one where those differ.
# ---------------------------------------------------------------------------

import json as _json
from types import SimpleNamespace

from multivac_rsi.host import Host, _serve_resolve_source

#: Any sha256-shaped string: these clauses drive the method, and what makes an
#: identity is pinned where it is computed (``probe_resolve`` on a real
#: process, and ``process_identity``'s own tests), not restated here.
IDENTITY = 'a' * 64
OTHER_IDENTITY = 'b' * 64


class _Compute:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def connect_exec(self, lease, argv, timeout_s=None):
        self.calls.append(list(argv))
        return self.replies.pop(0)


def _reply(stdout, exit_code=0):
    return SimpleNamespace(exit_code=exit_code, stdout=stdout, stderr='', timed_out=False)


def _host(*replies):
    compute = _Compute(*replies)
    written = []
    journal = SimpleNamespace(append=lambda event, **fields: written.append((event, fields)))
    host = SimpleNamespace(host_compute=lambda: compute,
                           trajectory_journal=lambda: journal)
    return host, compute, written


def test_the_target_is_journalled_before_the_signal_is_sent():
    """Order is the whole point: the record has to precede the act."""
    host, compute, written = _host(
        _reply(_json.dumps({'present': True, 'pid': 4242, 'start_ticks': '9911',
                            'identity_sha256': IDENTITY})),
        _reply(_json.dumps({'stopped': True, 'pid': 4242, 'killed': False,
                            'alive_after': False})))
    order = []
    inner_append = host.trajectory_journal().append
    host.trajectory_journal = lambda: SimpleNamespace(
        append=lambda event, **fields: (order.append('journal'), inner_append(event, **fields))[0])
    inner_exec = compute.connect_exec

    def watched(lease, argv, timeout_s=None):
        # By the program, not by the shape of the call. Length was the wrong
        # handle twice over: the resolve call grew a fifth argument, and N2
        # was exactly a swap that kept the length identical.
        order.append('resolve' if argv[2] == _serve_resolve_source() else 'stop')
        return inner_exec(lease, argv, timeout_s)

    compute.connect_exec = watched
    assert Host.stop_model_service(host, 'lease-1', port=8111,
                                   identity_profile='executable', expect_identity=IDENTITY) is True
    assert order == ['resolve', 'journal', 'stop'], order
    event, fields = written[0]
    assert event == 'driver_service_stop_target'
    assert fields['pid'] == 4242 and fields['start_ticks'] == '9911'
    assert fields['pid_file'] == '/tmp/model-serve-8111.pid'


def test_the_stop_is_told_which_pid_and_identity_the_resolve_saw():
    """Otherwise the second round trip would trust the file all over again."""
    host, compute, _written = _host(
        _reply(_json.dumps({'present': True, 'pid': 4242, 'start_ticks': '9911',
                            'identity_sha256': IDENTITY})),
        _reply(_json.dumps({'stopped': True, 'pid': 4242, 'killed': False,
                            'alive_after': False})))
    Host.stop_model_service(host, 'lease-1', port=8111, identity_profile='executable', expect_identity=IDENTITY)
    stop_argv = compute.calls[1]
    assert stop_argv[-2:] == ['4242', '9911'], stop_argv
    # And that the second round trip carries the program that signals. Nothing
    # pinned this: swapping it for the resolve program left every clause green
    # while the method reported "nothing to stop" about a live service.
    assert stop_argv[2] == _serve_stop_source(), 'the second trip must carry the stop program'
    assert 'os.kill(' in stop_argv[2]
    assert compute.calls[0][2] == _serve_resolve_source(), 'the first trip resolves'


def test_a_deployment_with_no_pid_file_is_not_stopped_and_not_signalled():
    host, compute, written = _host(_reply(_json.dumps({'present': False})))
    assert Host.stop_model_service(host, 'lease-1', port=8111,
                                   identity_profile='executable', expect_identity=IDENTITY) is False
    assert len(compute.calls) == 1, 'nothing may be signalled'
    assert written == [], 'there is no target to record'


def test_a_pid_whose_process_is_gone_is_left_alone_entirely():
    """A reload after the server already exited is the same request as before.

    The file is not removed either. With no live process there is nothing to
    identify, so removing it would act on an unverified guess -- and on a
    shared path that guess can delete the PID file another service just wrote.
    The next launch overwrites it anyway.
    """
    host, compute, written = _host(
        _reply(_json.dumps({'present': True, 'pid': 4242, 'start_ticks': None,
                            'identity_sha256': None})))
    assert Host.stop_model_service(host, 'lease-1', port=8111,
                                   identity_profile='executable', expect_identity=IDENTITY) is False
    assert len(compute.calls) == 1, 'nothing further may be done: %r' % compute.calls
    assert written[0][1]['start_ticks'] is None


def test_a_refused_resolve_stops_the_whole_thing_and_says_why():
    host, compute, written = _host(
        SimpleNamespace(exit_code=1, stdout='',
                        stderr="ValueError: refusing to signal PID 0: 0 is the sender process "
                               "group, 1 is init", timed_out=False))
    with pytest.raises(RuntimeError, match='could not be resolved'):
        Host.stop_model_service(host, 'lease-1', port=8111, identity_profile='executable', expect_identity=IDENTITY)
    assert len(compute.calls) == 1
    assert written == []


def test_the_resolve_program_never_signals(guard):
    """It names the target; it is not allowed to touch it."""
    whole = _serve_resolve_source()
    assert SERVE_PID_GUARD in whole, 'the guard must be embedded'
    # Of the WHOLE program, not just the part below the guard: the ability to
    # signal does not belong in the program that only names the target, so it
    # lives in the stop program's own text instead of the shared guard.
    #
    # By the tree, not by a substring. The substring form passed on a program
    # that imported the signal module as `pathlib, signal, sys`.
    assert 'signal' not in _imported_modules(whole), (
        'the program that only names the target must not be handed the means '
        'to signal it: imports are %s' % sorted(_imported_modules(whole)))
    assert not _sends_a_signal(whole), 'the resolve program must not signal'
    assert _sends_a_signal(_serve_stop_source()), (
        'the stop program is the one that signals')
    assert 'signal' in _imported_modules(_serve_stop_source())


def _run_stop(path, expect_pid, expect_ticks):
    return subprocess.run([sys.executable, '-c', _serve_stop_source(), str(path), '1',
                           str(expect_pid), str(expect_ticks)],
                          capture_output=True, text=True)


def test_a_pid_whose_process_went_away_between_the_two_trips_is_not_an_error(tmp_path):
    """The server exiting on its own between resolve and stop is normal.

    A PID that does not exist cannot reach the recycled path -- it is gone,
    and gone is the same request as a reload after the server had exited. This
    clause exists because my first version of it expected a refusal here and
    was wrong about which branch a dead PID takes.
    """
    path = tmp_path / 'model-serve-8111.pid'
    path.write_bytes(b'4242')
    done = _run_stop(path, 4242, '9911')
    assert done.returncode == 0, done.stderr[-300:]
    assert json.loads(done.stdout) == {'stopped': False, 'alive_after': False, 'pid': 4242}
    assert not path.exists(), 'the stale file goes'


def test_a_live_pid_with_different_start_ticks_is_refused_and_left_alone(tmp_path):
    """The recycled case, which needs a live process to exist at all.

    The process is a child of this test, so if the guard failed the signal
    would land on it and the final assertion would say so. That is the point:
    "was it left alone" is checked, not assumed.
    """
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        path = tmp_path / 'model-serve-8111.pid'
        path.write_bytes(str(child.pid).encode())
        done = _run_stop(path, child.pid, '1')
        assert done.returncode != 0
        assert 'recycled' in done.stderr + done.stdout, done.stderr[-300:]
        assert child.poll() is None, 'the process was signalled despite the refusal'
        assert path.exists(), 'a refused stop must not take the file away'
    finally:
        child.kill()
        child.wait()


def test_a_live_pid_that_is_not_the_one_observed_is_refused_and_left_alone(tmp_path):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        path = tmp_path / 'model-serve-8111.pid'
        path.write_bytes(str(child.pid).encode())
        done = _run_stop(path, child.pid + 1, '1')
        assert done.returncode != 0
        assert 'no longer names the process' in done.stderr + done.stdout, done.stderr[-300:]
        assert child.poll() is None, 'the process was signalled despite the refusal'
    finally:
        child.kill()
        child.wait()

def test_signalling_without_naming_whose_process_it_is_cannot_be_asked_for():
    """The parameter has no default, so the question cannot go unanswered.

    The profile IS given here, so the TypeError can only be about the
    identity. Omitting both raises the same exception for either reason, and
    the clause could then not say which parameter it is about.
    """
    host, compute, _written = _host(_reply(_json.dumps({'present': False})))
    with pytest.raises(TypeError):
        Host.stop_model_service(host, 'lease-1', port=8111,
                                identity_profile='executable')
    assert compute.calls == [], 'nothing may be reached before the identity is given'


@pytest.mark.parametrize('given', ['', None, 123])
def test_an_identity_that_is_not_one_is_refused_before_anything_is_reached(given):
    host, compute, _written = _host(_reply(_json.dumps({'present': False})))
    with pytest.raises(ValueError, match='needs the identity'):
        Host.stop_model_service(host, 'lease-1', port=8111, identity_profile='executable', expect_identity=given)
    assert compute.calls == []


def test_a_process_that_is_not_the_one_this_run_observed_is_refused():
    """N1: agreeing with itself across two trips is not ownership.

    A stale PID file already pointing at a recycled, unrelated process is
    self-consistent -- both trips read the same PID and the same start_ticks --
    and the old guard signalled it. Measured: an unrelated live child was
    ended, and in the SIGTERM-ignoring case it was SIGKILLed. So the resolve
    trip now also answers *whose* process this is, using the identity the
    service contract already observes on this same file, and a mismatch
    refuses before the signalling trip exists.
    """
    host, compute, written = _host(
        _reply(_json.dumps({'present': True, 'pid': 4242, 'start_ticks': '9911',
                            'identity_sha256': OTHER_IDENTITY})))
    with pytest.raises(ValueError, match='not the service this run started'):
        Host.stop_model_service(host, 'lease-1', port=8111, identity_profile='executable', expect_identity=IDENTITY)
    assert len(compute.calls) == 1, 'the signalling trip must not happen: %r' % compute.calls
    event, fields = written[0]
    assert event == 'driver_service_stop_target'
    assert fields['identity_sha256'] == OTHER_IDENTITY
    assert fields['expected_identity_sha256'] == IDENTITY, (
        'the record has to show both, or the refusal cannot be read afterwards')


def test_the_resolve_program_is_asked_for_the_identity_profile():
    host, compute, _written = _host(_reply(_json.dumps({'present': False})))
    Host.stop_model_service(host, 'lease-1', port=8111, expect_identity=IDENTITY,
                            identity_profile='lifecycle')
    assert compute.calls[0][-1] == 'lifecycle', compute.calls[0][-1:]


def test_a_banner_on_the_channel_does_not_break_the_answer():
    """Shell banners happen; the answer is the last line."""
    host, _compute, _written = _host(
        _reply('Welcome to the deployment\n'
               + _json.dumps({'present': True, 'pid': 4242, 'start_ticks': None,
                              'identity_sha256': None})))
    assert Host.stop_model_service(host, 'lease-1', port=8111,
                                   identity_profile='executable', expect_identity=IDENTITY) is False


@pytest.mark.parametrize('answer,why', [
    ('not json at all', 'did not answer with JSON'),
    ('[]', 'answered with'),
    ('{"present": true}', 'answered with'),
])
def test_an_answer_that_is_not_shaped_like_one_says_so(answer, why):
    """The sibling observer checks the shape of its answer for this reason.

    Without it a missing key is a KeyError three lines later, and a banner is
    a JSONDecodeError -- neither of which says which program answered what.
    """
    host, _compute, _written = _host(_reply(answer))
    with pytest.raises(RuntimeError, match=why):
        Host.stop_model_service(host, 'lease-1', port=8111, identity_profile='executable', expect_identity=IDENTITY)


def test_a_process_that_cannot_be_read_counts_as_gone(guard, monkeypatch, tmp_path):
    """``/proc`` under hidepid, or a PID belonging to another user.

    "This process is not ours" is the whole threat model here, so the reader
    has to survive meeting one. ``child_runs._alive`` catches the same three.
    """
    import pathlib
    real = pathlib.Path.read_text

    def refused(self, *args, **kwargs):
        if str(self).startswith('/proc/'):
            raise PermissionError(13, 'Permission denied')
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, 'read_text', refused)
    assert guard['live_start_ticks'](os.getpid()) is None

def test_stopping_without_naming_the_profile_cannot_be_asked_for():
    """The digest is computed over the profile, so omission is not an option.

    A service observed under ``lifecycle`` whose stop resolves under the
    default ``executable`` would be refused on every reload, with a message
    about an unrelated process. The parameter therefore has no default, the
    same reason ``expect_identity`` has none.
    """
    host, compute, _written = _host(_reply(_json.dumps({'present': False})))
    with pytest.raises(TypeError):
        Host.stop_model_service(host, 'lease-1', port=8111, expect_identity=IDENTITY)
    assert compute.calls == [], 'nothing may be reached before the profile is given'


@pytest.mark.parametrize('profile', ['', None, 'EXECUTABLE', 'whatever'])
def test_a_profile_the_observer_does_not_know_is_refused_before_anything_is_reached(profile):
    host, compute, _written = _host(_reply(_json.dumps({'present': False})))
    with pytest.raises(ValueError, match='identity profile'):
        Host.stop_model_service(host, 'lease-1', port=8111, expect_identity=IDENTITY,
                                identity_profile=profile)
    assert compute.calls == []
