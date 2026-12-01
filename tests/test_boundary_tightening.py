"""A worker that holds no capability can still narrow itself for a child.

Measured without Landlock wherever that is possible, because the suite host
has none: ``landlock_create_ruleset`` answers ENOSYS on its kernel. The rules
are read off a syscall replacement, which is how the rest of this boundary is
tested; the two places that need the feature say so by name -- one by
asserting the refusal its absence must produce, the other by skipping.
"""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import venv

import pytest

from multivac_rsi.compute import process_boundary


ABI = 3


def landlock_abi():
    return process_boundary.landlock_abi()


def tree(tmp_path):
    outside, sandbox = tmp_path / "cases", tmp_path / "sandbox"
    (outside / "sub").mkdir(parents=True)
    (outside / "case.json").write_text('{"case_id": "c1"}', encoding="utf-8")
    (outside / "sub" / "score.json").write_text('{"score": 1.0}', encoding="utf-8")
    sandbox.mkdir()
    (sandbox / "module.py").write_text("value = 1\n", encoding="utf-8")
    return outside, sandbox


# --------------------------------------------------------------- the command line
def test_a_tightening_names_what_may_be_read_and_nothing_that_needs_a_privilege(tmp_path):
    _, sandbox = tree(tmp_path)
    argv = process_boundary.tighten_argv([], [str(sandbox)])
    assert argv[0] == sys.executable  # this runtime's own, not a caller's choice
    assert argv[1:3] == ["-I", "-S"]
    assert Path(argv[3]).name == "process_boundary.py"
    policy = json.loads(argv[4])
    assert set(policy) == {"allow_read_roots", "writable_roots"}
    assert policy["allow_read_roots"] == []
    assert policy["writable_roots"] == [str(sandbox)]


def test_an_empty_allow_list_is_a_policy_and_not_an_absence(tmp_path):
    """The tightest useful shape: the sandbox, this runtime, two devices."""
    _, sandbox = tree(tmp_path)
    policy = json.loads(process_boundary.tighten_argv([], [str(sandbox)])[4])
    assert "allow_read_roots" in policy  # the mode is the key, not its contents


@pytest.mark.parametrize("arguments, keywords, message", [
    (([], []), {}, "explicit roots"),
    ((["/"], ["/b"]), {}, "explicit roots"),
    (([], ["/"]), {}, "explicit roots"),
    ((["relative"], ["/b"]), {}, "must be absolute"),
    (([], ["/b"]), {"python": "python3"}, "absolute trusted interpreter"),
])
def test_a_tightening_refuses_a_shape_it_cannot_honour(arguments, keywords, message):
    with pytest.raises(process_boundary.ProcessBoundaryError, match=message):
        process_boundary.tighten_argv(*arguments, **keywords)


@pytest.mark.parametrize("key, value", [
    ("deny_read_roots", ["/etc"]), ("deny_read_roots", []), ("prepare_roots", ["/tmp/x"]),
    ("home", "/tmp/home"), ("scrub_environment", ["SECRET"]), ("proc_runtime_writes", True),
    ("proc_runtime_writes", False), ("writable_devices", ["/dev/kmsg"]),
    ("network", "none"), ("network", ""), ("path", "/usr/bin"),
])
def test_a_worker_policy_key_beside_an_allow_list_is_refused(tmp_path, key, value):
    _, sandbox = tree(tmp_path)
    with pytest.raises(process_boundary.ProcessBoundaryError, match="worker policy key"):
        process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)],
                                         key: value})


# --------------------------------------------------------------------- the rights
def test_listing_stays_public_for_a_worker_and_never_for_a_tightened_child():
    read, handled = process_boundary._rights(ABI)
    assert not read & (1 << 3) and not handled & (1 << 3)
    read, handled = process_boundary._rights(ABI, deny_listing=True)
    assert read & (1 << 3) and handled & (1 << 3)


@pytest.mark.parametrize("abi, refer, truncate", [(1, False, False), (2, True, False), (3, True, True)])
def test_a_newer_abi_declares_more_rather_than_permitting_more(abi, refer, truncate):
    _, handled = process_boundary._rights(abi)
    assert bool(handled & (1 << 13)) is refer
    assert bool(handled & (1 << 14)) is truncate


def fake_libc(recorded, *, abi=ABI, errno=0):
    def unwrap(value, kind):
        target = getattr(value, "_obj", value)
        if isinstance(target, kind):
            return target
        return ctypes.cast(target, ctypes.POINTER(kind)).contents
    def syscall(number, *args):
        if number == 444 and len(args) == 3 and args[2] == 1:
            if errno:
                ctypes.set_errno(errno)
                return -1
            return abi
        if number == 444:
            recorded.append(("ruleset", unwrap(args[0], process_boundary.Ruleset).handled_access_fs))
            return os.open(os.devnull, os.O_RDONLY)
        if number == 445:
            rule = unwrap(args[2], process_boundary.PathRule)
            recorded.append(("rule", os.readlink("/proc/self/fd/%d" % rule.parent_fd),
                             rule.allowed_access))
            return 0
        recorded.append(("restrict", number))
        return 0
    return SimpleNamespace(syscall=syscall, prctl=lambda *a: 0, capset=lambda *a: 0,
                           unshare=lambda *a: 0)


def install(monkeypatch, recorded, **kwargs):
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", lambda *a, **k: fake_libc(recorded, **kwargs))
    monkeypatch.setattr(process_boundary.os, "closerange", lambda *a: None)


def rules_of(recorded):
    return {path: rights for kind, path, rights in (row for row in recorded if row[0] == "rule")}


def test_an_allow_list_grants_only_what_it_names_and_walks_nothing(monkeypatch, tmp_path):
    outside, sandbox = tree(tmp_path)
    recorded = []
    install(monkeypatch, recorded)
    monkeypatch.setattr(process_boundary.Path, "iterdir",
                        lambda self: pytest.fail("an allow list must not walk any directory"))
    policy = json.loads(process_boundary.tighten_argv([], [str(sandbox)])[4])
    assert process_boundary.apply_boundary(policy) == ABI
    rules = rules_of(recorded)
    read, handled = process_boundary._rights(ABI, deny_listing=True)
    assert rules[str(sandbox)] == handled
    # The tree outside is denied by never being named -- and so is everything
    # a deny list would have granted wholesale.
    assert str(outside) not in rules
    assert "/etc" not in rules
    assert str(tmp_path) not in rules
    # This runtime's own files, so the child can start, and the two devices.
    assert any(path.startswith(sys.base_prefix) or path in ("/usr/lib", "/lib64", "/usr/lib64")
               for path in rules), rules
    # A device is not a directory, so allow masks the listing right off
    # it (:212-213); what matters is the pair below, not the whole word.
    assert rules["/dev/null"] & (1 << 2) and rules["/dev/null"] & (1 << 1)
    assert not rules["/dev/null"] & (1 << 3)
    assert rules["/dev/urandom"] & (1 << 2)
    assert not rules["/dev/urandom"] & (1 << 1)  # read-only on purpose
    declared = [rights for kind, rights in ((row[0], row[1]) for row in recorded
                                            if row[0] == "ruleset")]
    assert declared == [handled]


def test_an_allow_list_adds_what_it_is_given_beyond_the_sandbox(monkeypatch, tmp_path):
    outside, sandbox = tree(tmp_path)
    recorded = []
    install(monkeypatch, recorded)
    policy = json.loads(process_boundary.tighten_argv([str(outside / "sub")], [str(sandbox)])[4])
    process_boundary.apply_boundary(policy)
    rules = rules_of(recorded)
    read, _ = process_boundary._rights(ABI, deny_listing=True)
    assert rules[str(outside / "sub")] == read
    assert str(outside) not in rules  # the parent is not granted by naming a child


def test_a_worker_deny_list_still_grants_the_public_tree(monkeypatch, tmp_path):
    """The shape the rjob backend uses is unchanged by any of this."""
    outside, writable = tree(tmp_path)
    recorded = []
    install(monkeypatch, recorded)
    process_boundary.apply_boundary({"deny_read_roots": [str(outside)],
                                     "writable_roots": [str(writable)]})
    rules = rules_of(recorded)
    assert str(outside) not in rules
    assert "/etc" in rules


def test_the_walk_tolerates_an_entry_that_vanishes_under_it(monkeypatch, tmp_path):
    """Other attempts and episodes write the directories a deny list walks."""
    outside, writable = tree(tmp_path)
    recorded = []
    install(monkeypatch, recorded)
    real = Path.iterdir
    def iterdir(self):
        entries = list(real(self))
        if self == tmp_path:
            entries.append(self / "an-entry-that-just-exited")
        return iter(entries)
    monkeypatch.setattr(process_boundary.Path, "iterdir", iterdir)
    # Before the fix this raised FileNotFoundError out of apply_boundary, which
    # the launcher turns into a refusal and the caller into a failed case.
    assert process_boundary.apply_boundary({"deny_read_roots": [str(outside)],
                                            "writable_roots": [str(writable)]}) == ABI
    assert "an-entry-that-just-exited" not in " ".join(rules_of(recorded))


def test_the_cover_is_built_before_the_privileges_are_dropped(monkeypatch, tmp_path):
    outside, sandbox = tree(tmp_path)
    order = []
    def libc(*a, **k):
        base = fake_libc(order)
        return SimpleNamespace(syscall=base.syscall, unshare=base.unshare,
                               prctl=lambda *args: order.append(("prctl", args[0])) or 0,
                               capset=lambda *args: order.append(("capset",)) or 0)
    monkeypatch.setattr(process_boundary.ctypes, "CDLL", libc)
    monkeypatch.setattr(process_boundary.os, "closerange", lambda *a: None)
    process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)]})
    kinds = [row[0] for row in order]
    assert kinds.index("rule") < kinds.index("prctl") < kinds.index("capset")
    assert kinds.index("capset") < kinds.index("restrict")
    assert ("prctl", 38) in order  # PR_SET_NO_NEW_PRIVS


# ------------------------------------------------------------------- the refusals
def test_a_kernel_without_landlock_is_a_refusal_of_its_own(monkeypatch, tmp_path):
    _, sandbox = tree(tmp_path)
    recorded = []
    install(monkeypatch, recorded, errno=38)
    with pytest.raises(process_boundary.LandlockUnavailable, match="errno=38"):
        process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)]})
    recorded = []
    install(monkeypatch, recorded, errno=95)
    with pytest.raises(process_boundary.LandlockUnavailable):
        process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)]})
    recorded = []
    install(monkeypatch, recorded, errno=1)
    with pytest.raises(process_boundary.ProcessBoundaryError) as other:
        process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)]})
    # A container's own seccomp answers EPERM here, and that is not "this
    # kernel cannot confine": it is a refusal the caller must not read as one.
    assert not isinstance(other.value, process_boundary.LandlockUnavailable)


def test_the_exit_code_says_which_refusal_it_was(monkeypatch):
    def refuse(error):
        monkeypatch.setattr(process_boundary, "apply_boundary",
                            lambda *a, **k: (_ for _ in ()).throw(error))
        monkeypatch.setattr(process_boundary.sys, "argv",
                            ["boundary", json.dumps({"allow_read_roots": [],
                                                     "writable_roots": ["/b"]}), "/bin/true"])
        return process_boundary.main()
    assert refuse(process_boundary.LandlockUnavailable("no landlock")) == process_boundary.EXIT_NO_LANDLOCK
    assert refuse(process_boundary.ProcessBoundaryError("bad policy")) == process_boundary.EXIT_REFUSED
    assert process_boundary.EXIT_NO_LANDLOCK != process_boundary.EXIT_REFUSED


def test_a_non_zero_exit_means_the_command_did_not_run(tmp_path):
    """Whichever host runs this. The code itself is only for the message.

    A kernel with no Landlock refuses with ``EXIT_NO_LANDLOCK``; a container
    whose own seccomp answers the ruleset call, or more than sixteen nested
    domains, refuse with ``EXIT_REFUSED``. What a caller may conclude from any
    non-zero code is the same thing: its command was not started.
    """
    _, sandbox = tree(tmp_path)
    argv = process_boundary.tighten_argv([], [str(sandbox)])
    finished = subprocess.run(argv + [sys.executable, "-c", "print('ran')"],
                              capture_output=True, text=True, timeout=120)
    abi = landlock_abi()
    if finished.returncode != 0:
        assert "ran" not in finished.stdout, finished.stdout
        assert "Process boundary refused execution" in finished.stderr
        if abi in (-38, -95):
            assert finished.returncode == process_boundary.EXIT_NO_LANDLOCK, finished.stderr
            assert "landlock is unavailable" in finished.stderr
        else:
            assert finished.returncode == process_boundary.EXIT_REFUSED, finished.stderr
    else:
        assert abi >= 0
        assert finished.stdout.strip() == "ran"


def test_a_child_in_the_tightened_domain_reads_its_sandbox_and_nothing_else(tmp_path):
    abi = landlock_abi()
    if abi < 0:
        pytest.skip("landlock unavailable on this kernel (errno %d); the denial itself is "
                    "measured inside an evaluation lease instead" % -abi)
    outside, sandbox = tree(tmp_path)
    argv = process_boundary.tighten_argv([], [str(sandbox)])
    program = ("import json,os,pathlib,sys\n"
               "out={}\n"
               "for name,call in ((\"read\",lambda: pathlib.Path(sys.argv[1],'case.json').read_text()),\n"
               "                  (\"deep\",lambda: pathlib.Path(sys.argv[1],'sub','score.json').read_text()),\n"
               "                  (\"list\",lambda: sorted(os.listdir(sys.argv[1]))),\n"
               "                  (\"own\",lambda: pathlib.Path(sys.argv[2],'module.py').read_text()),\n"
               "                  (\"write\",lambda: pathlib.Path(sys.argv[2],'out.txt').write_text('x')),\n"
               "                  (\"devnull\",lambda: open(os.devnull,'w').write('x'))):\n"
               "    try: out[name]=('ok',str(call())[:12])\n"
               "    except OSError as error: out[name]=('errno',error.errno)\n"
               "print(json.dumps(out))\n")
    finished = subprocess.run(argv + [sys.executable, "-c", program, str(outside), str(sandbox)],
                              capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    answer = json.loads(finished.stdout)
    assert answer["read"] == ["errno", 13], answer
    assert answer["deep"] == ["errno", 13], answer
    assert answer["list"][0] == "errno", answer
    assert answer["own"][0] == "ok", answer
    assert answer["write"][0] == "ok", answer
    assert answer["devnull"][0] == "ok", answer


@pytest.mark.parametrize("abi, expect_truncate", [(1, False), (2, False), (3, True), (4, True)])
def test_writable_devices_grant_truncate_only_when_abi_supports_it(monkeypatch, tmp_path, abi, expect_truncate):
    outside, sandbox = tree(tmp_path)
    recorded_allow = []
    install(monkeypatch, recorded_allow, abi=abi)
    process_boundary.apply_boundary({"allow_read_roots": [], "writable_roots": [str(sandbox)]})
    allow_rules = rules_of(recorded_allow)
    for device in process_boundary.TIGHTENED_DEVICES_RW:
        assert bool(allow_rules[device] & (1 << 14)) is expect_truncate, (abi, device, allow_rules[device])
    assert not (allow_rules["/dev/urandom"] & (1 << 14))

    recorded_worker = []
    install(monkeypatch, recorded_worker, abi=abi)
    process_boundary.apply_boundary({"deny_read_roots": [str(outside)],
                                     "writable_roots": [str(sandbox)],
                                     "writable_devices": ["/dev/null"]})
    worker_rules = rules_of(recorded_worker)
    assert bool(worker_rules["/dev/null"] & (1 << 14)) is expect_truncate, (abi, worker_rules["/dev/null"])


def test_runtime_read_roots_includes_venv_root_under_dash_S(tmp_path):
    v = tmp_path / "venv"
    venv.create(v, with_pip=False)
    src_root = str(Path(process_boundary.__file__).resolve().parents[2])
    code = (
        "import json, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from multivac_rsi.compute import process_boundary; "
        "print(json.dumps([str(p) for p in process_boundary.runtime_read_roots()]))"
    )
    finished = subprocess.run(
        [str(v / "bin" / "python"), "-I", "-S", "-c", code, src_root],
        capture_output=True, text=True, timeout=60,
    )
    assert finished.returncode == 0, finished.stderr
    roots = [Path(p) for p in json.loads(finished.stdout)]
    assert v.resolve() in roots, roots


def test_runtime_read_roots_detects_exe_dir_pyvenv_cfg_and_skips_non_venv(tmp_path, monkeypatch):
    exe_dir = tmp_path / "exe_venv"
    exe_dir.mkdir()
    (exe_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (exe_dir / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr(process_boundary.sys, "executable", str(exe_dir / "python"))
    assert exe_dir.resolve() in process_boundary.runtime_read_roots()

    plain_bin = tmp_path / "plain" / "bin"
    plain_bin.mkdir(parents=True)
    (plain_bin / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr(process_boundary.sys, "executable", str(plain_bin / "python"))
    plain_roots = process_boundary.runtime_read_roots()
    assert plain_bin.resolve() not in plain_roots
    assert plain_bin.parent.resolve() not in plain_roots

    dir_cfg_bin = tmp_path / "dir_cfg" / "bin"
    dir_cfg_bin.mkdir(parents=True)
    (dir_cfg_bin.parent / "pyvenv.cfg").mkdir()
    (dir_cfg_bin / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr(process_boundary.sys, "executable", str(dir_cfg_bin / "python"))
    dir_roots = process_boundary.runtime_read_roots()
    assert dir_cfg_bin.resolve() not in dir_roots
    assert dir_cfg_bin.parent.resolve() not in dir_roots

    bad_bin = tmp_path / "bad_cfg" / "bin"
    bad_bin.mkdir(parents=True)
    (bad_bin / "python").write_text("", encoding="utf-8")
    (bad_bin.parent / "pyvenv.cfg").symlink_to(tmp_path / "missing_target")
    monkeypatch.setattr(process_boundary.sys, "executable", str(bad_bin / "python"))
    bad_roots = process_boundary.runtime_read_roots()
    assert bad_bin.resolve() not in bad_roots
    assert bad_bin.parent.resolve() not in bad_roots

    real_is_file = Path.is_file
    def raise_on_cfg(self):
        if self.name == "pyvenv.cfg":
            raise PermissionError("denied")
        return real_is_file(self)
    monkeypatch.setattr(process_boundary.Path, "is_file", raise_on_cfg)
    (bad_bin.parent / "pyvenv.cfg").unlink()
    (bad_bin.parent / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    assert bad_bin.parent.resolve() not in process_boundary.runtime_read_roots()


def test_tighten_argv_allows_venv_child_site_init(tmp_path):
    abi = landlock_abi()
    if abi < 0:
        pytest.skip("landlock unavailable on this kernel (errno %d); the denial itself is "
                    "measured inside an evaluation lease instead" % -abi)
    v = tmp_path / "venv"
    venv.create(v, with_pip=False)
    writable = tmp_path / "writable"
    writable.mkdir()
    venv_py = str(v / "bin" / "python")
    argv = process_boundary.tighten_argv([], [str(writable)], python=venv_py)
    finished = subprocess.run(
        argv + [venv_py, "-I", "-c", "import sys, site; print(sys.prefix)"],
        cwd=str(writable), capture_output=True, text=True, timeout=120,
    )
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.strip() == str(v)
