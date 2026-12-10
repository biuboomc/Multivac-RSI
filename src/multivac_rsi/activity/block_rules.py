"""Rule table v3: which of the three blocks one tool call is *doing* -- or unknown.

observe = gathers information; change = alters what the Agent is building or its working files;
experiment = runs it, its tests or an evaluation, or starts / submits such a run.
None = unknown. Hand-offs, bookkeeping, releasing compute and killing processes are never inferred.

v3 is v2 with two kinds of change, and nothing else:

* No rule names a program that a task brings with it. v2 had rules for one task family's tools; v3 has
  none, and a call to such a program is unknown like any other program the table does not know.
  (With only that removed, the table is "v2g".)
* Narrowing rules (``NARROW``) that only ever turn an answer into unknown -- never one block into
  another, never unknown into a block. Each has an id; ``explain`` says which rule decided a call.

Every literal program name below is either a general system / development tool or the platform's
own command line; the name list in ``names_v3.py`` says which, and a test keeps a third class out.
"""
import json
import re

RULE_ID, VERSION = "action-block", 3
OBSERVE, CHANGE, EXPERIMENT = "observe", "change", "experiment"
SKIP = "skip"  # a simple command that says nothing about the block (cd, echo, sleep, kill, ...)
RANK = {OBSERVE: 1, CHANGE: 2, EXPERIMENT: 3}

#: Every rule that fired while judging the last call (explain_full); a trace only, it decides nothing.
_FIRED = []
#: The narrowing rules in force. Empty = v2g exactly (a test checks this on the whole corpus).
ALL_NARROW = ("inline-imports-writes", "file-after-wait", "analysis-name", "kill", "handoff")
NARROW = set(ALL_NARROW)

TOOLS = {
    "read": OBSERVE, "read_image": OBSERVE, "web_search": OBSERVE, "websearch": OBSERVE, "web_fetch": OBSERVE,
    "webfetch": OBSERVE, "job_output": OBSERVE, "job_list": OBSERVE, "list_agents": OBSERVE, "grep": OBSERVE,
    "glob": OBSERVE, "ls": OBSERVE,
    "edit": CHANGE, "write": CHANGE, "multiedit": CHANGE, "apply_patch": CHANGE, "notebookedit": CHANGE,
}
SHELL = {"bash", "exec_command", "shell", "local_shell"}
COMMANDS = {
    OBSERVE: {"cat", "head", "tail", "less", "more", "grep", "rg", "egrep", "fgrep", "ls", "find", "wc", "diff",
              "stat", "file", "which", "ps", "du", "df", "nvidia-smi", "tree", "jq", "strings", "od", "md5sum",
              "sha256sum", "sha1sum", "nproc", "awk", "cut", "sort", "uniq", "readlink", "realpath", "free", "top",
              "uptime", "hexdump", "xxd", "cmp", "comm", "column", "tr", "paste", "basename", "dirname", "printenv",
              "whoami", "id", "hostname", "uname", "lscpu", "type", "zcat", "gzip -l", "nl", "fold", "rev", "tac",
              "sed", "pgrep", "lsof", "getconf", "locale", "ulimit"},
    CHANGE: {"mkdir", "cp", "mv", "rm", "rmdir", "touch", "patch", "ln", "chmod", "tee", "unzip", "tar", "rsync",
             "truncate", "install", "gzip", "gunzip", "zip"},
    EXPERIMENT: {"pytest", "make", "torchrun", "accelerate", "deepspeed",
                 "cmake", "gcc", "g++", "cc", "clang", "nvcc", "go", "cargo", "javac", "java", "node", "julia",
                 "Rscript"},
}
SKIPPED = {"cd", "export", "set", "source", ".", "true", "false", ":", "pwd", "date", "echo", "printf", "sleep",
           "wait", "kill", "pkill", "killall", "unset", "shopt", "trap", "umask", "hash", "[", "[[", "test", "{",
           "}", "exit", "return", "break", "continue", "read", "clear", "alias", "local", "declare", "pushd", "popd",
           "ulimit -n", "seq"}
KILLS = {"kill", "pkill", "killall"}
WRAPPERS = {"timeout", "nice", "time", "env", "stdbuf", "sudo", "exec", "nohup", "command", "builtin", "ionice",
            "taskset", "numactl", "xargs"}
WRAPPER_TAKES_VALUE = {"timeout": 1, "nice": 0, "ionice": 0, "taskset": 1}
PLATFORM_CLI = ("rsiplat", "multivac-rsi")
PLATFORM = {
    ("eval", "submit-attempt"): EXPERIMENT, ("eval", "submit-reference"): EXPERIMENT, ("eval", "request-final"): EXPERIMENT,
    ("train", "evaluate"): EXPERIMENT, ("lease", "request"): EXPERIMENT,
    ("train", "start"): EXPERIMENT, ("infer", "start"): EXPERIMENT,
    ("eval", "wait"): OBSERVE, ("eval", "last-result"): OBSERVE, ("eval", "status"): OBSERVE,
    ("eval", "attempt-status"): OBSERVE, ("eval", "task-view"): OBSERVE, ("eval", "candidates"): OBSERVE,
    ("eval", "checkout"): CHANGE, ("eval", "replicate"): EXPERIMENT, ("train", "wait"): OBSERVE,
    ("train", "status"): OBSERVE, ("train", "describe"): OBSERVE, ("infer", "wait"): OBSERVE, ("lease", "wait"): OBSERVE,
    ("lease", "status"): OBSERVE, ("lease", "list"): OBSERVE,
    ("layer", "read"): OBSERVE, ("layer", "trajectory"): OBSERVE, ("layer", "status"): OBSERVE,
    ("layer", "files"): OBSERVE, ("layer", "trace"): OBSERVE, ("layer", "history"): OBSERVE, ("action", "list"): OBSERVE,
    ("layer", "commit"): CHANGE, ("layer", "commit-loop"): CHANGE,
    ("lease", "release"): SKIP,
    # lease exec: by its inner command. layer pass (a hand-off), eval cancel, layer ssh: unknown.
}
#: Platform commands that wait for, or read the state or result of, a run already started.
PLATFORM_WAITS = {"wait", "status", "last-result", "attempt-status"}
#: The platform's hand-off file: writing it hands over to the next layer; it is not one of the three blocks.
HANDOFF_FILE = "agent_next.json"
#: Words in a script's own file name that say it looks at results or makes files: whether running it is a run,
#: a look or a change, the rule cannot tell, so it gives no block. Plain English stems, no program names. Each
#: stem was kept by one rule written before its numbers were seen (protocol corrections 6-U, 7-V): on the
#: agreed labelled rows of rounds 1-2 whose call was shown whole (<= 600 characters), the experiment it
#: withholds was wrong at least as often as right; stems with no such row were dropped.
ANALYSIS_WORDS = re.compile(r"cmp|poll|probe|patch", re.I)
PY_RUNS = re.compile(r"\bsubprocess\.\w+\(|\bcheck_output\(|\bcheck_call\(|\bos\.system\(|\bos\.popen\(|\bPopen\(|\bos\.exec\w*\(|\bos\.spawn\w*\(")
PY_WRITES = re.compile(
    r"""\bopen\([^()]*(?:\([^()]*\)[^()]*)*,\s*(?:mode\s*=\s*)?['"][wax]b?\+?['"]|\.write_text\(|\.write_bytes\("""
    r"""|\bshutil\.(?:copy\w*|move|rmtree)\(|\bos\.(?:remove|unlink|makedirs|mkdir|rename|replace|rmdir|symlink)\("""
    r"""|\.mkdir\(|\.unlink\(|\.rename\(|\.touch\(|\.rmdir\(|\bnp\.save\w*\(|\btorch\.save\(|\.to_csv\(|\.to_json\(""")
PY_READ_ONLY_MODULES = {
    "json", "math", "re", "os", "sys", "collections", "statistics", "glob", "pathlib", "csv", "itertools",
    "functools", "random", "time", "datetime", "gzip", "hashlib", "struct", "string", "textwrap", "pprint", "heapq",
    "bisect", "ast", "io", "typing", "dataclasses", "fractions", "decimal", "operator", "copy", "numpy", "pandas",
    "tokenize", "zlib", "base64", "difflib", "fnmatch", "shlex", "platform", "resource",
}
_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w., ]+))", re.M)
_LOADS_CODE = re.compile(r"\bsys\.path\.(?:insert|append)\(|\bexec\(|\beval\(|\b__import__\(|\bimportlib\b")
_HEADER_LINE = re.compile(r"^(?:Chunk ID:|Wall time:|Process running with session ID|Process exited with code"
                          r"|Original token count:|Output:|Total output lines:)")


class Unsplittable(ValueError):
    pass


class Segment:
    __slots__ = ("words", "redirects", "stdin")

    def __init__(self):
        self.words, self.redirects, self.stdin = [], [], None


def _scan_subst(text, i):
    """text[i:] starts just after `$(`; return (content, index after the matching `)`)."""
    depth, j, n = 1, i, len(text)
    while j < n:
        ch = text[j]
        if ch == "\\":
            j += 2; continue
        if ch == "'":
            k = text.find("'", j + 1)
            if k < 0:
                raise Unsplittable("unclosed quote in $()")
            j = k + 1; continue
        if ch == '"':
            j = _scan_double(text, j + 1, [])[1]; continue
        if ch == "`":
            raise Unsplittable("backtick")
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[i:j], j + 1
        j += 1
    raise Unsplittable("unclosed $(")


def _scan_double(text, i, subs):
    """text[i:] starts just after `"`; return (literal, index after the closing quote)."""
    out, j, n = [], i, len(text)
    while j < n:
        ch = text[j]
        if ch == "\\" and j + 1 < n:
            out.append(text[j + 1]); j += 2; continue
        if ch == '"':
            return "".join(out), j + 1
        if ch == "`":
            raise Unsplittable("backtick")
        if text.startswith("$((", j):
            k = text.find("))", j)
            if k < 0:
                raise Unsplittable("unclosed $((")
            out.append(text[j:k + 2]); j = k + 2; continue
        if text.startswith("$(", j):
            content, j = _scan_subst(text, j + 2)
            subs.append(content); out.append("$(...)"); continue
        out.append(ch); j += 1
    raise Unsplittable("unclosed double quote")


def split(command):
    """Split shell text into simple commands. Returns (segments, substitutions). Raises Unsplittable."""
    segs, subs, pending = [], [], []  # pending heredocs: (segment, delimiter, strip_tabs)
    seg, word, in_word, redirect_next = Segment(), [], False, None
    i, n = 0, len(command)

    def end_word():
        nonlocal word, in_word, redirect_next
        if not in_word:
            return
        w = "".join(word)
        if redirect_next is not None:
            seg.redirects.append((redirect_next, w)); redirect_next = None
        else:
            seg.words.append(w)
        word, in_word = [], False

    def end_seg():
        nonlocal seg
        end_word()
        if redirect_next is not None:
            raise Unsplittable("redirect without target")
        if seg.words or seg.redirects or seg.stdin is not None:
            segs.append(seg)
        seg = Segment()

    while i < n:
        ch = command[i]
        if ch == "\\":
            if i + 1 < n and command[i + 1] == "\n":
                i += 2; continue
            if i + 1 >= n:
                raise Unsplittable("trailing backslash")
            word.append(command[i + 1]); in_word = True; i += 2; continue
        if ch == "'":
            k = command.find("'", i + 1)
            if k < 0:
                raise Unsplittable("unclosed single quote")
            word.append(command[i + 1:k]); in_word = True; i = k + 1; continue
        if ch == '"':
            lit, i = _scan_double(command, i + 1, subs)
            word.append(lit); in_word = True; continue
        if ch == "`":
            raise Unsplittable("backtick")
        if command.startswith("$((", i):
            k = command.find("))", i)
            if k < 0:
                raise Unsplittable("unclosed $((")
            word.append(command[i:k + 2]); in_word = True; i = k + 2; continue
        if command.startswith("$(", i):
            content, i = _scan_subst(command, i + 2)
            subs.append(content); word.append("$(...)"); in_word = True; continue
        if ch == "#" and not in_word:
            k = command.find("\n", i)
            i = n if k < 0 else k
            continue
        if ch in " \t":
            end_word(); i += 1; continue
        if ch == "\n":
            end_seg()
            i += 1
            for owner, delim, strip_tabs in pending:
                body = []
                while True:
                    if i >= n:
                        raise Unsplittable("unterminated heredoc")
                    k = command.find("\n", i)
                    line = command[i:] if k < 0 else command[i:k]
                    i = n if k < 0 else k + 1
                    if (line.lstrip("\t") if strip_tabs else line) == delim:
                        break
                    body.append(line)
                owner.stdin = "\n".join(body)
            pending = []
            continue
        if command.startswith("<<<", i):
            end_word(); redirect_next = "<<<"; i += 3; continue
        if command.startswith("<<", i):
            end_word()
            strip_tabs = command.startswith("<<-", i)
            i += 3 if strip_tabs else 2
            while i < n and command[i] in " \t":
                i += 1
            m = re.match(r"""'([^']*)'|"([^"]*)"|\\?([A-Za-z_][\w]*)""", command[i:])
            if not m:
                raise Unsplittable("heredoc delimiter")
            delim = next(g for g in m.groups() if g is not None)
            i += m.end()
            pending.append((seg, delim, strip_tabs))
            continue
        if ch in ">&<|;()":
            if ch == ">" or (ch == "&" and command.startswith("&>", i)) or ch == "<":
                fd_word = "".join(word) if in_word else ""
                if in_word and fd_word.isdigit():
                    word, in_word = [], False
                else:
                    end_word()
                op = ch
                j = i + 1
                if ch == "&":
                    op, j = "&>", i + 2
                if j < n and command[j] == ">":
                    op += ">"; j += 1
                if ch == ">" and j < n and command[j] == "&":  # >&2, 2>&1
                    m = re.match(r"&\d+-?", command[j:])
                    if not m:
                        raise Unsplittable(">& target")
                    i = j + m.end(); continue
                if ch == ">" and j < n and command[j] == "|":
                    j += 1
                redirect_next = op; i = j; continue
            if command.startswith("&&", i) or command.startswith("||", i):
                end_seg(); i += 2; continue
            if ch in "|;&":
                end_seg(); i += 1; continue
            if ch == "(":
                if in_word:
                    raise Unsplittable("function definition or array")
                end_seg(); i += 1; continue
            if ch == ")":
                end_seg(); i += 1; continue
        word.append(ch); in_word = True; i += 1
    end_seg()
    if pending:
        raise Unsplittable("unterminated heredoc")
    return segs, subs


def _strip_structure(words):
    """Drop shell keywords; return the command words, [] for a structural-only segment, or raise."""
    while words:
        w = words[0]
        if w in ("case", "function", "select", "coproc"):
            raise Unsplittable(w)
        if w == "for":
            return []  # `for x in a b c` -- the list, not a command
        if w in ("do", "then", "else", "while", "until", "if", "elif", "!", "{", "time"):
            words = words[1:]; continue
        if w in ("done", "fi", "}", "esac"):
            return []
        return words
    return words


def _unwrap(words):
    while words:
        w = words[0].rsplit("/", 1)[-1]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
            words = words[1:]; continue
        if w in WRAPPERS:
            words = words[1:]
            while words and words[0].startswith("-"):
                flag = words[0]
                words = words[1:]
                if flag in ("-n", "-k", "-s", "--signal", "--kill-after", "-u", "-I", "-c", "-p", "-L", "-P") and words:
                    words = words[1:]
            if w in WRAPPER_TAKES_VALUE and WRAPPER_TAKES_VALUE[w] and words and re.fullmatch(r"[\d.]+[smhd]?|0x\w+|[\d,-]+", words[0]):
                words = words[1:]
            continue
        return words
    return words


def _python_code(code):
    """(block, rule) for inline Python."""
    if not code or not code.strip():
        return None, "inline:empty"
    runs, writes = bool(PY_RUNS.search(code)), bool(PY_WRITES.search(code))
    if runs:
        return EXPERIMENT, "inline:runs"
    if writes:
        if "inline-imports-writes" in NARROW and _python_loads_other_code(code):
            # It writes, but it also imports or loads code the table cannot see -- the Agent's own
            # program, mostly -- and running that may be the point of the call, not the write.
            return None, "v3:inline-imports-writes"
        return CHANGE, "inline:writes"
    for m in _IMPORT.finditer(code):
        if m.group(1):  # from X import ...: a bare imported name could run or write anything
            if m.group(1).split(".")[0] not in PY_READ_ONLY_MODULES:
                return None, "inline:imports"
            continue
        for name in (x.strip().split(" as ")[0] for x in m.group(2).split(",")):
            # `import subprocess` is harmless here: any call through it was caught by PY_RUNS above
            if name.split(".")[0] not in PY_READ_ONLY_MODULES | {"subprocess", "shutil"}:
                return None, "inline:imports"
    if _LOADS_CODE.search(code):
        return None, "inline:loads-code"
    return OBSERVE, "inline:reads"


def _python_loads_other_code(code):
    for m in _IMPORT.finditer(code):
        if m.group(1):
            if m.group(1).split(".")[0] not in PY_READ_ONLY_MODULES | {"subprocess", "shutil"}:
                return True
            continue
        for name in (x.strip().split(" as ")[0] for x in m.group(2).split(",")):
            if name.split(".")[0] not in PY_READ_ONLY_MODULES | {"subprocess", "shutil"}:
                return True
    return bool(_LOADS_CODE.search(code))


def _is_help(words):
    return any(w in ("--help", "-help", "--version") for w in words[1:]) or \
        (len(words) > 1 and words[1] == "help") or (len(words) > 1 and words[-1] == "-h")


def _file_run(path, rule):
    """A script file is run: experiment, unless its own name says it looks at results or makes files."""
    if "analysis-name" in NARROW and ANALYSIS_WORDS.search(path.rsplit("/", 1)[-1]):
        return None, "v3:analysis-name"
    return EXPERIMENT, rule


def _segment(seg, depth):
    """(block, rule) for one simple command."""
    words = _unwrap(_strip_structure(list(seg.words)))
    writes_file = any(op in (">", ">>", "&>", "&>>") and t not in ("/dev/null", "/dev/stderr", "/dev/stdout")
                      for op, t in seg.redirects)
    if not words:
        return (CHANGE, "redirect-only") if writes_file else (SKIP, "structure")
    head = words[0].rsplit("/", 1)[-1]
    if head in SKIPPED or " ".join(words[:2]) in SKIPPED:
        if head in ("echo", "printf", "cat") and writes_file:
            return CHANGE, "skipped:writes"
        if writes_file and head not in ("kill", "pkill", "killall", "sleep"):
            return CHANGE, "skipped:writes"
        return SKIP, "skipped:" + head
    if head in ("bash", "sh", "zsh", "dash"):
        rest = words[1:]
        while rest and rest[0].startswith("-") and not re.fullmatch(r"-\w*c", rest[0]):
            rest = rest[1:]
        if rest and re.fullmatch(r"-\w*c", rest[0]):
            return _shell(rest[1] if len(rest) > 1 else "", depth + 1)
        if rest and rest[0].endswith(".sh"):
            return _file_run(rest[0], "shell-script")
        if not rest and seg.stdin is not None:
            return _shell(seg.stdin, depth + 1)
        return None, "shell:other"
    if head in PLATFORM_CLI:
        rest = [w for w in words[1:] if not w.startswith("-")]
        if tuple(rest[:2]) == ("lease", "exec"):
            if "--" not in words:
                return None, "lease-exec:no-inner"
            inner = words[words.index("--") + 1:]
            if not inner:
                return None, "lease-exec:no-inner"
            sub = Segment(); sub.words = inner
            return _segment(sub, depth + 1)
        if _is_help(words) or "-h" in words:
            return OBSERVE, "help"
        got = PLATFORM.get(tuple(rest[:2]))
        return got, "platform:" + " ".join(rest[:2]) if got is not None else "platform:unknown"
    if _is_help(words):
        return OBSERVE, "help"
    if head == "git":
        verb = next((w for w in words[1:] if not w.startswith("-")), "")
        got = {"status": OBSERVE, "log": OBSERVE, "diff": OBSERVE, "show": OBSERVE, "blame": OBSERVE,
               "branch": OBSERVE, "rev-parse": OBSERVE, "ls-files": OBSERVE,
               "apply": CHANGE, "commit": CHANGE, "checkout": CHANGE, "add": CHANGE, "restore": CHANGE,
               "reset": CHANGE, "stash": CHANGE, "init": CHANGE, "mv": CHANGE, "rm": CHANGE}.get(verb)
        return got, "git"
    if head == "sed":
        return (CHANGE if any(w.startswith("-i") or w == "--in-place" for w in words[1:]) or writes_file else OBSERVE), "sed"
    if head == "find":
        if "-delete" in words:
            return CHANGE, "find"
        if "-exec" in words or "-execdir" in words:
            k = words.index("-exec") if "-exec" in words else words.index("-execdir")
            sub = Segment(); sub.words = [w for w in words[k + 1:] if w not in ("{}", ";", "+", "\\;")]
            inner, why = _segment(sub, depth + 1)
            return (None, why) if inner in (None, SKIP) else (max(inner, OBSERVE, key=RANK.get), why)
        return (CHANGE if writes_file else OBSERVE), "find"
    if re.fullmatch(r"python[\d.]*|pypy3?", head):
        rest = words[1:]
        while rest and rest[0].startswith("-") and rest[0] not in ("-c", "-m", "-"):
            rest = rest[1:]
        if not rest:
            return _python_code(seg.stdin) if seg.stdin is not None else (None, "python:bare")
        if rest[0] == "-c":
            return _python_code(rest[1] if len(rest) > 1 else "")
        if rest[0] == "-":
            return _python_code(seg.stdin)
        if rest[0] == "-m":
            mod = rest[1] if len(rest) > 1 else ""
            got = {"pytest": EXPERIMENT, "pip": CHANGE if "install" in rest else None,
                   "py_compile": OBSERVE, "compileall": OBSERVE, "json.tool": OBSERVE}.get(mod)
            return got, "python-m"
        if rest[0].endswith(".py"):
            return _file_run(rest[0], "python-file")
        return None, "python:other"
    if head in ("pip", "pip3", "uv", "conda", "apt", "apt-get"):
        return (CHANGE if "install" in words or "uninstall" in words else None), "installer"
    if words[0].startswith("./") or (words[0].startswith("/") and words[0].endswith(".sh")):
        return _file_run(words[0], "path-run")
    for kind, heads in COMMANDS.items():
        if head in heads:
            if kind == OBSERVE and writes_file:
                return CHANGE, "table:observe-writes"
            return kind, "table:" + kind
    return None, "no-rule"


def _waits(words):
    """A simple command that waits, or reads the state or result of a run already started."""
    words = _unwrap(_strip_structure(list(words)))
    if not words:
        return False
    head = words[0].rsplit("/", 1)[-1]
    if head == "sleep":
        return True
    if head in PLATFORM_CLI:
        rest = [w for w in words[1:] if not w.startswith("-")]
        return len(rest) >= 2 and rest[1] in PLATFORM_WAITS
    return False


def _shell(command, depth=0):
    """(block, rule) for shell text."""
    if depth > 4:
        return None, "shell:too-deep"
    try:
        segs, subs = split(command)
    except Unsplittable:
        return None, "shell:unsplittable"
    kinds, waited, killed = [], False, False
    for seg in segs:
        try:
            got = _segment(seg, depth)
        except Unsplittable:
            return None, "shell:unsplittable"
        if "file-after-wait" in NARROW and waited and got[0] == EXPERIMENT and got[1] in ("python-file", "shell-script", "path-run"):
            # After waiting for a run, a script mostly reads what the run left.
            got = (None, "v3:file-after-wait")
        _FIRED.append(got[1])
        if _waits(seg.words):
            waited = True
        words = _unwrap(_strip_structure(list(seg.words)))
        if words and words[0].rsplit("/", 1)[-1] in KILLS:
            killed = True
        kinds.append(got)
    for sub in subs:
        kinds.append(_shell(sub, depth + 1) if sub.strip() else (SKIP, "structure"))
        _FIRED.append(kinds[-1][1])
    real = [k for k in kinds if k[0] != SKIP]
    if not real:
        return None, "shell:nothing"
    known = [k for k in real if k[0] is not None]
    if not known:
        return None, real[0][1]
    top = max(known, key=lambda k: RANK[k[0]])
    if len(known) < len(real) and top[0] != EXPERIMENT:
        return None, "outrank:" + next(k[1] for k in real if k[0] is None)  # an unknown command could outrank it
    if "kill" in NARROW and killed and top[0] == OBSERVE:
        # Stopping processes is neither block, and looking around beside it does not say which one this
        # is; a change or a run beside it still outranks it, as the rubric's precedence says.
        _FIRED.append("v3:kill")
        return None, "v3:kill"
    return top


def _poll(output):
    if not output:
        return None, "poll:empty"
    body = [l for l in output.splitlines() if l.strip() and not _HEADER_LINE.match(l.strip())]
    return (OBSERVE, "poll:body") if body else (None, "poll:header-only")


_H = re.escape(HANDOFF_FILE)
_HANDOFF_PATH = r"""["']?[^\s"'<>|;&()]*""" + _H
#: Places in a command where the hand-off file is the thing written: a redirection target, tee's file,
#: cp / mv / install's last argument, sed -i's file, and Python's Path(...) or open(..., "w"/"a").
HANDOFF_WRITE = re.compile(
    r""">>?\|?[ \t]*""" + _HANDOFF_PATH +
    r"""|\btee\b(?:[ \t]+-\w+)*[ \t]+""" + _HANDOFF_PATH +
    r"""|\b(?:cp|mv|install)\b[^\n;&|]*[ \t]""" + _HANDOFF_PATH + r"""["']?[ \t]*(?:$|[\n;&|])"""
    r"""|\bsed\b[^\n;&|]*[ \t]-i\S*[^\n;&|]*[ \t]""" + _HANDOFF_PATH +
    r"""|\bPath\([^()\n]*""" + _H +
    r"""|\bopen\([^()\n,]*""" + _H + r"""[^()\n,]*,[ \t]*(?:mode[ \t]*=[ \t]*)?['"][wax]""", re.M)
#: Python that names the hand-off file once and writes it through that name: p = ".../agent_next.json", then
#: open(p, "w"), Path(p) or p.write_text(.
HANDOFF_NAMED = re.compile(r"""\b([A-Za-z_]\w*)[ \t]*=[ \t]*(?:Path\([ \t]*)?['"][^'"\n]*""" + _H + r"""['"]""")


def _writes_through_name(text):
    for match in HANDOFF_NAMED.finditer(text):
        name = re.escape(match.group(1))
        if re.search(r"""\bopen\([ \t]*""" + name + r"""[ \t]*,[ \t]*(?:mode[ \t]*=[ \t]*)?['"][wax]"""
                     r"""|\bPath\([ \t]*""" + name + r"""[ \t]*\)|(?<![\w.])""" + name + r"""\.write_(?:text|bytes)\(""",
                     text[match.end():]):
            return True
    return False


#: Argument keys of the file-writing tools that name the file written.
FILE_KEYS = ("file_path", "filePath", "path", "filename", "file")
#: A patch's header line for a file it adds or updates (apply_patch and friends).
PATCH_HEADER = re.compile(r"\*\*\* (?:Add|Update) File: [^\n]*" + _H + r"[ \t]*(?:\n|$)")


def _mentions_handoff(command, args):
    """True when the hand-off file is what this call writes -- not merely named in what it writes."""
    if HANDOFF_WRITE.search(command or "") or _writes_through_name(command or ""):
        return True
    args = args if isinstance(args, dict) else {}
    for key in FILE_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.rstrip().endswith(HANDOFF_FILE):
            return True
    for value in args.values():
        if isinstance(value, str) and (PATCH_HEADER.search(value) or HANDOFF_WRITE.search(value)
                                       or _writes_through_name(value)):
            return True
    return False


def explain_full(tool, command, *, args=None, output=None):
    """(block or None, the rule that gave the final answer, every rule that fired -- sorted).

    A rule can be in the last item twice: bare and as ``outrank:<rule>``.
    """
    _FIRED.clear()
    got = explain(tool, command, args=args, output=output, _keep=True)
    return got[0], got[1], tuple(sorted(set(_FIRED) | {got[1]}))


def explain(tool, command, *, args=None, output=None, _keep=False):
    """(block or None, the id of the rule that decided)."""
    if not _keep:
        _FIRED.clear()
    name = (tool or "").lower()
    if name in TOOLS:
        got = (TOOLS[name], "tool:" + name)
    elif name == "write_stdin":
        chars = (args or {}).get("chars", "")
        got = _poll(output) if chars in ("", None) else (None, "stdin:input")
    elif name not in SHELL or not command:
        got = (None, "tool:unknown")
    else:
        got = _shell(command)
    if "handoff" in NARROW and got[0] == CHANGE and _mentions_handoff(command, args):
        _FIRED.append("v3:handoff")
        return None, "v3:handoff"  # the platform's hand-off file: not one of the three blocks
    return got


def block(tool, command, *, args=None, output=None):
    """observe / change / experiment, or None."""
    return explain(tool, command, args=args, output=output)[0]
