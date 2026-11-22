"""promptfoo grading a candidate's prompts against the task's own test cases.

promptfoo is a Node tool, so this is the first bridge here whose worker is not
Python. Nothing about that is cosmetic: the prepared image carries no
interpreter at all (``command -v python3`` in it answers nothing), its lock is
npm's, and its version is read by running its own binary. The worker below is
JavaScript handed to the image's ``node`` with ``-e``, and the division of
labour is otherwise exactly the Python bridges': the library runs where the
library is, the Host only reads the receipt.

**What the candidate is, and what it may not be.** promptfoo exists to compare
prompts, so the candidate is the prompts and the task owns everything that
decides whether they are any good -- the providers, the test cases and their
assertions. A candidate that carried ``tests``, ``assert``, ``providers`` or
``defaultTest`` would be writing its own exam, which is the same rule the
SWE-bench bridge states about the gold lists, so those keys are refused in a
candidate rather than ignored.

**The endpoint key is never in the target.** ``api_key_env`` names the variable
and the worker reads it out of its own environment, renaming it to the one
promptfoo's OpenAI-compatible provider reads. So the key is not an argv
element, not in the assembled config written beside the receipt, and not in
the receipt. ``api_key`` in a target is refused outright.

Read out of promptfoo 0.125.1 by running it rather than assumed:

``promptfoo eval -c <config> -o <out.json>`` writes ``{evalId, results,
config, ...}`` where ``results`` carries ``stats``, ``prompts`` and
``results``. ``stats`` is ``{successes, failures, errors, tokenUsage{...},
durationMs, evaluationDurationMs}``; each ``prompts[i].metrics`` carries
``testPassCount``, ``testFailCount``, ``testErrorCount``, ``assertPassCount``,
``assertFailCount`` and ``score``; each row of ``results`` carries
``gradingResult{pass, score, reason, componentResults}`` with ``promptIdx``.

``errors`` is counted separately from ``failures`` and is **not** folded into
the rate, for the reason the SWE-bench bridge keeps ``unparseable_count``
apart: a pass rate of 0.3 means something different when a third of the cases
never reached the provider. ``cases_scored`` is successes plus failures, and a
target that wants to know about the rest asks for ``error_count``.

``prompt_count`` and ``best_prompt_pass_rate`` are reported because a
candidate may carry several prompts and a prompt-optimising run wants the best
of them, not their average -- promptfoo already computes the per-prompt
metrics, so nothing here recomputes a score.

The exit code is not the result. ``promptfoo eval`` exits non-zero when any
case fails, which for this bridge is an ordinary measurement, so the worker
reads the output file and lets a missing or unreadable file be the failure.

**How this one is smoked, and why it is different.** Every other evaluator
here is driven by ``scripts/adapter_smoke_evaluation.py`` run *inside* the
adapter's own image, because that script is Python and those images carry
Python. This one's does not, so the Host side runs outside the image and
``command_prefix`` puts the worker inside it -- for example ``docker run
--rm -v {run_dir}:{run_dir} -v {candidate_dir}:{candidate_dir} <digest>``.
The prefix must pass argv through untouched, which ``docker run`` does; an
``ssh`` prefix does not, because ssh joins its argv and a remote shell splits
the result, so ``node -e <source>`` would arrive as many words (the
browsergym environment bridge states that finding where it had to solve it).
Both directories are named because the candidate is not always inside the run
directory, and a path the container cannot see fails inside someone else's
tool instead of saying which file was missing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError

#: The metrics the worker always reports. A target may declare any subset.
REPORTED = (
    "pass_rate", "cases_scored", "successes", "failures", "error_count",
    "assertions_passed", "assertions_failed",
    "prompt_count", "best_prompt_pass_rate", "total_tokens", "duration_s",
)

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "node", "promptfoo_bin", "command", "command_prefix", "fingerprint",
    "timeout_s", "env", "providers", "tests", "tests_path", "default_test", "api_base",
    "api_key_env", "max_concurrency"})

_REFUSED_RUNTIME = {
    "api_key": "api_key_env names the variable the key is read from; a key written into the "
               "target would be a key on disk in the run directory",
    "key": "api_key_env names the variable the key is read from",
    "sharing": "sharing uploads the eval to promptfoo's cloud and is forced off by this bridge",
    "output_path": "the output path is the one this bridge gives promptfoo, so the receipt and "
                   "the library's own output agree",
}

#: What a candidate may carry. Everything that decides whether the prompts are
#: any good belongs to the task.
_CANDIDATE_FIELDS = {"prompts", "metadata"}

_REFUSED_CANDIDATE = {
    "tests": "the test cases are the task's; a candidate supplying them would write its own exam",
    "assert": "the assertions are the task's",
    "defaultTest": "the shared assertions are the task's",
    "default_test": "the shared assertions are the task's",
    "providers": "the provider is the task's: a candidate choosing its own would be measured "
                 "against a different model",
    "redteam": "red-teaming generates its own cases, so a candidate could not be compared",
    "env": "a candidate never sets the worker's environment",
    "sharing": "sharing uploads the eval to promptfoo's cloud",
    "outputPath": "the output path is the one this bridge gives promptfoo",
    "scenarios": "scenarios carry their own tests",
    "derivedMetrics": "a candidate does not define the metric it is scored by",
}


class PromptfooConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def protocol_fingerprint(target) -> str:
    """Everything that decides the number, hashed; nothing that does not."""
    runtime = thaw_json(target["evaluator_runtime"])
    for name, why in _REFUSED_RUNTIME.items():
        if name in runtime:
            raise PromptfooConfigurationError(
                "promptfoo evaluator_runtime may not set " + repr(name) + ": " + why)
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise PromptfooConfigurationError(
            "unknown promptfoo evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise PromptfooConfigurationError("promptfoo version must be explicitly pinned")
    providers = runtime.get("providers")
    if not isinstance(providers, list) or not providers:
        raise PromptfooConfigurationError("promptfoo target names at least one provider")
    tests, tests_path = runtime.get("tests"), runtime.get("tests_path")
    if bool(tests) == bool(tests_path):
        raise PromptfooConfigurationError(
            "name exactly one source of the test cases: tests or tests_path")
    if tests is not None and not isinstance(tests, list):
        raise PromptfooConfigurationError("tests is a list of promptfoo test cases")
    if tests_path is not None and (not isinstance(tests_path, str) or not tests_path.strip()):
        raise PromptfooConfigurationError("tests_path is a nonempty path inside the unit")
    default_test = runtime.get("default_test")
    if default_test is not None and not isinstance(default_test, Mapping):
        raise PromptfooConfigurationError("default_test is a promptfoo test-case object")
    concurrency = runtime.get("max_concurrency")
    if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
        raise PromptfooConfigurationError("max_concurrency is a positive integer")
    api_base = runtime.get("api_base")
    if api_base is not None and (not isinstance(api_base, str) or not api_base.strip()):
        raise PromptfooConfigurationError("api_base is the endpoint root")
    # Deliberately NOT hashed: api_base, api_key_env, the command and the
    # timeout. The model is in `providers`, which is hashed; `api_base` is
    # where that model is reached, and it is a {site:...} value, so hashing it
    # would mean a committed configuration's fingerprint could never match the
    # same configuration bound at a site -- and every endpoint-scored bridge
    # here already treats the gateway as the site's business (tau-bench's
    # fingerprint is the image digest). What that assumes is stated rather
    # than hidden: two gateways serving the same model name are taken to be
    # the same measurement. The receipt records the api_base that was used, so
    # a reader can see where the number came from. The key's value never
    # enters this hash because it never enters this process.
    material = json.dumps({"version": runtime["version"], "providers": providers,
                           "tests": tests, "tests_path": tests_path,
                           "default_test": default_test,
                           "max_concurrency": concurrency},
                          sort_keys=True, ensure_ascii=False)
    return "promptfoo-prompts-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def candidate_digest(candidate) -> str:
    return hashlib.sha256(Path(candidate).read_bytes()).hexdigest()


def read_prompts(path) -> list:
    """The candidate, checked on the Host before the image runs anything.

    Refused here rather than in the worker so a malformed candidate fails with
    a message about the candidate instead of a stack from someone else's tool.
    """
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(body, Mapping):
        raise EvaluationRuntimeError("a promptfoo candidate is an object with prompts")
    for name, why in _REFUSED_CANDIDATE.items():
        if name in body:
            raise EvaluationRuntimeError(
                "a promptfoo candidate may not carry " + repr(name) + ": " + why)
    unknown = set(body) - _CANDIDATE_FIELDS
    if unknown:
        raise EvaluationRuntimeError(
            "unknown promptfoo candidate fields: " + ", ".join(sorted(unknown)))
    prompts = body.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise EvaluationRuntimeError("a promptfoo candidate carries at least one prompt")
    for prompt in prompts:
        if isinstance(prompt, str):
            if not prompt.strip():
                raise EvaluationRuntimeError("a promptfoo prompt is a nonempty template")
            continue
        if not isinstance(prompt, Mapping) or not isinstance(prompt.get("raw"), str) \
                or not prompt["raw"].strip():
            raise EvaluationRuntimeError(
                "a promptfoo prompt is a template string, or an object with a raw template")
        if set(prompt) - {"raw", "label"}:
            raise EvaluationRuntimeError("a prompt object carries raw and an optional label")
    return prompts


#: The worker, byte for byte the same every run. JavaScript, because the image
#: it runs in is a Node image. It assembles the suite, runs promptfoo's own
#: CLI, and turns promptfoo's output into the platform's receipt.
_WORKER = r"""
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

function readJson(p) { return JSON.parse(fs.readFileSync(p, 'utf-8')); }

function main() {
  const [targetPath, candidatePath, receiptPath] = process.argv.slice(1);
  const target = readJson(targetPath);
  const candidate = readJson(candidatePath);
  const runtime = target.evaluator_runtime || {};
  const bin = runtime.promptfoo_bin || '/opt/promptfoo/node_modules/.bin/promptfoo';

  const installed = readJson(path.join(path.dirname(path.dirname(bin)),
                                       'promptfoo', 'package.json')).version;
  if (installed !== runtime.version) {
    throw new Error('promptfoo version differs: image has ' + installed +
                    ', target pinned ' + runtime.version);
  }

  const suite = { prompts: candidate.prompts, providers: runtime.providers, sharing: false };
  suite.tests = runtime.tests_path ? runtime.tests_path : runtime.tests;
  if (runtime.default_test) suite.defaultTest = runtime.default_test;
  const work = path.dirname(receiptPath);
  const configPath = path.join(work, 'promptfoo_suite.json');
  const outputPath = path.join(work, 'promptfoo_output.json');
  fs.writeFileSync(configPath, JSON.stringify(suite, null, 1) + '\n');

  const childEnv = Object.assign({}, process.env, {
    PROMPTFOO_DISABLE_TELEMETRY: '1', PROMPTFOO_DISABLE_UPDATE: '1',
    PROMPTFOO_DISABLE_SHARING: '1',
  });
  if (runtime.api_key_env) {
    const key = process.env[runtime.api_key_env];
    if (!key) throw new Error('the endpoint key variable ' + runtime.api_key_env + ' is unset');
    childEnv.OPENAI_API_KEY = key;
  }
  if (runtime.api_base) {
    childEnv.OPENAI_BASE_URL = runtime.api_base;
    childEnv.OPENAI_API_BASE = runtime.api_base;
  }
  const argv = ['eval', '-c', configPath, '-o', outputPath, '--no-progress-bar'];
  if (runtime.max_concurrency) argv.push('-j', String(runtime.max_concurrency));
  // The exit code is not the result: promptfoo exits non-zero when a case
  // fails, which here is an ordinary measurement. A missing output file is
  // the failure.
  const done = spawnSync(bin, argv, { cwd: work, env: childEnv, encoding: 'utf-8' });
  if (!fs.existsSync(outputPath)) {
    throw new Error('promptfoo wrote no output (exit ' + done.status + '): ' +
                    String(done.stderr || done.stdout || '').slice(-1000));
  }

  const output = readJson(outputPath);
  const results = output.results || {};
  const stats = results.stats || {};
  const successes = Number(stats.successes || 0);
  const failures = Number(stats.failures || 0);
  const errors = Number(stats.errors || 0);
  const scored = successes + failures;
  const prompts = Array.isArray(results.prompts) ? results.prompts : [];
  let assertPass = 0, assertFail = 0, best = 0.0;
  const perPrompt = [];
  for (const prompt of prompts) {
    const m = prompt.metrics || {};
    assertPass += Number(m.assertPassCount || 0);
    assertFail += Number(m.assertFailCount || 0);
    const cases = Number(m.testPassCount || 0) + Number(m.testFailCount || 0);
    const rate = cases ? Number(m.testPassCount || 0) / cases : 0.0;
    if (rate > best) best = rate;
    perPrompt.push({ label: prompt.label, pass_rate: rate, cases: cases,
                     errors: Number(m.testErrorCount || 0), score: Number(m.score || 0) });
  }
  const tokens = (stats.tokenUsage || {}).total || 0;
  const body = {
    api_base: runtime.api_base || null,
    metrics: {
      pass_rate: scored ? successes / scored : 0.0,
      cases_scored: scored, successes: successes, failures: failures,
      error_count: errors, assertions_passed: assertPass, assertions_failed: assertFail,
      prompt_count: prompts.length, best_prompt_pass_rate: best,
      total_tokens: Number(tokens), duration_s: Number(stats.durationMs || 0) / 1000.0,
    },
    promptfoo_version: installed,
    eval_id: output.evalId || null,
    prompts: perPrompt,
    exit_status: done.status,
  };
  fs.writeFileSync(receiptPath, JSON.stringify(body, null, 1) + '\n');
}

main();
"""

#: The digest of the worker above. A target that pinned a different protocol
#: is a different measurement, so the fingerprint covers the worker too.
WORKER_SHA256 = hashlib.sha256(_WORKER.encode("utf-8")).hexdigest()


class PromptfooAdapter(CommandEvaluationAdapter):
    """promptfoo's own eval over a candidate's prompts."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "PromptfooAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("promptfoo evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("promptfoo target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError("promptfoo reports " + ", ".join(REPORTED)
                                         + "; target asks for " + ", ".join(sorted(unknown)))
        timeout = runtime.get("timeout_s", 3600)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("promptfoo timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        for reserved in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
            if reserved in environment:
                raise EvaluationRuntimeError(
                    reserved + " is set by the worker from api_key_env and api_base, not by "
                    "configuration: a key written into env would be a key in the target on disk")
        prefix = runtime.get("command_prefix") or ()
        if isinstance(prefix, str) or not isinstance(prefix, (list, tuple)):
            raise EvaluationRuntimeError(
                "command_prefix is a list of argv elements placed before the interpreter")
        command = runtime.get("command")
        if command is not None and prefix:
            raise EvaluationRuntimeError(
                "name command or command_prefix, not both: a whole command already says "
                "where the worker runs")
        if command is None:
            node = str(runtime.get("node") or "/usr/local/bin/node")
            command = (*prefix, node, "-e", _WORKER, "{target}", "{candidate}", "{receipt}")
        return cls(name="promptfoo", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def score(self, candidate, target, *, run_dir):
        digest = candidate_digest(candidate)
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != digest:
            raise EvaluationRuntimeError("promptfoo prompts differ from the frozen submission")
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("promptfoo protected protocol changed")
        read_prompts(candidate)
        return super().score(candidate, target, run_dir=run_dir)


__all__ = ["PromptfooAdapter", "PromptfooConfigurationError", "REPORTED", "WORKER_SHA256",
           "candidate_digest", "protocol_fingerprint", "read_prompts"]
