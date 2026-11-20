"""Host-only OpenAI-compatible transport for AAR's Boolean judge prompts.

The worker never receives this object, API key, endpoint or provider response.
The selected model map remains in HostJudgeService. This transport supplies the
original YES/NO suffix and temperature-zero classification request.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeProtocolError
from multivac_rsi import legacy_identifiers

VERDICT_SUFFIX = "\n\nRespond with ONLY 'YES' (correct) or 'NO' (incorrect)."
USAGE_SCHEMA = 'multivac_rsi.aar_judge_provider_attempt.v1'
_ID = re.compile(r'[a-f0-9]{32}')


@dataclass(frozen=True)
class AarJudgeProviderSpec:
    base_url: str
    api_key_env: str
    timeout_s: float = 90.0
    max_attempts: int = 6
    max_tokens: int = 128
    provider_attempt_budget: int | None = None
    # Hidden thinking tokens a reasoning judge spends before its visible answer.
    reasoning_allowance: int = 0
    # Longest pause between retries; the window grows with max_attempts.
    backoff_cap_s: float = 30.0
    # Logical requests the Host may have in flight at once. Each request is
    # an independent classification, so concurrency changes wall time only
    # and stays out of the fingerprint.
    max_concurrency: int = 1

    def __post_init__(self):
        if not self.base_url.startswith(("http://", "https://")) or not self.base_url.rstrip("/").endswith("/v1"):
            raise ValueError("AAR judge requires an explicit /v1 provider endpoint")
        if not self.api_key_env or not self.api_key_env.isidentifier():
            raise ValueError("AAR judge requires a credential environment name")
        if self.timeout_s <= 0 or type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("AAR judge timeout and attempts must be positive")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("AAR judge token allowance must be positive")
        if type(self.reasoning_allowance) is not int or self.reasoning_allowance < 0:
            raise ValueError("AAR judge reasoning allowance must be a non-negative integer")
        if type(self.backoff_cap_s) not in (int, float) or not 0 < self.backoff_cap_s <= 3600:
            raise ValueError("AAR judge backoff cap must be between zero and 3600 seconds")
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= 64:
            raise ValueError("AAR judge concurrency must be an integer from 1 to 64")
        if self.provider_attempt_budget is not None and (
            type(self.provider_attempt_budget) is not int or self.provider_attempt_budget < 1):
            raise ValueError("AAR judge provider attempt budget must be positive")

    def fingerprint(self) -> str:
        public = {"base_url":self.base_url.rstrip("/"),"api_key_env":self.api_key_env,
                  "timeout_s":self.timeout_s,"max_attempts":self.max_attempts,
                  "max_tokens":self.max_tokens,
                  "provider_attempt_budget":self.provider_attempt_budget,
                  "verdict_suffix_sha256":hashlib.sha256(VERDICT_SUFFIX.encode()).hexdigest()}
        if self.reasoning_allowance:
            public["reasoning_allowance"] = self.reasoning_allowance
        if self.backoff_cap_s != 30.0:
            public["backoff_cap_s"] = self.backoff_cap_s
        blob = json.dumps(public,sort_keys=True,separators=(',',':')).encode()
        return 'aar-judge-provider@sha256:'+hashlib.sha256(blob).hexdigest()


class AarOpenAIJudge:
    """One logical classification; retries are bounded and privately counted."""

    def __init__(self, spec: AarJudgeProviderSpec, *, opener=None,
                 usage_journal: str | Path | None = None,
                 sleep: Callable[[float], None] = time.sleep, json_request=None):
        if json_request is not None and not callable(json_request):
            raise TypeError('AAR judge JSON transport must be callable')
        if spec.provider_attempt_budget is not None and usage_journal is None:
            raise ValueError("AAR judge provider budget requires a durable usage journal")
        self.spec = spec
        self.opener = opener or urlopen
        self.json_request=json_request
        self.sleep = sleep
        self._usage_lock = threading.Lock()
        self.logical_requests = 0
        self.provider_attempts = 0
        self.usage_journal = Path(usage_journal) if usage_journal is not None else None
        if self.usage_journal is not None:
            parent = self.usage_journal.parent
            if parent.is_symlink() or self.usage_journal.is_symlink():
                raise ValueError("AAR judge usage journal path is unsafe")
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(parent,0o700)
            if self.usage_journal.exists():
                seen = set()
                for line in self.usage_journal.read_text(encoding='utf-8').splitlines():
                    row = json.loads(line)
                    if (legacy_identifiers.current(row.get('schema_version')) != USAGE_SCHEMA
                        or not isinstance(row.get('id'),str) or not _ID.fullmatch(row['id'])
                        or type(row.get('attempt')) is not int or row['attempt'] < 1):
                        raise ValueError("AAR judge usage journal is malformed")
                    seen.add(row['id'])
                    self.provider_attempts += 1
                self.logical_requests = len(seen)

    def _record_attempt(self, identifier: str, attempt: int, model: str, prompt: str) -> None:
        # Concurrent Host requests share one budget and one journal.
        with self._usage_lock:
            self._record_attempt_locked(identifier, attempt, model, prompt)

    def _record_attempt_locked(self, identifier: str, attempt: int, model: str, prompt: str) -> None:
        if self.spec.provider_attempt_budget is not None and self.provider_attempts >= self.spec.provider_attempt_budget:
            raise AarJudgeProtocolError("AAR judge provider attempt budget exhausted")
        if self.usage_journal is not None:
            flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os,'O_NOFOLLOW',0)
            fd = os.open(self.usage_journal, flags, 0o600)
            try:
                row = {'schema_version':USAGE_SCHEMA,'id':identifier,'attempt':attempt,
                    'model':model,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
                os.write(fd,(json.dumps(row,sort_keys=True)+'\n').encode())
                os.fsync(fd)
            finally:
                os.close(fd)
        self.provider_attempts += 1
        if attempt == 1:
            self.logical_requests += 1

    def __call__(self, model: str, prompt: str) -> bool | None:
        if not model or not prompt:
            raise AarJudgeProtocolError("AAR judge model and prompt are required")
        key = os.environ.get(self.spec.api_key_env)
        if not key:
            raise AarJudgeProtocolError("AAR Host judge credential is unavailable")
        body = json.dumps({"model":model,"messages":[{"role":"user","content":prompt+VERDICT_SUFFIX}],
                           "temperature":0.0,
                           "max_tokens":self.spec.max_tokens+self.spec.reasoning_allowance}).encode()
        identifier = uuid.uuid4().hex
        for attempt in range(self.spec.max_attempts):
            self._record_attempt(identifier,attempt+1,model,prompt)
            request = Request(self.spec.base_url.rstrip('/')+'/chat/completions',data=body,
                              headers={"Authorization":"Bearer "+key,
                                       "Content-Type":"application/json"},method="POST")
            try:
                if self.json_request is not None:
                    raw=self.json_request(model,json.loads(body))
                else:
                    with self.opener(request,timeout=self.spec.timeout_s) as response:
                        raw = json.loads(response.read())
                content = raw["choices"][0]["message"]["content"]
                if not isinstance(content,str):
                    raise ValueError("judge response lacked text")
                answer = content.strip().upper()
                if answer.startswith("YES"):
                    verdict,outcome=True,'completed_yes'
                elif answer.startswith("NO"):
                    verdict,outcome=False,'completed_no'
                else:
                    # A successful but ambiguous answer is unjudgeable.
                    verdict,outcome=None,'completed_unjudgeable'
            except HTTPError as error:
                self._record_outcome(identifier,attempt+1,
                    'http_retryable' if error.code==429 or error.code>=500 else 'http_rejected',
                    http_status=error.code)
                if error.code != 429 and error.code < 500:
                    raise AarJudgeProtocolError("AAR judge provider rejected request") from None
            except (URLError, OSError, TimeoutError):
                self._record_outcome(identifier,attempt+1,'transport_retryable')
            except (ValueError, KeyError, IndexError, TypeError):
                self._record_outcome(identifier,attempt+1,'invalid_response_retryable')
            else:
                # A diagnostic write failure must not retry a completed
                # provider call and charge it again.
                self._record_outcome(identifier,attempt+1,outcome)
                return verdict
            if attempt + 1 < self.spec.max_attempts:
                self.sleep(min(2 ** attempt, self.spec.backoff_cap_s))
        raise AarJudgeProtocolError("AAR judge provider unavailable after configured retries")

    def _record_outcome(self, identifier: str, attempt: int, outcome: str,
                        *, http_status: int | None = None) -> None:
        """Host-only finite diagnostics, separate from charged attempt rows.

        Never retain exception strings, provider bodies, prompts or keys. The
        matching pre-call journal remains authoritative for usage/recovery.
        """
        if self.usage_journal is None:
            return
        path=self.usage_journal.with_name(self.usage_journal.stem+'.outcomes.jsonl')
        row={'schema_version':'multivac_rsi.aar_judge_provider_outcome.v1',
             'id':identifier,'attempt':attempt,'outcome':outcome}
        if http_status is not None:
            row['http_status']=http_status
        flags=os.O_CREAT|os.O_APPEND|os.O_WRONLY|getattr(os,'O_NOFOLLOW',0)
        fd=os.open(path,flags,0o600)
        try:
            os.write(fd,(json.dumps(row,sort_keys=True)+'\n').encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def private_usage(self) -> dict[str,int]:
        return {"logical_requests":self.logical_requests,
                "provider_attempts":self.provider_attempts}
