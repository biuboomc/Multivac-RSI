Scenario: adapting a pinned benchmark on Windows for Linux execution (Pensieve).
Title: Git archive also performs checkout conversion.
Objective: identical source fingerprints and runnable harness profiles across hosts.
Status: verified against committed blobs, including all 800 benchmark cases.
Repeated blocker: a Windows archive injected CRLF into LF source; Linux then rejected skill frontmatter and case hashes differed.
Reusable lesson: export with `git -c core.autocrlf=false -c core.eol=lf archive`; use `git cat-file --batch` as an independent byte-level check.
Next-time workflow: confirm requested task scope, inspect current entry points, pin upstream, compare canonical bytes, then run contract tests before any real experiment.
Why remember: passing syntax checks cannot detect source-identity drift or prove that a real model emits a new tool protocol.
