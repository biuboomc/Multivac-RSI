"""Shared by the evaluation plugins that score an agent-harness candidate (rsibench GPQA harness, checked-plan-harness): the worker that runs one harness session per item (``dsh_harness_worker``) and the session evidence it keeps (``harness_session_evidence``).

It registers nothing. It is a plugin-support distribution rather than platform
code because only those evaluations use it, and it is one distribution rather
than a copy in each because both ship it to their workers verbatim.
"""
