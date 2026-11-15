"""The two roles that observe, whose rules differ.

``outer_agent`` is the Agent doing RSI: it observes task material and the
diagnostics of its own candidates, delivered into its workspace. Its engine is
``agent.harness`` and its model ``agent.driver``.

``inner_model`` is the model or policy under test inside a benchmark loop: what
it sees each step (a desktop screenshot, a camera frame) is part of the
candidate harness being evaluated. Its sources are fixed by the benchmark, the
benchmark's adapter plugin delivers them, and a score is only comparable with
scores measured under the same inner observation configuration.
"""
from __future__ import annotations

OUTER_AGENT = "outer_agent"
INNER_MODEL = "inner_model"
ROLES = (OUTER_AGENT, INNER_MODEL)
