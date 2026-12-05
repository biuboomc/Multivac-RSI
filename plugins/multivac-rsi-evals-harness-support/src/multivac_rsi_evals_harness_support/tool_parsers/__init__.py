"""vLLM tool-call parser plugins registered via ``multivac_rsi.tool_parsers``."""
from __future__ import annotations

MINICPM5_PARSER_RELPATH = "multivac_rsi_evals_harness_support/tool_parsers/minicpm5_tool_parser.py"


def minicpm5_parser_path() -> str:
    """Relative path under the staged runtime for the MiniCPM5 vLLM tool parser."""
    return MINICPM5_PARSER_RELPATH


__all__ = ["MINICPM5_PARSER_RELPATH", "minicpm5_parser_path"]
