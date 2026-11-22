"""A recorded run is read as one timeline of what it did, and shows no credential.

The fixtures below are in the shape each engine really writes: the field names
and nesting were read off archived sessions of the five engines (one recorded
run each), with invented values. A reader tested only on a shape its author
imagined is green and idle at once, so the shapes are kept close to the files.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from multivac_rsi import activity
from multivac_rsi.activity import native, read_run
from multivac_rsi.activity.__main__ import main
from multivac_rsi.harness_engine import (exports_native_trace, harness_engine_class, harness_engine_names,
                                    native_activity_reader)

T0 = 1794738827.0  # 2026-11-15T10:33:47Z


def iso(seconds: float) -> str:
    return activity.instant(seconds)


def ms(seconds: float) -> int:
    return int(round(seconds * 1000))


# --------------------------------------------------------------- shapes
#: What every fixture's Agent says before its first call: a thought in words,
#: a thought with no words (empty or encrypted, so withheld), and a reply.
THOUGHT, REPLY_TEXT = "Look first, then read.", "I will list the files."


def dsh_records():
    return [
        {"type": "session", "version": 3, "id": "s", "createdAt": ms(T0), "cwd": "/workspace"},
        {"type": "step/start", "seq": 6, "time": ms(T0 + 1), "data": {"turn": 1, "step": 1}},
        {"type": "assistant/message", "seq": 14, "time": ms(T0 + 3), "data": {
            "turn": 1, "step": 1,
            "message": {"role": "assistant", "content": [
                {"type": "reasoning", "text": THOUGHT}, {"type": "reasoning", "text": ""},
                {"type": "text", "text": REPLY_TEXT}, {}], "id": "m1",
                        "source": {"kind": "model", "provider": "p", "model": "model-a"}},
            "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 150, "cacheReadTokens": 30}}},
        {"type": "tool/call", "seq": 15, "time": ms(T0 + 3), "data": {
            "turn": 1, "step": 1, "callId": "call_1", "name": "bash",
            "arguments": json.dumps({"command": "ls -la /workspace", "description": "look"})}},
        {"type": "tool/result", "seq": 16, "time": ms(T0 + 5), "data": {
            "turn": 1, "step": 1, "message": {
                "source": {"kind": "tool", "callId": "call_1"}, "role": "user", "id": "r1",
                "content": [{"type": "tool_result", "toolCallId": "call_1", "isError": False, "content": []}]}}},
        {"type": "tool/call", "seq": 17, "time": ms(T0 + 6), "data": {
            "turn": 1, "step": 1, "callId": "call_2", "name": "read",
            "arguments": json.dumps({"file_path": "/workspace/missing.txt"})}},
        {"type": "tool/result", "seq": 18, "time": ms(T0 + 7), "data": {
            "turn": 1, "step": 1, "error": "ENOENT", "message": {
                "source": {"kind": "tool", "callId": "call_2"}, "role": "user", "id": "r2",
                "content": [{"type": "tool_result", "toolCallId": "call_2", "isError": True,
                             "content": [{"type": "text", "text": "no such file"}]}]}}},
        {"type": "web/some-search-request", "seq": 19, "time": ms(T0 + 8), "data": {}},
        {"type": "step/end", "seq": 20, "time": ms(T0 + 8), "data": {"turn": 1, "step": 1}},
    ]


def codex_records():
    def item(at, payload):
        return {"timestamp": iso(at), "type": "response_item", "payload": payload}
    return [
        {"timestamp": iso(T0), "type": "session_meta", "payload": {"id": "s", "cwd": "/workspace"}},
        {"timestamp": iso(T0), "type": "turn_context", "payload": {"turn_id": "t", "model": "model-a"}},
        item(T0 + 1, {"type": "reasoning", "id": "x", "summary": [],
                      "content": [{"type": "reasoning_text", "text": THOUGHT}]}),
        item(T0 + 1, {"type": "reasoning", "id": "y", "summary": [], "content": [], "encrypted_content": "gAAA"}),
        item(T0 + 2, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": REPLY_TEXT}]}),
        item(T0 + 3, {"type": "function_call", "id": "f1", "name": "exec_command", "call_id": "call_1",
                      "arguments": json.dumps({"cmd": "ls -la /workspace"})}),
        {"timestamp": iso(T0 + 3), "type": "token_usage_record", "payload": {
            "response_id": "resp_1", "usage": {"input_tokens": 130, "cached_input_tokens": 30,
                                               "cache_write_input_tokens": 0, "output_tokens": 20,
                                               "reasoning_output_tokens": 5, "total_tokens": 150}}},
        item(T0 + 5, {"type": "function_call_output", "id": "o1", "call_id": "call_1",
                      "output": "Chunk ID: ab12cd\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nfile"}),
        {"timestamp": iso(T0 + 5), "type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"total_tokens": 150}, "last_token_usage": {
                "input_tokens": 130, "cached_input_tokens": 30, "output_tokens": 20, "total_tokens": 150}}}},
        item(T0 + 6, {"type": "function_call", "id": "f2", "name": "exec_command", "call_id": "call_2",
                      "arguments": json.dumps({"cmd": "cat /workspace/missing.txt"})}),
        item(T0 + 7, {"type": "function_call_output", "id": "o2", "call_id": "call_2",
                      "output": "Chunk ID: ef34ab\nWall time: 0.0 seconds\nProcess exited with code 1\nOutput:\nno such file"}),
        {"timestamp": iso(T0 + 8), "type": "event_msg", "payload": {"type": "task_complete"}},
    ]


def claude_code_records():
    usage = {"input_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 30,
             "output_tokens": 20, "output_tokens_details": {"thinking_tokens": 5}}

    def reply(at, block, message_id="msg_1"):
        return {"type": "assistant", "timestamp": iso(at), "isSidechain": False, "uuid": "u",
                "message": {"id": message_id, "role": "assistant", "model": "model-a", "type": "message",
                            "content": [block], "usage": usage}}

    def result(at, call, failed, text):
        return {"type": "user", "timestamp": iso(at), "uuid": "u", "message": {"role": "user", "content": [
            {"tool_use_id": call, "type": "tool_result", "content": text, "is_error": failed}]}}
    return [
        {"type": "queue-operation", "operation": "enqueue", "timestamp": iso(T0), "sessionId": "s"},
        {"type": "user", "timestamp": iso(T0), "uuid": "u", "message": {"role": "user", "content": "the task"}},
        reply(T0 + 3, {"type": "thinking", "thinking": THOUGHT, "signature": "sig"}),
        reply(T0 + 3, {"type": "thinking", "thinking": "", "signature": "sig"}),
        reply(T0 + 3, {"type": "text", "text": REPLY_TEXT}),
        reply(T0 + 3, {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "ls -la /workspace"}}),
        # The same blocks again as a request body: not a call.
        {"type": "api-request-blob", "sessionId": "s", "hash": "h", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "ls -la /workspace"}}]}},
        result(T0 + 5, "call_1", False, "file"),
        reply(T0 + 6, {"type": "tool_use", "id": "call_2", "name": "Read",
                       "input": {"file_path": "/workspace/missing.txt"}}, "msg_2"),
        result(T0 + 7, "call_2", True, "no such file"),
        {"type": "cost-state", "sessionId": "s", "totalCostUSD": 0.1},
        {"type": "mode", "mode": "normal", "sessionId": "s"},
    ]


def pi_records():
    def reply(at, sent, calls, said=()):
        return {"type": "message", "id": "a", "parentId": "p", "timestamp": iso(at), "message": {
            "role": "assistant", "model": "model-a", "responseId": "resp-%d" % at, "timestamp": ms(sent),
            "content": list(said) + [{"type": "toolCall", "id": call, "name": "bash", "arguments": {"command": cmd}}
                                     for call, cmd in calls],
            "usage": {"input": 100, "output": 20, "cacheRead": 30, "cacheWrite": 0, "reasoning": 5,
                      "totalTokens": 150}}}

    def result(at, call, failed, text):
        return {"type": "message", "id": "r", "parentId": "a", "timestamp": iso(at), "message": {
            "role": "toolResult", "toolCallId": call, "toolName": "bash", "isError": failed,
            "content": [{"type": "text", "text": text}], "timestamp": ms(at)}}
    return [
        {"type": "session", "version": 3, "id": "s", "timestamp": iso(T0), "cwd": "/workspace"},
        {"type": "model_change", "id": "c", "timestamp": iso(T0), "provider": "p", "modelId": "model-a"},
        {"type": "message", "id": "u", "timestamp": iso(T0), "message": {
            "role": "user", "content": [{"type": "text", "text": "the task"}], "timestamp": ms(T0)}},
        reply(T0 + 3, T0 + 1, [("call_1", "ls -la /workspace")], said=[
            {"type": "thinking", "thinking": THOUGHT}, {"type": "thinking", "thinking": ""},
            {"type": "text", "text": REPLY_TEXT}]),
        result(T0 + 5, "call_1", False, "file"),
        reply(T0 + 6, T0 + 5, [("call_2", "cat /workspace/missing.txt")]),
        result(T0 + 7, "call_2", True, "no such file"),
    ]


def opencode_records():
    def message(created, done, parts, message_id):
        return {"type": "message", "info": {
            "role": "assistant", "modelID": "model-a", "id": message_id,
            "tokens": {"total": 150, "input": 100, "output": 15, "reasoning": 5, "cache": {"write": 0, "read": 30}},
            "time": {"created": ms(created), "completed": ms(done)}}, "parts": parts}

    def tool(call, cmd, start, end, status="completed", exit_code=0, **extra):
        return {"type": "tool", "tool": "bash", "callID": call, "id": "prt", "state": {
            "status": status, "input": {"command": cmd}, "output": "out", "title": "t",
            "metadata": {"exit": exit_code}, "time": {"start": ms(start), "end": ms(end)}, **extra}}
    return [
        {"type": "session", "info": {"id": "s", "directory": "/workspace"}},
        {"type": "message", "info": {"role": "user", "id": "u", "time": {"created": ms(T0)}},
         "parts": [{"type": "text", "text": "the task"}]},
        message(T0 + 1, T0 + 5, [{"type": "step-start", "id": "p"},
                                 {"type": "reasoning", "text": THOUGHT, "id": "p", "time": {"start": ms(T0 + 2)}},
                                 {"type": "reasoning", "text": "", "id": "p"},
                                 {"type": "text", "text": REPLY_TEXT, "id": "p", "time": {"start": ms(T0 + 2)}},
                                 tool("call_1", "ls -la /workspace", T0 + 3, T0 + 5),
                                 {"type": "step-finish", "id": "p"}], "msg_1"),
        message(T0 + 5, T0 + 7, [tool("call_2", "cat /workspace/missing.txt", T0 + 6, T0 + 7,
                                      status="error", exit_code=1, error="no such file")], "msg_2"),
    ]


#: One fixture per engine. Kept beside the engines' own registry by the test
#: below: an engine that exports a trace and is not here fails it.
SHAPES = {"dsh": dsh_records, "codex": codex_records, "claude-code": claude_code_records,
          "pi": pi_records, "opencode": opencode_records}


# ----------------------------------------------------------------- runs
def archive(path: Path, engine: str, records, *, member="native/session.jsonl", schema="multivac_rsi.native_trace.v1",
            extra=()) -> None:
    """A session trace archive laid out as ``runner.trace_evidence`` writes one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join((row if isinstance(row, str) else json.dumps(row)) + "\n" for row in records).encode()
    files = [{"path": member, "kind": "native_jsonl", "rows": len(records)}]
    members = {member: body}
    for name, kind, rows in extra:
        files.append({"path": name, "kind": kind, "rows": len(rows)})
        members[name] = "".join(json.dumps(row) + "\n" for row in rows).encode()
    manifest = {"schema_version": schema, "engine": engine, "session_id": "s", "sanitized": False, "files": files}
    members["manifest.json"] = json.dumps(manifest, indent=2).encode()
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def journal(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_with(tmp_path: Path, engine: str, records=None, **options) -> Path:
    run = tmp_path / ("run-" + engine)
    archive(run / "agent_process/native_trace/session_evidence.tar.gz", engine,
            SHAPES[engine]() if records is None else records, **options)
    return run


def rows_of(answer, kind):
    return [row for row in answer["rows"] if row["kind"] == kind]


# ------------------------------------------------------ the five readers
@pytest.mark.parametrize("engine", sorted(SHAPES))
def test_each_engine_s_trace_becomes_the_same_two_tool_rows(tmp_path, engine):
    answer = read_run(run_with(tmp_path, engine))
    first, second = rows_of(answer, activity.TOOL)
    assert (first["source"]["call_id"], second["source"]["call_id"]) == ("call_1", "call_2")
    assert first["name"].lower() in ("bash", "exec_command") and first["engine"] == engine
    assert first["target"] == "ls -la /workspace" and first["target_kind"] == "command"
    assert (first["started_at"], first["ended_at"], first["duration_s"]) == (iso(T0 + 3), iso(T0 + 5), 2.0)
    assert first["status"] == activity.OK and first["error"] is None
    assert (second["started_at"], second["ended_at"], second["duration_s"]) == (iso(T0 + 6), iso(T0 + 7), 1.0)
    assert second["status"] == activity.FAILED and second["error"]
    assert first["who"] == "agent" and first["model"] == "model-a"
    trace, = answer["summary"]["traces"]
    assert trace["unpaired"] == {"open": 0, "orphan": 0} and trace["unrecognized"] == {}
    assert trace["tools"] == 2 and trace["undecodable_lines"] == 0


@pytest.mark.parametrize("engine", sorted(SHAPES))
def test_each_engine_s_agent_says_the_same_thing_and_withholds_a_wordless_thought(tmp_path, engine):
    answer = read_run(run_with(tmp_path, engine))
    said = rows_of(answer, activity.AGENT_TEXT)
    assert [(row["name"], row["output"]["text"]) for row in said] == [("thinking", THOUGHT), ("text", REPLY_TEXT)]
    assert all(row["who"] == "agent" and row["engine"] == engine and row["model"] == "model-a" and row["started_at"]
               and row["output"]["cut"] is False and row["status"] == activity.OK for row in said)
    trace, = answer["summary"]["traces"]
    assert trace["agent_texts"] == 2 and trace["thinking_withheld"] == 1 and trace["unrecognized"] == {}
    # Each points back at the line it was read from.
    for row in said:
        with tarfile.open(run_with(tmp_path / "again", engine) / row["source"]["file"]) as tar:
            line = tar.extractfile(row["source"]["member"]).read().decode().splitlines()[row["source"]["line"] - 1]
        assert row["output"]["text"] in line


#: What each fixture's two calls gave back.
OUTPUTS = {"dsh": ("", "no such file"), "pi": ("file", "no such file"), "claude-code": ("file", "no such file"),
           "codex": ("Chunk ID: ab12cd\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nfile",
                     "Chunk ID: ef34ab\nWall time: 0.0 seconds\nProcess exited with code 1\nOutput:\nno such file"),
           "opencode": ("out", "out")}


@pytest.mark.parametrize("engine", sorted(SHAPES))
def test_each_engine_s_tool_rows_carry_what_the_tool_gave_back(tmp_path, engine):
    first, second = rows_of(read_run(run_with(tmp_path, engine)), activity.TOOL)
    assert (first["output"]["text"], second["output"]["text"]) == OUTPUTS[engine]
    assert all(row["output"]["chars"] == len(row["output"]["text"]) and not row["output"]["cut"]
               for row in (first, second))


def test_an_open_call_has_no_output_yet(tmp_path):
    records = pi_records()[:-1]  # the second call's result was never written
    second = rows_of(read_run(run_with(tmp_path, "pi", records)), activity.TOOL)[1]
    assert second["status"] == activity.OPEN and second["output"] is None


def long_result(text):
    records = pi_records()
    records[4]["message"]["content"] = [{"type": "text", "text": text}]
    return records


def test_a_long_output_is_redacted_whole_and_then_cut_to_its_head_and_tail(tmp_path):
    held = "a-secret-this-process-holds"
    # A secret held by value, and a credential slot, each straddling the head's cut.
    head = "x" * (activity.OUTPUT_HEAD - 10) + held + " API_KEY=" + "S" * 40 + " "
    text = head + "m" * 20000 + " end: 3 passed, TOKEN=" + "T" * 30
    answer = read_run(run_with(tmp_path, "pi", long_result(text)), secrets=[held])
    output = rows_of(answer, activity.TOOL)[0]["output"]
    assert output["chars"] == len(text) and output["cut"] is True
    for gone in (held, held[:9], "SSSS", "TTTT"):
        assert gone not in output["text"], gone
    # The end is shown: that is where a test summary or an error usually is.
    assert output["text"].endswith(" end: 3 passed, TOKEN=[REDACTED]")
    assert "characters not shown" in output["text"]
    assert len(output["text"]) < activity.OUTPUT_HEAD + activity.OUTPUT_TAIL + 60


def test_a_private_key_in_a_long_output_is_hidden_whole_wherever_the_cut_falls(tmp_path):
    begin, end = "-----BEGIN " + "OPENSSH PRIVATE KEY-----", "-----END " + "OPENSSH PRIVATE KEY-----"
    body = ("b3Bl" * 17 + "\n") * 40
    # The block starts before the head's cut and ends long after it.
    text = "x" * (activity.OUTPUT_HEAD - 50) + begin + "\n" + body + end + "\n" + "y" * 6000 + " done"
    answer = read_run(run_with(tmp_path, "pi", long_result(text)), secrets=())
    output = rows_of(answer, activity.TOOL)[0]["output"]
    assert "b3Bl" not in output["text"] and output["text"].endswith(" done")
    assert answer["summary"]["masked"]["key_blocks"] == {"OPENSSH PRIVATE KEY": 1}
    # And in a survey, apart from the by-name counts.
    assert activity.survey(tmp_path)["masked"]["tool"] == {"key_block OPENSSH PRIVATE KEY": 1}


def test_a_shaped_credential_in_an_output_is_hidden_and_counted_by_its_kind(tmp_path):
    token = "gh" + "p_" + "Qx7mZ2kL" * 4 + "Qx7m"
    text = "x" * (activity.OUTPUT_HEAD - 20) + " token " + token + " " + "y" * 6000 + " done"
    answer = read_run(run_with(tmp_path, "pi", long_result(text)), secrets=())
    output = rows_of(answer, activity.TOOL)[0]["output"]
    assert "Qx7m" not in output["text"] and output["text"].endswith(" done")
    assert answer["summary"]["masked"]["token_shapes"] == {"github": 1}
    assert answer["summary"]["masked"]["by_name"] == {}
    assert activity.survey(tmp_path)["masked"]["tool"] == {"token_shape github": 1}


def test_an_output_longer_than_is_kept_shows_only_its_head_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "KEEP", 8000)
    held = "a-secret-this-process-holds"
    text = "x" * (activity.OUTPUT_HEAD - 10) + held + " API_KEY=" + "S" * 40 + "y" * 20000
    answer = read_run(run_with(tmp_path, "pi", long_result(text)), secrets=[held])
    output = rows_of(answer, activity.TOOL)[0]["output"]
    assert output["chars"] == len(text) and output["cut"] is True
    for gone in (held, held[:9], "SSSS", "yyyy"):
        assert gone not in output["text"], gone
    assert "too long to show its end" in output["text"]


@pytest.mark.parametrize("engine", sorted(SHAPES))
def test_each_row_points_back_at_the_record_it_was_read_from(tmp_path, engine):
    run = run_with(tmp_path, engine)
    answer = read_run(run)
    for row in rows_of(answer, activity.TOOL):
        source = row["source"]
        with tarfile.open(run / source["file"]) as tar:
            lines = tar.extractfile(source["member"]).read().decode().splitlines()
        started = lines[source["line"] - 1]
        assert source["call_id"] in started and row["name"] in started
        assert source["call_id"] in lines[source["end_line"] - 1]


@pytest.mark.parametrize("engine", sorted(SHAPES))
def test_each_engine_s_tokens_mean_the_same_thing(tmp_path, engine):
    """Fresh input 100, cached 30, output 20 of which 5 reasoning: however the engine splits them."""
    answer = read_run(run_with(tmp_path, engine))
    turns = rows_of(answer, activity.MODEL_TURN)
    assert turns and all(row["who"] == "model" and row["model"] == "model-a" for row in turns)
    counts = turns[0]["tokens"]
    assert (counts["input"], counts["cached"], counts["output"], counts["total"]) == (100, 30, 20, 150)
    assert counts["reasoning"] in (5, 0)  # dsh records no reasoning count


def test_codex_exit_codes_come_from_the_head_of_the_output(tmp_path):
    first, second = rows_of(read_run(run_with(tmp_path, "codex")), activity.TOOL)
    assert (first["exit_code"], second["exit_code"]) == (0, 1)


def test_opencode_exit_codes_come_from_the_part_s_metadata(tmp_path):
    first, second = rows_of(read_run(run_with(tmp_path, "opencode")), activity.TOOL)
    assert (first["exit_code"], second["exit_code"]) == (0, 1)


def test_a_claude_code_reply_written_as_several_lines_is_counted_once(tmp_path):
    answer = read_run(run_with(tmp_path, "claude-code"))
    turns = rows_of(answer, activity.MODEL_TURN)
    # Three assistant lines, two replies (msg_1 twice, msg_2 once).
    assert [row["source"]["turn_id"] for row in turns] == ["msg_1", "msg_2"]
    # And the request-body copy of the first call is not a second call.
    assert len(rows_of(answer, activity.TOOL)) == 2
    assert answer["summary"]["traces"][0]["repeated_calls"] == 0


def test_a_codex_rollout_without_usage_records_falls_back_to_token_counts(tmp_path):
    records = [row for row in codex_records() if row["type"] != "token_usage_record"]
    turn, = rows_of(read_run(run_with(tmp_path, "codex", records)), activity.MODEL_TURN)
    assert (turn["tokens"]["input"], turn["tokens"]["cached"], turn["tokens"]["total"]) == (100, 30, 150)


def test_a_dsh_compaction_is_a_model_call_of_its_own_and_its_tokens_count(tmp_path):
    records = dsh_records() + [
        {"type": "compaction/start", "seq": 30, "time": ms(T0 + 10), "data": {"compactionId": "c1", "turn": 1}},
        {"type": "compaction/summary", "seq": 31, "time": ms(T0 + 14), "data": {
            "compactionId": "c1", "summary": [{}], "model": "model-a", "provider": "p",
            "usage": {"inputTokens": 40, "outputTokens": 60, "totalTokens": 500, "cacheReadTokens": 400}}},
        {"type": "compaction/end", "seq": 32, "time": ms(T0 + 14), "data": {"compactionId": "c1", "turn": 1}},
        {"type": "compaction/prune", "seq": 33, "time": ms(T0 + 15), "data": {"shadowedSeqs": [3]}},
        {"type": "assistant/attempt", "seq": 34, "time": ms(T0 + 16), "data": {"turn": 1, "step": 2, "stream": []}},
        {"type": "llm/retry", "seq": 35, "time": ms(T0 + 16), "data": {"retry": 1, "failure": {"code": "TIMEOUT"}}},
        {"type": "llm/retry-started", "seq": 36, "time": ms(T0 + 17), "data": {"retry": 1}},
    ]
    answer = read_run(run_with(tmp_path, "dsh", records))
    reply, compaction = rows_of(answer, activity.MODEL_TURN)
    assert (reply["name"], compaction["name"]) == (activity.REPLY, activity.COMPACTION)
    assert (compaction["started_at"], compaction["ended_at"]) == (iso(T0 + 10), iso(T0 + 14))
    assert compaction["tokens"]["total"] == 500 and compaction["tokens"]["cached"] == 400
    assert answer["summary"]["traces"][0]["unrecognized"] == {}


def test_a_reply_s_start_is_kept_where_the_engine_records_one(tmp_path):
    for engine in ("dsh", "pi", "opencode"):
        turn = rows_of(read_run(run_with(tmp_path, engine)), activity.MODEL_TURN)[0]
        assert turn["started_at"] == iso(T0 + 1), engine


# ----------------------------------------- what a reader could not pair
@pytest.mark.parametrize("engine", sorted(set(SHAPES) - {"opencode"}))
def test_a_call_with_no_result_stays_open_and_is_counted(tmp_path, engine):
    records = SHAPES[engine]()
    # Drop the record that carries the second call's result.
    drop = max(index for index, row in enumerate(records) if "call_2" in json.dumps(row))
    answer = read_run(run_with(tmp_path, engine, records[:drop] + records[drop + 1:]))
    first, second = rows_of(answer, activity.TOOL)
    assert first["status"] == activity.OK
    assert second["status"] == activity.OPEN and second["ended_at"] is None and second["duration_s"] is None
    assert answer["summary"]["traces"][0]["unpaired"] == {"open": 1, "orphan": 0}


def test_an_opencode_call_still_running_is_open(tmp_path):
    records = opencode_records()
    records[-1]["parts"][0]["state"].update({"status": "running", "time": {"start": ms(T0 + 6)}})
    second = rows_of(read_run(run_with(tmp_path, "opencode", records)), activity.TOOL)[1]
    assert second["status"] == activity.OPEN and second["ended_at"] is None


@pytest.mark.parametrize("engine", sorted(set(SHAPES) - {"opencode"}))
def test_a_result_nobody_asked_for_is_kept_as_an_orphan(tmp_path, engine):
    records = SHAPES[engine]()
    # Drop the record that carries the first call (its first mention).
    drop = min(index for index, row in enumerate(records)
               if "call_1" in json.dumps(row) and row.get("type") != "api-request-blob")
    answer = read_run(run_with(tmp_path, engine, records[:drop] + records[drop + 1:]))
    assert answer["summary"]["traces"][0]["unpaired"] == {"open": 0, "orphan": 1}
    orphan, = [row for row in rows_of(answer, activity.TOOL) if row["status"] == activity.ORPHAN]
    assert orphan["source"]["call_id"] == "call_1" and orphan["target"] is None


@pytest.mark.parametrize("engine,record,named", [
    ("dsh", {"type": "tool/retry", "seq": 99, "time": ms(T0 + 9), "data": {}}, "tool/retry"),
    ("codex", {"timestamp": iso(T0 + 9), "type": "response_item", "payload": {"type": "web_search"}},
     "response_item/web_search"),
    ("claude-code", {"type": "tool-progress", "timestamp": iso(T0 + 9)}, "tool-progress"),
    ("pi", {"type": "compaction", "id": "c", "timestamp": iso(T0 + 9)}, "compaction"),
    ("opencode", {"type": "message", "info": {"role": "assistant", "id": "m9"},
                  "parts": [{"type": "browser", "id": "p"}]}, "part/browser"),
])
def test_a_record_kind_a_reader_was_not_written_for_is_named_not_skipped(tmp_path, engine, record, named):
    answer = read_run(run_with(tmp_path, engine, SHAPES[engine]() + [record]))
    assert answer["summary"]["traces"][0]["unrecognized"] == {named: 1}
    assert len(rows_of(answer, activity.TOOL)) == 2


# --------------------------------------------------------- the registry
def test_every_engine_that_exports_a_trace_has_a_reader_and_every_reader_a_fixture():
    """Two pins, because one is blind to the case it exists for.

    The universe is the registry's own list of engines. Every one of them that
    exports a trace must name a reader that loads, and must have a fixture
    here in its real shape -- so an engine added to the platform fails this
    test until its trace can be read *and* that reading is tested.
    """
    exporting = {name for name in harness_engine_names() if exports_native_trace(name)}
    reading = {name for name in harness_engine_names() if native_activity_reader(name) is not None}
    assert exporting, "the registry lists no engine that exports a trace"
    assert exporting == reading
    assert exporting == set(SHAPES)
    # Five engines, five different functions: none borrows another's reader.
    assert len({native_activity_reader(name) for name in exporting}) == len(exporting)


def test_a_reader_is_named_by_the_engine_class_and_a_bad_name_is_an_error(monkeypatch):
    assert native_activity_reader("dsh") is native.dsh
    assert native_activity_reader("no-such-engine") is None
    monkeypatch.setattr(harness_engine_class("dsh"), "native_activity", "multivac_rsi.activity.native:no_such_reader")
    with pytest.raises(AttributeError):
        native_activity_reader("dsh")
    monkeypatch.setattr(harness_engine_class("dsh"), "native_activity", "not-a-reference")
    with pytest.raises(ValueError):
        native_activity_reader("dsh")
    monkeypatch.setattr(harness_engine_class("dsh"), "native_activity", None)
    assert native_activity_reader("dsh") is None


# ------------------------------------------------------- what is unread
def test_a_trace_nobody_can_read_is_reported_with_its_file_and_reason(tmp_path, monkeypatch):
    run = tmp_path / "run"
    where = "agent_process/native_trace/session_evidence.tar.gz"
    archive(run / where, "no-such-engine", dsh_records())
    answer = read_run(run)
    assert answer["rows"] == [] and answer["summary"]["traces"] == []
    unread, = answer["summary"]["unread"]
    assert unread["file"] == where and "no-such-engine" in unread["reason"]

    archive(run / where, "dsh", dsh_records(), schema="multivac_rsi.native_trace.v9")
    unread, = read_run(run)["summary"]["unread"]
    assert "native_trace.v9" in unread["reason"]

    archive(run / where, "dsh", dsh_records())
    monkeypatch.setattr(harness_engine_class("dsh"), "native_activity", "multivac_rsi.activity.native:no_such_reader")
    unread, = read_run(run)["summary"]["unread"]
    assert "cannot be loaded" in unread["reason"]

    (run / where).write_bytes(b"not a tar file")
    unread, = read_run(run)["summary"]["unread"]
    assert "cannot be opened" in unread["reason"]


def test_a_trace_recorded_under_either_product_name_is_the_same_format(tmp_path):
    for schema in ("multivac_rsi.native_trace.v1", "multivac_rsi.native_trace.v1"):
        run = run_with(tmp_path / schema, "pi", schema=schema)
        assert len(rows_of(read_run(run), activity.TOOL)) == 2, schema
    assert activity.same_format("multivac_rsi.native_trace.v1", activity.TRACE_FORMAT)
    assert not activity.same_format("multivac_rsi.native_trace.v10", activity.TRACE_FORMAT)
    assert not activity.same_format("native_trace.v1.extra", activity.TRACE_FORMAT)


def test_a_line_that_is_not_json_is_counted_and_the_rest_is_read(tmp_path):
    records = pi_records()
    answer = read_run(run_with(tmp_path, "pi", records[:4] + ["{not json", "[1, 2]"] + records[4:]))
    assert answer["summary"]["traces"][0]["undecodable_lines"] == 2
    assert len(rows_of(answer, activity.TOOL)) == 2


def test_a_reader_that_stops_part_way_keeps_what_it_had_found(tmp_path, monkeypatch):
    def half(records, trace):
        for line, record in records:
            if line == 6:
                raise RuntimeError("a shape nobody expected")
            native.pi([(line, record)], trace)

    monkeypatch.setattr(native, "half", half, raising=False)
    monkeypatch.setattr(harness_engine_class("pi"), "native_activity", "multivac_rsi.activity.native:half")
    answer = read_run(run_with(tmp_path, "pi"))
    assert [row["source"]["call_id"] for row in rows_of(answer, activity.TOOL)] == ["call_1"]
    unread, = answer["summary"]["unread"]
    assert unread["file"].endswith("!native/session.jsonl") and "RuntimeError" in unread["reason"]


def test_only_the_engine_s_own_session_file_is_read_out_of_an_archive(tmp_path):
    """dsh archives its SDK events beside its session file; both hold the same calls."""
    run = run_with(tmp_path, "dsh", extra=[("harness_events.jsonl", "sdk_events",
                                            [{"event": "sdk_event", "data": row} for row in dsh_records()])])
    answer = read_run(run)
    assert len(rows_of(answer, activity.TOOL)) == 2
    assert [trace["member"] for trace in answer["summary"]["traces"]] == ["native/session.jsonl"]


def test_the_finished_archive_is_read_and_a_snapshot_only_when_there_is_no_other(tmp_path):
    run = tmp_path / "run"
    folder = run / "agent_process/native_trace"
    archive(folder / "session_evidence_snapshot.tar.gz", "pi", pi_records()[:5])
    answer = read_run(run)
    assert answer["summary"]["traces"][0]["snapshot"] is True and len(rows_of(answer, activity.TOOL)) == 1
    archive(folder / "session_evidence.tar.gz", "pi", pi_records())
    answer = read_run(run)
    assert answer["summary"]["traces"][0]["snapshot"] is False and len(rows_of(answer, activity.TOOL)) == 2


def test_a_generation_s_trace_carries_its_generation(tmp_path):
    run = tmp_path / "run"
    archive(run / "generations/gen0/agent_process/native_trace/session_evidence.tar.gz", "pi", pi_records())
    archive(run / "generations/gen2/agent_process/native_trace/session_evidence.tar.gz", "codex", codex_records())
    answer = read_run(run, layer=1)
    assert {(row["engine"], row["generation"]) for row in rows_of(answer, activity.TOOL)} == {("pi", 0), ("codex", 2)}
    assert {row["layer"] for row in answer["rows"]} == {1}


# ---------------------------------- the platform's own three sources
def full_run(tmp_path: Path) -> Path:
    run = run_with(tmp_path, "pi")
    journal(run / "gate_audit.jsonl", [
        {"ts": "2026-11-15T10:33:49Z", "op": "eval.submit_attempt", "requester": "agent", "ok": True, "id": None,
         "role": None, "image": None, "has_argv": False, "mode": None, "error_type": None,
         "kind": "solver_program", "path": "solver", "attempt_id": "att-1"},
        {"ts": "2026-11-15T10:34:30Z", "op": "eval.wait", "requester": "agent", "ok": False, "id": None,
         "role": None, "image": None, "has_argv": False, "mode": None, "error_type": "LeaseRejected",
         "error": "unknown evaluation attempt_id"},
    ])
    journal(run / "ledger.jsonl", [
        {"kind": "llm", "ref": "llm", "ts": T0 + 2, "tokens": 5, "data": {}, "note": "", "charged": True},
        {"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 4, "charged": False, "note": "", "data": {
            "cmd": "HTTPS_PROXY=http://proxy.internal:3128 python3 evaluate.py", "exit": 0, "duration_s": 1.5,
            "denied": False}},
        {"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 9, "charged": False, "note": "not on the allow list",
         "data": {"cmd": "rm -rf /", "exit": None, "duration_s": None, "denied": True}},
    ])
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-15T10:33:48Z", "event": "loop_started", "operations": ["propose"]},
        {"ts": "2026-11-15T10:33:49Z", "event": "loop_step_started", "step": "round/1/change/0",
         "operation": "propose", "position": "change", "performer": "agent"},
        {"ts": "2026-11-15T10:34:00Z", "event": "loop_framework_evaluation", "step": "round/1/experiment/0",
         "ok": True, "attempt_id": "att-1"},
        {"ts": "2026-11-15T10:34:01Z", "event": "loop_step_started", "step": "round/2/change/0",
         "operation": "propose", "position": "change", "performer": "agent"},
    ])
    journal(run / "loop/steps.jsonl", [
        {"step": "round/1/change/0", "operation": "propose", "position": "change", "seconds": 4.0},
        {"step": "round/1/experiment/0", "operation": "evaluate", "position": "experiment", "seconds": 6.0,
         "attempt_id": "att-1"},
    ])
    return run


def test_gate_operations_commands_and_loop_steps_join_the_timeline(tmp_path):
    answer = read_run(full_run(tmp_path))
    assert answer["summary"]["kinds"] == {"tool": 2, "gate": 2, "platform_cmd": 2, "model_turn": 2, "loop_step": 3,
                                          "agent_text": 2}
    assert answer["summary"]["sources"] == {"gate_audit.jsonl": 2, "ledger.jsonl": 2, "monitor_trajectory.jsonl": 3}

    submit, wait = rows_of(answer, activity.GATE)
    assert (submit["name"], submit["who"], submit["status"]) == ("eval.submit_attempt", "agent", activity.OK)
    assert submit["target"] == "kind=solver_program path=solver" and submit["where"]["attempt_id"] == "att-1"
    assert wait["status"] == activity.FAILED and wait["error"] == "LeaseRejected: unknown evaluation attempt_id"
    assert submit["duration_s"] is None  # the audit records one instant, not how long it took

    ran, refused = rows_of(answer, activity.PLATFORM_CMD)
    assert (ran["started_at"], ran["ended_at"], ran["duration_s"]) == (iso(T0 + 2.5), iso(T0 + 4), 1.5)
    assert (ran["status"], ran["exit_code"], ran["who"]) == (activity.OK, 0, "platform")
    assert ran["source"]["lease"] == "lease-1"
    assert refused["status"] == activity.DENIED and refused["error"] == "not on the allow list"
    assert (refused["started_at"], refused["ended_at"]) == (iso(T0 + 9), None)

    first, evaluated, second = rows_of(answer, activity.LOOP_STEP)
    assert (first["name"], first["who"], first["duration_s"], first["status"]) == ("propose", "agent", 4.0, activity.OK)
    assert first["where"] == {"round": 1, "position": "change", "step": "round/1/change/0", "phase": None,
                              "attempt_id": None, "how_known": activity.RECORDED}
    # The harness's own evaluation is written when it ends, so its start is worked back.
    assert (evaluated["name"], evaluated["who"]) == (activity.FRAMEWORK_STEP, "framework")
    assert (evaluated["started_at"], evaluated["ended_at"]) == (iso(T0 + 7), iso(T0 + 13))
    assert second["status"] == activity.OPEN and second["ended_at"] is None


def test_a_row_s_place_in_the_loop_says_how_it_is_known(tmp_path):
    answer = read_run(full_run(tmp_path))
    known = {(row["kind"], row["source"].get("call_id") or row["name"]): row["where"] for row in answer["rows"]}
    # 10:33:50, inside round/1/change (10:33:49 -- 10:33:53): matched, and said to be matched.
    assert known[("tool", "call_1")] == {"round": 1, "position": "change", "step": "round/1/change/0",
                                         "phase": None, "attempt_id": None, "how_known": activity.TIME_WINDOW}
    # 10:33:53 is the step's last second; 10:33:54 would not be. call_2 starts at :53.
    assert known[("tool", "call_2")]["how_known"] == activity.TIME_WINDOW
    # 10:34:30 falls in round 2's change step, which has not ended: it runs on.
    assert known[("gate", "eval.wait")]["round"] == 2
    assert known[("gate", "eval.wait")]["how_known"] == activity.TIME_WINDOW
    # Nothing but a loop step is ever "recorded": no source records a place on anything else.
    assert {row["kind"] for row in answer["rows"] if row["where"]["how_known"] == activity.RECORDED} == {"loop_step"}
    # 10:33:48, a second before the first step began: no step to match, and none is made up.
    early = rows_of(answer, activity.MODEL_TURN)[0]
    assert early["started_at"] == iso(T0 + 1) and early["where"]["how_known"] == activity.UNKNOWN
    assert early["where"]["round"] is None
    # What the Agent said before its first call falls in a step's window like the call does.
    assert answer["summary"]["how_known"] == {"recorded": 3, "time_window": 9, "unknown": 1}


def test_without_a_loop_no_place_is_claimed(tmp_path):
    answer = read_run(run_with(tmp_path, "codex"))
    assert {row["where"]["how_known"] for row in answer["rows"]} == {activity.UNKNOWN}
    assert all(row["where"]["round"] is None and row["where"]["position"] is None for row in answer["rows"])


def test_rows_are_in_time_order_numbered_and_all_of_one_shape(tmp_path):
    answer = read_run(full_run(tmp_path))
    rows = answer["rows"]
    assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1))
    moments = [row["started_at"] or row["ended_at"] for row in rows]
    assert all(moments) and moments == sorted(moments)
    fields = {"schema", "seq", "run", "layer", "generation", "where", "who", "engine", "model", "kind", "name",
              "target", "target_kind", "input", "started_at", "ended_at", "duration_s", "status", "exit_code",
              "error", "outcome", "outcome_word", "output", "tokens", "source"}
    assert all(set(row) == fields for row in rows)
    assert {row["schema"] for row in rows} == {"multivac_rsi.activity.v1"} == {answer["schema"]}
    assert {row["kind"] for row in rows} <= set(activity.KINDS)
    assert {row["run"] for row in rows} == {"run-pi"}
    # At one instant: the step, then the reply, then what the reply asked for.
    at = [row["kind"] for row in rows if (row["started_at"] or row["ended_at"]) == iso(T0 + 2)]
    assert at == sorted(at, key=["loop_step", "model_turn", "gate", "tool", "platform_cmd"].index)


def test_reading_a_run_changes_nothing_in_it(tmp_path):
    run = full_run(tmp_path)
    before = {path.relative_to(run).as_posix(): (path.stat().st_mtime_ns, path.stat().st_size)
              for path in run.rglob("*")}
    read_run(run)
    assert before == {path.relative_to(run).as_posix(): (path.stat().st_mtime_ns, path.stat().st_size)
                      for path in run.rglob("*")}


def test_an_empty_directory_is_an_empty_timeline_and_not_an_error(tmp_path):
    answer = read_run(tmp_path)
    assert answer["rows"] == [] and answer["summary"]["unread"] == []
    assert answer["summary"]["kinds"] == {kind: 0 for kind in activity.KINDS}


# ------------------------------------------------------------ redaction
SECRET = "s3cr3t-value-of-this-test"


def test_what_a_row_shows_has_lost_every_credential_by_value_and_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    records = pi_records()
    records[3]["message"]["content"][-1]["arguments"] = {
        "command": "export OPENAI_API_KEY=abcdefgh12345 && curl -H 'Authorization: Bearer zyxwvu98765' "
                   "https://example.invalid/v1 -d " + SECRET, "timeout": 30}
    records[6]["message"]["content"][0]["text"] = "denied for " + SECRET
    run = run_with(tmp_path, "pi", records)
    journal(run / "ledger.jsonl", [{"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 4, "note": "", "data": {
        "cmd": "HTTPS_PROXY=http://proxy.internal:3128 NO_PROXY=localhost,10.0.0.1 python3 evaluate.py " + SECRET,
        "exit": 0, "duration_s": 1.5, "denied": False}}])
    answer = read_run(run)
    printed = json.dumps(answer, ensure_ascii=False)
    for gone in (SECRET, "abcdefgh12345", "zyxwvu98765", "proxy.internal", "10.0.0.1"):
        assert gone not in printed, gone
    first = rows_of(answer, activity.TOOL)[0]
    assert first["target"] == ("export OPENAI_API_KEY=[REDACTED] && curl -H 'Authorization: Bearer [REDACTED]' "
                               "https://example.invalid/v1 -d [REDACTED]")
    # The arguments beyond the command are kept, redacted the same way.
    assert json.loads(first["input"])["timeout"] == 30 and SECRET not in first["input"]
    assert json.loads(first["input"])["command"] == first["target"]
    assert rows_of(answer, activity.TOOL)[1]["error"] == "denied for [REDACTED]"
    # The same result is the call's output too, redacted the same way.
    assert rows_of(answer, activity.TOOL)[1]["output"] == {"text": "denied for [REDACTED]", "chars": len("denied for " + SECRET), "cut": False}
    command, = rows_of(answer, activity.PLATFORM_CMD)
    assert command["target"] == "HTTPS_PROXY=[REDACTED] NO_PROXY=[REDACTED] python3 evaluate.py [REDACTED]"
    # What was removed is counted by the slot's name; no value is kept anywhere.
    masked = answer["summary"]["masked"]
    # Each place a value was shown counts: the denied call's error and its output are two.
    assert masked["by_value"] == 5
    assert masked["by_name"] == {"credential": {"AUTHORIZATION": 2, "OPENAI_API_KEY": 2},
                                 "proxy": {"HTTPS_PROXY": 1, "NO_PROXY": 1}}
    # And per kind of row, so "what the Agent typed" can be told from "what the platform ran".
    assert masked["by_kind"] == {
        "tool": {"by_value": 4, "by_name": {"credential": {"AUTHORIZATION": 2, "OPENAI_API_KEY": 2}},
                 "addresses": {}, "key_blocks": {}, "token_shapes": {}},
        "platform_cmd": {"by_value": 1, "by_name": {"proxy": {"HTTPS_PROXY": 1, "NO_PROXY": 1}},
                         "addresses": {}, "key_blocks": {}, "token_shapes": {}}}
    # The private address inside NO_PROXY went with the slot's value: not counted again as an address.
    assert masked["addresses"] == {}


def test_addresses_are_hidden_everywhere_a_row_shows_text_and_counted_apart(tmp_path):
    from multivac_rsi.redaction import site_addresses

    site = site_addresses({"egress_proxy": "http://198.51.100.7:3128", "control_host": "ctl.example.test"})
    near = "10.0.0.9"
    records = pi_records()
    records[3]["message"]["content"][-1]["arguments"] = {"command": "ssh %s -p 22 ; ping 198.51.100.7" % near}
    records[6]["message"]["content"][0]["text"] = "dial tcp %s:22: connection refused" % near
    run = run_with(tmp_path, "pi", records)
    journal(run / "ledger.jsonl", [{"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 4, "note": "", "data": {
        "cmd": "curl -x http://198.51.100.7:3128 https://ctl.example.test/x", "exit": 0, "duration_s": 1.5,
        "denied": False}}])
    answer = read_run(run, site=site, secrets=())
    printed = json.dumps(answer, ensure_ascii=False)
    for gone in (near, "198.51.100.7", "ctl.example.test"):
        assert gone not in printed, gone
    first, second = rows_of(answer, activity.TOOL)[:2]
    assert first["target"] == "ssh [ADDRESS] -p 22 ; ping {site:egress_proxy:host}"
    assert second["error"] == "dial tcp [ADDRESS]:22: connection refused"
    command, = rows_of(answer, activity.PLATFORM_CMD)
    assert command["target"] == "curl -x {site:egress_proxy} https://{site:control_host}/x"
    masked = answer["summary"]["masked"]
    assert masked["by_value"] == 0 and masked["by_name"] == {}
    assert second["output"]["text"] == "dial tcp [ADDRESS]:22: connection refused"
    # The command's target, the failed call's error and the same call's output.
    assert masked["addresses"] == {"private": 3, "site:egress_proxy:host": 1, "site:egress_proxy": 1,
                                   "site:control_host": 1}
    assert masked["site_addresses"] == "loaded"
    # Read with no profile, it says so instead of hiding fewer addresses quietly.
    from multivac_rsi.redaction import SiteAddresses
    bare = read_run(run, site=SiteAddresses({}, "profile missing"), secrets=())
    assert bare["summary"]["masked"]["site_addresses"] == "profile missing"
    assert near not in json.dumps(bare)


# ------------------------------------------------------------------ CLI
def test_the_command_prints_a_summary_or_the_rows(tmp_path, capsys):
    run = full_run(tmp_path)
    assert main([str(run)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema"] == activity.SCHEMA and summary["kinds"]["tool"] == 2 and "rows" in summary
    assert main([str(run), "--rows", "--kind", "tool"]) == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["source"]["call_id"] for row in printed] == ["call_1", "call_2"]
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nowhere")])


def test_the_command_folds_tool_output_and_thinking_unless_asked_and_prints_what_the_agent_said(tmp_path, capsys):
    run = run_with(tmp_path, "pi")
    assert main([str(run), "--rows"]) == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    tools = [row for row in printed if row["kind"] == activity.TOOL and row["output"]]
    thoughts = [row for row in printed if row["kind"] == activity.AGENT_TEXT and row["name"] == "thinking"]
    said = [row for row in printed if row["kind"] == activity.AGENT_TEXT and row["name"] == "text"]
    assert tools and thoughts and said
    for row in tools + thoughts:
        # Folded to its size: how long it was and whether it was cut stay.
        assert row["output"]["text"] is None and row["output"]["folded"] is True and row["output"]["chars"] > 0
    assert [row["output"]["text"] for row in said] == [REPLY_TEXT]
    assert THOUGHT not in json.dumps(printed)
    assert main([str(run), "--rows", "--show-output", "--show-thinking"]) == 0
    shown_all = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(row["output"]["text"] and "folded" not in row["output"] for row in shown_all if row["output"])
    assert THOUGHT in json.dumps(shown_all)
    # One flag opens one of the two.
    assert main([str(run), "--rows", "--show-output"]) == 0
    one = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(row["output"]["text"] for row in one if row["kind"] == activity.TOOL and row["output"])
    assert THOUGHT not in json.dumps(one)


def test_a_survey_says_which_engines_real_traces_reached_and_what_was_not_read(tmp_path, capsys):
    """Counts over every run under a root, child runs included, and no row's content."""
    root = tmp_path / "runs"
    full_run(root)                                              # run-pi, with a loop
    run_with(root, "codex", codex_records() + [
        {"timestamp": iso(T0 + 9), "type": "response_item", "payload": {"type": "web_search"}}])
    child = root / "run-codex/children/l001-abcdef/run"
    archive(child / "agent_process/native_trace/session_evidence.tar.gz", "pi", pi_records()[:6])   # one call open
    archive(root / "strange/agent_process/native_trace/session_evidence.tar.gz", "no-such-engine", pi_records())
    (root / "empty").mkdir()
    (root / "a-file-not-a-run").write_text("x")
    answer = activity.survey(root)
    assert (answer["runs"], answer["runs_with_rows"], answer["runs_that_could_not_be_read"]) == (5, 3, 0)
    assert answer["engines"]["pi"]["traces"] == 2 and answer["engines"]["pi"]["tools"] == 4
    assert answer["engines"]["pi"]["open"] == 1 and answer["engines"]["pi"]["orphan"] == 0
    assert answer["engines"]["codex"]["unrecognized"] == {"response_item/web_search": 1}
    assert answer["engines_with_a_reader_no_trace_reached"] == ["claude-code", "dsh", "opencode"]
    assert answer["unread"] == [{"file": "session_evidence.tar.gz", "times": 1,
                                 "reason": "engine 'no-such-engine' declares no activity reader (native_activity)"}]
    assert answer["kinds"]["tool"] == 6 and answer["how_known"]["recorded"] == 3
    assert "ls -la" not in json.dumps(answer)
    assert main([str(root), "--survey"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == 5
