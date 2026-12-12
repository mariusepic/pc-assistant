import json

from pc_assistant import tools
from pc_assistant.llm import SCREEN_MARK, collapse_turns, compact_history, summarize_turn


def _call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_compact_keeps_last_screen():
    msgs = [{"role": "assistant", "content": None, "tool_calls": [_call("a", "read_screen", {})]},
            {"role": "tool", "tool_call_id": "a", "content": "BIG1"},
            {"role": "assistant", "content": None, "tool_calls": [_call("b", "read_screen", {})]},
            {"role": "tool", "tool_call_id": "b", "content": "BIG2"}]
    compact_history(msgs)
    assert msgs[1]["content"].startswith("(old screen") and msgs[3]["content"] == "BIG2"


def test_summary():
    turn = [{"role": "user", "content": "disk"},
            {"role": "assistant", "content": None, "tool_calls": [_call("x", "run_shell", {"command": "df -h /"})]},
            {"role": "tool", "tool_call_id": "x", "content": "exit 0\nFilesystem Size\n/dev/x 1T"}]
    s = summarize_turn("You have 1 TB.", turn)
    assert s.startswith("You have 1 TB.") and "$ run_shell df -h /" in s and "/dev/x 1T" in s


def test_registry_and_schemas():
    names = {t["function"]["name"] for t in tools.schemas()}
    assert {"run_shell", "open", "read_screen", "click", "type_text", "press_keys", "scroll",
            "window", "wait", "play_youtube", "set_volume", "system_status"} <= names


def test_unknown_tool_and_bad_args():
    from pc_assistant.config import Config
    ctx = tools.Context(cfg=Config())
    assert tools.call("nope", {}, ctx).startswith("error")
    assert "waited" in tools.call("wait", {"seconds": 0.1, "junk": 1}, ctx)


def test_compact_drops_old_action_screens():
    msgs = [{"role": "assistant", "content": None, "tool_calls": [_call("a", "click", {"item": 1})]},
            {"role": "tool", "tool_call_id": "a", "content": "left-clicked [1]" + SCREEN_MARK + "BIG1"},
            {"role": "assistant", "content": None, "tool_calls": [_call("b", "press_keys", {"keys": "enter"})]},
            {"role": "tool", "tool_call_id": "b", "content": "pressed enter" + SCREEN_MARK + "BIG2"}]
    compact_history(msgs)
    assert msgs[1]["content"] == "left-clicked [1]" and msgs[3]["content"].endswith("BIG2")


def test_collapse_turns_keeps_last_whole():
    sysm = {"role": "system", "content": "S"}
    t1 = [{"role": "user", "content": "q1"},
          {"role": "assistant", "content": None, "tool_calls": [_call("a", "run_shell", {"command": "x"})]},
          {"role": "tool", "tool_call_id": "a", "content": "exit 0"},
          {"role": "assistant", "content": "a1"}]
    t2 = [{"role": "user", "content": "q2"},
          {"role": "assistant", "content": None, "tool_calls": [_call("b", "run_shell", {"command": "y"})]},
          {"role": "tool", "tool_call_id": "b", "content": "exit 0"},
          {"role": "assistant", "content": "a2"}]
    out = collapse_turns([sysm] + t1 + t2)
    assert out == [sysm, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}] + t2
