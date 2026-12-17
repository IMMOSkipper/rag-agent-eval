from app.agent import get_safe_history

def _msg(role, content="x"):
    return {"role": role, "content": content}

def test_empty_history_returns_empty():
    assert get_safe_history([]) == []

def test_system_prompt_survives_truncation():
    messages = [_msg("system", "规则")]
    for i in range(20):
        messages.append(_msg("user", f"u{i}"))
        messages.append(_msg("assistant", f"a{i}"))

    assert all(isinstance(m, dict) for m in messages)

    result = get_safe_history(messages)

    assert result[0]["role"] == "system"
    assert len(result) < len(messages)

def test_truncation_never_starts_with_tool_message():
    messages = [_msg("system", "规则")]
    for i in range(10):
        messages.append(_msg("user", f"u{i}"))
        messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c[i]"}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "结果"})

    result = get_safe_history(messages)

    assert result[0]["role"] == "system"
    assert result[1]["role"] == "user"

def test_without_system_prompt_starts_with_user():
    messages = []
    for i in range(10):
        messages.append(_msg("user", f"u{i}"))
        messages.append(_msg("assistant", f"a{i}"))

    result = get_safe_history(messages)

    assert result[0]["role"] == "user"