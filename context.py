"""Context management: shrink old tool results before each model call.

The full history stays in `messages` (and in the run log); only the copy sent
to the model is compacted. Old tool output is usually the bulk of the tokens
(file contents, command output) and the least useful once the model has
acted on it.
"""

TRUNCATE_TO = 300  # chars kept from an old tool result
NEVER_TRUNCATE = {"load_skill"}  # instructions, not data: must stay readable for the whole task


def compact(messages: list[dict], keep_recent: int = 4) -> tuple[list[dict], list[str], int]:
    """Return (messages_to_send, truncated_tool_call_ids, chars_saved).

    The newest `keep_recent` tool results are sent in full; older ones longer
    than TRUNCATE_TO are cut, with a note telling the model how to get them back.
    """
    pinned = {
        tc["id"]
        for m in messages
        for tc in m.get("tool_calls") or []
        if tc["function"]["name"] in NEVER_TRUNCATE
    }
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool" and m["tool_call_id"] not in pinned]
    old = set(tool_idx[: len(tool_idx) - keep_recent]) if keep_recent > 0 else set(tool_idx)

    out, truncated, saved = [], [], 0
    for i, m in enumerate(messages):
        content = m.get("content") or ""
        if i in old and len(content) > TRUNCATE_TO:
            short = (
                content[:TRUNCATE_TO]
                + f"\n...[old tool result truncated, was {len(content)} chars; "
                "call the tool again if you need the rest]"
            )
            saved += len(content) - len(short)
            truncated.append(m["tool_call_id"])
            m = {**m, "content": short}  # copy: never edit the real history
        out.append(m)
    return out, truncated, saved
