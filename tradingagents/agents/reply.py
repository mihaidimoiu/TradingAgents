"""A reply with nothing in it: asked for once more, and named when it stays empty."""

from collections.abc import Callable
from typing import Any

# What a debate records for a voice whose model answered nothing twice. An empty
# argument reads as a case to rebut, and the next speaker invents one (#1176).
NO_ARGUMENT = "(No argument this turn: the model returned no text. Do not infer what it would have said.)"


def text_of(reply: Any) -> str:
    """The reply's text; a provider's content blocks joined, anything that is not text left out."""
    content = getattr(reply, "content", "")
    if isinstance(content, str):
        return content.strip()
    parts = (block if isinstance(block, str) else block.get("text", "") if isinstance(block, dict) else ""
             for block in content or ())
    return "".join(parts).strip()


def blank(reply: Any) -> bool:
    """Whether the model said nothing: no text and no tool call (a cap spent on reasoning returns this)."""
    return not getattr(reply, "tool_calls", None) and not text_of(reply)


def asked_again(invoke: Callable[[Any], Any], prompt: Any) -> Any:
    """`invoke`'s reply to `prompt`, asked for once more when the first is blank. The second stands, blank or not."""
    reply = invoke(prompt)
    return invoke(prompt) if blank(reply) else reply


def said(reply: Any) -> str:
    """What a debate voice said, or the note that it said nothing."""
    return text_of(reply) or NO_ARGUMENT
