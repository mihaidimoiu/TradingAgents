"""A reply with no text and no tool call (a cap spent on reasoning) is asked for once more."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from tradingagents.agents.calculator import invoke_calculating
from tradingagents.agents.reply import NO_ARGUMENT, asked_again, blank, said
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher

_STATE = {
    "asset_type": "stock", "instrument_context": "AAPL", "market_report": "m", "sentiment_report": "s",
    "news_report": "n", "macro_report": "mac", "fundamentals_report": "f",
    "investment_debate_state": {"history": "", "bull_history": "", "bear_history": "", "current_response": "",
                                "count": 0},
}


class Model:
    """Answers with each of ``replies`` in turn; binds no tools, so every call is the plain one."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content=self.replies.pop(0))


@pytest.mark.unit
def test_a_blank_reply_is_asked_for_once_more():
    model = Model("", "the case")
    assert invoke_calculating(model, "prompt").content == "the case"
    assert model.calls == 2


@pytest.mark.unit
def test_a_reply_with_text_or_a_tool_call_is_not_asked_again():
    assert not blank(AIMessage(content="", tool_calls=[{"name": "calculate", "args": {}, "id": "1"}]))
    assert not blank(AIMessage(content=[{"type": "text", "text": "said"}]))
    assert blank(AIMessage(content=[{"type": "reasoning", "summary": []}]))
    model = Model("the case")
    asked_again(model.invoke, "prompt")
    assert model.calls == 1


@pytest.mark.unit
def test_a_voice_blank_twice_is_recorded_as_having_said_nothing():
    model = Model("", "  ")
    turn = create_bull_researcher(model)(_STATE)["investment_debate_state"]
    assert model.calls == 2
    assert turn["current_response"] == f"Bull Analyst: {NO_ARGUMENT}"
    assert said(SimpleNamespace(content="the case")) == "the case"
