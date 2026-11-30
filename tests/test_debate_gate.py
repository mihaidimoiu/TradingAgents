"""The optional Jev debate gate (#1404): early stop only on a confident decision-ready
transcript, never on failure, never before both sides have spoken once, and never
consulted unless the config enables it and a TypeSafe key is set.
"""

from unittest.mock import patch

import pytest

from tradingagents.agents.debate_gate import DebateGateVerdict, jev_debate_gate
from tradingagents.agents.post_screen import SystemOneReply, TypeSafeError
from tradingagents.default_config import build_default_config
from tradingagents.graph.conditional_logic import ConditionalLogic

ENABLED = {"jev_debate_gate": True}
ASK = "tradingagents.agents.debate_gate.ask_system_one"


def _replying(*scores: float):
    """A stand-in for ``ask_system_one`` answering ``scores`` in turn."""
    replies = iter(SystemOneReply({"decision_ready": {"noul": s}}) for s in scores)
    return lambda state, questions, api_key: next(replies)


def _state(count: int, current: str = "Bull researcher: x") -> dict:
    return {
        "investment_debate_state": {
            "count": count,
            "current_response": current,
            "bull_history": "bull argument",
            "bear_history": "bear argument",
            "history": "bull argument bear argument",
            "judge_decision": "",
        }
    }


def _debate(count: int = 2, bull: str = "b", bear: str = "r") -> dict:
    return {"count": count, "bull_history": bull, "bear_history": bear}


@pytest.mark.unit
def test_gate_true_ends_debate_after_a_complete_round():
    logic = ConditionalLogic(max_debate_rounds=3, debate_gate=lambda s: True)
    assert logic.should_continue_debate(_state(2)) == "Research Manager"


@pytest.mark.unit
def test_gate_none_keeps_alternation():
    logic = ConditionalLogic(max_debate_rounds=3, debate_gate=lambda s: None)
    assert logic.should_continue_debate(_state(2)) == "Bear Researcher"


@pytest.mark.unit
def test_round_cap_wins_over_gate():
    logic = ConditionalLogic(max_debate_rounds=1, debate_gate=lambda s: None)
    assert logic.should_continue_debate(_state(2)) == "Research Manager"


@pytest.mark.unit
def test_gate_not_consulted_mid_round():
    calls = []

    def gate(state) -> bool | None:
        calls.append(state["count"])
        return True

    logic = ConditionalLogic(max_debate_rounds=3, debate_gate=gate)
    assert logic.should_continue_debate(_state(1)) == "Bear Researcher"
    assert calls == []


@pytest.mark.unit
def test_gate_false_keeps_alternation():
    logic = ConditionalLogic(max_debate_rounds=3, debate_gate=lambda s: False)
    assert logic.should_continue_debate(_state(2)) == "Bear Researcher"


@pytest.mark.unit
def test_factory_without_key_returns_none(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert jev_debate_gate(ENABLED) is None


@pytest.mark.unit
def test_factory_disabled_returns_none_even_with_a_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    assert jev_debate_gate({"jev_debate_gate": False}) is None
    assert jev_debate_gate(build_default_config()) is None


@pytest.mark.unit
def test_factory_gate_maps_answers_to_bool(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    def fake_ask(state, questions, api_key):
        assert "decision_ready" in questions
        assert state["rounds_completed"] == 1
        return SystemOneReply({"decision_ready": {"noul": 0.9}})

    with patch(ASK, fake_ask):
        gate = jev_debate_gate(ENABLED)
        assert gate is not None
        assert gate(_debate()) is True


@pytest.mark.unit
def test_factory_gate_degrades_on_error(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    with patch(ASK, side_effect=TypeSafeError("HTTP 500")):
        assert jev_debate_gate(ENABLED)(_debate()) is None


@pytest.mark.unit
def test_env_override_registers(monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_JEV_DEBATE_GATE", "true")
    assert build_default_config()["jev_debate_gate"] is True


@pytest.mark.unit
def test_gate_is_off_by_default(monkeypatch):
    monkeypatch.delenv("TRADINGAGENTS_JEV_DEBATE_GATE", raising=False)
    assert build_default_config()["jev_debate_gate"] is False


@pytest.mark.unit
def test_each_judgement_is_reported(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    verdicts: list[DebateGateVerdict] = []
    with patch(ASK, _replying(0.4, 0.8)):
        gate = jev_debate_gate(ENABLED, on_verdict=verdicts.append)
        assert gate(_debate(2)) is False
        assert gate(_debate(4)) is True

    assert verdicts == [
        DebateGateVerdict(round=1, score=0.4, stop=False),
        DebateGateVerdict(round=2, score=0.8, stop=True),
    ]


@pytest.mark.unit
def test_a_failed_judgement_is_reported_without_a_score(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    verdicts: list[DebateGateVerdict] = []

    with patch(ASK, side_effect=TypeSafeError("HTTP 500")):
        jev_debate_gate(ENABLED, on_verdict=verdicts.append)(_debate())

    assert verdicts == [DebateGateVerdict(round=1, score=None, stop=False, failure="HTTP 500")]


@pytest.mark.unit
def test_only_the_tail_of_each_side_leaves_the_machine(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    sent = {}

    def fake_ask(state, questions, api_key):
        sent.update(state)
        return SystemOneReply({"decision_ready": {"noul": 0.1}})

    with patch(ASK, fake_ask):
        jev_debate_gate(ENABLED)(_debate(bull="B" * 10_000 + "end", bear="short"))

    assert set(sent) == {"rounds_completed", "bull_argument", "bear_argument"}
    assert len(sent["bull_argument"]) == 4000 and sent["bull_argument"].endswith("end")
    assert sent["bear_argument"] == "short"


@pytest.mark.unit
def test_the_key_rings_key_is_sent_not_the_environments(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-key")
    asked, keys = [], []

    def fake_ask(state, questions, api_key):
        keys.append(api_key)
        return SystemOneReply({"decision_ready": {"noul": 0.1}})

    config = {**ENABLED, "api_key_for": lambda provider: asked.append(provider) or "org-key"}
    with patch(ASK, fake_ask):
        jev_debate_gate(config)(_debate())

    assert asked == ["typesafe"] and keys == ["org-key"]


@pytest.mark.unit
def test_a_key_ring_without_typesafe_never_reaches_the_environments_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-key")
    assert jev_debate_gate({**ENABLED, "api_key_for": lambda provider: None}) is None


@pytest.mark.unit
def test_without_a_key_ring_the_environments_key_is_sent(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-key")
    keys = []

    def fake_ask(state, questions, api_key):
        keys.append(api_key)
        return SystemOneReply({"decision_ready": {"noul": 0.1}})

    with patch(ASK, fake_ask):
        jev_debate_gate(ENABLED)(_debate())

    assert keys == ["server-key"]


@pytest.mark.unit
def test_a_ring_that_refuses_typesafe_refuses_the_gate(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "server-key")

    def refuse(provider):
        raise PermissionError(f"no {provider} key")

    with pytest.raises(PermissionError, match="no typesafe key"):
        jev_debate_gate({**ENABLED, "api_key_for": refuse})


@pytest.mark.unit
def test_an_answered_judgement_carries_the_replys_model_and_usage(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    verdicts: list[DebateGateVerdict] = []
    reply = SystemOneReply({"decision_ready": {"noul": 0.9}}, "jev-1.13.0", {"input_tokens": 296, "output_tokens": 20})

    with patch(ASK, lambda state, questions, api_key: reply):
        jev_debate_gate(ENABLED, on_verdict=verdicts.append)(_debate())

    assert verdicts == [DebateGateVerdict(round=1, score=0.9, stop=True, model="jev-1.13.0",
                                          usage={"input_tokens": 296, "output_tokens": 20})]
