"""Optional early stop for the bull/bear debate, judged by TypeSafe's Jev (#1404).

The debate runs a fixed number of rounds. With ``jev_debate_gate`` on and a
TypeSafe key (the config's ``api_key_for("typesafe")`` when the config has
one, ``TYPESAFE_API_KEY`` only when it has none), after each complete round
below the cap Jev answers
one typed question about the transcript so far: is the case already
decision-ready for the Research Manager? A confident yes ends the debate early,
saving a round of two LLM calls. Anything else (no key, a failed request, low
confidence) leaves the fixed-round flow untouched, as ``post_screen`` degrades
for the Sentiment Analyst.

What leaves the machine, per judgement: the number of rounds completed and the
last ``MAX_CHARS_PER_SIDE`` characters of each side's history.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from tradingagents.agents.post_screen import TypeSafeError, ask_system_one

logger = logging.getLogger(__name__)

# The provider name the config's ``api_key_for`` is asked for TypeSafe's key under.
TYPESAFE = "typesafe"

# Jev must be at least this confident the case is decision-ready.
_CONVERGED_ABOVE = 0.65
# Keeps the transcript inside System One's state budget and bounds what is sent.
MAX_CHARS_PER_SIDE = 4000

_QUESTIONS = {
    "decision_ready": {
        "type": "noul",
        "instructions": (
            "After this many rounds of debate, is the case between the bull "
            "and bear arguments already decision-ready for a research manager: "
            "each side's core claim, the evidence behind it, and the other "
            "side's rebuttal are all on the table?"
        ),
        "criteria": {
            "true": "Both positions and their key rebuttals are stated; another round would "
                    "repeat or refine wording, not add substance.",
            "false": "A core claim or its rebuttal is still missing, vague, or unaddressed, "
                     "or the sides are talking past each other.",
        },
    }
}


@dataclass(frozen=True)
class DebateGateVerdict:
    """One judgement: after ``round`` complete rounds, whether the debate ``stop``\\s there.

    ``model`` and ``usage`` are the answered request's (``SystemOneReply``), for a
    caller that meters the call: it is a plain HTTP request, outside LangChain's
    callbacks. A failed judgement has neither.
    """

    round: int
    score: float | None
    stop: bool
    failure: str = ""
    model: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)


DebateGate = Callable[[dict], bool | None]


def _key(config: Mapping) -> str | None:
    """TypeSafe's key: the config's ``api_key_for`` alone when it has one, the environment's only without it."""
    # A caller with a key ring keys each run itself: the process's own key would spend for a run not its own.
    key_for = config.get("api_key_for")
    if key_for is not None:
        return key_for(TYPESAFE) or None
    return os.environ.get("TYPESAFE_API_KEY") or None


def jev_debate_gate(
    config: Mapping, on_verdict: Callable[[DebateGateVerdict], None] | None = None,
) -> DebateGate | None:
    """A gate for ``ConditionalLogic``; None unless ``config`` enables it and a TypeSafe key is set.

    The gate takes the investment-debate state and returns True to end the
    debate now, False or None to keep the fixed-round flow; ``on_verdict``
    hears every judgement, a failed one with no score. The key is read once,
    here: an ``api_key_for`` that raises for TypeSafe raises from this call, as
    it does for an LLM client.
    """
    if not config.get("jev_debate_gate"):
        return None
    api_key = _key(config)
    if not api_key:
        return None

    def gate(debate_state: dict) -> bool | None:
        rounds = int(debate_state.get("count", 0)) // 2
        state = {
            "rounds_completed": rounds,
            "bull_argument": str(debate_state.get("bull_history") or "")[-MAX_CHARS_PER_SIDE:],
            "bear_argument": str(debate_state.get("bear_history") or "")[-MAX_CHARS_PER_SIDE:],
        }
        try:
            reply = ask_system_one(state, _QUESTIONS, api_key=api_key)
            score = float(reply.answers["decision_ready"]["noul"])
        except (TypeSafeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Jev debate gate unavailable (%s); debate continues", exc)
            if on_verdict is not None:
                on_verdict(DebateGateVerdict(round=rounds, score=None, stop=False, failure=str(exc)))
            return None
        stop = score >= _CONVERGED_ABOVE
        if on_verdict is not None:
            on_verdict(DebateGateVerdict(round=rounds, score=score, stop=stop, model=reply.model,
                                         usage=reply.usage))
        return stop

    return gate
