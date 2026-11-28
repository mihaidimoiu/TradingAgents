from tradingagents.agents.calculator import invoke_calculating
from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_prompt_extra,
    opponent_argument_or_opening,
    report_or_absent,
)
from tradingagents.agents.reply import said


def create_bear_researcher(llm):
    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

        current_response = opponent_argument_or_opening(
            investment_debate_state.get("current_response", ""), "bull analyst"
        )
        market_research_report = report_or_absent(state["market_report"], "market")
        sentiment_report = report_or_absent(state["sentiment_report"], "sentiment")
        news_report = report_or_absent(state["news_report"], "news")
        macro_report = report_or_absent(state.get("macro_report", ""), "macro")
        fundamentals_report = report_or_absent(state["fundamentals_report"], "fundamentals")
        instrument_context = get_instrument_context_from_state(state)
        asset_type = state.get("asset_type", "stock")
        target_label = "stock" if asset_type == "stock" else "asset"
        fundamentals_label = (
            "Company fundamentals report"
            if asset_type == "stock"
            else "Asset fundamentals report (may be unavailable: it is not a company)"
        )
        focus = (
            "- Risks and Challenges: Highlight factors like market saturation, financial instability, or macroeconomic threats that could hinder the stock's performance.\n"
            "- Competitive Weaknesses: Emphasize vulnerabilities such as weaker market positioning, declining innovation, or threats from competitors.\n"
            "- Negative Indicators: Use evidence from financial data, market trends, or recent adverse news to support your position."
            if asset_type == "stock"
            else "- Risks and Challenges: Highlight what could push the price down: a weakening trend, macro drivers turning against it (rates, the dollar, growth, policy), or supply outrunning demand.\n"
            "- Flows and Positioning: Emphasize selling pressure, outflows, or crowded positioning that could unwind.\n"
            "- Negative Indicators: Use evidence from the price data, macro data, or recent adverse news to support your position."
        )

        # Prompt layout is cache-aware (#750): the debate-wide shared context
        # (reports, trader decision where applicable, then the append-only
        # debate history) leads, and the per-role instructions trail. Every
        # debate turn therefore extends a byte-identical prefix that provider
        # prompt caches can serve at the cached-token rate; with the role text
        # first, no two turns ever share a prefix and every turn bills full
        # price. Wording is unchanged — sections are only reordered.
        prompt = f"""Resources available:

{instrument_context}
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Macroeconomic report: {macro_report}
{fundamentals_label}: {fundamentals_report}
Conversation history of the debate: {history}

You are a Bear Analyst making the case against investing in the {target_label}. Your goal is to present a well-reasoned argument emphasizing risks, challenges, and negative indicators. Leverage the research and data provided above to highlight potential downsides and counter bullish arguments effectively.

Key points to focus on:

{focus}
- Bull Counterpoints: Critically analyze the bull argument with specific data and sound reasoning, exposing weaknesses or over-optimistic assumptions.
- Engagement: Present your argument in a conversational style, directly engaging with the bull analyst's points and debating effectively rather than simply listing facts.

Last bull argument: {current_response}
Use this information to deliver a compelling bear argument, refute the bull's claims, and engage in a dynamic debate that demonstrates the risks and weaknesses of investing in the {target_label}.
""" + get_language_instruction() + get_prompt_extra("bear_researcher")

        response = invoke_calculating(llm, prompt)

        argument = f"Bear Analyst: {said(response)}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
