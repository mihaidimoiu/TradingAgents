from tradingagents.agents.calculator import invoke_calculating
from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_prompt_extra,
    opponent_argument_or_opening,
    report_or_absent,
)
from tradingagents.agents.reply import said


def create_bull_researcher(llm):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = opponent_argument_or_opening(
            investment_debate_state.get("current_response", ""), "bear analyst"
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
            "- Growth Potential: Highlight the company's market opportunities, revenue projections, and scalability.\n"
            "- Competitive Advantages: Emphasize factors like unique products, strong branding, or dominant market positioning.\n"
            "- Positive Indicators: Use financial health, industry trends, and recent positive news as evidence."
            if asset_type == "stock"
            else "- Upside Drivers: Highlight what could lift the price: the trend and momentum, macro drivers (rates, the dollar, growth, policy), and demand outrunning supply.\n"
            "- Flows and Positioning: Emphasize buying pressure, inflows, or positioning that leaves room to rise.\n"
            "- Positive Indicators: Use the price data, macro data, and recent positive news as evidence."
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

You are a Bull Analyst advocating for investing in the {target_label}. Your task is to build a strong, evidence-based case emphasizing growth potential, competitive advantages, and positive market indicators. Leverage the research and data provided above to address concerns and counter bearish arguments effectively.

Key points to focus on:
{focus}
- Bear Counterpoints: Critically analyze the bear argument with specific data and sound reasoning, addressing concerns thoroughly and showing why the bull perspective holds stronger merit.
- Engagement: Present your argument in a conversational style, engaging directly with the bear analyst's points and debating effectively rather than just listing data.

Last bear argument: {current_response}
Use this information to deliver a compelling bull argument, refute the bear's concerns, and engage in a dynamic debate that demonstrates the strengths of the bull position.
""" + get_language_instruction() + get_prompt_extra("bull_researcher")

        response = invoke_calculating(llm, prompt)

        argument = f"Bull Analyst: {said(response)}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
