# The fork

`mihaidimoiu/TradingAgents`, the Python library stonks-bot runs its research on, pinned there by `rev` in
`pyproject.toml`. This file is the one record of where the fork stands against upstream: where reading stopped,
what was taken, what was left out and what is ours. Update it in the same commit as any change it describes.

## Upstream is two lines now

| Line | What it is | What the fork does with it |
|---|---|---|
| `upstream/0.7.x` | The Python library, last released as v0.7.1 (27 Oct 2026) | **Merged** into `main` |
| `upstream/main` | Since 1.0.0 (24 Nov 2026) a TypeScript terminal app, published to npm. No Python package: no `pyproject.toml`, none of the modules stonks-bot imports | **Never merged** (it would delete the library). Read from release to release for fixes and ideas worth writing in Python |
| Open pull requests | Mostly written against the Python tree, which upstream no longer merges | Read, and ported by hand where they fix something |

## Where reading stopped

| What | Read through | On | Result |
|---|---|---|---|
| `upstream/0.7.x` | `9fa1196` (announce Trading-R1 official release) | 30 Dec 2026 | merged as `39503bd`; nothing new since |
| `upstream/main` | `d25ed95` (v1.0.4) | 30 Dec 2026 | the 1.0.0 tree (compute, tools, agents, skills, models, engine; not its terminal UI or the generated Tauric client) and each release since read; what was taken is listed below |
| Pull requests | #1849 | 30 Dec 2026 | taken and left out in the ledger below |
| Fork code | `7f4fb83` | 30 Dec 2026 | what stonks-bot pins (a later commit that edits only this file, the tests or `uv.lock` needs no new pin) |

### `upstream/main`, release by release

| Release | Commit | What changed that could matter in Python | Taken |
|---|---|---|---|
| 1.0.0 | `da95d50` | The rewrite: research agents answering a typed question over data from a Tauric API key. Its calculations, research methods and model plumbing were read against ours | The table below |
| 1.0.1 | `121265d` | A correlation of returns needs three returns, not three dates; price history reads 2, 3 and 5 years and a year spanning 29 February; report and plan wording | Nothing: stonks-bot's correlation asks for 30 shared returns (`data/correlation.MIN_OVERLAP`), and the rest is the terminal's own |
| 1.0.2 | `647ae8b` | At a step, time or token cap the lead agent gets five final steps in which only bookkeeping tools run, then answers; a specialist's report reaches the lead whole; a stream an OpenAI-compatible server ends without its finish is retried; a news time that is a listing time is labelled; a decision is kept only with an answer; a stale lock found on macOS too; Gemini 4 Carbon the Google default | Nothing: the Python line has no agent loop with caps or bookkeeping tools, and its debaters read the analysts' reports whole; a cut reply is stonks-bot's `research/stream.py`; Yahoo news is dated by `pubDate`/`providerPublishTime` alone, never a listing time; the memory log is unused (`PackMemory`); the fork's file locks are `flock`, released by the kernel when a process ends; model ids are stonks-bot's `llm_models.yaml` |
| 1.0.3 | `1d94c9c` | Tauric's API 2.x: renamed and nullable fields (`accepted_at`, a listing's last date and reason, a dataset's completeness), its own page sizes, its rate-limit retry instructions and daily allowance; an identical read asked once per turn (`src/data/request-scope.ts`); a capped turn's usage reported | Nothing: the Python line reads no Tauric API, and stonks-bot builds a run's evidence once, before the debate, so no read repeats within it |
| 1.0.4 | `d25ed95` | A flat series has no correlation; the optimiser's weights sum to 1 under nearly equal means; a peer listed twice counts once; a cited id with no source shows as `[?]`; every rating of one answer is kept; plan mode without agents; one date format reused per exchange zone; Tauric's API 3.0; automatic updates | Nothing: pandas gives no correlation for a price that never moved; stonks-bot has no optimiser, picks peers from its catalogue in code, counts unknown ids (`analysis/debates.py`) and keeps one ruling per run; the rest is the terminal's own |

### Taken from `upstream/main` (written in Python)

Most of it landed in stonks-bot, not here: the idea is upstream's, the code is ours. A stonks-bot commit is
marked `sb`.

| Idea | Upstream source (1.0.0) | Where in ours | Commit |
|---|---|---|---|
| A blank reply asked for once more; a debate turn that stays blank is named | `src/agents/recovery.ts` | `agents/reply.py` | `0957490` |
| A reply cut at the output cap is said to be cut | `src/agents/loop.ts` (`answerCut`) | sb `research/stream.py` | sb `6e0ad23e` |
| Every agent told to cite: the debaters too | `src/agents/prompts.ts` | sb `research/corpus.py` (`DEBATE_CITE`, through `prompt_extra`) | sb `c91f2069` |
| A cited id that names no record is counted | `src/tools/evidence-store.ts` (`citationsOf`) | sb `analysis/debates.py` | sb `2e3e0c25` |
| Per-bar figures annualised over the bars a year has (365 for crypto) | `src/compute/risk.ts` (`perYear`) | sb `quant/base.py`, `analysis/backtest.py` | sb `81bda8bb` |
| A DCF says what the price implies, the terminal value's share and net debt | `specs/skills/dcf-valuation`, `src/compute/valuation.ts` | sb `analysis/valuation.py` | sb `3307e6fc`, sb `d801975b` |
| A change between periods that are not adjacent is not annualised as if they were | `src/compute/screen.ts` (`changeOf`) | sb `analysis/valuation.py` (`_growth`) | sb `3307e6fc` |
| Drawdown with its dates, the worst sessions, recent against window volatility | `specs/skills/risk-assessment`, `src/compute/risk.ts` | sb `analysis/price_risk.py` | sb `ee522999` |
| A move's cause only from an item that states it; an inference marked as one | `specs/skills/company-snapshot`, `market-brief`, `specs/agents/*` | sb `research/corpus.py` (`STATED`) | sb `e7ab3c0d` |
| A session the size of an unadjusted split is named | `src/compute/risk.ts` (`SPLIT_LIKE`) | sb `analysis/price_risk.py`, `data/evidence_builder.py` | sb `d249eeb4` |
| Dated crossings of the indicator lines | `specs/skills/technical-analysis`, `src/compute/indicators.ts` (`crossingsOf`) | sb `analysis/crossings.py` | sb `abff2efc` |
| Returns taken after a pair's dates are matched | `src/compute/series.ts` (`align`) | sb `data/correlation.py` | sb `7cba93d8` |
| OpenAI asked not to keep responses (`store: false`), as a setting, off by default | `src/models/hosted.ts` | `openai_store` in `default_config.py`, `llm_clients/factory.py` | `4029e7f` |
| Model ids and prices the catalogue lists | `src/models/catalog.ts` | sb `llm_models.yaml` (prices from the providers' own pages) | sb `b69548e9` |

Read and not taken, with the reason:

| Upstream | Why not |
|---|---|
| Portfolio optimiser (`src/compute/optimize.ts`) | stonks-bot sizes one trade under hard caps; nothing allocates a book |
| Model-chosen WACC and growth, the sensitivity grid | code owns numbers: the DCF's rates are fixed |
| Plan mode, skills fetched on demand, agents choosing their tools | a run's evidence is built first and frozen; agent-invoked fetching is not reproducible |
| Doubling the output cap on a blank retry | the cap belongs to the client and changing it per call differs by provider; not verified live |
| Its own model clients, streaming stall watchdog, context compaction | langchain and the provider SDKs do this for the Python line; no multi-turn session to compact |
| Thesis-review devices (pre-mortem, conceded/answered/unsettled), calculator operands by evidence id | no evidence yet that they change a ruling; held until the judge-vs-debate record can measure it |

## Next time

```bash
git fetch upstream --tags
git log --oneline 9fa1196..upstream/0.7.x          # anything here is merged: git merge upstream/0.7.x
git log --oneline d25ed95..upstream/main           # new releases on the TypeScript line
git diff d25ed95 upstream/main -- CHANGELOG.md src/compute src/tools src/data src/agents   # read, never merge
gh pr list -R TauricResearch/TradingAgents --state all --limit 200   # numbers above #1849, open and closed
```

A pull request is applied with
`git diff $(git merge-base upstream/0.7.x pr/N) pr/N -- tradingagents tests | git apply --3way` after
`git fetch upstream pull/N/head:refs/remotes/pr/N`; one whose diff deletes `tradingagents/` was written against
the TypeScript tree and is skipped. Then `uv sync --upgrade --all-extras`, `uv run ruff check .`,
`uv run pytest -q`, this file's tables, a commit with no attribution lines, a push of `main`, and in stonks-bot
the new `rev`, `uv lock --upgrade-package tradingagents && uv sync`, its suite and `tests/test_upstream_contract.py`.

## What is ours

Changes no upstream pull request carries. A merge or a port must keep each of them.

| What | Where | Commit |
|---|---|---|
| A macro analyst; the news analyst reads news alone | `agents/analysts/macro_analyst.py` | `faff0d4` |
| Sentiment sources a caller supplies (upstream closed our #1407 unmerged) | `agents/analysts/sentiment_analyst.py` (`SentimentSources`) | `ad38511`, `0498681` |
| A calculator every agent works its arithmetic on; a schema answer makes its calculations in one call | `agents/calculator.py` | `68470e6`, `ce94c6b`, `69225ee` |
| A chain of stand-in providers, switched as the caller classifies each failure | `llm_clients/fallback.py` | `3c50b18` |
| Each provider's API key from the config's `api_key_for`, ahead of the environment | `llm_clients/` | `982d8b9` |
| The judges read a caller-built evidence index (`evidence_digest`) | `agents/managers/`, `agents/context.py` | `c293feb` |
| The caller states what each rating does with its book; the research manager reads the portfolio | `portfolio.py`, `agents/managers/` | `f938ab8`, `a58294b` |
| Prompt fixes: an instrument that is not a company, the run's own news, recalled ratings as past calls, no example confidence band | `agents/` | `ad7224c`, `36f07f1`, `a12258a`, `3e21fba` |
| Earnings: the EPS estimate trend, revisions and price targets; `include_next_report=False` | `dataflows/vendors/yahoo/earnings.py` | `e6ea026`, `f50d0ec` |
| SEC EDGAR statements one row per period, with our cutoff: facts filed before `as_of` | `dataflows/vendors/sec_edgar.py` | `5d34860` |
| A caller's tool node stays its own when the result budget is off | `graph/` | `a5e8606` |
| "Today" is UTC's: the future-date refusal, "historical", the OHLCV cache's day, SEC's default date and the CLI's | `dataflows/date_window.py` (`get_current_date`), `vendors/yahoo/ohlcv.py` (`_utc_now`), `cli/` | `d082305` |
| A symbol already Yahoo's skips the alias table (`as_given=True`), so the share WTI is not asked as the future CL=F: `get_fundamentals`, the three statements, `get_insider_transactions`, `get_earnings_context`, `get_fund_profile`, `get_news_yfinance` | `dataflows/symbols.py` (`normalize_symbol`), `vendors/yahoo/` | `d082305` |
| The Jev gate's TypeSafe key from `api_key_for("typesafe")` when the config has one, never then the environment's (`TYPESAFE_API_KEY` only without it); each answered judgement carries the reply's `model` and `usage` for the caller to meter; `jev_screen(api_key=)`; `ask_system_one` returns a `SystemOneReply` | `agents/debate_gate.py`, `agents/post_screen.py` | `d082305` |

### What stonks-bot changes when its pin reaches `d082305`

- Pass `as_given=True` to the fork's Yahoo tools (the `YAHOO` vendor in `data/sources.py`) and drop `remapped`'s
  refusal; the check in `tests/test_upstream_contract.py` moves with it.
- Delete the host-clock refusal of P-12 (`pipeline/run.py`, "this server's local date"): the fork's "today" is
  UTC's.
- Put a `typesafe` key in the KeyRing; refuse a gated run without one before anything is spent (the ring's
  refusal raises from `jev_debate_gate`); meter each verdict's `usage` at TypeSafe's price; pass the ring's key
  to `jev_screen`.

## Ledger

Upstream closed contributors' pull requests and re-landed them in releases, so the ledger tracks the number each
change carries ("—": came with the release merge).

| Upstream # | Title | Upstream state | In fork via | Fork commit | Note |
|---|---|---|---|---|---|
| #1613 | v0.7.1 release | released (`c454491`) | merged into main | `5278eb0`, CI `097ccdd`, `69225ee` | current base; its statement layout and non-finite portfolio check replace ours |
| #1536 | v0.7.0 release | released (`e8f5503`) | release | `ad38511`, `8f53b64` | previous base; its ChatGPT-plan provider and start-up check are not wired |
| #1478 | v0.6.0 release | released (`1394a3f`) | release | — | base before that |
| #1518 | a decision scored from the first close after its date | re-landed in v0.7.0 | release | — | memory log unused |
| #1542 | statements laid out one row per period | re-landed in v0.7.1 (#1517) | release | — | our cutoff kept: facts filed before `as_of` |
| #1545 | UK, Japan, Canada and Australia FRED aliases | open | cherry-picked | `7e9f435` | |
| #1416 | Jev endpoint from `TYPESAFE_BASE_URL` | re-landed in v0.6.0 | release | — | |
| #1417 | Gemini 600 s timeout | re-landed in v0.6.0 | release | — | |
| #1428 | past decisions settled beside the analysts | re-landed in v0.6.0 | release | — | `PackMemory` stands in |
| #1440 | per-tier provider | re-landed in v0.6.0, its thinking-setting fix in v0.7.0 | release | — | an idea |
| #1442 | Alpha Vantage refusal as a vendor error | re-landed in v0.6.0 | release | — | |
| #1456 | Yahoo money figures with currency | re-landed in v0.6.0 | release | — | |
| #1461 | crypto subreddits | re-landed in v0.6.0 | release | — | `subreddits_for` |
| #1465 | euro-area FRED aliases | re-landed in v0.6.0 | release | — | |
| #1466 | a quoted rating read as evidence | re-landed in v0.6.0 | release | — | `parse_rating` |
| #1467/#1469 | Yahoo search news fallback | re-landed in v0.6.0 | release | — | |
| #1476 | invalid model-written start date | re-landed in v0.6.0 | release | — | |
| #1281 | cache-friendly prompt order | open | adapted | `ad38511` | |
| #835 | earnings context tool | open | adapted | `ad38511` | past `as_of` gets surprises only |
| #819 | ETF profile | open | adapted | `ad38511` | past `as_of` withheld |
| #1407 | sentiment sources hook (ours) | closed unmerged | fork feature | `ad38511` | `sentiment_sources` |
| #1494 (part) | Claude structured output as JSON schema | open | adapted | `5dd1b6a` | |
| #1489/#1658 | retry once on a structured parse to nothing | open | ported | `b1aefcb` | |
| #1491 | OpenAI service tier (Flex) | open | ported | `9383af7` | off unless set |
| #1404 | Jev debate gate | open | ported | `a21244f`, `d082305` | off by default; its key from `api_key_for`, its usage on the verdict (ours) |
| #1513 | rating at the current price | open | cherry-picked | `50d28e3` | |
| #1509 | portfolio context refuses NaN | re-landed in v0.7.1 | release | — | |
| #1504 | a missing price row is not a holiday | open | cherry-picked | `535cef6` | |
| #1507 | analyst tool-result context bounded | open | ported by hand | `2debc1e`, `a5e8606` | pinned off in stonks-bot (`research/llm.PINNED`) |
| #1617 | Claude Haiku 5.5 in model catalog and effort gate | open | ported | `0b1a549` | |
| #1618 | CLI prefs sanitize guards malformed saved types | open | ported | `0b1a549` | |
| #1629 | Alpha Vantage insider transactions capped and CSV-formatted | open | ported | `0b1a549` | `insider_transaction_limit` |
| #1633 | OpenRouter Claude 5.5 / Fable 5.1 suppress forced tool_choice | open | adapted | `0b1a549` | reconciled with #1640 |
| #1634 | backtest summary counts pending REVIEW cells as pending | open | ported | `0b1a549` | |
| #1635 | settlement skips infinite closes | open | ported | `0b1a549` | |
| #1636/#1637/#1644 | backtest rating-shuffle test and per-indicator tool resilience | open | adapted | `0b1a549` | English comments |
| #1638 | non-finite structured price fields coerced to None; Windows CI | open | ported | `0b1a549` | |
| #1640 | REVIEW replacement on re-run, 0-round guard, OpenRouter DeepSeek tool_choice | open | adapted | `0b1a549` | UUID temp path (#1648), DeepSeek-only required tool_choice (#1633) |
| #1645 | explicit api_key kwarg works without provider env var | open | ported | `0b1a549` | |
| #1646/#1647 | Polymarket non-array JSON and non-finite/out-of-range probabilities skipped | open | ported | `0b1a549` | |
| #1648 | unique temp file names for memory log atomic writes | open | ported | `0b1a549` | |
| #1649 | Yahoo news search retry inside yf_retry, quote-feed error fallback, warning filter | open | ported | `0b1a549` | |
| #1651 | FRED 3m_treasury alias and strict alphanumeric series ID validation | open | adapted | `0b1a549` | alias also added to `macro_analyst.py` |
| #1653 | clear_all_checkpoints removes only SQLite sidecars (-wal, -shm, -journal) | open | ported | `0b1a549` | |
| #1659 | localized Chinese rating labels parsed in extract_rating | open | adapted | `0b1a549` | fixed `\s*` regex escape |
| #1661 | Alpha Vantage statements at the frequency asked, one CSV row per period | open | adapted | `fe1181c`, `fcf6357` | |
| #1664/#1688 | a bank's revenue read from RevenuesNetOfInterestExpense | open | adapted | `fe1181c` | |
| #1671 | yfinance floor 1.8.0 | open | ported | `6c55c8e` | |
| #1680 | ChatGPT plan keeps the arguments of tool calls made in one turn | open | ported | `6c55c8e` | provider not wired in stonks-bot; #1673 (no parallel calls) left out |
| #1681 | global news searched by phrase, one article per topic in turn | open | ported | `6c55c8e` | seven short queries; #1684/#1690 are the same fix |
| #1682 | a windowed indicator reported only once its window is full | open | ported | `6c55c8e` | "N/A: needs N sessions of history"; stonks-bot's numbers come from its quant engine |
| #1686 (part) | price history anchored at the analysis date; the cache records its span | open | adapted | `6c55c8e` | a cache with no Date column is a miss; its warm-up half is #1682's |
| #1694 | Yahoo's free cash flow labelled levered; the standard figure from the cash-flow statement | open | ported | `6c55c8e` | |
| #1695 | `replace_file` removes its temporary file when the write fails | open | ported | `6c55c8e` | |
| #1707 | Yahoo price rows with no close dropped and named | open | ported | `6c55c8e` | |
| #1711 (part) | a ticker may not start with a dot or hold `..`; Gulf currencies | open | adapted | `6c55c8e` | its company aliases left out (`STC` is a NYSE ticker) and its dotenv guard |
| #1716 | an OpenAI-compatible server asked for the Responses API | open | adapted | `6c55c8e` | off by default; the environment variable added |
| #1524 | a columnless OHLCV cache refetched | closed unmerged | adapted | `af217ca` | an empty, window-line-only, unparsable or undecodable cache is a miss, downloaded and replaced; upstream caught `EmptyDataError` alone |
| #1827 | missing data is not evidence for a rating | open (TypeScript) | rewritten in Python | `7f4fb83` | one sentence in both managers' prompts; stonks-bot's quick judge already had its own. No model run has measured its effect |
| #1832 | profile fractions shown as percentages | open (TypeScript) | rewritten in Python | `2f018c9` | Yahoo's margins and returns, which stood bare beside a yield in percent; the ETF profile already did |
| #1845 (part) | a DCF does not mix the reporting and listing currencies | open (TypeScript) | idea, in stonks-bot | sb `4f1dd295`, sb `cee2973d` | only the guard, which 1.0.0 already had: `analysis/valuation.py` had none, and valued Imperial Oil's CAD figures at its USD price. The PR's own change, amounts typed in by the caller, does not apply |

## Read and left out

| Upstream # | Why |
|---|---|
| #1406, #1432 | watching: each adds an analyst tool, and stonks-bot's `ANALYST_TOOLS` would drift |
| #1700 | the shuffle test is in from #1636/#1644 |
| #1699 | vectorbt, a new dependency for a backtest stonks-bot does not run |
| #1674 | tests only |
| #1691 | README |
| #1673, #1684, #1690 | the same fixes as #1680 and #1681 |
| #1714, #1732, #1735, #1728, #1736, #1737 | written against the TypeScript tree |
| #1632 | vendors chosen through environment variables: stonks-bot chooses vendors itself, through its Settings and `data/providers.py` |
| #922 | Bluesky, Mastodon and Fear & Greed sentiment sources (closed unmerged): left out for now, pending the owner's decision on new data sources |
| #1670, #1698, #1713, #1717, #1720, #1731 | large features outside what stonks-bot uses (a web UI, a crypto trader, a research platform) |
| #1738, #1746 | npm dependency bumps for the TypeScript tree |
| #1739 | written against the TypeScript tree (re-landed in 1.0.2): its news list labels a listing time; the Python Yahoo reader dates an article by its publication time alone |
| #1741, #1742 | written against the TypeScript tree (closed): Shanghai and Shenzhen listings on Yahoo; `normalize_symbol` already keeps `.SS`/`.SZ` and maps `.SH` to `.SS` |
| #1744 | written against the TypeScript tree: its `record_decision` tool acknowledges a repeated call; the Python line has no such tool |
| #1751, #1753 | written against the TypeScript tree: model providers through a local Claude, Gemini or Antigravity CLI subscription; stonks-bot calls provider APIs on its own keys and meters them |
| #1749, #1755–#1761 | one contributor's own signal pipeline (notification cards, a whale agent, GitHub workflows) added at the repository root, outside `tradingagents/` |
| #1791, #1795 | written against the TypeScript tree: a flat series correlates as null, not ±1 from a rounded mean; stonks-bot's correlation is pandas' (`data/correlation.py`), which gives about 0 there, read as uncorrelated, never ±1 |
| #1810 | written against the TypeScript tree: returns equal up to rounding are taken as constant, so a Sharpe ratio is not about 10¹⁴; stonks-bot's backtest Sharpe (`analysis/backtest.py`) has the same edge, reached only by an equity curve growing at one exact rate, which no fill-priced backtest makes |
| #1768, #1794, #1807 | written against the TypeScript tree: the portfolio optimiser's weights and a peer comparison's repeated tickers; stonks-bot has neither |
| #1762, #1767, #1769, #1772, #1773, #1774, #1777, #1780, #1781, #1786, #1805, #1806, #1809 | written against the TypeScript tree: its web interface, plan tool, model providers (the Responses API option is #1716's, taken), Yahoo formatting, Indian market tools, citation and news-source display in its terminal, the decision log, turn cleanup and a tool-call review gate |
| #1782 | written against the TypeScript tree: CFTC Commitments of Traders positioning, a keyless new data source for the macro analyst; a source worth adding in stonks-bot's own data layer, pending the owner's decision on new data sources, as #922 |
| #1804 | a sample job-listing source for company research, against the TypeScript tree |
| #1763, #1764, #1788, #1789, #1801 | npm dependency bumps for the TypeScript tree |
| #1785, #1802 | closed: Telegram desk alerts, and a Vietnamese market fork of the whole repository |
| #1842 | flat closes give a false SMA crossing: pandas and pandas-ta give the exact mean (200 random series, no gap), and TA-Lib (`QUANT_TALIB`, off by default) left a rounding gap on 194 of them but no false crossing, over 50 equal closes |
| #1822 | two values for one date: no duplicate date in three years of Yahoo bars for twelve listings, funds, pairs, futures and indices |
| #1824, #1839 | the DCF's sensitivity grid and a zero enterprise value: stonks-bot's DCF has no grid and is not made without positive owner earnings |
| #1829 | a cumulative cash flow read as one quarter: `sec_edgar.py` already takes the quarter where filed and names a span to date in its column |
| #1828 | news one agent lacked called missing for the whole run: the judges read the run's evidence index (`evidence_digest`), and `report_or_absent` names an absent report |
| #1830 | growth ranked after rounding: stonks-bot's screener rounds a score after it ranks |
| #1841 | a note on a final bar taken as provisional: stonks-bot drops the running bar by the session clock, not by a note |
| #1826 | `reasoning_effort` for an OpenAI-compatible server: stonks-bot wires no such provider |
| #1816 | candlestick patterns through TA-Lib: a new set of signals, with no evidence yet that they change a ruling |
| #1835, #1844 | Tauric's API, which the Python line does not read |
| #1833, #1838, #1849 | a paper portfolio, data tools over MCP and NSE quotes over MCP: features for the TypeScript app; agent-invoked fetching is not reproducible |
| #1847, #1848, #1814 | its agent files' byte-order mark, a terminal preview's columns, its README |
| #1812, #1813, #1818, #1819, #1846 | dependency bumps for the TypeScript tree |
