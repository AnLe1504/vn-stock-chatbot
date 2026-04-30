"""
================================================================================
FILE:         tools/stock_price_tool.py
PURPOSE:      Tool 1 of the VN Stock Bot. Returns historical daily price data
              (OHLCV) for any stock listed on Vietnam's HOSE/HNX/UPCoM
              exchanges, plus the VNINDEX market index.
CALLER:       agent.py imports `get_stock_price` and registers it with
              LangChain's AgentExecutor as one of the agent's six tools.
DEPENDENCIES: vnstock (for the data API), langchain-core (for @tool decorator),
              pandas (transitively, returned by vnstock).
DATA SOURCE:  vnstock 4.x, source='KBS' — verified working on 2026-04-28.
              See api_test_report.txt.
================================================================================
"""

# ==============================================================================
# IMPORTS
# ==============================================================================

# `tool` is a decorator from LangChain. When you put @tool above a function,
# LangChain wraps the function in a BaseTool object the agent can route to.
# The wrapper reads the function's name, type hints, and docstring as metadata
# the LLM uses to decide whether to call this tool.
from langchain_core.tools import tool

# `Quote` is the vnstock class that fetches historical price data. We tested
# it in test_apis.py — the .history() method returns a pandas DataFrame with
# columns: time, open, high, low, close, volume.
from vnstock import Quote


# ==============================================================================
# THE TOOL FUNCTION
# ==============================================================================
# The @tool decorator below converts get_stock_price() from a plain Python
# function into a LangChain BaseTool. After this transformation:
#   - The agent (not your code) decides when to call it
#   - The function name + type hints + docstring become the LLM's routing info
#   - Exceptions raised inside get the caught and returned to the agent loop
@tool
def get_stock_price(symbol: str, start_date: str, end_date: str, interval: str = "1D") -> str:
    """Fetch historical daily price data (OHLCV) for a Vietnam-listed stock or the VNINDEX market index.

    USE THIS TOOL when the user asks about:
        - The current or recent price of a Vietnamese stock ("What is VCB trading at?")
        - Historical price performance ("How has FPT done this month?")
        - Price charts or trends ("Show me HPG's price history from January")
        - Movement of the overall Vietnamese market ("How is the VNINDEX doing?")
        - Any question containing words like: ticker, price, trading, performance,
          chart, history, OHLC, close, high, low, volume

    DO NOT use this tool for:
        - Financial statements (revenue, profit, P/E) → use get_financial_data
        - Top gainers/losers across the market → use get_market_movers
        - Macro indicators (GDP, inflation) → use get_macro_data

    ARGUMENTS:
        symbol:     A Vietnam stock ticker, ALL UPPERCASE.
                    Examples: 'VCB', 'FPT', 'HPG', 'TCB', 'MBB', 'VNINDEX'.
                    Must be a real listed ticker — futures contracts (VN30F1M)
                    are not supported.
        start_date: Beginning of the date range, ISO format 'YYYY-MM-DD'.
                    Example: '2025-01-01'.
        end_date:   End of the date range, ISO format 'YYYY-MM-DD'. Must be
                    after start_date. Example: '2025-04-27'.
        interval:   Bar interval. Default '1D' (daily). Other valid values:
            '1W' (weekly), '1M' (monthly). The LLM may omit this for
            most price questions; specify only when the user asks
            for weekly/monthly resolution.


    RETURNS:
        A multi-line text summary with the symbol, the date range, the first
        and last close prices, percent change over the period, the period
        high and low, and the average daily trading volume. On error, returns
        a single-line message describing what went wrong.
    """

    # --------------------------------------------------------------------------
    # STEP 1: Call the API inside try/except
    # --------------------------------------------------------------------------
    # We wrap the API call so a network error or bad ticker can't crash the
    # whole agent. Whatever happens, the function must return a STRING the
    # LLM can read — never let an exception escape this function.
    try:
        # Build the Quote object for the requested symbol. We hardcode
        # source='KBS' because:
        #   1. KBS is the source we verified working in test_apis.py
        #   2. The 'VCI' source is blocked when running from cloud hosts like
        #      HuggingFace Spaces, where this bot will be deployed
        # Then call .history() with explicit start/end dates and daily interval.
        # This returns a pandas DataFrame.
        df = Quote(symbol=symbol, source='KBS').history(
            start=start_date,
            end=end_date,
            interval=interval,
        )

    # `Exception` catches anything vnstock might raise: network errors, bad
    # tickers ("FAKE123"), invalid dates, vnstock internal errors, etc.
    # We use a broad catch on purpose — the goal is "never crash the agent",
    # not granular error classification.
    except Exception as e:
        # Return a clear, short message naming the symbol and the date range
        # so the LLM can apologize specifically. type(e).__name__ gives us
        # the exception class (e.g. "ConnectionError") without leaking a
        # full Python traceback into the user-facing reply.
        return (
            f"Could not fetch price for {symbol} between {start_date} and "
            f"{end_date}. Error type: {type(e).__name__}."
        )

    # --------------------------------------------------------------------------
    # STEP 2: Handle the "valid call but no rows" case
    # --------------------------------------------------------------------------
    # The API can succeed (no exception) yet return an empty DataFrame. This
    # happens when the ticker is real but has no trading data in the date
    # range — e.g. a newly-listed stock, a holiday-only window, or a future
    # date range. We must distinguish this from STEP 1's failure: the API
    # is fine, the data simply isn't there.
    if df is None or df.empty:
        return (
            f"No price data available for {symbol} between {start_date} "
            f"and {end_date}. The ticker may be valid but inactive in that "
            f"date range."
        )

    # --------------------------------------------------------------------------
    # STEP 3: Compute summary statistics from the DataFrame
    # --------------------------------------------------------------------------
    # df.iloc[0] is the FIRST row (oldest date in the range).
    # df.iloc[-1] is the LAST row (most recent date).
    # We pull the close price from each — this is the standard reference
    # price for "what was the stock worth that day".
    first_close = df['close'].iloc[0]
    last_close = df['close'].iloc[-1]

    # Percent change from first close to last close. We guard against
    # divide-by-zero (which shouldn't happen for a real stock, but better
    # safe than sorry). The formula: (new - old) / old * 100.
    if first_close == 0:
        percent_change = 0.0
    else:
        percent_change = (last_close - first_close) / first_close * 100

    # Highest high and lowest low across the entire period — useful context
    # for the LLM when summarizing volatility.
    period_high = df['high'].max()
    period_low = df['low'].min()

    # Average daily volume — gives the LLM a sense of liquidity. .mean()
    # returns a float; we'll round it when formatting.
    average_volume = df['volume'].mean()

    # Number of trading sessions in the returned data. Useful for the LLM
    # to know "this is a 76-day window" vs "we only got 3 days back".
    n_sessions = len(df)

    # --------------------------------------------------------------------------
    # STEP 4: Format the summary as a multi-line string
    # --------------------------------------------------------------------------
    # We return a STRING, not a DataFrame. The LLM reads tool output as text
    # and re-quotes it to the user — a raw DataFrame would confuse it.
    # f-strings let us embed values directly. {x:,.2f} formats a number with
    # thousands separators and 2 decimal places. {x:,.0f} drops the decimals.
    summary = (
        f"Price summary for {symbol} ({start_date} to {end_date}, Interval: {interval}):\n"
        f"- Trading sessions: {n_sessions}\n"
        f"- First close ({start_date}): {first_close:,.2f}\n"
        f"- Last close ({end_date}):  {last_close:,.2f}\n"
        f"- Percent change: {percent_change:+.2f}%\n"
        f"- Period high: {period_high:,.2f}\n"
        f"- Period low:  {period_low:,.2f}\n"
        f"- Average daily volume: {average_volume:,.0f} shares"
    )

    # Return the formatted string. This is what the agent feeds back into
    # the LLM, which then writes the user-facing reply.
    return summary


# ==============================================================================
# STANDALONE SMOKE TEST
# ==============================================================================
# This block only runs when you execute this file DIRECTLY (e.g.
# `python tools/stock_price_tool.py`). When agent.py imports this file, the
# `__name__` variable is "tools.stock_price_tool" instead of "__main__", so
# this block is skipped. This is a standard Python pattern for "module also
# acts as a script".
if __name__ == "__main__":

    # Note: because @tool wraps our function, we don't call it like a normal
    # Python function (get_stock_price("VCB", ...)). We have to use .invoke()
    # and pass arguments as a dictionary. This is how the agent will call it
    # at runtime, so testing it this way mirrors real usage.

    print("--- Test 1: VCB (real stock — should print a summary) ---")
    print(get_stock_price.invoke({
        "symbol": "VCB",
        "start_date": "2025-01-01",
        "end_date": "2025-04-27",
        "interval": "1W",
    }))

    print("\n--- Test 2: FAKE123 (bogus ticker — should print error message) ---")
    print(get_stock_price.invoke({
        "symbol": "FAKE123",
        "start_date": "2025-01-01",
        "end_date": "2025-04-27",
    }))

    print("\n--- Test 3: VNINDEX (market index — should print a summary) ---")
    print(get_stock_price.invoke({
        "symbol": "VNINDEX",
        "start_date": "2025-01-01",
        "end_date": "2025-04-27",
        "interval": "1M"
    }))
