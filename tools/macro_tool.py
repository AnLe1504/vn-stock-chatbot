"""
================================================================================
FILE:         tools/macro_tool.py
PURPOSE:      Tool 4 of the VN Stock Bot. Returns Vietnam's macroeconomic
              indicators (GDP growth, inflation, unemployment, lending rate,
              GDP per capita, FDI) by querying the public World Bank API.
CALLED BY:    agent.py — registered alongside the 5 other tools so the agent
              can route macro questions ("What is Vietnam's inflation?") here.
DEPENDS ON:   requests   — fires HTTP GETs to the World Bank API
              langchain-core — provides the @tool decorator
              (no API key needed; World Bank is public and free)
DATA SOURCE:  World Bank v2 indicator API. Verified working 2026-04-28 in
              test_apis.py — see api_test_report.txt block 4.
================================================================================
"""

# ==============================================================================
# IMPORTS
# ==============================================================================

# `requests` is Python's standard HTTP library. We use it directly (no SDK
# wrapper) because the World Bank exposes a simple REST endpoint and writing
# raw HTTP teaches the underlying mechanics. Returns a Response object whose
# .json() method parses the response body as JSON.
import requests

# `tool` is LangChain's decorator that wraps a function into a BaseTool the
# agent can route to. It uses the function name, type hints, and docstring
# as the LLM's routing metadata.
from langchain_core.tools import tool


# ==============================================================================
# INDICATOR CATALOG
# ==============================================================================
# Module-level constant — defined once, reused on every call.
# Key   = human-readable label the LLM and user can recognize
# Value = (World Bank indicator code, unit string for formatting)
# Codes verified working in test_apis.py (block 4). Adding new indicators is
# as simple as appending to this dict; the rest of the function loops over it.
INDICATORS = {
    # GDP growth rate, annual % change. Most-cited "is the economy growing?" metric.
    "GDP growth rate":       ("NY.GDP.MKTP.KD.ZG", "%"),
    # Consumer Price Index — annual inflation, %.
    "Inflation (CPI)":       ("FP.CPI.TOTL.ZG",    "%"),
    # Modeled ILO unemployment estimate, % of total labor force.
    "Unemployment rate":     ("SL.UEM.TOTL.ZS",    "%"),
    # Lending interest rate banks charge prime customers, %.
    "Lending interest rate": ("FR.INR.LEND",       "%"),
    # GDP per capita in constant 2015 USD — proxy for living standard.
    "GDP per capita":        ("NY.GDP.PCAP.KD",    "USD"),
    # Foreign Direct Investment net inflows in current USD — capital flowing in.
    "FDI net inflows":       ("BX.KLT.DINV.CD.WD", "USD"),
    #Vietnam's exports of goods and services as a percent of GDP
    "Exports (% of GDP)":    ("NE.EXP.GNFS.ZS", "%"),
}

# Base URL pattern. {code} is filled in for each indicator.
# - country/VN  → Vietnam (ISO-3166 country code)
# - format=json → ask for JSON instead of XML (default is XML)
# - mrv=5       → "most recent values, 5" → World Bank returns the latest 5
#                 data points; older years are available but we don't need them
WORLD_BANK_URL = "https://api.worldbank.org/v2/country/VN/indicator/{code}?format=json&mrv=5"


# ==============================================================================
# THE TOOL FUNCTION
# ==============================================================================
@tool
def get_macro_data(query: str = "") -> str:
    """Fetch Vietnam's latest macroeconomic indicators from the World Bank.

    USE THIS TOOL when the user asks about:
        - Vietnam's GDP, GDP growth, or economy size
        - Inflation, CPI, or rising prices in Vietnam
        - Unemployment in Vietnam
        - Interest rates / lending rates in Vietnam
        - GDP per capita / standard of living
        - Foreign direct investment (FDI)
        - Generic "how is Vietnam's economy doing" or "macro overview" questions
        - Give me a summary of Vietnam's economic health.
        - How much did Vietnam export last year?
        - I need the latest GDP per capita and FDI numbers for a presentation.
        - Give me a macro summary of Vietnam: GDP, Inflation, and Unemployment.
        - Compare the GDP growth rate with the inflation rate to see if growth is real.

    DO NOT use this tool for:
        - Individual stock prices → use get_stock_price
        - Company financial statements → use get_financial_data
        - Stock market gainers/losers → use get_market_movers
        - News headlines → use get_market_news

    ARGUMENTS:
        query: Optional free-text from the user. If it contains keywords like
               "GDP", "inflation", "unemployment", "interest", "FDI", or
               "per capita", the tool returns ONLY that indicator. Otherwise
               (or if empty), the tool returns ALL six indicators as a
               full macro overview. Default is an empty string.

    RETURNS:
        A multi-line text summary. Each line shows: indicator name,
        latest value, unit, and the year that value is from. If a single
        indicator fails to fetch, that one line is replaced with an error
        note while the others still appear. If everything fails, returns
        a single error message string.
    """

    # --------------------------------------------------------------------------
    # STEP 1: Decide which indicators to fetch (filter by query keywords)
    # --------------------------------------------------------------------------
    # Lowercase the query once so keyword matching is case-insensitive.
    # Without .lower(), "GDP" and "gdp" would not match the same way.
    q = query.lower()

    # Map of keyword → indicator name. The LLM might phrase questions many
    # ways; this is a simple "if any of these substrings appear, focus on
    # this indicator." Order matters slightly: the FIRST match wins.
    KEYWORD_MAP = {
        # ── GDP growth rate (English) ──────────────────────────────────────────
        "gdp growth":           "GDP growth rate",
        "growth":               "GDP growth rate",
        "economic growth":      "GDP growth rate",
        "gdp":                  "GDP growth rate",
        "output growth":        "GDP growth rate",

        # ── GDP growth rate (Vietnamese) ───────────────────────────────────────
        # "tăng trưởng" = growth; "kinh tế" = economy
        "tăng trưởng gdp":      "GDP growth rate",
        "tăng trưởng kinh tế":  "GDP growth rate",
        "tăng trưởng":          "GDP growth rate",
        "kinh tế tăng":         "GDP growth rate",
        "tốc độ tăng":          "GDP growth rate",

        # ── Inflation (CPI) (English) ──────────────────────────────────────────
        "inflation":            "Inflation (CPI)",
        "cpi":                  "Inflation (CPI)",
        "price":                "Inflation (CPI)",
        "cost of living":       "Inflation (CPI)",
        "consumer prices":      "Inflation (CPI)",
        "purchasing power":     "Inflation (CPI)",

        # ── Inflation (CPI) (Vietnamese) ───────────────────────────────────────
        # "lạm phát" = inflation; "giá cả" = prices; "chỉ số giá" = price index
        "lạm phát":             "Inflation (CPI)",
        "giá cả":               "Inflation (CPI)",
        "chỉ số giá":           "Inflation (CPI)",
        "giá tiêu dùng":        "Inflation (CPI)",
        "chi phí sinh hoạt":    "Inflation (CPI)",

        # ── Unemployment rate (English) ────────────────────────────────────────
        "unemployment":         "Unemployment rate",
        "jobless":              "Unemployment rate",
        "job market":           "Unemployment rate",
        "labor market":         "Unemployment rate",
        "jobs":                 "Unemployment rate",
        "employment rate":      "Unemployment rate",

        # ── Unemployment rate (Vietnamese) ─────────────────────────────────────
        # "thất nghiệp" = unemployment; "việc làm" = employment/jobs
        "thất nghiệp":          "Unemployment rate",
        "tỷ lệ thất nghiệp":    "Unemployment rate",
        "việc làm":             "Unemployment rate",
        "thị trường lao động":  "Unemployment rate",

        # ── Lending interest rate (English) ────────────────────────────────────
        "interest":             "Lending interest rate",
        "lending":              "Lending interest rate",
        "borrowing cost":       "Lending interest rate",
        "loan rate":            "Lending interest rate",
        "prime rate":           "Lending interest rate",
        "bank rate":            "Lending interest rate",

        # ── Lending interest rate (Vietnamese) ─────────────────────────────────
        # "lãi suất" = interest rate; "lãi vay" = loan interest
        "lãi suất":             "Lending interest rate",
        "lãi vay":              "Lending interest rate",
        "lãi suất cho vay":     "Lending interest rate",
        "chi phí vay":          "Lending interest rate",

        # ── GDP per capita (English) ───────────────────────────────────────────
        "per capita":           "GDP per capita",
        "income per head":      "GDP per capita",
        "wealth per person":    "GDP per capita",
        "living standard":      "GDP per capita",
        "average income":       "GDP per capita",

        # ── GDP per capita (Vietnamese) ────────────────────────────────────────
        # "đầu người" = per person/capita; "bình quân" = average
        "bình quân đầu người":  "GDP per capita",
        "gdp đầu người":        "GDP per capita",
        "thu nhập bình quân":   "GDP per capita",
        "mức sống":             "GDP per capita",
        "thu nhập":             "GDP per capita",

        # ── FDI net inflows (English) ──────────────────────────────────────────
        "fdi":                  "FDI net inflows",
        "foreign invest":       "FDI net inflows",
        "foreign capital":      "FDI net inflows",
        "direct investment":    "FDI net inflows",
        "capital inflows":      "FDI net inflows",

        # ── FDI net inflows (Vietnamese) ───────────────────────────────────────
        # "đầu tư trực tiếp nước ngoài" = foreign direct investment
        "đầu tư trực tiếp":     "FDI net inflows",
        "vốn ngoại":            "FDI net inflows",
        "đầu tư nước ngoài":    "FDI net inflows",
        "vốn fdi":              "FDI net inflows",

        # ── Exports (% of GDP) (English) ───────────────────────────────────────
        "export intensity":     "Exports (% of GDP)",
        "exports as % of gdp":  "Exports (% of GDP)",
        "trade openness":       "Exports (% of GDP)",
        "export share":         "Exports (% of GDP)",
        "export gdp":           "Exports (% of GDP)",
        "total exports":        "Exports (% of GDP)",
        "export":               "Exports (% of GDP)",

        # ── Exports (% of GDP) (Vietnamese) ───────────────────────────────────
        # "xuất khẩu" = exports; "kim ngạch" = trade volume
        "xuất khẩu":            "Exports (% of GDP)",
        "kim ngạch xuất":       "Exports (% of GDP)",
        "hàng xuất":            "Exports (% of GDP)",
    }

    # Find the first keyword in the query that matches one of our indicators.
    # If none match, `selected` stays None and we fetch ALL indicators below.
    selected = None
    for keyword, indicator_name in KEYWORD_MAP.items():
        if keyword in q:
            selected = indicator_name
            break  # first match wins; don't keep scanning

    # Build the working dict: either the one matched indicator, or all of them.
    if selected:
        # Tip: dict comprehension here is just a one-key dict, but using the
        # same shape as INDICATORS keeps the loop below simple.
        targets = {selected: INDICATORS[selected]}
    else:
        targets = INDICATORS  # no keyword match → return everything

    # --------------------------------------------------------------------------
    # STEP 2: Fetch each indicator and collect formatted result lines
    # --------------------------------------------------------------------------
    # We accumulate one human-readable line per indicator into this list. At
    # the end we join the lines with "\n" to produce the final summary string.
    output_lines = []

    # Track how many indicators failed. If ALL of them fail, we return a
    # single error message instead of a half-empty summary.
    failure_count = 0

    # Loop over each indicator in our `targets` dict.
    # `name` is the human label; `code` is the World Bank ID; `unit` is "%" or "USD".
    for name, (code, unit) in targets.items():

        # Fill the {code} placeholder in the URL template.
        url = WORLD_BANK_URL.format(code=code)

        # Try the HTTP request. We isolate failures PER indicator so that one
        # broken endpoint doesn't kill the whole response — the user still
        # sees the other 5 indicators.
        try:
            # GET the URL with a 10-second timeout. Without timeout the call
            # could hang forever if the server is slow or unreachable, which
            # would freeze the whole agent.
            r = requests.get(url, timeout=10)

            # raise_for_status() converts a 4xx/5xx HTTP status into an
            # HTTPError exception. Without this line, a 404 would be treated
            # as a success and we'd try to .json() an HTML error page.
            r.raise_for_status()

            # Parse the JSON body. World Bank returns a 2-item list:
            #   data[0] = metadata about the request (page count, etc.)
            #   data[1] = the actual list of yearly data points (newest first)
            data = r.json()

            # Defensive shape check. If the response isn't a 2-item list
            # something is very wrong (different schema, error envelope, etc.)
            # Raising ValueError here jumps to our except block below.
            if not isinstance(data, list) or len(data) < 2 or data[1] is None:
                raise ValueError("World Bank response did not contain data")

            entries = data[1]

            # Filter out entries where 'value' is None — happens for the most
            # recent year(s) when data isn't published yet. Without this
            # filter, "latest" might be a None and break the format string.
            non_null = [e for e in entries if e.get("value") is not None]

            # If after filtering nothing is left, treat as no-data. We DON'T
            # raise here because the request technically succeeded — we just
            # don't have a usable number. Append a dedicated message and
            # continue to the next indicator.
            if not non_null:
                output_lines.append(f"- {name}: no recent data available")
                continue  # skip to the next indicator in the loop

            # `entries` arrives newest-first per World Bank's response order,
            # so the first non-null entry IS the latest value.
            latest = non_null[0]
            year = latest["date"]      # e.g. "2024"
            value = latest["value"]    # float

            # Format the value. USD figures are typically large (billions of
            # dollars or thousands per capita); thousands separators help
            # readability. % figures use 2 decimal places — a meaningful
            # precision for inflation/growth rates.
            if unit == "USD":
                formatted_value = f"${value:,.0f}"
            else:
                formatted_value = f"{value:.2f}{unit}"

            # Push the success line. Example:
            #   "- GDP growth rate: 7.09% (2024)"
            output_lines.append(f"- {name}: {formatted_value} ({year})")

        # Catch ANY exception raised by the requests/parsing code:
        #   - requests.exceptions.RequestException (connection, timeout, HTTPError)
        #   - ValueError from our defensive shape check
        #   - JSONDecodeError if response body isn't JSON
        # Broad catch is intentional — for each indicator we want a graceful
        # message, not a crash.
        except Exception as e:
            failure_count += 1
            # Show the failure inline so the user (and the LLM) can tell which
            # specific indicator failed. type(e).__name__ gives the exception
            # class without leaking a full traceback.
            output_lines.append(
                f"- {name}: could not fetch ({type(e).__name__})"
            )

    # --------------------------------------------------------------------------
    # STEP 3: Build the final summary string
    # --------------------------------------------------------------------------

    # If EVERY indicator we attempted failed, return a single clear error
    # message instead of a wall of failure lines. The agent can then apologize
    # with a useful explanation rather than reciting six "could not fetch"s.
    if failure_count == len(targets):
        return (
            "Could not fetch any Vietnam macro data from the World Bank API "
            "right now. The service may be unreachable. Please try again."
        )

    # Header line tells the LLM what it's looking at — useful when it re-quotes
    # this back to the user. We adapt the header based on whether we filtered.
    if selected:
        header = f"Vietnam macro indicator — {selected} (source: World Bank):"
    else:
        header = "Vietnam macroeconomic overview (source: World Bank):"

    # Join header + all the lines. \n produces real newlines in the final
    # string, which the LLM and Gradio chat interface render correctly.
    return header + "\n" + "\n".join(output_lines)


# ==============================================================================
# STANDALONE SMOKE TEST
# ==============================================================================
# Runs only when this file is executed directly (`python tools/macro_tool.py`),
# not when agent.py imports it. This is the standard Python idiom for "module
# is also a script" — __name__ equals "__main__" only on direct execution.
if __name__ == "__main__":

    # Test 1: empty query → should fetch all 6 indicators.
    print("--- Test 1: empty query (full overview) ---")
    print(get_macro_data.invoke({"query": ""}))

    # Test 2: keyword-filtered query → should return only the inflation line.
    print("\n--- Test 2: 'inflation' query (filtered) ---")
    print(get_macro_data.invoke({"query": "What is Vietnam's inflation rate?"}))

    # Test 3: free-text query that hits no keywords → should fall back to full
    # overview, exercising the "no match → return all" branch.
    print("\n--- Test 3: 'economic overview' (no keyword match → full set) ---")
    print(get_macro_data.invoke({"query": "Give me a Vietnam economic overview"}))

    # Test 4: Export query ->
    print("\n--- Test 4: export keyword ---")
    print(get_macro_data.invoke({"query":  "How much does Vietnam export in 2024?"}))
