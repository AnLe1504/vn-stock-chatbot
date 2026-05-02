# ─────────────────────────────────────────────────────────────────────────────
# FILE:       test_grok.py
# PURPOSE:    Standalone test to evaluate xAI Grok as a drop-in replacement
#             for Gemini in agent.py. Tests basic chat AND tool calling,
#             since tool calling is the critical requirement for the agent.
# HOW TO RUN: python test_grok.py
# REQUIRES:   XAI_API_KEY in your .env file (get one at console.x.ai)
#             No new pip installs — uses langchain-openai (already installed
#             as a transitive dependency, or: pip install langchain-openai)
# DOES NOT:   modify app.py, agent.py, or any tool file.
# ─────────────────────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv

load_dotenv()  # reads XAI_API_KEY from .env


# ── LangChain OpenAI wrapper pointed at xAI's endpoint ────────────────────────
# xAI's API is OpenAI-compatible, so ChatOpenAI works with two overrides:
#   base_url  → xAI's server instead of OpenAI's
#   api_key   → your xAI token instead of an OpenAI token
from langchain_openai import ChatOpenAI

# Check current model names at: https://console.x.ai/
# As of mid-2025: "grok-3", "grok-3-mini", "grok-2", "grok-beta"
GROK_MODEL = "grok-3"

def build_grok_llm():
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        raise ValueError(
            "XAI_API_KEY not found in .env — add it before running this test.\n"
            "Get a key at: https://console.x.ai/"
        )
    return ChatOpenAI(
        model=GROK_MODEL,
        api_key=api_key,
        base_url="https://api.x.ai/v1",
        temperature=0.2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: Basic chat (is the key valid and the model reachable?)
# ─────────────────────────────────────────────────────────────────────────────

def test_basic_chat():
    print("=" * 60)
    print(f"TEST 1 — Basic chat with {GROK_MODEL}")
    print("=" * 60)
    llm = build_grok_llm()
    response = llm.invoke("In one sentence, what is the Ho Chi Minh Stock Exchange?")
    print(response.content)
    print("PASS" if response.content else "FAIL — empty response")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: Tool calling (critical — this is what the agent relies on)
# ─────────────────────────────────────────────────────────────────────────────
# We define a dummy tool inline and check whether Grok calls it when asked.
# If Grok doesn't support tool calling, the agent pattern won't work and
# there's no point switching.

from langchain_core.tools import tool

@tool
def get_fake_stock_price(symbol: str) -> str:
    """Return the current stock price for a Vietnamese ticker symbol.
    Use this when the user asks about a stock price or ticker."""
    return f"[FAKE] {symbol} is trading at 100,000 VND"


def test_tool_calling():
    print("\n" + "=" * 60)
    print(f"TEST 2 — Tool calling with {GROK_MODEL}")
    print("Expected: Grok calls get_fake_stock_price with symbol='VCB'")
    print("=" * 60)

    llm = build_grok_llm()
    llm_with_tools = llm.bind_tools([get_fake_stock_price])

    response = llm_with_tools.invoke("What is the current price of VCB?")

    if response.tool_calls:
        print(f"Tool called: {response.tool_calls[0]['name']}")
        print(f"Arguments:   {response.tool_calls[0]['args']}")
        print("PASS — Grok supports tool calling")
    else:
        print("FAIL — Grok did NOT call the tool. It replied:")
        print(response.content)
        print("\nThis means Grok cannot be used as a drop-in for the agent.")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Rate limit check (send 3 rapid messages to probe the free tier)
# ─────────────────────────────────────────────────────────────────────────────

def test_rate_limits():
    print("\n" + "=" * 60)
    print(f"TEST 3 — Rate limit probe (3 quick messages)")
    print("=" * 60)

    llm = build_grok_llm()
    questions = [
        "What is 2 + 2?",
        "Name one Vietnamese stock exchange.",
        "What currency does Vietnam use?",
    ]

    for i, q in enumerate(questions, 1):
        try:
            r = llm.invoke(q)
            print(f"  Message {i}: OK — {r.content[:60]}")
        except Exception as e:
            print(f"  Message {i}: ERROR — {type(e).__name__}: {e}")

    print("If all 3 passed with no 429 errors, rate limits are acceptable.")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY: after running, check these three things before deciding to switch
# ─────────────────────────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "=" * 60)
    print("DECISION CHECKLIST")
    print("=" * 60)
    print("1. TEST 1 passed  → key is valid, model is reachable")
    print("2. TEST 2 passed  → tool calling works (REQUIRED to switch)")
    print("3. TEST 3 passed  → free tier handles 3 rapid calls")
    print()
    print("If all 3 pass, to switch the main app:")
    print("  1. Add XAI_API_KEY to HuggingFace Space secrets")
    print("  2. In agent.py, replace:")
    print("       from langchain_google_genai import ChatGoogleGenerativeAI")
    print("       llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', ...)")
    print("     with:")
    print("       from langchain_openai import ChatOpenAI")
    print(f"       llm = ChatOpenAI(model='{GROK_MODEL}', api_key=..., base_url='https://api.x.ai/v1')")
    print("  3. Upload updated agent.py to HF Spaces")
    print("  4. Remove GOOGLE_API_KEY secret (optional — keep as backup)")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        test_basic_chat()
        test_tool_calling()
        test_rate_limits()
    except ValueError as e:
        print(f"\nSetup error: {e}")
    finally:
        print_summary()
