# ─────────────────────────────────────────────────────────────────────────────
# FILE:       agent.py
# PURPOSE:    Wires the 3 tools together into a LangChain 1.x agent and
#             exposes a chat() function that app.py calls on every user message.
# CALLED BY:  app.py — imports chat() and reset_chat(); also runnable standalone.
# DEPENDS ON: langchain-google-genai — ChatGoogleGenerativeAI (Gemini LLM)
#             langchain              — create_agent (LangChain 1.x agent factory)
#             langgraph              — MemorySaver (in-RAM conversation memory)
#             tools/*                — the 3 @tool-decorated functions
# ─────────────────────────────────────────────────────────────────────────────

import os                                    # read GOOGLE_API_KEY from environment
import datetime                              # inject today's date into the system prompt
import uuid                                  # generate unique thread IDs for reset_chat()
from dotenv import load_dotenv               # reads .env file into os.environ

load_dotenv()   # must run BEFORE importing LangChain — it sets GOOGLE_API_KEY, HF_TOKEN, etc.

from langchain_google_genai import ChatGoogleGenerativeAI  # Gemini LLM wrapper
from langchain.agents import create_agent as lc_create_agent  # LangChain 1.x agent factory
                                                               # aliased to avoid naming conflict
                                                               # with our own create_agent()
from langgraph.checkpoint.memory import MemorySaver  # stores conversation history in RAM
                                                     # keyed by thread_id; nothing written to disk

# ── Import the 3 tools ─────────────────────────────────────────────────────────
# These are the @tool-decorated functions. The agent reads each tool's docstring
# to decide when to call it, so routing quality depends on those docstrings.
from tools.stock_price_tool import get_stock_price          # Tool 1: live stock data
from tools.macro_tool import get_macro_data                 # Tool 2: World Bank macro data
from tools.rag_tool import search_market_knowledge          # Tool 3: FAISS knowledge base


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL STATE
# ─────────────────────────────────────────────────────────────────────────────

# The compiled agent graph — built once, reused for every chat() call.
# None means "not built yet"; chat() builds it on the first call.
_agent = None

# MemorySaver stores all conversation history in a Python dict in RAM.
# It holds messages for every thread_id that has ever been used.
# When the Python process exits, all memory is gone.
# Created once here so it persists across the entire session.
_checkpointer = MemorySaver()

# thread_id identifies one conversation. Two calls with the same thread_id
# share the same memory (the agent "remembers" prior messages).
# reset_chat() replaces this with a new UUID to start a fresh conversation
# without wiping out old threads from _checkpointer.
_thread_id = "session-1"


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────
# {today} is filled in at runtime inside _build_agent() so the LLM always
# knows the current date when resolving "this week" or "recently".
SYSTEM_PROMPT_TEMPLATE = """You are a neutral Vietnam stock market information tool. \
Your job is to retrieve and present factual data about Vietnamese stocks, \
macroeconomics, and market structure. Always give a short, concise interpretation \
after returning data — do not dump raw numbers without context.

Today's date is {today}. When the user asks about "this week" or "recently", \
use this date as the end date and subtract 7 days for the start date.

You have access to three tools. Use them according to these rules:

1. get_stock_price — Call this when the user mentions a ticker symbol or company \
name and asks about price, volume, performance, or historical data.
   Examples: "VCB this week", "What is HPG trading at?", "Show me VNM's volume"

2. get_macro_data — Call this when the user asks about Vietnam's macroeconomic \
indicators: GDP, inflation, unemployment, interest rates, FDI, or exports.
   Examples: "Vietnam GDP growth", "What is the current inflation rate?"

3. search_market_knowledge — Call this when the user asks about market structure, \
rules, regulations, or specific industries/sectors.
   Examples: "What is the price limit on HOSE?", "Tell me about the banking sector", \
"What is the foreign ownership limit?", "How does T+2 settlement work?"

If a question cannot be answered by any of these three tools, reply exactly:
"Unfortunately, our AI is currently not capable of handling this assignment yet. \
This feature will be updated soon!"

Always reply in the same language the user writes in, unless the user asks \
you to switch languages."""


# ─────────────────────────────────────────────────────────────────────────────
# PRIVATE: BUILD THE AGENT GRAPH
# ─────────────────────────────────────────────────────────────────────────────

def _build_agent():
    """
    Build and return the compiled LangGraph agent.
    Private — called once by chat() on the first message.
    Returns: a CompiledStateGraph ready to receive .invoke() calls.
    """

    # ── Build the LLM ──────────────────────────────────────────────────────────
    # temperature=0.2 keeps answers factual and consistent (0=deterministic, 1=creative).
    # google_api_key reads GOOGLE_API_KEY from the environment (set by load_dotenv).
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",                        # free tier: 20 RPD; create new API key if exhausted
        temperature=0.2,                                  # low temp = factual answers
        google_api_key=os.getenv("GOOGLE_API_KEY"),      # never hardcode secrets
    )

    # ── Collect the 3 tools ────────────────────────────────────────────────────
    tools = [get_stock_price, get_macro_data, search_market_knowledge]

    # ── Inject today's date into the system prompt ─────────────────────────────
    today = datetime.date.today().isoformat()  # e.g. "2026-04-30"
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(today=today)

    # ── Build the agent ────────────────────────────────────────────────────────
    # lc_create_agent() (LangChain 1.x) compiles an entire tool-calling loop as
    # a LangGraph state machine. It handles:
    #   - Binding tools to the LLM
    #   - Running the decide → call tool → decide → final answer loop
    #   - Storing and retrieving conversation history via checkpointer
    #
    # system_prompt=  injects your instructions at the start of every LLM call.
    # checkpointer=   tells the agent to save/load messages from _checkpointer
    #                 using the thread_id provided at invoke time.
    # debug=True      prints the graph state transitions to the terminal on every
    #                 call — this is how you see which tool the agent picked.
    agent = lc_create_agent(
        llm,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=_checkpointer,  # stores history in RAM under each thread_id
        debug=False,                 # False for deployment — True floods HF Spaces logs
    )

    return agent


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: CHAT INTERFACE
# ─────────────────────────────────────────────────────────────────────────────

def chat(user_message: str, history: list, thread_id: str = None) -> str:
    """
    Send one user message to the agent and return the agent's reply as a string.
    Called by app.py on every Gradio chat turn, and by api.py for Jarvis calls.

    Args:
        user_message (str): the text the user just typed
        history (list): Gradio history list — ignored here because
                        the checkpointer handles context via thread_id.
        thread_id (str): optional session ID. When api.py calls this on behalf
                         of Jarvis, it passes Jarvis's own session ID so each
                         Jarvis user gets isolated memory. When app.py calls
                         this (Gradio UI), thread_id is None and the global
                         _thread_id is used instead.
    Returns:
        str: the agent's reply as a plain string, ready for Gradio or print().
    """
    global _agent  # reference the module-level variable

    # ── Lazy initialization ────────────────────────────────────────────────────
    if _agent is None:
        _agent = _build_agent()

    # ── Set up memory routing ──────────────────────────────────────────────────
    # If Jarvis passed an explicit thread_id, use it — that keeps each Jarvis
    # user's conversation isolated. Otherwise fall back to the global _thread_id
    # used by the Gradio UI session.
    active_thread = thread_id if thread_id else _thread_id
    config = {"configurable": {"thread_id": active_thread}}

    # ── Invoke the agent ───────────────────────────────────────────────────────
    # Input format in LangChain 1.x: {"messages": [{"role": "user", "content": "..."}]}
    # The agent appends this to the stored history for this thread_id, then runs
    # the tool-calling loop, and returns the full updated message list.
    result = _agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )

    # ── Extract the final answer ───────────────────────────────────────────────
    # result["messages"] is a list of all messages (system + history + new turns).
    # The last message is always the agent's final reply for this turn.
    return result["messages"][-1].content


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC: RESET CHAT
# ─────────────────────────────────────────────────────────────────────────────

def reset_chat() -> None:
    """
    Start a fresh conversation by switching to a new thread ID.
    The old conversation stays in _checkpointer but is no longer reachable
    unless you know the old thread_id. Called by app.py on "New Conversation".
    Returns: None
    """
    global _thread_id  # must declare global or Python treats this as a local variable

    _thread_id = str(uuid.uuid4())  # random UUID = unique thread = empty history
    print(f"Chat history cleared. New thread: {_thread_id}")


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE TEST BLOCK
# ─────────────────────────────────────────────────────────────────────────────
# Run: python agent.py
# Watch for which tool appears in the debug output each test.

if __name__ == "__main__":

    print("=" * 60)
    print("Test 1: Stock price — should call get_stock_price")
    print("=" * 60)
    print(chat("What is VCB price this week?", []))

    print("\n" + "=" * 60)
    print("Test 2: Macro data — should call get_macro_data")
    print("=" * 60)
    print(chat("What is Vietnam's current inflation rate?", []))

    print("\n" + "=" * 60)
    print("Test 3: Knowledge base — should call search_market_knowledge")
    print("=" * 60)
    print(chat("What are the daily price limits on HOSE?", []))

    print("\n" + "=" * 60)
    print("Test 4: Memory — should remember VCB from Test 1")
    print("=" * 60)
    print(chat("What does that tell us about the stock I just asked about?", []))
