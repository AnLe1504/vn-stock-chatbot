# ─────────────────────────────────────────────────────────────────────────────
# FILE:       app.py
# PURPOSE:    Gradio web UI that wraps agent.py, logs every exchange to
#             logs/conversations.jsonl, and serves the chat at localhost:7860.
# CALLED BY:  Run manually: python app.py
#             On HuggingFace Spaces: the platform runs this automatically.
# DEPENDS ON: gradio — web UI framework (ChatInterface, launch)
#             agent  — chat() and reset_chat() from agent.py
# ─────────────────────────────────────────────────────────────────────────────

import json                              # serialize each log entry to a JSON string
import gradio as gr                      # Gradio web UI framework
from datetime import datetime, timezone  # UTC timestamp — timezone-aware, sortable
from pathlib import Path                 # create logs/ directory without os.makedirs
from agent import chat, reset_chat       # agent functions built in agent.py


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# Path to the log file. One JSON object per line (JSONL format).
# Opened in append mode so old entries are never overwritten.
LOG_FILE = "logs/conversations.jsonl"

# These strings appear as clickable example buttons below the chat input.
# They let graders and demo viewers quickly test all 3 tools without typing.
# Covers: stock price tool, macro tool (x2), and knowledge base tool (x3).
EXAMPLES = [
    "What is VCB's price this week?",
    "What is Vietnam's current GDP growth rate?",
    "What is the foreign ownership limit for banking stocks?",
    "I'm new to Vietnam investing, what do I need to know?",
    "How is Vietnam's economy performing compared to neighbors?",
    "What sectors benefit most from Vietnam's FTSE upgrade?",
]


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING HELPER
# ─────────────────────────────────────────────────────────────────────────────

def log_conversation(user_msg: str, assistant_reply: str) -> None:
    """
    Append one user/assistant exchange to logs/conversations.jsonl.
    Creates the logs/ directory first if it does not exist.
    Args:
        user_msg (str): the user's message text
        assistant_reply (str): the agent's reply text
    Returns: None
    """

    # ── Ensure logs/ directory exists ──────────────────────────────────────────
    # exist_ok=True means no error if the folder already exists — safe to call
    # on every message without checking first.
    # Without this line, open() below would raise FileNotFoundError on a fresh clone.
    Path("logs").mkdir(exist_ok=True)

    # ── Build the log entry ────────────────────────────────────────────────────
    # datetime.now(timezone.utc) → timezone-aware UTC time.
    # .isoformat() → "2026-05-01T14:32:00+00:00" — alphabetically sortable.
    # Using UTC (not local time) means entries are consistent regardless of
    # where the app runs (your laptop, HuggingFace Spaces, etc.)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user":      user_msg,
        "assistant": assistant_reply,
    }

    # ── Write to file ──────────────────────────────────────────────────────────
    # "a" = append mode — never truncates the file, just adds to the end.
    # json.dumps() converts the dict to a single-line JSON string.
    # ensure_ascii=False preserves Vietnamese characters (ơ, ề, ạ, etc.)
    #   instead of escaping them as \uXXXX sequences.
    # The trailing "\n" makes each entry its own line — this is what makes
    # the format JSONL (JSON Lines), not a JSON array.
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO RESPONSE HANDLER
# ─────────────────────────────────────────────────────────────────────────────

def respond(message: str, history: list) -> str:
    """
    Called by Gradio on every user message submission.
    Passes the message to the agent, logs the exchange, and returns the reply.
    Args:
        message (str): the text the user just submitted
        history (list): Gradio's visual chat history — ignored here because
                        agent.py's MemorySaver checkpointer handles context.
    Returns:
        str: agent's reply — Gradio renders this as the assistant's chat bubble.
    """

    # ── Sync memory when user clears the chat ─────────────────────────────────
    # When the user clicks Gradio's Clear button, the next message arrives with
    # history=[] (empty list). We use this as the signal to also reset the agent's
    # MemorySaver so the LLM forgets the old conversation.
    # Without this check, the visual bubbles would be cleared but the agent would
    # still remember the prior session — the two would be out of sync.
    if len(history) == 0:
        reset_chat()

    # ── Call the agent ─────────────────────────────────────────────────────────
    # chat() in agent.py picks the right tool, runs it, and returns a plain string.
    # Wrapped in try/except so quota errors (429) return a readable message instead
    # of crashing the entire Gradio process on HuggingFace Spaces.
    try:
        reply = chat(message, history)
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            reply = (
                "The AI is temporarily rate-limited (Gemini free-tier quota reached). "
                "Please wait 1–2 minutes and try again."
            )
        else:
            reply = f"An error occurred: {type(e).__name__}. Please try again."

    # ── Log AFTER getting the reply ────────────────────────────────────────────
    log_conversation(message, reply)

    # ── Return the reply to Gradio ─────────────────────────────────────────────
    return reply


# ─────────────────────────────────────────────────────────────────────────────
# BUILD AND LAUNCH THE UI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Build the chat interface ───────────────────────────────────────────────
    # gr.ChatInterface() creates a complete chatbot UI from a single function.
    # Included automatically: chat bubbles, text input, submit button,
    #   clear button, retry button, and the example query buttons below.
    #
    # fn=respond    → the function Gradio calls on every submission
    # title=        → H1 heading shown at the top of the page
    # description=  → subtitle text shown below the title
    # examples=     → list of strings rendered as clickable query buttons
    demo = gr.ChatInterface(
        fn=respond,
        title="VN Stock Chatbot",
        description=(
            "Ask about Vietnamese stocks, macroeconomic indicators, "
            "or market structure and regulations."
        ),
        examples=EXAMPLES,
    )

    # ── Start the local server ─────────────────────────────────────────────────
    # Starts a web server at http://127.0.0.1:7860.
    # Keep this terminal open — closing it kills the server.
    # share=False (default) → local only. Do NOT add share=True for HuggingFace;
    # the Space handles public serving automatically.
    demo.launch()
